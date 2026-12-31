"""Survivor packing and write/read RoPE geometry for Wave 3."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import pairwise
from operator import index

import torch
from torch import Tensor

from .contracts import INVALID_PAGE_ID, LAYOUT_NAMES, Layout, gap_positions, safe_gap_cap


def _integers(values: Sequence[int] | Tensor) -> tuple[int, ...]:
    if isinstance(values, Tensor):
        if values.ndim == 2 and values.shape[0] == 1:
            values = values[0]
        if values.ndim != 1:
            raise ValueError("expected a vector or a single batch row")
        values = values.tolist()
    result = []
    for i in values:
        if isinstance(i, bool):
            raise ValueError("expected integers, got a boolean")
        result.append(index(i))
    return tuple(result)


def build_survivor_indices(
    prefix_len: int,
    selected_pages: Sequence[int],
    *,
    page_size: int = 64,
    sink_tokens: int = 4,
    local_window: int = 512,
    excluded_pages: Sequence[int] = (),
) -> tuple[int, ...]:
    """Union at the original cut. Exclusions also remove sink and tail tokens."""
    if page_size <= 0 or min(prefix_len, sink_tokens, local_window) < 0:
        raise ValueError("need positive page_size and nonnegative token counts")
    excluded = set(_integers(excluded_pages))
    kept = set(range(min(sink_tokens, prefix_len)))
    kept.update(range(max(0, prefix_len - local_window), prefix_len))
    for page in set(_integers(selected_pages)):
        if page == INVALID_PAGE_ID or page in excluded:
            continue
        if page < 0:
            raise ValueError(f"invalid page id {page}")
        start = page * page_size
        kept.update(range(start, min(start + page_size, prefix_len)))
    return tuple(i for i in sorted(kept) if i // page_size not in excluded)


def build_layout(
    name: str,
    physical_indices: Sequence[int] | Tensor,
    token_ids: Sequence[int] | Tensor,
    next_position: int,
    *,
    accepted_context_limit: int = 32768,
    prefix_version: str = "v0",
    gap_cap_override: int | None = None,
    n_online: int = 1,
) -> Layout:
    """Build a layout from packed IDs or a physical prefix ending at the cut.

    For Gsafe, reserve the question plus generation budget via n_online.
    A gap override can tighten that bound or replace the fixed G64 cap.
    """
    if name not in LAYOUT_NAMES:
        raise ValueError(f"unknown layout {name!r}")
    phys = _integers(physical_indices)
    cap = 64 if gap_cap_override is None else gap_cap_override
    if name == "Gsafe":
        gaps = sum(j > i + 1 for i, j in pairwise((-1, *phys, next_position)))
        cap = min(cap, safe_gap_cap(
            len(phys), n_online, gaps, max_pos=accepted_context_limit, hard_cap=64
        ))
    write_cap = read_cap = None
    if name in ("D", "Y"):
        write_cap = 0
    if name in ("B_static", "D", "X"):
        read_cap = 0
    if name in ("G64_G64", "Gsafe"):
        write_cap = read_cap = cap
    if name == "P_G64":
        read_cap = cap
    write, write_start = gap_positions(phys, next_position, write_cap)
    read, read_start = gap_positions(phys, next_position, read_cap)
    if write and write[-1] >= accepted_context_limit:
        raise ValueError("survivor write position exceeds accepted context")
    # Gather before converting a long archive into a CPU manifest.
    if isinstance(token_ids, Tensor) and token_ids.ndim == 2 and token_ids.shape[0] == 1:
        token_ids = token_ids[0]
    if len(token_ids) != len(phys):
        if len(token_ids) != next_position:
            raise ValueError("expected packed IDs or the full prefix up to next_position")
        if isinstance(token_ids, Tensor):
            gather = torch.tensor(phys, device=token_ids.device, dtype=torch.long)
            token_ids = token_ids.index_select(0, gather)
        else:
            token_ids = [token_ids[i] for i in phys]
    return Layout(
        layout_name=name,
        physical_token_indices=phys,
        packed_token_ids=_integers(token_ids),
        write_positions=tuple(write),
        read_positions=tuple(read),
        query_start_read_pos=read_start,
        query_start_write_pos=write_start,
        accepted_context_limit=accepted_context_limit,
        prefix_version=prefix_version,
    )


Tables = tuple[Tensor, Tensor]
TableSource = Tables | Callable[[Tensor], Tables]


def rope_cos_sin(
    positions: Tensor,
    head_dim: int,
    *,
    inv_freq: Tensor | None = None,
    cos_sin_fn: TableSource | None = None,
    rope_theta: float = 1000000.0,
) -> Tables:
    """FP32 [tokens, head_dim] tables shared across heads and layers.

    A callable receives a 1D positions tensor and returns aligned rows.
    A (cos, sin) pair is an absolute lookup table. Both forms support
    leading singleton axes and either one or two copies of each half.
    """
    if positions.ndim != 1 or head_dim <= 0 or head_dim % 2:
        raise ValueError("expected 1D positions and a positive even head dimension")
    if cos_sin_fn is None:
        if inv_freq is None:
            if rope_theta <= 0:
                raise ValueError("rope_theta must be positive")
            dims = torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32)
            inv_freq = 1.0 / (rope_theta ** (dims / head_dim))
        freq = torch.as_tensor(inv_freq, device=positions.device, dtype=torch.float32)
        if freq.shape != (head_dim // 2,):
            raise ValueError("expected one inverse frequency per pair")
        angles = positions.float()[:, None] * freq
        angles = torch.cat((angles, angles), -1)
        return angles.cos(), angles.sin()

    aligned = callable(cos_sin_fn)
    cos, sin = cos_sin_fn(positions) if aligned else cos_sin_fn

    def rows(table: Tensor) -> Tensor:
        table = torch.as_tensor(table, device=positions.device)
        if table.ndim < 2 or any(size != 1 for size in table.shape[:-2]):
            raise ValueError("expected RoPE table shaped [..., positions, dim] with singleton batch")
        table = table.reshape(table.shape[-2:])
        if not aligned:
            table = table.index_select(0, positions)
        if table.shape[-1] == head_dim // 2:
            table = torch.cat((table, table), -1)
        if table.shape != (positions.numel(), head_dim):
            raise ValueError("RoPE table and key dimensions do not match")
        return table.float()

    return rows(cos), rows(sin)


def apply_rotary(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply HuggingFace's rotate_half convention in the input dtype."""
    left, right = x.chunk(2, dim=-1)
    return x * cos.to(x.dtype) + torch.cat((-right, left), -1) * sin.to(x.dtype)


def rephase_cos_sin(
    write_positions: Tensor,
    read_positions: Tensor,
    head_dim: int,
    *,
    inv_freq: Tensor | None = None,
    cos_sin_fn: TableSource | None = None,
    rope_theta: float = 1000000.0,
) -> Tables:
    """Compose read with inverse write once, for use on all packed KV heads."""
    if write_positions.shape != read_positions.shape:
        raise ValueError("write and read positions must match in length")
    # Form the phase difference from the same rounded absolute angles that
    # produced the cache. Multiplying a long delta by inv_freq rounds differently.
    kwargs = dict(inv_freq=inv_freq, cos_sin_fn=cos_sin_fn, rope_theta=rope_theta)
    write = rope_cos_sin(write_positions, head_dim, **kwargs)
    read = rope_cos_sin(read_positions, head_dim, **kwargs)
    return relative_cos_sin(write, read)


def relative_cos_sin(write_pair: Tables, read_pair: Tables) -> Tables:
    """Compose two actual RoPE tables, including any nonunit scale."""
    cw, sw = (x.float() for x in write_pair)
    cr, sr = (x.float() for x in read_pair)
    head_dim = cw.size(-1)
    # For repeated halves, the determinant is cos² + sin², which can
    # differ from 1 under scaled RoPE. Invert the actual 2x2 write map.
    cw_pair, sw_pair = cw.roll(head_dim // 2, -1), sw.roll(head_dim // 2, -1)
    det = cw * cw_pair + sw * sw_pair
    invertible = (det != 0).all()
    if invertible.is_cuda:
        torch._assert_async(invertible, "singular write rotation")
    elif not invertible:
        raise ValueError("singular write rotation")
    return (cr * cw_pair + sr * sw_pair) / det, (sr * cw - cr * sw) / det


def rephase_keys_fp32(
    k_write: Tensor,
    write_positions: Sequence[int] | Tensor,
    read_positions: Sequence[int] | Tensor,
    *,
    inv_freq: Tensor | None = None,
    cos_sin_fn: TableSource | None = None,
    pre_rope_k: Tensor | None = None,
    rope_theta: float = 1000000.0,
) -> Tensor:
    """Rephase [..., tokens, head_dim] in FP32, casting back only at output."""
    write = torch.as_tensor(write_positions, device=k_write.device, dtype=torch.long)
    read = torch.as_tensor(read_positions, device=k_write.device, dtype=torch.long)
    if k_write.ndim < 2 or write.shape != read.shape or read.shape != (k_write.size(-2),):
        raise ValueError("expected one position per key token")
    kwargs = dict(inv_freq=inv_freq, cos_sin_fn=cos_sin_fn, rope_theta=rope_theta)
    if pre_rope_k is not None:
        if pre_rope_k.shape != k_write.shape:
            raise ValueError("pre_rope_k and k_write must have identical shapes")
        rotation = rope_cos_sin(read, k_write.size(-1), **kwargs)
        source = pre_rope_k
    else:
        rotation = rephase_cos_sin(write, read, k_write.size(-1), **kwargs)
        source = k_write
    return apply_rotary(source.float(), *rotation).to(k_write.dtype)


def build_packed_b_static_kv(
    donor_k: Tensor | Sequence[Tensor],
    donor_v: Tensor | Sequence[Tensor],
    layout: Layout,
    **rope_kwargs,
) -> tuple[Tensor, Tensor] | tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
    """Gather full donor tensors or layers and rotate each selected KV head once."""
    if layout.layout_name != "B_static":
        raise ValueError("expected a B_static layout")

    def layers(x):
        return (x,) if isinstance(x, Tensor) else tuple(x)

    keys, values = layers(donor_k), layers(donor_v)
    raw = rope_kwargs.pop("pre_rope_k", None)
    sources = keys if raw is None else layers(raw)
    if not keys or len(keys) != len(values) or len(keys) != len(sources):
        raise ValueError("expected matching donor key/value layers")
    device, dim = keys[0].device, keys[0].size(-1)
    indices = torch.tensor(layout.physical_token_indices, device=device, dtype=torch.long)
    read = torch.tensor(layout.read_positions, device=device, dtype=torch.long)
    if raw is None:
        rotation = rephase_cos_sin(indices, read, dim, **rope_kwargs)
    else:
        rotation = rope_cos_sin(read, dim, **rope_kwargs)
    packed_k = []
    packed_v = []
    for k, v, source in zip(keys, values, sources):
        if raw is not None and source.size(-2) == indices.numel():
            selected = source
        else:
            selected = source.index_select(-2, indices)
        packed_k.append(apply_rotary(selected.float(), *rotation).to(k.dtype))
        packed_v.append(v.index_select(-2, indices))
    if isinstance(donor_k, Tensor):
        return packed_k[0], packed_v[0]
    return tuple(packed_k), tuple(packed_v)
