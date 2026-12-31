"""Page-sparse GQA decode, Quest routing and pinned-host KV storage."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
import gc
import os
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor
from torch.nn import functional as F

from ..sota_bench.sparse_qwen import QuestTree, _beam_search, build_quest_hiertree

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def _require_triton() -> None:
    if triton is None or not torch.cuda.is_available():
        raise RuntimeError("Track 2 Triton kernels require CUDA and an installed Triton package")


if triton is not None:
    @triton.jit
    def _paged_decode(
        Q, KF, VF, KR, VR, SLOTS, OUT, group, n_fixed, n_slots, budget,
        kfh, kfn, kfd, vfh, vfn, vfd, krh, krs, krp, krd, vrh, vrs, vrp, vrd,
        SCALE: tl.constexpr, D: tl.constexpr, P: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        h = row // group
        d = tl.arange(0, D)
        q = tl.load(Q + row * D + d).to(tl.float32)
        acc = tl.zeros([D], tl.float32)
        m = -float("inf")
        z = 0.0
        nf = tl.cdiv(n_fixed, BLOCK_N)
        np = tl.cdiv(P, BLOCK_N)
        for block in range(0, nf + budget * np):
            if block < nf:
                t = block * BLOCK_N + tl.arange(0, BLOCK_N)
                valid = t < n_fixed
                k = tl.load(KF + h * kfh + t[:, None] * kfn + d[None, :] * kfd,
                            valid[:, None], other=0.).to(tl.float32)
                v = tl.load(VF + h * vfh + t[:, None] * vfn + d[None, :] * vfd,
                            valid[:, None], other=0.).to(tl.float32)
            else:
                # Keep int64 IDs at full width so e.g. 2**32 cannot alias slot zero.
                slot = tl.load(SLOTS + row * budget + (block - nf) // np)
                t = (block - nf) % np * BLOCK_N + tl.arange(0, BLOCK_N)
                valid = (slot >= 0) & (slot < n_slots) & (t < P)
                k = tl.load(KR + h * krh + slot * krs + t[:, None] * krp + d[None, :] * krd,
                            valid[:, None], other=0.).to(tl.float32)
                v = tl.load(VR + h * vrh + slot * vrs + t[:, None] * vrp + d[None, :] * vrd,
                            valid[:, None], other=0.).to(tl.float32)
            scores = tl.where(valid, tl.sum(k * q[None, :], 1) * SCALE, -float("inf"))
            new_m = tl.maximum(m, tl.max(scores, 0))
            # Even a leading sequence of masked pages must keep zero mass.
            shift = tl.where(new_m == -float("inf"), 0., new_m)
            alpha = tl.exp(m - shift)
            prob = tl.exp(scores - shift)
            acc = acc * alpha + tl.sum(prob[:, None] * v, 0)
            z = z * alpha + tl.sum(prob, 0)
            m = new_m
        tl.store(OUT + row * D + d, acc / tl.where(z > 0., z, 1.))

    @triton.jit
    def _quest_sum(x, M: tl.constexpr, D: tl.constexpr, SMALL: tl.constexpr):
        # Match PyTorch's FP32 CUDA sum by accumulating strided columns per
        # lane, then adjacent pairs. A different order can change close ranks.
        if D == 128:
            first, last = tl.split(tl.permute(tl.reshape(x, (M, 2, 2, 32)), (0, 3, 2, 1)))
            a, b = tl.split(first)
            c, d = tl.split(last)
            if SMALL:
                x = (a + c) + (b + d)
            else:
                x = a + b + c + d
        elif D == 64:
            a, b = tl.split(tl.permute(tl.reshape(x, (M, 2, 32)), (0, 2, 1)))
            x = a + b
        LANES: tl.constexpr = 32 if D >= 32 else D
        for level in tl.static_range(5):
            if LANES > (1 << level):
                a, b = tl.split(tl.reshape(x, (M, LANES >> (level + 1), 2)))
                x = a + b
        return tl.reshape(x, (M,))

    @triton.jit
    def _quest_candidates(
        Q, LO, HI, IDX, OUT, group, nodes, width, lh, ln, ld, hh, hn, hd,
        D: tl.constexpr, BLOCK_M: tl.constexpr, SMALL: tl.constexpr,
    ):
        row = tl.program_id(0)
        h = row // group
        d = tl.arange(0, D)
        m = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        idx = tl.load(IDX + row * width + m, m < width, other=-1)
        valid = (idx >= 0) & (idx < nodes)
        q = tl.load(Q + row * D + d).to(tl.float32)
        lo = tl.load(LO + h * lh + idx[:, None] * ln + d[None, :] * ld,
                     valid[:, None], other=0.).to(tl.float32)
        hi = tl.load(HI + h * hh + idx[:, None] * hn + d[None, :] * hd,
                     valid[:, None], other=0.).to(tl.float32)
        scores = _quest_sum(tl.maximum(q[None, :] * lo, q[None, :] * hi), BLOCK_M, D, SMALL)
        tl.store(OUT + row * width + m, tl.where(valid, scores, -float("inf")), m < width)


def _group_size(q: Tensor, kv_heads: int) -> int:
    """Flatten [1,H,Q,D] or [H,D] into adjacent query rows per KV head."""
    if q.ndim == 2:
        heads, length = q.size(0), 1
    elif q.ndim == 4 and q.size(0) == 1:
        heads, length = q.shape[1:3]
    else:
        raise ValueError("q must be [H,D] or [1,H,Q,D]")
    if min(heads, length, kv_heads) < 1 or heads % kv_heads:
        raise ValueError("expected nonempty GQA with H_q divisible by H_kv")
    return heads // kv_heads * length


def _indices(q: Tensor, pages: Tensor) -> Tensor:
    if pages.device != q.device or pages.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected int32/int64 page indices on the query device")
    if q.ndim == 4 and pages.ndim == 2:
        pages = pages[None, :, None, :]
    return pages.expand(*q.shape[:-1], pages.size(-1)).contiguous()


def _require_single_query(q: Tensor) -> None:
    # [H,D] is already a single decode step. Routing alone can still handle Q > 1.
    if q.ndim == 4 and q.size(2) != 1:
        raise ValueError("paged decode requires a single query (Q == 1) because it has no causal mask")


def _decode_inputs(
    q: Tensor, k_fixed: Tensor, v_fixed: Tensor, k_remote_cache: Tensor, v_remote_cache: Tensor,
    page_slots: Tensor,
) -> tuple[int, Tensor]:
    _require_single_query(q)
    kv = (k_fixed, v_fixed, k_remote_cache, v_remote_cache)
    if (k_fixed.ndim != 3 or k_remote_cache.ndim != 4 or k_fixed.shape != v_fixed.shape
            or k_remote_cache.shape != v_remote_cache.shape or k_remote_cache.size(2) < 1
            or any(x.device != q.device or x.size(-1) != q.size(-1)
                   or x.size(0) != k_fixed.size(0) for x in kv)):
        raise ValueError("expected paired [H_kv,F,D] and [H_kv,S,P,D] KV on the query device")
    return _group_size(q, k_fixed.size(0)), _indices(q, page_slots)


def pytorch_paged_gqa_decode(
    q: Tensor, k_fixed: Tensor, v_fixed: Tensor, k_remote_cache: Tensor, v_remote_cache: Tensor,
    page_slots: Tensor,
) -> Tensor:
    """FP32 single-query reference. Non-finite scores on valid keys propagate as NaN."""
    group, slots = _decode_inputs(q, k_fixed, v_fixed, k_remote_cache, v_remote_cache, page_slots)
    d = q.size(-1)
    rows = q.numel() // d
    heads = torch.arange(rows, device=q.device) // group
    slots = slots.reshape(rows, -1).long()
    n, p = k_remote_cache.shape[1:3]
    if not n:
        slots = slots[:, :0]
    valid = (slots >= 0) & (slots < n)

    def gather(fixed: Tensor, cache: Tensor) -> Tensor:
        remote = cache[heads[:, None], slots.masked_fill(~valid, 0)]
        remote = remote.masked_fill(~valid[..., None, None], 0.).flatten(1, 2)
        return torch.cat((fixed[heads], remote), dim=1).float()

    scores = (q.reshape(rows, 1, d).float() * gather(k_fixed, k_remote_cache)).sum(-1)
    # Reserve -inf for the mask, even if a genuine dot product overflowed to -inf.
    scores.masked_fill_(~scores.isfinite(), torch.nan)
    scores[:, k_fixed.size(1):].masked_fill_(~valid.repeat_interleave(p, dim=1), -torch.inf)
    if not k_fixed.size(1):
        # Avoid softmax over all -inf. Every value gathered for these rows is zero.
        scores.masked_fill_(~valid.any(dim=1, keepdim=True), 0.)
    weights = (scores * d ** -0.5).softmax(-1)
    return (weights[..., None] * gather(v_fixed, v_remote_cache)).sum(1).view_as(q).to(q.dtype)


def triton_paged_gqa_decode(
    q: Tensor, k_fixed: Tensor, v_fixed: Tensor, k_remote_cache: Tensor, v_remote_cache: Tensor,
    page_slots: Tensor,
) -> Tensor:
    """Single-kernel GQA. Each row sees its fixed KV and valid slots, with no causal mask."""
    group, slots = _decode_inputs(q, k_fixed, v_fixed, k_remote_cache, v_remote_cache, page_slots)
    _require_triton()
    d = q.size(-1)
    if not q.is_cuda or d not in (64, 128):
        raise ValueError("expected CUDA queries with D=64 or 128")
    q = q.contiguous()
    out = torch.empty_like(q)
    with torch.cuda.device(q.device):
        _paged_decode[(q.numel() // d,)](
            q, k_fixed, v_fixed, k_remote_cache, v_remote_cache, slots, out, group,
            k_fixed.size(1), k_remote_cache.size(1), slots.size(-1),
            *k_fixed.stride(), *v_fixed.stride(), *k_remote_cache.stride(), *v_remote_cache.stride(),
            d ** -0.5, d, k_remote_cache.size(2), 32, num_warps=4, num_stages=1,
        )
    return out


def triton_quest_envelope_candidates(
    q: Tensor, k_min: Tensor, k_max: Tensor, cand_idx: Tensor, out_scores: Tensor | None = None,
) -> Tensor:
    """Score only candidate boxes. Invalid node IDs receive negative infinity."""
    _require_triton()
    d = q.size(-1)
    if (not q.is_cuda or not 1 <= d <= 128 or d & (d - 1) or k_min.ndim != 3 or k_min.shape != k_max.shape
            or k_min.size(-1) != d or q.device != k_min.device or q.device != k_max.device):
        raise ValueError("expected CUDA [H_kv,N,D] envelopes with power-of-two D <= 128")
    group = _group_size(q, k_min.size(0))
    idx = _indices(q, cand_idx)
    if out_scores is None:
        out_scores = torch.empty_like(idx, dtype=torch.float32)
    if (out_scores.shape != idx.shape or not out_scores.is_contiguous()
            or out_scores.dtype != torch.float32 or out_scores.device != q.device):
        raise ValueError("out_scores must be a contiguous FP32 candidate-shaped tensor")
    if idx.numel():
        with torch.cuda.device(q.device):
            _quest_candidates[(q.numel() // d, triton.cdiv(idx.size(-1), 16))](
                q.contiguous(), k_min, k_max, idx, out_scores, group, k_min.size(1), idx.size(-1),
                *k_min.stride(), *k_max.stride(), d, 16, idx.numel() < 16, num_warps=4,
            )
    return out_scores


def triton_hiertree_beam_route(
    q: Tensor, tree: QuestTree, top_k: int, beam_width: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Match _beam_search ordering, physical IDs, padding and on-device node count."""
    _require_triton()
    beam = max(4, 2 * top_k) if beam_width is None else beam_width
    if top_k < 0 or beam < 1:
        raise ValueError("require top_k >= 0 and beam_width >= 1")
    count = q.new_zeros((), dtype=torch.long)
    offsets = torch.arange(tree.fanout, device=q.device)
    parents = None
    for depth in reversed(range(len(tree.levels))):
        level = tree.levels[depth]
        n = level.k_min.size(-2)
        if parents is None:
            candidates = torch.arange(n, device=q.device).expand(*q.shape[:-1], n)
            count += candidates.numel()
        else:
            candidates = (parents[..., None] * tree.fanout + offsets).flatten(-2)
            count += (candidates < n).sum()
        scores = triton_quest_envelope_candidates(q, level.k_min[0], level.k_max[0], candidates)
        rank = scores.topk(min(beam if depth else top_k, n, scores.size(-1)), dim=-1).indices
        parents = candidates.gather(-1, rank)
    if not tree.page_ids.numel():
        return parents, count
    pages = tree.page_ids[parents.clamp_max(n - 1)]
    return pages.masked_fill(parents >= n, -1), count


_MIB = 2**20


def _check_host_capacity(size: int) -> None:
    """Check available memory, including a possible cgroup limit, before pinning."""
    available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    info = Path("/proc/meminfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available = int(line.split()[1]) * 1024
    limit = Path("/sys/fs/cgroup/memory.max")
    if limit.exists() and (maximum := limit.read_text().strip()).isdecimal():
        available = min(available, int(maximum) - int(limit.with_name("memory.current").read_text()))
    if size > 0.9 * available:
        raise MemoryError(f"need {size / _MIB:.1f} MiB pinned with {available / _MIB:.1f} MiB available")


def _tree(pages: Tensor) -> QuestTree:
    lo, hi = torch.aminmax(pages, dim=-2)
    return build_quest_hiertree(lo[None], hi[None], torch.arange(pages.size(1), device=pages.device))


def _metadata_bytes(trees: Sequence[QuestTree]) -> int:
    return sum(t.page_ids.nbytes + sum(l.k_min.nbytes + l.k_max.nbytes for l in t.levels)
               for t in trees)


class _Timers:
    """Resolve CUDA event pairs only after the measured work is complete."""

    def __init__(self) -> None:
        self.events: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = {
            name: [] for name in ("route_ms", "attn_ms", "pcie_ms", "total_ms")
        }

    @contextmanager
    def measure(self, name: str, stream: torch.cuda.Stream) -> Iterator[torch.cuda.Event]:
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record(stream)
        yield end
        end.record(stream)
        self.events[name].append((begin, end))

    def elapsed(self) -> dict[str, float]:
        return {name: sum(a.elapsed_time(b) for a, b in pairs) for name, pairs in self.events.items()}


class OffloadedPagedKVStore:
    """Layer-local LRU with one contiguous pinned K+V slab per remote page.

    Use one compute stream for fetch and consumption. The transfer stream
    waits for previous reads before reusing a slot. Only the misses transfer
    KV payload, which is what pcie_bytes counts. Tiny routing and slot index
    transfers are included in wall time. load_layer is outside decode timing.
    """

    def __init__(
        self, n_layers: int, n_pages: int, *, h_kv: int = 2, head_dim: int = 128,
        page_size: int = 64, hot_cache_slots: int = 64, fixed_tokens: int = 576,
        dtype: torch.dtype = torch.bfloat16, device: str | torch.device = "cuda",
    ):
        if min(n_layers, n_pages, h_kv, head_dim, page_size, hot_cache_slots) < 1 or fixed_tokens < 0:
            raise ValueError("invalid cache dimensions")
        if torch.device(device).type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("pinned KV offload requires a CUDA device")
        self.n_pages = n_pages
        self.hot_cache_slots = hot_cache_slots
        self.page_bytes = 2 * h_kv * page_size * head_dim * dtype.itemsize
        self.host_bytes = n_layers * n_pages * self.page_bytes
        _check_host_capacity(self.host_bytes)
        page = (2, h_kv, page_size, head_dim)
        self.host = [torch.empty(n_pages, *page, dtype=dtype, pin_memory=True) for _ in range(n_layers)]
        self._cache = torch.empty(n_layers, hot_cache_slots, *page, dtype=dtype, device=device)
        self.device = self._cache.device
        self.k_cache, self.v_cache = self._cache.transpose(1, 3).unbind(2)
        self.fixed = torch.zeros(n_layers, 2, h_kv, fixed_tokens, head_dim, dtype=dtype, device=device)
        self.trees: dict[int, QuestTree] = {}
        self._lru: list[OrderedDict[int, int]] = [OrderedDict() for _ in range(n_layers)]
        self.transfer_stream = torch.cuda.Stream(device=self.device)
        self.reset_metrics()

    def reset_metrics(self) -> None:
        """Keep hot pages across the warmup boundary."""
        self.lru_hits = self.lru_misses = self.pcie_bytes = 0
        self.timers = _Timers()

    def flush(self) -> None:
        for table in self._lru:
            table.clear()

    @torch.no_grad()
    def load_layer(self, layer_idx: int, k: Tensor, v: Tensor, fixed: Tensor | None = None) -> None:
        """Ingest remote [H_kv, pages, P, D] and optional fixed [2, H_kv, F, D] KV."""
        if not 0 <= layer_idx < len(self.host):
            raise IndexError("invalid layer index")
        host = self.host[layer_idx]
        if (k.shape != host[:, 0].transpose(0, 1).shape or v.shape != k.shape
                or k.dtype != host.dtype or v.dtype != host.dtype):
            raise ValueError("remote KV shape or dtype mismatch")
        if layer_idx in self.trees:
            self.transfer_stream.synchronize()
        if fixed is not None:
            if fixed.shape != self.fixed[layer_idx].shape or fixed.dtype != host.dtype:
                raise ValueError("fixed KV shape or dtype mismatch")
            self.fixed[layer_idx].copy_(fixed)
        self._lru[layer_idx].clear()
        host[:, 0].copy_(k.transpose(0, 1))
        host[:, 1].copy_(v.transpose(0, 1))
        self.trees[layer_idx] = _tree(k.to(self.device))

    def fetch_pages(self, layer_idx: int, page_ids_unique: Sequence[int] | Tensor) -> Tensor:
        """Return device int32 slots in request order. Count each distinct page once."""
        if layer_idx not in self.trees:
            raise ValueError("load the layer before fetching")
        ids = page_ids_unique.tolist() if isinstance(page_ids_unique, Tensor) else list(page_ids_unique)
        needed = dict.fromkeys(ids)
        if len(needed) > self.hot_cache_slots:
            raise ValueError("the current unique page set exceeds hot_cache_slots")
        if any(not isinstance(p, int) or p < 0 or p >= self.n_pages for p in needed):
            raise ValueError("remote page out of bounds")
        table = self._lru[layer_idx]
        misses = []
        for page in needed:
            if page in table:
                table.move_to_end(page)
                continue
            if len(table) == self.hot_cache_slots:
                victim = next(p for p in table if p not in needed)
                slot = table.pop(victim)
            else:
                slot = len(table)
            table[page] = slot
            misses.append((page, slot))
        self.lru_hits += len(needed) - len(misses)
        self.lru_misses += len(misses)
        self.pcie_bytes += len(misses) * self.page_bytes
        slots = torch.tensor([table[p] for p in ids], dtype=torch.int32).to(
            self.device, non_blocking=True,
        )
        if misses:
            compute = torch.cuda.current_stream(self.device)
            transfer = self.transfer_stream
            transfer.wait_stream(compute)
            with torch.cuda.stream(transfer), self.timers.measure("pcie_ms", transfer) as ready:
                for page, slot in misses:
                    self._cache[layer_idx, slot].copy_(self.host[layer_idx][page], non_blocking=True)
            compute.wait_event(ready)
        return slots

    def decode_layer(self, layer_idx: int, q: Tensor, top_k: int) -> Tensor:
        """Route and consume heads together when their union fits in the LRU."""
        _require_single_query(q)  # Reject before splitting queries into flattened rows.
        stream = torch.cuda.current_stream(self.device)
        with self.timers.measure("total_ms", stream):
            with self.timers.measure("route_ms", stream):
                pages, _ = triton_hiertree_beam_route(q, self.trees[layer_idx], top_k)
            # The default beam reaches K real leaves or all available pages.
            ids = pages.flatten().tolist()
            fixed = self.fixed[layer_idx]
            k, v = self.k_cache[layer_idx], self.v_cache[layer_idx]
            if len(set(ids)) <= self.hot_cache_slots:
                slots = self.fetch_pages(layer_idx, ids).view_as(pages)
                with self.timers.measure("attn_ms", stream):
                    return triton_paged_gqa_decode(q, *fixed, k, v, slots)

            # Independent queries can collectively exceed capacity. Split
            # within KV groups so each row still sees its full K-page softmax.
            width = pages.size(-1)
            if width > self.hot_cache_slots:
                raise ValueError("a single query must fit in hot_cache_slots")
            group = _group_size(q, k.size(0))
            results = []
            for g, queries in enumerate(q.reshape(-1, q.size(-1)).split(group)):
                start = g * group * width
                for block in queries.split(self.hot_cache_slots // width):
                    stop = start + len(block) * width
                    slots = self.fetch_pages(layer_idx, ids[start:stop]).view(-1, width)
                    with self.timers.measure("attn_ms", stream):
                        results.append(triton_paged_gqa_decode(
                            block, *fixed[:, g:g+1], k[g:g+1], v[g:g+1], slots,
                        ))
                    start = stop
            return torch.cat(results).view_as(q)

    def stats(self) -> dict[str, float | int]:
        torch.cuda.synchronize(self.device)
        return dict(
            lru_hits=self.lru_hits, lru_misses=self.lru_misses, pcie_bytes=self.pcie_bytes,
            hit_rate=self.lru_hits / max(1, self.lru_hits + self.lru_misses),
            metadata_mb=_metadata_bytes(list(self.trees.values())) / _MIB,
            fixed_mb=self.fixed.nbytes / _MIB, hot_cache_mb=self._cache.nbytes / _MIB,
            host_ram_mb=self.host_bytes / _MIB,
            gpu_alloc_mb=torch.cuda.memory_allocated(self.device) / _MIB,
            gpu_peak_mb=torch.cuda.max_memory_allocated(self.device) / _MIB,
            **self.timers.elapsed(),
        )


_SHAPES = {"qwen1.5b": (28, 12), "qwen3b": (36, 16)}
_METHODS = ("dense_sdpa", "pytorch_eager_sparse", "triton_sparse_gpu",
            "triton_sparse_cpu_offload_cold", "triton_sparse_cpu_offload_75",
            "triton_sparse_cpu_offload_90")


def _workload(
    n_layers: int, heads: int, n_pages: int, top_k: int, slots: int,
    steps: int, locality: float, dtype: torch.dtype, rng: torch.Generator,
) -> tuple[Tensor, Tensor, Tensor]:
    """Encode sliding sets in actual keys and queries, without overriding routes.

    Up to four groups of correlated heads address different K-page subsets
    of a random permutation per layer. A strong key feature identifies each
    step's subset, so the real tree search produces the desired overlap.
    """
    groups = 4 if min(slots, n_pages) >= 4 * top_k else 2 if min(slots, n_pages) >= 2 * top_k else 1
    width = groups * top_k
    channels = max(1, groups // 2)
    period = min(128 // channels, steps)
    t = torch.arange(period, device="cuda")
    offset = (t * (width * (1 - locality))).round().long()
    pages = (offset[:, None] + torch.arange(width, device="cuda")) % n_pages
    pages = pages.view(period, groups, top_k).expand(period, channels * 2, top_k)
    features = t[:, None] * channels + torch.arange(channels, device="cuda")
    q = torch.randn(steps, n_layers, heads, 128, dtype=dtype, device="cuda", generator=rng) * .001
    dims = features.repeat(1, 2).repeat_interleave(heads // (2 * channels), 1)
    q.scatter_(-1, dims[torch.arange(steps, device="cuda") % period, None, :, None]
               .expand(-1, n_layers, -1, -1), 1.)
    return q, pages.view(period, 2, channels, top_k), features


def _systems_case(
    method: str, layers: int, heads: int, length: int, top_k: int, hot_slots: int,
    warmup: int, steps: int, dtype: torch.dtype,
) -> dict:
    p, fixed = 64, 576
    n_pages = length // p
    offload = "offload" in method
    cold = method.endswith("_cold")
    locality = .9 if method.endswith("_90") else .75
    rng = torch.Generator(device="cuda").manual_seed(42)
    queries, pattern, features = _workload(layers, heads, n_pages, top_k, hot_slots,
                                           warmup + steps, locality, dtype, rng)
    trees = []
    if offload:
        store = OffloadedPagedKVStore(layers, n_pages, hot_cache_slots=hot_slots, dtype=dtype)
    else:
        # Reject oversubscription even on systems that silently page CUDA allocations.
        if layers * 4 * (length + fixed) * 128 * dtype.itemsize > torch.cuda.mem_get_info()[1]:
            raise torch.cuda.OutOfMemoryError("full KV exceeds device capacity")
        resident = torch.empty(layers, 2, 2, length + fixed, 128, device="cuda", dtype=dtype)

    for i in range(layers):
        kv = (torch.empty(2, 2, length + fixed, 128, device="cuda", dtype=dtype)
              if offload else resident[i])
        kv.normal_(generator=rng)
        remote = kv[:, :, fixed:].unflatten(2, (n_pages, p))
        ids = torch.randperm(n_pages, device="cuda", generator=rng)[pattern]
        remote[0, torch.arange(2, device="cuda")[None, :, None, None],
               ids, 0, features[:, None, :, None]] = 16.
        if offload:
            store.load_layer(i, *remote, fixed=kv[:, :, :fixed])
        elif method != "dense_sdpa":
            trees.append(_tree(remote[0]))
        del kv, remote, ids
    del pattern, features

    stream = torch.cuda.current_stream()
    timers = _Timers()

    def token(step: int) -> None:
        if cold:
            store.flush()
        for i, q in enumerate(queries[step]):
            if offload:
                store.decode_layer(i, q, top_k)
                continue
            k, v = resident[i]
            if method == "dense_sdpa":
                with timers.measure("attn_ms", stream):
                    F.scaled_dot_product_attention(q[None, :, None], k[None], v[None], enable_gqa=True)
                continue
            eager = method == "pytorch_eager_sparse"
            with timers.measure("route_ms", stream):
                if eager:
                    pages, _ = _beam_search(q[None, :, None], trees[i], top_k, max(4, 2 * top_k))
                    pages = pages[0, :, 0]
                else:
                    pages, _ = triton_hiertree_beam_route(q, trees[i], top_k)
            with timers.measure("attn_ms", stream):
                decode = pytorch_paged_gqa_decode if eager else triton_paged_gqa_decode
                decode(q, k[:, :fixed], v[:, :fixed], k[:, fixed:].unflatten(1, (n_pages, p)),
                       v[:, fixed:].unflatten(1, (n_pages, p)), pages)

    for step in range(warmup):
        token(step)
    torch.cuda.synchronize()
    if offload:
        store.reset_metrics()
    timers = _Timers()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for step in range(warmup, warmup + steps):
        token(step)
        torch.cuda.synchronize()
    elapsed = (perf_counter() - start) * 1000
    if offload:
        result = store.stats()
    else:
        result = dict(
            metadata_mb=_metadata_bytes(trees) / _MIB, host_ram_mb=0., hot_cache_mb=0.,
            fixed_mb=resident[:, :, :, :fixed].nbytes / _MIB,
            gpu_alloc_mb=torch.cuda.memory_allocated() / _MIB,
            gpu_peak_mb=torch.cuda.max_memory_allocated() / _MIB,
            lru_hits=0, lru_misses=0, pcie_bytes=0, hit_rate=None, **timers.elapsed(),
        )
    for field in ("route_ms", "pcie_ms", "attn_ms"):
        result[field] /= steps
    result.update(total_ms=elapsed / steps, pcie_bytes_per_tok=result["pcie_bytes"] / steps,
                  target_hit_rate=(0. if cold else locality) if offload else None)
    return result


@torch.inference_mode()
def benchmark_systems(
    shapes: Sequence[str] = ("qwen1.5b", "qwen3b"),
    lengths: Sequence[int] = (16384, 32768, 65536, 131072, 262144),
    top_ks: Sequence[int] = (4, 8, 16), hot_slots: int = 64, warmup: int = 5,
    steps: int = 20, dtype: torch.dtype = torch.bfloat16,
) -> list[dict]:
    """All-layer attention decode using synthetic KV, excluding prefill and model weights.

    Length counts historical tokens. The same 576 fixed tokens are added
    to every method. Latencies are ms per token, counters span measured
    steps, and memory fields are MiB. Cold runs invalidate every layer's LRU
    before each token. The other offload rows report measured locality.
    """
    _require_triton()
    if (not shapes or any(s not in _SHAPES for s in shapes) or not lengths or not top_ks
            or min(lengths) < 64 or any(n % 64 for n in lengths) or warmup < 0 or steps < 1
            or min(top_ks) < 1 or max(top_ks) > min(hot_slots, min(lengths) // 64)):
        raise ValueError("require valid shapes, page-aligned lengths, steps and K fitting the cache")
    rows = []
    for shape in shapes:
        layers, heads = _SHAPES[shape]
        for length in lengths:
            for k in top_ks:
                for method in _METHODS:
                    gc.collect()
                    torch.cuda.empty_cache()
                    row = dict(method=method, shape=shape, n_layers=layers, h_q=heads, h_kv=2,
                               length=length, n_pages=length // 64, fixed_tokens=576,
                               top_k=k, hot_slots=hot_slots, dtype=str(dtype),
                               warmup=warmup, steps=steps, gpu=torch.cuda.get_device_name())
                    try:
                        stats = _systems_case(method, layers, heads, length, k, hot_slots,
                                              warmup, steps, dtype)
                        row.update(status="OK", **stats)
                    except (torch.cuda.OutOfMemoryError, MemoryError) as exc:
                        row.update(status="OOM", error=str(exc))
                    rows.append(row)
    return rows
