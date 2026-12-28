"""Frozen prefix and online Qwen2 readers. All positions and layers are zero-based.

All three stateful query arms support state interventions. Forced evidence
is confined to the verification-only sparse reader.
"""
from __future__ import annotations

import hashlib
import math
import zlib
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import NamedTuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.bias import CausalBias, CausalVariant
from torch.utils.checkpoint import checkpoint
from transformers import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from remapkv import core
from . import stage0a_benchmark as bench

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


STATEFUL_QUERY_ARMS = ("remapkv", "remapkv_hybrid", "remapkv_hybrid_attn")
TRAINABLE_ARMS = ("attuner_qlora", "residual_recurrent", "gdn_residual", *STATEFUL_QUERY_ARMS)
ARM_NAMES = ("dense_frozen", "sparse_frozen", *TRAINABLE_ARMS, "oracle_evidence")
DEFAULT_LAYERS = None
LENGTHS = (4096, 16384)
WIDTH = BLOCK = 32
READ_RANK = 7
KV = tuple[tuple[Tensor, Tensor], ...]
_QWEN_BF16_ROWS = 1536


class State(NamedTuple):
    M: Tensor
    G: Tensor | None


class WriterDiagnostics(NamedTuple):
    alpha: Tensor
    M_after_directive: Tensor
    pre_gate_logits: Tensor
    writer_gate: str


@dataclass(frozen=True)
class Prefix:
    prefix_kv: KV
    writer_hidden: Tensor
    next_position: Tensor


@dataclass
class OnlineOutput:
    logits: Tensor
    state: State | None
    page_scores: dict[int, Tensor]
    online_kv: KV
    n_remote: int | None = None
    excluded_pages: Tensor | None = None
    selected_pages: dict[int, Tensor] | None = None


def cache_tensors(cache) -> KV:
    """Read either public DynamicCache representation or legacy layer pairs."""
    if hasattr(cache, "layers"):
        return tuple((layer.keys, layer.values) for layer in cache.layers)
    if hasattr(cache, "key_cache"):
        return tuple(zip(cache.key_cache, cache.value_cache, strict=True))
    return tuple((k, v) for k, v in cache)


def hash_prefix_kv(prefix_kv, prefix_len: int | None = None) -> str:
    """SHA-256 in layer, K/V, batch, head, token, channel order, including BF16."""
    digest = hashlib.sha256()
    for layer in cache_tensors(prefix_kv):
        for tensor in layer:
            if prefix_len is not None and not 0 <= prefix_len <= tensor.size(2):
                raise ValueError("prefix length outside cache")
            raw = tensor.detach()[:, :, :prefix_len, :].contiguous().view(torch.uint8)
            digest.update(raw.cpu().numpy())
    return digest.hexdigest()


if triton is not None:
    @triton.jit
    def _mix64(x):
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
        x = (x ^ (x >> 27)) * 0x94d049bb133111eb
        return x ^ (x >> 31)


    @triton.jit
    def _fingerprint_kernel(tensors, idx, out):
        # One grid covers the whole cache. Mix words in registers, then
        # reduce each block into four unsigned accumulators modulo 2**64.
        row = tensors + 3 * tl.program_id(1)
        data = tl.load(row).to(tl.pointer_type(tl.uint64))
        count = tl.load(row + 1)
        salt = _mix64(tl.load(row + 2).to(tl.uint64))
        i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
        valid = i < count
        pos = salt + 0x9e3779b97f4a7c15 * tl.load(idx + i, valid, 0).to(tl.uint64)
        x = tl.load(data + i, valid, 0)
        h = _mix64(x ^ pos)
        a = tl.sum(tl.where(valid, h, 0), 0) + tl.where(tl.program_id(0) == 0, salt, 0)
        b = tl.xor_sum(tl.where(valid, (x + pos) * (pos | 1), 0), 0)
        c = tl.sum(tl.where(valid, (h ^ (h >> 23)) + (x << 17), 0), 0)
        d = tl.sum(tl.where(valid, ((h << 31) | (h >> 33)) * (pos | 1), 0), 0)
        tl.atomic_add(out, a.to(tl.int64), sem="relaxed")
        tl.atomic_xor(out + 1, b.to(tl.int64), sem="relaxed")
        tl.atomic_add(out + 2, c.to(tl.int64), sem="relaxed")
        tl.atomic_add(out + 3, d.to(tl.int64), sem="relaxed")


@torch.no_grad()
def fingerprint_prefix_kv(prefix_kv, prefix_len: int | None = None) -> str:
    """Byte-sensitive mutation check. Use hash_prefix_kv for serialized SHA-256."""
    layers = cache_tensors(prefix_kv)
    if not layers or not layers[0][0].is_cuda:
        return hash_prefix_kv(layers, prefix_len)
    if triton is None:
        raise RuntimeError("CUDA prefix fingerprints require Triton")
    device = layers[0][0].device
    tensors = []
    for layer in layers:
        for tensor in layer:
            if tensor.device != device:
                raise ValueError("prefix cache must be on one device")
            if prefix_len is not None and not 0 <= prefix_len <= tensor.size(2):
                raise ValueError("prefix length outside cache")
            tensors.append(tensor if prefix_len is None else tensor[:, :, :prefix_len, :])

    words = max((t.nbytes + 7) // 8 for t in tensors)
    idx = torch.arange(words, device=device, dtype=torch.int32)
    out = torch.zeros(4, device=device, dtype=torch.int64)

    def launch(rows):
        table = torch.tensor(rows, device=device, dtype=torch.int64)
        grid = (max(1, triton.cdiv(words, 1024)), len(rows))
        _fingerprint_kernel[grid](table, idx, out)

    rows = []
    with torch.cuda.device(device):
        for i, tensor in enumerate(tensors):
            # i = 2 * layer + K/V. Include logical shape and dtype, never
            # allocation address or strides, in the per-tensor salt.
            salt = (i << 32) | zlib.crc32(f"{tuple(tensor.shape)}:{tensor.dtype}".encode())
            if tensor.is_contiguous() and tensor.nbytes % 8 == 0 and tensor.data_ptr() % 8 == 0:
                rows.append((tensor.data_ptr(), tensor.nbytes // 8, salt))
            else:
                # Pack strided views and zero-extend an incomplete word.
                # Only one tensor of scratch is live at a time.
                raw = torch.zeros((tensor.nbytes + 7) // 8, device=device, dtype=torch.int64)
                raw.view(torch.uint8)[:tensor.nbytes].view(tensor.dtype).view_as(tensor).copy_(tensor)
                launch([(raw.data_ptr(), raw.numel(), salt)])
                del raw
        if rows:
            launch(rows)
    return "".join(f"{word & 0xffffffffffffffff:016x}" for word in out.cpu().tolist())


def project_qkv(attn, normed_hidden, cos, sin, delta_q=None):
    """Use the native, biased Q/K/V projections and native split-half rotary map."""
    shape = (*normed_hidden.shape[:2], -1, attn.head_dim)
    q = attn.q_proj(normed_hidden)
    if delta_q is not None:
        q = q + delta_q.to(q.dtype)
    q = q.view(shape)
    k = attn.k_proj(normed_hidden).view(shape)
    v = attn.v_proj(normed_hidden).view(shape)
    if getattr(attn, "q_norm", None) is not None:
        q = attn.q_norm(q)
    if getattr(attn, "k_norm", None) is not None:
        k = attn.k_norm(k)
    q, k = apply_rotary_pos_emb(q.transpose(1, 2), k.transpose(1, 2), cos, sin)
    return q, k, v.transpose(1, 2)


def _causal_mask(q, k):
    # Queries are the uncached tail. All earlier online keys remain visible.
    pos = torch.arange(k.size(2), device=q.device)
    return pos <= pos[-q.size(2):, None]


class _ForcedPages(NamedTuple):
    ids: Tensor


class _ExcludedPages(NamedTuple):
    ids: Tensor
    pages: Tensor
    tokens: Tensor


def _prepare_exclusions(excluded_pages, prefix_len, page_size, device):
    """One shared set of absolute page IDs per forward, including dense layers."""
    if excluded_pages is None or isinstance(excluded_pages, _ExcludedPages):
        return excluded_pages
    if isinstance(excluded_pages, set):
        excluded_pages = sorted(excluded_pages)
    ids = torch.as_tensor(excluded_pages)
    if not ids.numel():
        return None
    if ids.ndim != 1 or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("excluded_pages must be a vector of integer page IDs")
    count = (prefix_len + page_size - 1) // page_size
    if ((ids < 0) | (ids >= count)).any():
        raise ValueError("excluded page outside prefix")
    ids = ids.to(device=device, dtype=torch.long, non_blocking=True)
    pages = torch.zeros(count, device=device, dtype=torch.bool).index_fill_(0, ids, True)
    return _ExcludedPages(ids, pages, pages.repeat_interleave(page_size)[:prefix_len])


def _prepare_oracle(oracle_pages, batch, n_pages, device):
    """Validate and deduplicate once per forward, outside the decoder layer loop."""
    if (oracle_pages.ndim not in (1, 2) or oracle_pages.size(0) != batch
            or oracle_pages.dtype not in (torch.int32, torch.int64)):
        raise ValueError("oracle needs integer page indices of shape [B] or [B, N]")
    # Single-page copy needs a real page. A multi-page set permits -1 padding.
    minimum = 0 if oracle_pages.ndim == 1 else -1
    if ((oracle_pages < minimum) | (oracle_pages >= n_pages)).any():
        raise ValueError("oracle page outside prefix")
    forced = oracle_pages.to(device=device, dtype=torch.long).reshape(batch, -1)
    if forced.size(1) > 1:
        forced = forced.sort(dim=-1).values
        duplicates = F.pad(forced[:, 1:] == forced[:, :-1], (1, 0))
        forced = forced.masked_fill(duplicates, -1)
    return _ForcedPages(forced)


def sparse_attention(q, k, v, prefix_len, *, page_size, top_k, local_window, oracle_pages=None,
                     online_k=None, online_v=None, excluded_pages=None, return_selected=False):
    """Exact diagnostic scan in native rotary space, without duplicating GQA keys.

    Accept either combined K/V or a frozen prefix and separate online K/V.
    Page zero is a free sink. Other pages with any remote tokens compete by
    their full score. The oracle replaces that competition with a page set.
    Exclusions override remote, sink, local and forced access without moving keys.
    """
    if (online_k is None) != (online_v is None):
        raise ValueError("provide both online keys and values")
    if online_k is None:
        online_k, online_v = k[:, :, prefix_len:], v[:, :, prefix_len:]
        k, v = k[:, :, :prefix_len], v[:, :, :prefix_len]
    elif k.size(2) != prefix_len or v.size(2) != prefix_len:
        raise ValueError("separate prefix keys and values must match prefix_len")
    batch, heads, time, dim = q.shape
    groups = k.size(1)
    per_group = heads // groups
    grouped_f = q.reshape(batch, groups, per_group * time, dim).float()

    def scores(keys):
        # Rounding the dot product to BF16 before ranking can change the selected pages.
        with torch.autocast(device_type=q.device.type, enabled=False):
            product = grouped_f @ keys.float().mT
        return product.view(batch, groups, per_group, time, keys.size(2)) * dim**-0.5

    prefix_scores = scores(k)
    excluded = _prepare_exclusions(excluded_pages, prefix_len, page_size, q.device)
    if excluded is not None:
        # Mask before both the page reduction and all fine attention gathers.
        prefix_scores.masked_fill_(excluded.tokens, -torch.inf)
    pad = -prefix_len % page_size
    padded = F.pad(prefix_scores, (0, pad), value=-torch.inf) if pad else prefix_scores
    pages = padded.unflatten(-1, (-1, page_size)).amax(dim=(2, 5))

    remote_end = max(0, prefix_len - local_window)
    n_remote = (remote_end + page_size - 1) // page_size
    chosen = None
    if oracle_pages is not None:
        if not isinstance(oracle_pages, _ForcedPages):
            oracle_pages = _prepare_oracle(oracle_pages, batch, pages.size(-1), q.device)
        if n_remote > 1:
            chosen = oracle_pages.ids[:, None, None, :].expand(batch, groups, time, -1)
            if excluded is not None:
                chosen = chosen.masked_fill(excluded.pages[chosen.clamp_min(0)], -1)
    elif n_remote > 1 and top_k:
        ranking = pages[..., 1:n_remote].detach()
        ranks = ranking.topk(min(top_k, n_remote - 1), dim=-1)
        chosen = ranks.indices + 1
        if excluded is not None:
            # If fewer than K pages remain, never gather an evicted page as padding.
            chosen.masked_fill_(ranks.values.isneginf(), -1)

    # The sink stops at the local boundary. Top-k indices are distinct. A
    # forced page may be the sink itself or lie partly/entirely in the tail.
    sink = torch.arange(min(page_size, remote_end), device=q.device)
    indices = sink.expand(batch, groups, time, -1)
    if chosen is not None:
        extra = (chosen[..., None] * page_size + sink).flatten(-2)
        invalid = (extra < page_size) | (extra >= remote_end)
        indices = torch.cat((indices, extra.masked_fill(invalid, 0)), dim=-1)
    remote_scores = prefix_scores.gather(-1, indices.unsqueeze(2).expand(-1, -1, per_group, -1, -1))
    if chosen is not None:
        remote_scores[..., page_size:].masked_fill_(invalid.unsqueeze(2), -torch.inf)
    local_scores = prefix_scores[..., remote_end:]
    online_scores = scores(online_k)
    if time > 1:
        online_scores = online_scores.masked_fill(~_causal_mask(q, online_k), -torch.inf)
    weights = torch.cat((remote_scores, local_scores, online_scores), -1).softmax(-1)
    remote_w, local_w, online_w = weights.split(
        (indices.size(-1), prefix_len - remote_end, online_k.size(2)), dim=-1,
    )
    # Gather only V rows that compete remotely. Flatten time into the gather
    # indices so backward never needs a [B,G,T,prefix_len,D] temporary.
    remote_v = v.gather(2, indices.flatten(2).unsqueeze(-1).expand(-1, -1, -1, dim))
    remote_v = remote_v.view(batch, groups, time, indices.size(-1), dim)
    # Accumulate the three compact contributions in FP32 and round only once.
    with torch.autocast(device_type=q.device.type, enabled=False):
        remote = (remote_w.transpose(2, 3) @ remote_v.float()).transpose(2, 3)
        context = remote.flatten(2, 3) + local_w.flatten(2, 3) @ v[:, :, remote_end:].float()
        context = context + online_w.flatten(2, 3) @ online_v.float()
    result = context.reshape_as(q).to(v.dtype), pages
    if return_selected:
        if chosen is None:
            chosen = indices[..., :0]
        return *result, chosen
    return result


def _dense_attention(q, k, v, per_group, excluded=None):
    # Group query rows instead of expanding the long prefix by num_key_value_groups.
    grouped = q.reshape(q.size(0), k.size(1), -1, q.size(-1))
    mask = _causal_mask(q, k).repeat(per_group, 1) if q.size(2) > 1 else None
    if excluded is not None:
        visible = F.pad(~excluded.tokens, (0, k.size(2) - excluded.tokens.numel()), value=True)[None]
        mask = visible if mask is None else (mask & visible)
    return F.scaled_dot_product_attention(grouped, k, v, attn_mask=mask).reshape_as(q)


def _support(G, key):
    """Full Cholesky reference for the block writer's support calculation."""
    if not (G.is_cuda and torch.is_grad_enabled()):
        return core.gram_support_cholesky(G, key.unsqueeze(-1)).squeeze(-1)
    # Same full support with lambda=1. Avoid the synchronous CUDA
    # cholesky_solve in the per-block training loop, as in phase2_models.
    eye = torch.eye(G.size(-1), device=G.device, dtype=G.dtype)
    L = torch.linalg.cholesky_ex((G + G.mT) * .5 + eye).L
    y = torch.linalg.solve_triangular(L, key.unsqueeze(-1), upper=False)
    y = torch.linalg.solve_triangular(L.mT, y, upper=True).squeeze(-1)
    norm = key.square().sum(-1)
    return (norm - (key * y).sum(-1)).clamp_min(0).minimum(norm)


@lru_cache(maxsize=None)
def _writer_stream(device):
    # cuBLAS retains workspace for each stream. Share the capture stream
    # across writers, with replays on the caller's own stream.
    return torch.cuda.Stream(device=device)


@contextmanager
def _capture_writer_graph():
    # torch.cuda.graph synchronizes the entire device on entry. The writer
    # orders warmup and capture on a private stream with stream waits instead.
    graph = torch.cuda.CUDAGraph()
    graph.capture_begin()
    try:
        yield graph
    finally:
        graph.capture_end()


class _PoolScore(nn.Linear):
    def reset_parameters(self):
        # Keep all shared parameters identical for the two same-seed hybrids.
        nn.init.zeros_(self.weight)


def _validate_block_size(block_size: int) -> int:
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    return block_size


class PrefixWriter(nn.Module):
    """One learned candidate per completed block, including the partial tail."""

    def __init__(self, hidden, bottleneck, gdn, attn_pool=False, writer_gate: str = "hard",
                 block_size: int = BLOCK):
        super().__init__()
        self.block_size = _validate_block_size(block_size)
        if writer_gate not in ("hard", "smooth"):
            raise ValueError("writer_gate must be hard or smooth")
        self.writer_gate = writer_gate
        self.gdn = gdn
        self.features = nn.Linear(hidden, bottleneck, bias=False)
        self.project = nn.Linear(bottleneck, 2 * WIDTH + (2 if gdn else 1), bias=False)
        if gdn:
            # Share a nonlinear key/value projection over the 32 coordinates.
            # It adds capacity to the cheaper GDN write without enlarging the
            # state or paying for 32 independent sets of weights on small models.
            self.kv_mix = nn.Sequential(
                nn.Linear(2, 2 * WIDTH, bias=False), nn.SiLU(), nn.Linear(2 * WIDTH, 2, bias=False),
            )
        else:
            self.stats = nn.Linear(3, 1, bias=False)
            self._graphs = {}
        self.pool_score = _PoolScore(hidden, 1, bias=False) if attn_pool else None

    def _pool(self, blocks):
        """Pool [batch, blocks, real tokens, hidden] in FP32, including short tails."""
        if self.pool_score is None:
            return blocks.mean(-2, dtype=torch.float32)
        h = blocks.float()
        normed = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-6)
        weights = self.pool_score(normed).squeeze(-1).softmax(-1)
        if h.size(-2) != self.block_size or self.block_size & (self.block_size - 1):
            # On a tail or a non-power-of-two block, 1/n need not be exactly
            # representable. Center the sum to recover the FP32 mean at zero.
            deviation = weights - 1 / h.size(-2)
            return blocks.mean(-2, dtype=torch.float32) + (deviation.unsqueeze(-1) * h).sum(-2)
        return (weights.unsqueeze(-1) * h).sum(-2)

    def _admit(self, logit, support, response, innovation, stats_weight=None):
        statistics = torch.stack((support, response, innovation), dim=-1)
        return logit + F.linear(statistics, self.stats.weight if stats_weight is None else stats_weight).squeeze(-1)

    def _transition(self, M, G, key, value, logit, valid, support, stats_weight=None):
        """Both full-support solvers use exactly the same Mode-S write."""
        if self.writer_gate == "hard":
            admit = self._admit if stats_weight is None else partial(self._admit, stats_weight=stats_weight)
            return core.mode_s_transition(
                M, G, key, value, logit, valid, support, admit, tau=0.4,
            )[:4]
        prediction = (M @ key.unsqueeze(-1)).squeeze(-1)
        response = prediction.norm(dim=-1)
        innovation = core.guarded_directional_innovation(prediction, value)
        admit_logit = self._admit(logit, support, response, innovation, stats_weight=stats_weight)
        # Match the hard gate at zero logit (1/6) without a closed interval.
        alpha = (admit_logit - math.log(5.0)).sigmoid().masked_fill(~valid, 0)
        M_next = M + (alpha[:, None] * (value - prediction)).unsqueeze(-1) * key[:, None]
        G_next = G + (alpha[:, None] * key).unsqueeze(-1) * key[:, None]
        active = valid[:, None, None]
        return torch.where(active, M_next, M), torch.where(active, G_next, G), alpha, admit_logit

    def _inverse_steps(self, M, G, P, keys, values, logits, valid, *, trace=False, stats_weight=None):
        """Sherman-Morrison for P = (G + I)^-1, with rho = lambda_g = 1."""
        if trace:
            admissions, snapshots, pre_gate = [], [], []
        for t in range(keys.size(1)):
            key = keys[:, t]
            k64 = key.double()
            y = (P @ k64.unsqueeze(-1)).squeeze(-1)
            k_dot_y = (k64 * y).sum(-1)
            norm_sq = k64.square().sum(-1)
            support = (norm_sq - k_dot_y).clamp_min(0).minimum(norm_sq).float()
            M, G, alpha, admit_logit = self._transition(
                M, G, key, values[:, t], logits[:, t], valid[:, t], support,
                stats_weight=stats_weight,
            )
            a64 = alpha.double()
            scale = a64 / (1.0 + a64 * k_dot_y).clamp_min(1e-12)
            P_next = P - scale[:, None, None] * y.unsqueeze(-1) * y.unsqueeze(-2)
            P_next = 0.5 * (P_next + P_next.mT)
            P = torch.where((alpha == 0)[:, None, None], P, P_next)
            M = core.frobenius_project(M, 16.0)
            if trace:
                admissions.append(alpha)
                snapshots.append(M)
                pre_gate.append(admit_logit)
        if trace:
            return M, G, P, torch.stack(admissions, 1), torch.stack(snapshots, 1), torch.stack(pre_gate, 1)
        return M, G, P

    def _capture_inverse_chunk(self, sample, trace):
        """Capture one sequence of writes and its autograd derivative on CUDA."""
        grad = torch.is_grad_enabled()
        weight = self.stats.weight
        current = torch.cuda.current_stream()
        stream = _writer_stream(current.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            # Include derivatives wrt all three incoming states even though
            # the first chunk starts from constants. The last input is a mask.
            buffers = tuple(x.detach().clone(memory_format=torch.contiguous_format)
                            .requires_grad_(grad and x.is_floating_point()) for x in sample)
            # A prior eager pass may have attached the parameter's autograd
            # accumulator to the legacy stream. Capture only private leaves.
            weight_buf = weight.detach().clone(memory_format=torch.contiguous_format).requires_grad_(grad)
            warmup = self._inverse_steps(*buffers, trace=trace, stats_weight=weight_buf)
            if grad:
                incoming = tuple(torch.zeros_like(x) for x in warmup)
                variables = (*buffers[:-1], weight_buf)
                torch.autograd.grad(warmup, variables, incoming)
            with _capture_writer_graph() as forward:
                outputs = self._inverse_steps(*buffers, trace=trace, stats_weight=weight_buf)
            if grad:
                with _capture_writer_graph() as backward:
                    gradients = torch.autograd.grad(outputs, variables, incoming)
        current.wait_stream(stream)

        def replay(values, stats_w):
            for dst, src in zip(buffers, values, strict=True):
                dst.copy_(src)
            weight_buf.copy_(stats_w)
            forward.replay()

        class Chunk(torch.autograd.Function):
            @staticmethod
            def forward(ctx, *inputs):
                ctx.save_for_backward(*inputs)
                replay(inputs[:-1], inputs[-1])
                return tuple(x.clone() for x in outputs)

            @staticmethod
            @torch.autograd.function.once_differentiable
            def backward(ctx, *grads):
                # Shared scratch has since been overwritten by later chunks.
                # Rebuild this chunk's activations before replaying its VJP.
                saved = ctx.saved_tensors
                replay(saved[:-1], saved[-1])
                for dst, src in zip(incoming, grads):
                    dst.copy_(src)
                backward.replay()
                *states_and_inputs, stats = (x.clone() for x in gradients)
                return *states_and_inputs, None, stats

        return Chunk.apply

    def _inverse_scan(self, M, G, keys, values, logits, valid, directive_block):
        P = torch.eye(WIDTH, device=G.device, dtype=torch.float64).expand_as(G)
        chunk = 16
        state = M, G, P
        data = keys, values, logits, valid
        weight = self.stats.weight
        grad = torch.is_grad_enabled()
        trace = directive_block is not None
        run = None

        # Scratch is local to the replay stream. The live weight is copied
        # on every replay, so replacing its storage does not require recapture.
        capture = G.is_cuda and keys.size(1) >= chunk and (not grad or weight.requires_grad)
        with torch.cuda.device(G.device) if capture else nullcontext():
            if capture and not torch.cuda.is_current_stream_capturing():
                key = (torch.cuda.current_stream(), G.size(0), grad, trace, self.writer_gate, self.block_size,
                       weight.shape, weight.dtype)
                if key not in self._graphs:
                    sample = (*state, *(x[:, :chunk] for x in data))
                    # Capture initializes mutable RNG state reused by training and no_grad.
                    with torch.inference_mode(False), torch.set_grad_enabled(grad):
                        self._graphs[key] = self._capture_inverse_chunk(sample, trace)
                run = self._graphs[key]

            # The optional history is local to a chunk. One capture works for
            # every directive position and the ordinary writer pays no trace cost.
            admissions, pre_gate = [], []
            for start in range(0, keys.size(1), chunk):
                part = tuple(x[:, start:start + chunk] for x in data)
                if run is not None and part[0].size(1) == chunk:
                    out = run(*state, *part, weight)
                else:
                    out = self._inverse_steps(*state, *part, trace=trace)
                state = out[:3]
                if trace:
                    admissions.append(out[3])
                    pre_gate.append(out[5])
                    if start <= directive_block < start + chunk:
                        after = out[4][:, directive_block - start]
        if trace:
            return State(*state[:2]), WriterDiagnostics(
                torch.cat(admissions, 1), after, torch.cat(pre_gate, 1), self.writer_gate,
            )
        return State(*state[:2])

    def forward(self, hidden, *, return_diagnostics=False, directive_block=None):
        """Optionally report gates and post-write M at a zero-based block (default last)."""
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            # Avoid padding the final partial candidate into a smaller magnitude.
            full, tail = divmod(hidden.size(1), self.block_size)
            pooled = self._pool(hidden[:, :full * self.block_size].unflatten(1, (full, self.block_size)))
            if tail:
                last = self._pool(hidden[:, None, -tail:])
                pooled = torch.cat((pooled, last), dim=1)
            if return_diagnostics:
                if directive_block is None:
                    directive_block = pooled.size(1) - 1
                if not 0 <= directive_block < pooled.size(1):
                    raise ValueError("directive block outside writer input")
                admissions, pre_gate = [], []
            projected = self.project(F.silu(self.features(pooled)))
            k, v = projected[..., :2 * WIDTH].chunk(2, dim=-1)
            if self.gdn:
                kv = torch.stack((k, v), dim=-1)
                k, v = (kv + self.kv_mix(kv)).unbind(-1)
            k, valid_k = core.signed_norm(k)
            v, valid_v = core.signed_norm(v)
            gates = projected[..., 2 * WIDTH:]
            M = projected.new_zeros(hidden.size(0), WIDTH, WIDTH)
            G = None if self.gdn else torch.zeros_like(M)
            # core.cached_solve32 uses the CUDA compiler introduced after PyTorch 2.5.
            cached = G is not None and G.is_cuda and WIDTH == 32 and hasattr(torch.cuda, "_compile_kernel")
            if cached:
                # G starts at zero, hence chol(G + I) is already known.
                L_chol = torch.eye(WIDTH, device=G.device, dtype=G.dtype).expand_as(G).contiguous()
                last_alpha = G.new_zeros(hidden.size(0))
            elif G is not None:
                return self._inverse_scan(M, G, k, v, gates[..., 0], valid_k & valid_v,
                                          directive_block if return_diagnostics else None)
            for t in range(pooled.size(1)):
                key, value, logit = k[:, t], v[:, t], gates[:, t, 0]
                if self.gdn:
                    damped = gates[:, t, 1].sigmoid()[:, None, None] * M
                    error = value - (damped @ key.unsqueeze(-1)).squeeze(-1)
                    admit_logit = logit
                    alpha = admit_logit.sigmoid()
                    M = damped + (alpha[:, None] * error).unsqueeze(-1) * key[:, None]
                else:
                    key = key.contiguous()
                    L_chol, y = core.cached_solve32(G, key, last_alpha, L_chol)
                    support = core.SolvedSupport.apply(G, key, y).clamp_min(0).minimum(key.square().sum(-1))
                    M, G, alpha, admit_logit = self._transition(
                        M, G, key, value, logit, valid_k[:, t] & valid_v[:, t],
                        support,
                    )
                    last_alpha = alpha.detach()
                    M = core.frobenius_project(M, 16.0)
                if return_diagnostics:
                    admissions.append(alpha)
                    pre_gate.append(admit_logit)
                    if t == directive_block:
                        after = M
            if return_diagnostics:
                return State(M, G), WriterDiagnostics(
                    torch.stack(admissions, 1), after, torch.stack(pre_gate, 1), self.writer_gate,
                )
            return State(M, G)


class _Read(nn.Module):
    def __init__(self, hidden, output, rank, recurrent, hybrid=False):
        super().__init__()
        if hybrid and not recurrent:
            raise ValueError("a hybrid read needs a recurrent state")
        self.probe = nn.Linear(hidden, rank, bias=False)
        self.out = nn.Linear(rank, output, bias=False)
        nn.init.zeros_(self.out.weight)
        self.gamma = nn.Linear(hidden, 1, bias=False) if recurrent else None
        if recurrent:
            self.to_state = nn.Linear(rank, WIDTH, bias=False)
            self.from_state = nn.Linear(WIDTH, rank, bias=False)
        self.dyn_scale = nn.Parameter(torch.tensor(1.0)) if hybrid else None
        if hybrid:
            # For unit-RMS z, probe(z) has RMS 1/sqrt(3). A unit direction
            # through M has expected squared norm ||M||_F^2 / WIDTH. Match
            # those two scales at ||M||_F=1.25 before the ~0.5 gate.
            nn.init.normal_(self.from_state.weight, std=(WIDTH / 3)**0.5 / 1.25)

    def forward(self, x, state):
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            q = self.probe(x)
            if self.gamma is None:
                return self.out(q)
            probe, _ = core.signed_norm(self.to_state(q))
            response = self.from_state(probe @ state.M.mT)
            gate = self.gamma(x).sigmoid()
            if self.dyn_scale is not None:
                return self.out(q + self.dyn_scale * gate * response)
            return gate * self.out(response)


def _resolve_layers(config, layers):
    depth = config.num_hidden_layers
    layers = tuple(range(depth)) if layers is None else tuple(layers)
    if not layers or len(set(layers)) != len(layers) or any(i < 0 or i >= depth for i in layers):
        raise ValueError("choose unique adapted layers within the backbone")
    return layers


def _dimensions(config, count):
    hidden = config.hidden_size
    head_dim = getattr(config, "head_dim", None) or hidden // config.num_attention_heads
    output = config.num_attention_heads * head_dim
    # Balance the shared writer's parameters against one 32x32 state read
    # per layer. Rank 7 plus the two state factors and gate matches rank 8
    # static Q-LoRA on Qwen2.5-1.5B. Recompute the static rank for tiny models.
    bottleneck = max(1, round(count * WIDTH**2 / (hidden + 2 * WIDTH + 1)))
    read = count * (READ_RANK * (hidden + output + 2 * WIDTH) + hidden)
    write = bottleneck * (hidden + 2 * WIDTH + 1) + 3
    online_macs = read + count * WIDTH**2
    rank = round((read + write + online_macs) / (2 * count * (hidden + output)))
    return hidden, output, bottleneck, rank


def _backbone_flops(config, seq_len, online_tokens):
    """Logical causal forward work, two FLOPs per MAC, one logit vector per online token."""
    h = config.hidden_size
    d = getattr(config, "head_dim", None) or h // config.num_attention_heads
    q, kv = d * config.num_attention_heads, d * config.num_key_value_heads
    tokens = seq_len + online_tokens
    # Q/K/V/O and the three gated MLP projections. Charge full causal AV
    # for nominal parity across arms even when the sparse reader gathers V.
    linear = tokens * (2 * h * (q + kv) + 3 * h * config.intermediate_size)
    attention = q * tokens * (tokens + 1)  # QK and AV on the causal triangle
    return 2 * (config.num_hidden_layers * (linear + attention) + online_tokens * h * config.vocab_size)


class _Adapters(nn.Module):
    def __init__(self, config, arm, layers, writer_gate: str = "hard", block_size: int = BLOCK):
        super().__init__()
        self.block_size = _validate_block_size(block_size)
        self.reads = nn.ModuleDict()
        self.writer = None
        if arm not in ARM_NAMES:
            raise ValueError(f"unknown arm {arm}")
        if arm not in TRAINABLE_ARMS:
            return
        hidden, output, bottleneck, rank = _dimensions(config, len(layers))
        if arm in ("gdn_residual", "residual_recurrent"):
            output = hidden
        if arm != "attuner_qlora":
            self.writer = PrefixWriter(hidden, bottleneck, arm == "gdn_residual",
                                       attn_pool=arm == "remapkv_hybrid_attn", writer_gate=writer_gate,
                                       block_size=self.block_size)
            rank = READ_RANK
        hybrid = arm in ("remapkv_hybrid", "remapkv_hybrid_attn")
        for i in layers:
            self.reads[str(i)] = _Read(hidden, output, rank, self.writer is not None, hybrid)

    def profile(self, config, online_tokens):
        """Nominal forward matrix FLOPs for one request, keyed by prefix length as in JSON.

        Count two FLOPs per MAC, including each use of a shared projection.
        Include the learned pooling projection once per real prefix token.
        Exclude elementwise work, reductions, mask construction and page ranking.
        A partial tail costs one transition. No prefix LM head is run.
        """
        n = sum(p.numel() for p in self.parameters() if p.requires_grad)
        online = 2 * sum(p.numel() for p in self.reads.parameters() if p.ndim == 2)
        block = pool = 0
        if self.writer is not None:
            online += 2 * len(self.reads) * WIDTH**2
            block = 2 * sum(p.numel() for p in self.writer.parameters())
            if self.writer.pool_score is not None:
                pool = 2 * self.writer.pool_score.weight.numel()
                block -= pool  # charge this projection per token, not per transition
            block += 4 * WIDTH**2  # prediction and rank-one state update
            if self.writer.gdn:
                shared = sum(p.numel() for p in self.writer.kv_mix.parameters())
                block += 2 * (WIDTH - 1) * shared  # first use already counted
            else:
                # Charge a Gram update, two triangular solves and Cholesky per
                # block independent of factor reuse or Sherman-Morrison updates.
                block += 4 * WIDTH**2 + sum((WIDTH - j) * (2 * j + 1) for j in range(WIDTH))
        recurrent = {
            str(s): ((s + self.block_size - 1) // self.block_size) * block + online_tokens * online
            for s in LENGTHS
        }
        totals = {str(s): recurrent[str(s)] + s * pool for s in LENGTHS}
        return dict(
            trainable_params=n, online_adapter_flops_per_token=online,
            prefix_write_flops_per_token=block / self.block_size + pool,
            prefix_flops_per_block=block + self.block_size * pool,
            pool_score_flops_per_token=pool,
            recurrent_request_adapter_flops=recurrent,
            static_zero_prefix_write_flops=self.writer is None and bool(self.reads),
            online_tokens=online_tokens, total_request_adapter_flops=totals,
            total_request_flops_with_backbone={
                str(s): totals[str(s)] + _backbone_flops(config, s, online_tokens) for s in LENGTHS
            },
        )


def adapter_resource_profile(config, arm, adapted_layers=DEFAULT_LAYERS, block_size: int = BLOCK, *,
                             online_tokens=32):
    """Count the actual modules without allocating backbone weights or consuming RNG."""
    with torch.device("meta"):
        adapters = _Adapters(config, arm, _resolve_layers(config, adapted_layers), block_size=block_size)
        return adapters.profile(config, online_tokens)


class _SuffixBias(CausalBias):
    # Transformers 4.57 checks mask.ndim to slice 4-D materialized masks.
    # A lower-right causal bias represents a 2-D query/key triangle.
    ndim = 2


class _SuffixCache(DynamicCache):
    """Discard alignment rows before they can enter any layer's attention."""

    padding = 0

    def update(self, key_states, value_states, *args, **kwargs):
        if self.padding:
            key_states = key_states[:, :, self.padding:]
            value_states = value_states[:, :, self.padding:]
        return super().update(key_states, value_states, *args, **kwargs)


class RopeAdapter(nn.Module):
    """Two-phase Qwen2. Only the small adapter modules have trainable parameters."""

    def __init__(self, backbone, arm, *, writer_layer=None, adapted_layers=DEFAULT_LAYERS,
                 page_size=64, top_k=4, local_window=512, verify=False, gradient_checkpointing=False,
                 dense_reference=False, writer_gate: str = "hard", block_size: int = BLOCK):
        super().__init__()
        self.block_size = _validate_block_size(block_size)
        depth = len(backbone.model.layers)
        if writer_layer is None:
            writer_layer = min(12, depth // 2)
        if not 0 <= writer_layer < depth:
            raise ValueError("choose a writer layer within the backbone")
        if page_size < 1 or top_k < 0 or local_window < 0:
            raise ValueError("invalid sparse budget")
        if writer_gate not in ("hard", "smooth"):
            raise ValueError("writer_gate must be hard or smooth")
        self.writer_gate = writer_gate
        self.backbone = backbone.requires_grad_(False).eval()
        self.arm, self.writer_layer = arm, writer_layer
        self.adapted_layers = _resolve_layers(backbone.config, adapted_layers)
        self.page_size, self.top_k, self.local_window = page_size, top_k, local_window
        self.verify, self.gradient_checkpointing = verify, gradient_checkpointing
        self.sparse = arm != "dense_frozen" and not dense_reference
        if arm == "oracle_evidence" and not self.sparse:
            raise ValueError("oracle pages require the sparse reader")
        self.adapters = _Adapters(backbone.config, arm, self.adapted_layers, writer_gate, self.block_size).to(
            device=backbone.model.embed_tokens.weight.device, dtype=torch.float32,
        )

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def adapter_resource_profile(self, *, online_tokens=32):
        return self.adapters.profile(self.backbone.config, online_tokens)

    def _capture(self, input_ids, position_ids, total_length, cache=None):
        """Capture just one decoder output, never the full vocabulary or layer stack."""
        model = self.backbone.model
        captured = []
        mask = None
        padding = 0
        cuda_bf16 = (input_ids.is_cuda and model.dtype == torch.bfloat16
                     and model.config._attn_implementation == "sdpa")
        qwen_bf16 = cuda_bf16 and model.config.hidden_size == 1536
        if cuda_bf16 and cache is not None:
            # A materialized rectangular mask changes the SDPA backend even
            # on small fixtures. Keep lower-right FlashAttention for suffixes.
            # Only short full-width projections need extra rows to reproduce
            # full-prefill cuBLAS reductions. Discard them before caching.
            if qwen_bf16 and total_length in LENGTHS and input_ids.size(1) < _QWEN_BF16_ROWS:
                padding = cache.padding = _QWEN_BF16_ROWS - input_ids.size(1)
                input_ids = F.pad(input_ids, (padding, 0))
                position_ids = F.pad(position_ids, (padding, 0))
            mask = {"full_attention": _SuffixBias(CausalVariant.LOWER_RIGHT, input_ids.size(1), total_length)}

        def capture(module, args, output):
            captured.append(output[0] if isinstance(output, tuple) else output)

        hook = model.layers[self.writer_layer].register_forward_hook(capture)
        reduced = qwen_bf16 and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        try:
            # The archive and the two suffixes have different GEMM shapes.
            # Avoid shape-dependent intermediate rounding on split-K GEMMs.
            if reduced:
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            # CPU GQA uses math SDPA for full prefill. Keep that backend for
            # masked suffixes too so BF16 rounding cannot flip a close top-k.
            cpu_gqa = (cache is not None and input_ids.device.type == "cpu"
                       and model.config.num_key_value_heads < model.config.num_attention_heads)
            with sdpa_kernel(SDPBackend.MATH) if cpu_gqa else nullcontext():
                result = model(input_ids=input_ids, position_ids=position_ids, past_key_values=cache,
                               attention_mask=mask, use_cache=True, output_hidden_states=False, return_dict=True)
        finally:
            if reduced:
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
            hook.remove()
        kv = cache_tensors(result.past_key_values)
        if len(kv) != len(model.layers) or any(k.size(2) != total_length for k, v in kv):
            raise ValueError("Stage 0A requires a complete, non-sliding Qwen2 prefix cache")
        return kv, captured[0][:, padding:].detach()

    @torch.no_grad()
    def prefill(self, prefix_ids, position_ids=None):
        if position_ids is None:
            position_ids = torch.arange(prefix_ids.size(1), device=prefix_ids.device)[None]
        kv, hidden = self._capture(prefix_ids, position_ids, prefix_ids.size(1))
        return Prefix(kv, hidden, position_ids[:, -1:] + 1)

    @torch.no_grad()
    def prefill_pair(self, archive_ids, suffix_ids_pair, position_ids=None) -> tuple[Prefix, Prefix]:
        """Share the causal archive computation and isolate each mutable cache."""
        archive_len = archive_ids.size(1)
        left, right = suffix_ids_pair
        if position_ids is None:
            length = archive_len + max(left.size(1), right.size(1))
            position_ids = torch.arange(length, device=archive_ids.device)[None]
        arch_kv, arch_hidden = self._capture(archive_ids, position_ids[:, :archive_len], archive_len)
        prefixes = []
        for side, suffix_ids in enumerate((left, right)):
            length = archive_len + suffix_ids.size(1)
            cache = _SuffixCache((k.clone(), v.clone()) for k, v in arch_kv)
            if side:
                del arch_kv
            kv, hidden = self._capture(suffix_ids, position_ids[:, archive_len:length], length, cache)
            prefixes.append(Prefix(kv, torch.cat((arch_hidden, hidden), dim=1),
                                   position_ids[:, length - 1:length] + 1))
        return prefixes[0], prefixes[1]

    @torch.no_grad()
    def prefill_evicted_pair(self, pair, tokenizer, position_ids=None) -> tuple[Prefix, Tensor, Tensor]:
        """One decoder host and two code-blind writer histories with a common future."""
        world = pair.control_doc
        start = world.directive_page * self.page_size
        end = start + self.page_size
        length = len(world.prefix_ids)
        if (pair.page_size != self.page_size
                or not 0 < start <= world.directive_start < world.directive_end <= end <= length):
            raise ValueError("directive must fit in a complete page at the reader's page size")
        safe = bench.make_neutral_directive_pair(pair, tokenizer)
        safe_ids = safe.control_doc.prefix_ids
        if safe_ids != safe.revision_doc.prefix_ids:
            raise AssertionError("evicted decoder histories must be identical")
        redacted = bench.redact_archive_payloads_for_writer(pair, tokenizer)
        ctrl, rev = redacted.control_doc.prefix_ids, redacted.revision_doc.prefix_ids
        if safe_ids[start:end] in (ctrl[start:end], rev[start:end]):
            raise AssertionError("decoder retained a real directive page")
        if any(pos + 4 > start or ctrl[pos:pos + 4] != pair.mask_ids for pos in pair.payload_positions):
            raise AssertionError("every archive record must be redacted before the directive page")
        if not (len(ctrl) == len(rev) == len(safe_ids) == length
                and ctrl[:start] == rev[:start] and ctrl[end:] == rev[end:] == safe_ids[end:]):
            raise AssertionError("writer inputs differ outside the directive page")

        device = self.backbone.model.embed_tokens.weight.device
        if position_ids is None:
            position_ids = torch.arange(length, device=device)[None]

        def tokens(ids):
            return torch.tensor([ids], dtype=torch.long, device=device)

        # A. No real directive enters this cache, including through later filler.
        host = self.prefill(tokens(safe_ids), position_ids)
        # B. Only the redacted pre-page cache is shared. DynamicCache appends
        # by concatenation, so each continuation gets its own mutable wrapper.
        pre_kv, pre = self._capture(tokens(ctrl[:start]), position_ids[:, :start], start)

        def continuation(ids, stop):
            return self._capture(tokens(ids[start:stop]), position_ids[:, start:stop],
                                 stop, _SuffixCache(pre_kv))[1]

        # All payloads precede start, so this suffix is also the redacted
        # neutral suffix. It runs against the shared redacted KV, never A's KV.
        post = continuation(safe_ids, length)[:, self.page_size:]
        left = torch.cat((pre, continuation(ctrl, end), post), dim=1)
        right = torch.cat((pre, continuation(rev, end), post), dim=1)
        del pre_kv
        if not (torch.equal(left[:, :start].view(torch.uint8), right[:, :start].view(torch.uint8))
                and torch.equal(left[:, end:].view(torch.uint8), right[:, end:].view(torch.uint8))):
            raise AssertionError("writer hidden states differ outside the directive page")
        if torch.equal(left[:, start:end], right[:, start:end]):
            raise AssertionError("writer failed to distinguish directive pages")
        return host, left, right

    def build_state(self, prefix, writer_hidden=None):
        hidden = prefix.writer_hidden if writer_hidden is None else writer_hidden
        return self.adapters.writer(hidden) if self.adapters.writer is not None else None

    def build_state_with_diagnostics(self, prefix, directive_block=None, writer_hidden=None):
        if self.adapters.writer is None:
            raise ValueError("writer diagnostics require a recurrent adapter")
        hidden = prefix.writer_hidden if writer_hidden is None else writer_hidden
        return self.adapters.writer(hidden, return_diagnostics=True, directive_block=directive_block)

    @contextmanager
    def projected_query_differences(self, donor):
        """Compare two states at fixed host inputs for the first answer prediction.

        Each layer contributes [FP32 correction distance, distance after the
        native Q addition]. Observe the original projection without changing
        the host pass or feeding the donor correction into subsequent layers.
        """
        if self.arm not in STATEFUL_QUERY_ARMS:
            raise ValueError("query contrasts require a stateful query reader")
        differences = []
        pending = {}

        def observe_read(module, inputs, correction):
            if module in pending:
                return
            other = module.forward(inputs[0], donor)
            pending[module] = correction[:, -1], other[:, -1]

        def observe_query(read):
            def compare(module, inputs, query):
                if pending.get(read) is None:
                    return
                host, other = pending[read]
                pending[read] = None  # Ignore later autoregressive steps.
                q = query[:, -1]
                native_host, native_other = q + host.to(q.dtype), q + other.to(q.dtype)
                differences.append(torch.stack(((host - other).norm(),
                                                (native_host.float() - native_other.float()).norm())))
            return compare

        with ExitStack() as hooks:
            for i in self.adapted_layers:
                read = self.adapters.reads[str(i)]
                q_proj = self.backbone.model.layers[i].self_attn.q_proj
                hooks.enter_context(read.register_forward_hook(observe_read))
                hooks.enter_context(q_proj.register_forward_hook(observe_query(read)))
            yield differences

    def _layer(self, i, x, prefix_kv, previous, cos, sin, state, oracle_pages, excluded):
        layer = self.backbone.model.layers[i]
        adapted = i in self.adapted_layers
        residual = self.arm in ("residual_recurrent", "gdn_residual")
        normed = layer.input_layernorm(x)
        delta = None
        if adapted and residual:
            x = x + self.adapters.reads[str(i)](normed, state).to(x.dtype)
            normed = layer.input_layernorm(x)
        elif adapted and self.arm in ("attuner_qlora", *STATEFUL_QUERY_ARMS):
            delta = self.adapters.reads[str(i)](normed, state)
        attn = layer.self_attn
        q, k, v = project_qkv(attn, normed, cos, sin, delta)
        if previous is not None:
            k = torch.cat((previous[0], k), dim=2)
            v = torch.cat((previous[1], v), dim=2)
        online = (k, v)
        pages = selected = None
        if adapted and self.sparse:
            context, pages, selected = sparse_attention(
                q, *prefix_kv, prefix_kv[0].size(2), page_size=self.page_size,
                top_k=self.top_k, local_window=self.local_window, oracle_pages=oracle_pages,
                online_k=k, online_v=v, excluded_pages=excluded, return_selected=True,
            )
        else:
            k = torch.cat((prefix_kv[0], k), dim=2)
            v = torch.cat((prefix_kv[1], v), dim=2)
            context = _dense_attention(q, k, v, attn.num_key_value_groups, excluded)
        x = x + attn.o_proj(context.transpose(1, 2).reshape(*x.shape[:2], -1))
        return x + layer.mlp(layer.post_attention_layernorm(x)), pages, online, selected

    def forward(self, prefix, online_ids, *, state=None, state_override=None,
                oracle_pages=None, online_kv=None, logits_to_keep=0, writer_hidden=None,
                excluded_pages=None):
        """Run uncached tokens only. Pass online_kv and state back for greedy decoding.

        For an evicted host, supply the world's writer_hidden or a precomputed
        state. Repeat the same absolute excluded_pages on every decode step.
        """
        if (self.arm == "oracle_evidence") != (oracle_pages is not None):
            raise ValueError("only the verification reader requires and accepts oracle_pages")
        if self.arm == "oracle_evidence" and torch.is_grad_enabled() and self.training:
            raise ValueError("oracle evidence is evaluation-only")
        prefix_len = prefix.prefix_kv[0][0].size(2)
        excluded = _prepare_exclusions(excluded_pages, prefix_len, self.page_size, online_ids.device)
        if oracle_pages is not None:
            n_pages = (prefix_len + self.page_size - 1) // self.page_size
            oracle_pages = _prepare_oracle(oracle_pages, online_ids.size(0), n_pages, online_ids.device)
        if self.verify:
            before = hash_prefix_kv(prefix.prefix_kv)
        if state is None:
            state = self.build_state(prefix, writer_hidden)
        if state_override is not None:
            if self.arm not in STATEFUL_QUERY_ARMS:
                raise ValueError("state intervention requires a stateful query reader")
            if isinstance(state_override, State):
                state = state_override
            elif state_override == "zero":
                state = State(torch.zeros_like(state.M), torch.zeros_like(state.G))
            else:
                raise ValueError("expected a donor State or 'zero'")
        model = self.backbone.model
        x = model.embed_tokens(online_ids)
        past = 0 if online_kv is None else online_kv[0][0].size(2)
        positions = prefix.next_position + past + torch.arange(x.size(1), device=x.device)
        cos, sin = model.rotary_emb(x, positions)
        pages, selected, updated = {}, {}, []
        for i, cached in enumerate(prefix.prefix_kv):
            previous = None if online_kv is None else online_kv[i]
            args = (i, x, cached, previous, cos, sin, state, oracle_pages, excluded)
            if self.gradient_checkpointing and torch.is_grad_enabled() and (
                x.requires_grad or i in self.adapted_layers
            ):
                x, scores, kv, chosen = checkpoint(self._layer, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                x, scores, kv, chosen = self._layer(*args)
            if scores is not None:
                pages[i] = scores
                selected[i] = chosen
            updated.append(kv)
        logits = self.backbone.lm_head(model.norm(x[:, -logits_to_keep:]))
        if self.verify and hash_prefix_kv(prefix.prefix_kv) != before:
            raise AssertionError("historical prefix KV mutated")
        remote_end = max(0, prefix_len - self.local_window)
        n_remote = (remote_end + self.page_size - 1) // self.page_size
        return OnlineOutput(logits, state, pages, tuple(updated), n_remote,
                            None if excluded is None else excluded.ids, selected)
