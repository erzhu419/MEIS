"""Frozen prefix and online Qwen2 readers. All positions and layers are zero-based.

The sixth model (ReMapKV) also supports two interventions on its trained state.
The seventh arm is a verification-only sparse reader with forced evidence.
"""
from __future__ import annotations

import hashlib
import zlib
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import lru_cache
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

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


TRAINABLE_ARMS = ("attuner_qlora", "residual_recurrent", "gdn_residual", "remapkv")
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


def sparse_attention(q, k, v, prefix_len, *, page_size, top_k, local_window, oracle_pages=None,
                     online_k=None, online_v=None):
    """Exact diagnostic scan in native rotary space, without duplicating GQA keys.

    Accept either combined K/V or a frozen prefix and separate online K/V.
    Page zero is a free sink. Other pages with any remote tokens compete by
    their full score. The oracle replaces that competition with one page.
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
    pad = -prefix_len % page_size
    padded = F.pad(prefix_scores, (0, pad), value=-torch.inf) if pad else prefix_scores
    pages = padded.unflatten(-1, (-1, page_size)).amax(dim=(2, 5))

    remote_end = max(0, prefix_len - local_window)
    n_remote = (remote_end + page_size - 1) // page_size
    chosen = None
    if oracle_pages is not None:
        if oracle_pages.shape != (batch,):
            raise ValueError("oracle needs one gold page per example")
        if ((oracle_pages < 0) | (oracle_pages >= pages.size(-1))).any():
            raise ValueError("oracle page outside prefix")
        if n_remote > 1:
            chosen = oracle_pages.long()[:, None, None, None].expand(batch, groups, time, 1)
    elif n_remote > 1 and top_k:
        ranking = pages[..., 1:n_remote].detach()
        chosen = ranking.topk(min(top_k, n_remote - 1), dim=-1).indices + 1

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
    return context.reshape_as(q).to(v.dtype), pages


def _dense_attention(q, k, v, per_group):
    # Group query rows instead of expanding the long prefix by num_key_value_groups.
    grouped = q.reshape(q.size(0), k.size(1), -1, q.size(-1))
    mask = _causal_mask(q, k).repeat(per_group, 1) if q.size(2) > 1 else None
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


class PrefixWriter(nn.Module):
    """One learned candidate per completed block, including the partial tail."""

    def __init__(self, hidden, bottleneck, gdn):
        super().__init__()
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

    def _admit(self, logit, support, response, innovation):
        statistics = torch.stack((support, response, innovation), dim=-1)
        return logit + self.stats(statistics).squeeze(-1)

    def _inverse_steps(self, M, G, P, keys, values, logits, valid):
        """Sherman-Morrison for P = (G + I)^-1, with rho = lambda_g = 1."""
        for t in range(keys.size(1)):
            key = keys[:, t]
            k64 = key.double()
            y = (P @ k64.unsqueeze(-1)).squeeze(-1)
            k_dot_y = (k64 * y).sum(-1)
            norm_sq = k64.square().sum(-1)
            support = (norm_sq - k_dot_y).clamp_min(0).minimum(norm_sq).float()
            M, G, alpha, *_ = core.mode_s_transition(
                M, G, key, values[:, t], logits[:, t], valid[:, t], support, self._admit, tau=0.4,
            )
            a64 = alpha.double()
            scale = a64 / (1.0 + a64 * k_dot_y).clamp_min(1e-12)
            P_next = P - scale[:, None, None] * y.unsqueeze(-1) * y.unsqueeze(-2)
            P_next = 0.5 * (P_next + P_next.mT)
            P = torch.where((alpha == 0)[:, None, None], P, P_next)
            M = core.frobenius_project(M, 16.0)
        return M, G, P

    def _capture_inverse_chunk(self, sample):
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
            warmup = self._inverse_steps(*buffers)
            if grad:
                incoming = tuple(torch.zeros_like(x) for x in warmup)
                variables = (*buffers[:-1], weight)
                torch.autograd.grad(warmup, variables, incoming)
            with _capture_writer_graph() as forward:
                outputs = self._inverse_steps(*buffers)
            if grad:
                with _capture_writer_graph() as backward:
                    gradients = torch.autograd.grad(outputs, variables, incoming)
        current.wait_stream(stream)

        def replay(values):
            for dst, src in zip(buffers, values):
                dst.copy_(src)
            forward.replay()

        class Chunk(torch.autograd.Function):
            @staticmethod
            def forward(ctx, *inputs):
                ctx.save_for_backward(*inputs)
                replay(inputs)
                return tuple(x.clone() for x in outputs)

            @staticmethod
            @torch.autograd.function.once_differentiable
            def backward(ctx, *grads):
                # Shared scratch has since been overwritten by later chunks.
                # Rebuild this chunk's activations before replaying its VJP.
                replay(ctx.saved_tensors)
                for dst, src in zip(incoming, grads):
                    dst.copy_(src)
                backward.replay()
                *states_and_inputs, stats = (x.clone() for x in gradients)
                return *states_and_inputs, None, stats

        return Chunk.apply

    def _inverse_scan(self, M, G, keys, values, logits, valid):
        P = torch.eye(WIDTH, device=G.device, dtype=torch.float64).expand_as(G)
        chunk = 16
        state = M, G, P
        data = keys, values, logits, valid
        weight = self.stats.weight
        grad = torch.is_grad_enabled()
        if not G.is_cuda or keys.size(1) < chunk or (grad and not weight.requires_grad):
            return State(*self._inverse_steps(*state, *data)[:2])

        # Amortize the many small eager launches on PyTorch 2.5. Keep scratch
        # local to the stream and invalidate capture if parameter storage moves.
        with torch.cuda.device(G.device):
            if torch.cuda.is_current_stream_capturing():
                return State(*self._inverse_steps(*state, *data)[:2])
            key = (torch.cuda.current_stream(), G.size(0), grad, weight, weight.data_ptr())
            if key not in self._graphs:
                sample = (*state, *(x[:, :chunk] for x in data))
                # CUDA graph capture initializes mutable RNG state that
                # subsequent training and no_grad calls must be able to reuse.
                with torch.inference_mode(False), torch.set_grad_enabled(grad):
                    self._graphs[key] = self._capture_inverse_chunk(sample)
            run = self._graphs[key]
            for start in range(0, keys.size(1), chunk):
                part = tuple(x[:, start:start + chunk] for x in data)
                if part[0].size(1) == chunk:
                    state = run(*state, *part, weight)
                else:
                    state = self._inverse_steps(*state, *part)
        return State(*state[:2])

    def forward(self, hidden):
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            # Avoid padding the final partial candidate into a smaller magnitude.
            full, tail = divmod(hidden.size(1), BLOCK)
            pooled = hidden[:, :full * BLOCK].unflatten(1, (full, BLOCK)).mean(2, dtype=torch.float32)
            if tail:
                last = hidden[:, -tail:].mean(1, keepdim=True, dtype=torch.float32)
                pooled = torch.cat((pooled, last), dim=1)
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
                return self._inverse_scan(M, G, k, v, gates[..., 0], valid_k & valid_v)
            for t in range(pooled.size(1)):
                key, value, logit = k[:, t], v[:, t], gates[:, t, 0]
                if self.gdn:
                    damped = gates[:, t, 1].sigmoid()[:, None, None] * M
                    error = value - (damped @ key.unsqueeze(-1)).squeeze(-1)
                    M = damped + (logit.sigmoid()[:, None] * error).unsqueeze(-1) * key[:, None]
                else:
                    key = key.contiguous()
                    L_chol, y = core.cached_solve32(G, key, last_alpha, L_chol)
                    support = core.SolvedSupport.apply(G, key, y).clamp_min(0).minimum(key.square().sum(-1))
                    M, G, alpha, *_ = core.mode_s_transition(
                        M, G, key, value, logit, valid_k[:, t] & valid_v[:, t],
                        support, self._admit, tau=0.4,
                    )
                    last_alpha = alpha.detach()
                    M = core.frobenius_project(M, 16.0)
            return State(M, G)


class _Read(nn.Module):
    def __init__(self, hidden, output, rank, recurrent):
        super().__init__()
        self.probe = nn.Linear(hidden, rank, bias=False)
        self.out = nn.Linear(rank, output, bias=False)
        nn.init.zeros_(self.out.weight)
        self.gamma = nn.Linear(hidden, 1, bias=False) if recurrent else None
        if recurrent:
            self.to_state = nn.Linear(rank, WIDTH, bias=False)
            self.from_state = nn.Linear(WIDTH, rank, bias=False)

    def forward(self, x, state):
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            q = self.probe(x)
            if self.gamma is None:
                return self.out(q)
            probe, _ = core.signed_norm(self.to_state(q))
            response = self.from_state(probe @ state.M.mT)
            return self.gamma(x).sigmoid() * self.out(response)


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
    def __init__(self, config, arm, layers):
        super().__init__()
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
            self.writer = PrefixWriter(hidden, bottleneck, arm == "gdn_residual")
            rank = READ_RANK
        for i in layers:
            self.reads[str(i)] = _Read(hidden, output, rank, self.writer is not None)

    def profile(self, config, online_tokens):
        """Nominal forward matrix FLOPs for one request, keyed by prefix length as in JSON.

        Count two FLOPs per MAC, including each use of a shared projection.
        Exclude elementwise work, pooling, mask construction and page ranking.
        Both workloads contain whole writer blocks. No prefix LM head is run.
        """
        n = sum(p.numel() for p in self.parameters() if p.requires_grad)
        online = 2 * sum(p.numel() for p in self.reads.parameters())
        block = 0
        if self.writer is not None:
            online += 2 * len(self.reads) * WIDTH**2
            block = 2 * sum(p.numel() for p in self.writer.parameters())
            block += 4 * WIDTH**2  # prediction and rank-one state update
            if self.writer.gdn:
                shared = sum(p.numel() for p in self.writer.kv_mix.parameters())
                block += 2 * (WIDTH - 1) * shared  # first use already counted
            else:
                # Charge a Gram update, two triangular solves and Cholesky per
                # block independent of factor reuse or Sherman-Morrison updates.
                block += 4 * WIDTH**2 + sum((WIDTH - j) * (2 * j + 1) for j in range(WIDTH))
        totals = {str(s): (s // BLOCK) * block + online_tokens * online for s in LENGTHS}
        return dict(
            trainable_params=n, online_adapter_flops_per_token=online,
            prefix_write_flops_per_token=block / BLOCK, prefix_flops_per_block=block,
            static_zero_prefix_write_flops=self.writer is None and bool(self.reads),
            online_tokens=online_tokens, total_request_adapter_flops=totals,
            total_request_flops_with_backbone={
                str(s): totals[str(s)] + _backbone_flops(config, s, online_tokens) for s in LENGTHS
            },
        )


def adapter_resource_profile(config, arm, adapted_layers=DEFAULT_LAYERS, *, online_tokens=32):
    """Count the actual modules without allocating backbone weights or consuming RNG."""
    with torch.device("meta"):
        return _Adapters(config, arm, _resolve_layers(config, adapted_layers)).profile(config, online_tokens)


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
                 dense_reference=False):
        super().__init__()
        depth = len(backbone.model.layers)
        if writer_layer is None:
            writer_layer = min(12, depth // 2)
        if not 0 <= writer_layer < depth:
            raise ValueError("choose a writer layer within the backbone")
        if page_size < 1 or top_k < 0 or local_window < 0:
            raise ValueError("invalid sparse budget")
        self.backbone = backbone.requires_grad_(False).eval()
        self.arm, self.writer_layer = arm, writer_layer
        self.adapted_layers = _resolve_layers(backbone.config, adapted_layers)
        self.page_size, self.top_k, self.local_window = page_size, top_k, local_window
        self.verify, self.gradient_checkpointing = verify, gradient_checkpointing
        self.sparse = arm != "dense_frozen" and not dense_reference
        if arm == "oracle_evidence" and not self.sparse:
            raise ValueError("oracle pages require the sparse reader")
        self.adapters = _Adapters(backbone.config, arm, self.adapted_layers).to(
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
        qwen_bf16 = (input_ids.is_cuda and model.dtype == torch.bfloat16
                     and model.config._attn_implementation == "sdpa" and model.config.hidden_size == 1536)
        if (qwen_bf16 and cache is not None and total_length in LENGTHS
                and input_ids.size(1) < _QWEN_BF16_ROWS):
            # On Qwen2.5-1.5B short BF16 projections select different cuBLAS
            # reductions, and a dense suffix mask changes the SDPA backend.
            # A 1536-row tile and lower-right FlashAttention reproduce the
            # full prefill reductions. Only real tokens supply keys/values.
            padding = cache.padding = _QWEN_BF16_ROWS - input_ids.size(1)
            input_ids = F.pad(input_ids, (padding, 0))
            position_ids = F.pad(position_ids, (padding, 0))
            mask = {"full_attention": _SuffixBias(CausalVariant.LOWER_RIGHT, _QWEN_BF16_ROWS, total_length)}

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

    def build_state(self, prefix):
        return self.adapters.writer(prefix.writer_hidden) if self.adapters.writer is not None else None

    def _layer(self, i, x, prefix_kv, previous, cos, sin, state, oracle_pages):
        layer = self.backbone.model.layers[i]
        adapted = i in self.adapted_layers
        residual = self.arm in ("residual_recurrent", "gdn_residual")
        if adapted and residual:
            x = x + self.adapters.reads[str(i)](x, state).to(x.dtype)
        normed = layer.input_layernorm(x)
        delta = None
        if adapted and self.arm in ("attuner_qlora", "remapkv"):
            delta = self.adapters.reads[str(i)](normed, state)
        attn = layer.self_attn
        q, k, v = project_qkv(attn, normed, cos, sin, delta)
        if previous is not None:
            k = torch.cat((previous[0], k), dim=2)
            v = torch.cat((previous[1], v), dim=2)
        online = (k, v)
        pages = None
        if adapted and self.sparse:
            context, pages = sparse_attention(
                q, *prefix_kv, prefix_kv[0].size(2), page_size=self.page_size,
                top_k=self.top_k, local_window=self.local_window, oracle_pages=oracle_pages,
                online_k=k, online_v=v,
            )
        else:
            k = torch.cat((prefix_kv[0], k), dim=2)
            v = torch.cat((prefix_kv[1], v), dim=2)
            context = _dense_attention(q, k, v, attn.num_key_value_groups)
        x = x + attn.o_proj(context.transpose(1, 2).reshape(*x.shape[:2], -1))
        return x + layer.mlp(layer.post_attention_layernorm(x)), pages, online

    def forward(self, prefix, online_ids, *, state=None, state_override=None,
                oracle_pages=None, online_kv=None, logits_to_keep=0):
        """Run uncached tokens only. Pass online_kv and state back for greedy decoding."""
        if (self.arm == "oracle_evidence") != (oracle_pages is not None):
            raise ValueError("only the verification reader requires and accepts oracle_pages")
        if self.arm == "oracle_evidence" and torch.is_grad_enabled() and self.training:
            raise ValueError("oracle evidence is evaluation-only")
        if self.verify:
            before = hash_prefix_kv(prefix.prefix_kv)
        if state is None:
            state = self.build_state(prefix)
        if state_override is not None:
            if self.arm != "remapkv":
                raise ValueError("state intervention requires remapkv")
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
        pages, updated = {}, []
        for i, cached in enumerate(prefix.prefix_kv):
            previous = None if online_kv is None else online_kv[i]
            args = (i, x, cached, previous, cos, sin, state, oracle_pages)
            if self.gradient_checkpointing and torch.is_grad_enabled() and (
                x.requires_grad or i in self.adapted_layers
            ):
                x, scores, kv = checkpoint(self._layer, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                x, scores, kv = self._layer(*args)
            if scores is not None:
                pages[i] = scores
            updated.append(kv)
        logits = self.backbone.lm_head(model.norm(x[:, -logits_to_keep:]))
        if self.verify and hash_prefix_kv(prefix.prefix_kv) != before:
            raise AssertionError("historical prefix KV mutated")
        return OnlineOutput(logits, state, pages, tuple(updated))
