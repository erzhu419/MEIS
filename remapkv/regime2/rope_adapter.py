"""Frozen prefix and online Qwen2 readers. All positions and layers are zero-based.

The sixth model (ReMapKV) also supports two interventions on its trained state.
The seventh arm is a verification-only sparse reader with forced evidence.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from remapkv import core


TRAINABLE_ARMS = ("attuner_qlora", "residual_recurrent", "gdn_residual", "remapkv")
ARM_NAMES = ("dense_frozen", "sparse_frozen", *TRAINABLE_ARMS, "oracle_evidence")
DEFAULT_LAYERS = None
LENGTHS = (4096, 16384)
WIDTH = BLOCK = 32
READ_RANK = 7
KV = tuple[tuple[Tensor, Tensor], ...]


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


def sparse_attention(q, k, v, prefix_len, *, page_size, top_k, local_window, oracle_pages=None):
    """Exact diagnostic scan in native rotary space, without duplicating GQA keys.

    Page zero is a free sink. Other pages with any remote tokens compete by
    their full score. The oracle replaces that competition with one page.
    """
    batch, heads, time, dim = q.shape
    groups = k.size(1)
    per_group = heads // groups
    grouped = q.reshape(batch, groups, per_group * time, dim)
    scores = (grouped.float() @ k.float().mT).view(batch, groups, per_group, time, -1)
    scores = scores * dim**-0.5
    padded = F.pad(scores[..., :prefix_len], (0, -prefix_len % page_size), value=-torch.inf)
    pages = padded.unflatten(-1, (-1, page_size)).amax(dim=(2, 5))

    remote_end = max(0, prefix_len - local_window)
    n_remote = (remote_end + page_size - 1) // page_size
    selected = torch.zeros_like(pages, dtype=torch.bool)
    if prefix_len:
        selected[..., 0] = True
    if oracle_pages is not None:
        if oracle_pages.shape != (batch,):
            raise ValueError("oracle needs one gold page per example")
        if ((oracle_pages < 0) | (oracle_pages >= pages.size(-1))).any():
            raise ValueError("oracle page outside prefix")
        selected |= torch.arange(pages.size(-1), device=q.device) == oracle_pages[:, None, None, None]
    elif n_remote > 1 and top_k:
        # Slice the sink out of the ranking without modifying the route loss logits.
        ranking = pages[..., 1:n_remote].detach()
        chosen = ranking.topk(min(top_k, n_remote - 1), dim=-1).indices
        selected.scatter_(-1, chosen + 1, True)
    keep = selected.repeat_interleave(page_size, dim=-1)[..., :prefix_len]
    keep[..., remote_end:] = True
    online = _causal_mask(q, k)[:, prefix_len:].expand(batch, groups, -1, -1)
    union = torch.cat((keep, online), dim=-1)
    weights = scores.masked_fill(~union.unsqueeze(2), -torch.inf).softmax(-1)
    context = weights.flatten(2, 3).to(v.dtype) @ v
    return context.reshape_as(q), pages


def _dense_attention(q, k, v, per_group):
    # Group query rows instead of expanding the long prefix by num_key_value_groups.
    grouped = q.reshape(q.size(0), k.size(1), -1, q.size(-1))
    mask = _causal_mask(q, k).repeat(per_group, 1) if q.size(2) > 1 else None
    return F.scaled_dot_product_attention(grouped, k, v, attn_mask=mask).reshape_as(q)


def _support(G, key):
    if not (G.is_cuda and torch.is_grad_enabled()):
        return core.gram_support_cholesky(G, key.unsqueeze(-1)).squeeze(-1)
    # Same full support with lambda=1. Avoid the synchronous CUDA
    # cholesky_solve in the per-block training loop, as in phase2_models.
    eye = torch.eye(WIDTH, device=G.device, dtype=G.dtype)
    L = torch.linalg.cholesky_ex((G + G.mT) * .5 + eye).L
    y = torch.linalg.solve_triangular(L, key.unsqueeze(-1), upper=False)
    y = torch.linalg.solve_triangular(L.mT, y, upper=True).squeeze(-1)
    norm = key.square().sum(-1)
    return (norm - (key * y).sum(-1)).clamp_min(0).minimum(norm)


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

    def _admit(self, logit, support, response, innovation):
        statistics = torch.stack((support, response, innovation), dim=-1)
        return logit + self.stats(statistics).squeeze(-1)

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
            for t in range(pooled.size(1)):
                key, value, logit = k[:, t], v[:, t], gates[:, t, 0]
                if self.gdn:
                    damped = gates[:, t, 1].sigmoid()[:, None, None] * M
                    error = value - (damped @ key.unsqueeze(-1)).squeeze(-1)
                    M = damped + (logit.sigmoid()[:, None] * error).unsqueeze(-1) * key[:, None]
                else:
                    support = _support(G, key)
                    M, G, *_ = core.mode_s_transition(
                        M, G, key, value, logit, valid_k[:, t] & valid_v[:, t],
                        support, self._admit, tau=0.4,
                    )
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
    # Q/K/V/O and the three gated MLP projections. The diagnostic sparse
    # implementation scans all past keys and multiplies by the full V tensor.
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
        """Forward matrix FLOPs for one request, keyed by prefix length as in JSON.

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
                # Gram update, two triangular solves and Cholesky. Column j
                # uses j MACs and one division/sqrt on each remaining row.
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

    @torch.no_grad()
    def prefill(self, prefix_ids, position_ids=None):
        """Capture just one decoder output, never the full vocabulary or layer stack."""
        model = self.backbone.model
        if position_ids is None:
            position_ids = torch.arange(prefix_ids.size(1), device=prefix_ids.device)[None]
        captured = []

        def capture(module, args, output):
            captured.append(output[0] if isinstance(output, tuple) else output)

        hook = model.layers[self.writer_layer].register_forward_hook(capture)
        try:
            result = model(input_ids=prefix_ids, position_ids=position_ids, use_cache=True,
                           output_hidden_states=False, return_dict=True)
        finally:
            hook.remove()
        kv = cache_tensors(result.past_key_values)
        if len(kv) != len(model.layers) or any(k.size(2) != prefix_ids.size(1) for k, v in kv):
            raise ValueError("Stage 0A requires a complete, non-sliding Qwen2 prefix cache")
        return Prefix(kv, captured[0].detach(), position_ids[:, -1:] + 1)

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
        k = torch.cat((prefix_kv[0], k), dim=2)
        v = torch.cat((prefix_kv[1], v), dim=2)
        pages = None
        if adapted and self.sparse:
            context, pages = sparse_attention(
                q, k, v, prefix_kv[0].size(2), page_size=self.page_size,
                top_k=self.top_k, local_window=self.local_window, oracle_pages=oracle_pages,
            )
        else:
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
