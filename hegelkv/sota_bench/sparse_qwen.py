"""Frozen Qwen2 with one reusable prefix and independent, single-row online caches.

Physical positions and page IDs never change. Prefix prefill compacts excluded
tokens *after* assigning positions, then restores zero slots in the saved KV.
Only online attention is sparsified. The decoder never installs HF hooks or
constructs a second, Hugging Face cache.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter
from typing import Callable, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F


METHOD_NAMES = (
    "full_kv", "streaming_llm", "quest_flat", "quest_decode", "quest_hiertree",
    "snapkv", "mean_key", "forced_pages",
)
_EARLY_DENSE = {"quest_flat", "quest_decode", "quest_hiertree", "mean_key"}
_ONLINE_CHUNK = 32
LeafRerank = Callable[[int, Tensor, Tensor, Tensor], Tensor]
TokenMasks = tuple[Tensor, Tensor]


def _routing_settings(method, top_k, dense_early_layers, beam_width):
    if dense_early_layers is None:
        dense_early_layers = 2 if method in _EARLY_DENSE else 0
    if beam_width is None:
        beam_width = max(4, 2 * top_k)
    return dense_early_layers, beam_width


@dataclass(frozen=True)
class QuestLevel:
    k_min: Tensor  # [1, H_kv, nodes, D]
    k_max: Tensor


@dataclass(frozen=True)
class QuestTree:
    levels: list[QuestLevel]  # eligible leaves first, at most fanout roots
    page_ids: Tensor
    fanout: int


def quest_envelope_scores(q: Tensor, k_min: Tensor, k_max: Tensor) -> Tensor:
    """Per-query-head Quest bounds [1, H_q, Q, P] from [1, H_kv, P, D] boxes."""
    grouped = q.float().unflatten(1, (k_min.size(1), -1)).unsqueeze(-2)
    left = grouped * k_min.float()[:, :, None, None]
    right = grouped * k_max.float()[:, :, None, None]
    return torch.maximum(left, right).sum(-1).flatten(1, 2)


def build_quest_hiertree(
    k_min: Tensor, k_max: Tensor, eligible_page_ids: Tensor | Sequence[int], fanout: int = 4,
) -> QuestTree:
    """Select physical leaves from full page bounds and pool consecutive children."""
    if fanout < 2:
        raise ValueError("fanout must be at least two")
    ids = torch.as_tensor(eligible_page_ids, dtype=torch.long, device=k_min.device)
    lo = k_min.index_select(-2, ids).float()
    hi = k_max.index_select(-2, ids).float()
    levels = [QuestLevel(lo, hi)]
    while lo.size(-2) > fanout:
        pad = -lo.size(-2) % fanout
        lo = F.pad(lo, (0, 0, 0, pad), value=torch.inf).unflatten(-2, (-1, fanout)).amin(-2)
        hi = F.pad(hi, (0, 0, 0, pad), value=-torch.inf).unflatten(-2, (-1, fanout)).amax(-2)
        levels.append(QuestLevel(lo, hi))
    return QuestTree(levels, ids, fanout)


def _kv_groups(q: Tensor, kv: Tensor) -> Tensor:
    return torch.arange(q.size(1), device=q.device) // (q.size(1) // kv.size(1))


def _beam_search(q: Tensor, tree: QuestTree, top_k: int, beam_width: int, *,
                 layer_idx: int = 0, quest_leaf_rerank_fn: LeafRerank | None = None,
                 ) -> tuple[Tensor, Tensor]:
    """Return pages and the sum of real node evaluations. Keep counts on device."""
    q = q.float()
    count = q.new_zeros((), dtype=torch.long)
    root = tree.levels[-1]
    groups = _kv_groups(q, root.k_min)[:, None, None]
    offsets = torch.arange(tree.fanout, device=q.device)
    parents = None
    for depth in reversed(range(len(tree.levels))):
        level = tree.levels[depth]
        n = level.k_min.size(-2)
        if parents is None:
            scores = quest_envelope_scores(q, level.k_min, level.k_max)
            count += scores.numel()
            candidates = torch.arange(n, device=q.device).expand_as(scores)
        else:
            candidates = (parents.unsqueeze(-1) * tree.fanout + offsets).flatten(-2)
            valid = candidates < n
            count += valid.sum()
            # Invalid lanes represent padding in a partial group. Never allow
            # them to compete or to acquire children at a later level.
            idx = candidates[0].clamp_max(n - 1)
            lo = level.k_min[0, groups, idx]
            hi = level.k_max[0, groups, idx]
            query = q.unsqueeze(-2)
            scores = torch.maximum(query * lo, query * hi).sum(-1)
            scores.masked_fill_(~valid, -torch.inf)
        if depth == 0 and n and quest_leaf_rerank_fn is not None:
            valid = candidates < n
            leaves = tree.page_ids[candidates.clamp_max(n - 1)].masked_fill(~valid, -1)
            return quest_leaf_rerank_fn(layer_idx, leaves, scores, valid), count
        budget = beam_width if depth else top_k
        rank = scores.topk(min(budget, n, scores.size(-1)), dim=-1).indices
        parents = candidates.gather(-1, rank)
    if not tree.page_ids.numel():
        return parents, count
    # A user-specified beam narrower than K can reach fewer than K real leaves.
    pages = tree.page_ids[parents.clamp_max(n - 1)]
    return pages.masked_fill(parents >= n, -1), count


def search_quest_hiertree(
    q: Tensor, tree: QuestTree, top_k: int, beam_width: int | None = None,
) -> tuple[Tensor, float]:
    """Return [1,H_q,Q,K] pages (-1 for unreachable slots) and mean nodes per head/query."""
    width = max(4, 2 * top_k) if beam_width is None else beam_width
    if width < 1 or top_k < 0 or q.size(0) != 1:
        raise ValueError("require positive beam_width, nonnegative top_k and batch size one")
    pages, count = _beam_search(q, tree, top_k, width)
    return pages, count.item() / (q.size(1) * q.size(2))


@dataclass
class PrefixLayer:
    k: Tensor  # [1, H_kv, physical prefix length, D]
    v: Tensor
    k_min: Tensor
    k_max: Tensor
    mean_k: Tensor
    tree: QuestTree


@dataclass
class PrefixState:
    layers: list[PrefixLayer]
    prefix_len: int
    page_size: int
    n_remote: int
    excluded_pages: frozenset[int]
    eligible_page_ids: Tensor
    visible_tokens: Tensor | None  # None means the complete prefix
    fixed_tokens: Tensor  # visible sink and tail, including the partial remote page
    next_position: Tensor
    prefill_ms: float
    unit_l12: Tensor | None = None
    unit_l20: Tensor | None = None
    unit_valid: Tensor | None = None
    backend_path: str = "unknown"

    @property
    def n_eligible_remote(self) -> int:
        return self.eligible_page_ids.numel()


def prefix_digest(state: PrefixState) -> str:
    """Hash physical coordinates, KV, routing trees and pooled features byte for byte."""
    digest = sha256(repr((state.prefix_len, state.page_size, state.n_remote,
                          sorted(state.excluded_pages), len(state.layers))).encode())

    def add(tensor):
        if tensor is None:
            digest.update(b"None")
            return
        digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        digest.update(tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())

    for data in (state.eligible_page_ids, state.visible_tokens, state.fixed_tokens,
                 state.next_position, state.unit_l12, state.unit_l20, state.unit_valid):
        add(data)
    for layer in state.layers:
        for data in (layer.k, layer.v, layer.k_min, layer.k_max, layer.mean_k):
            add(data)
        tree = layer.tree
        digest.update(repr((tree.fanout, len(tree.levels))).encode())
        add(tree.page_ids)
        for level in tree.levels:
            add(level.k_min)
            add(level.k_max)
    return digest.hexdigest()


@dataclass(frozen=True)
class QuestionPass:
    base_logits: Tensor
    prompt_kv: dict[int, tuple[Tensor, Tensor]]
    raw_importance: dict[int, Tensor]
    stock_static_pages: dict[int, Tensor]
    q_l12: Tensor | None
    q_l20: Tensor | None
    t0_dense_mass: dict[int, dict[str, Tensor]] | None


def _normalize_summary(v: Tensor) -> Tensor:
    return F.normalize(F.layer_norm(v, (v.shape[-1],)), dim=-1, eps=1e-6)


def _pool_units(hidden: Tensor, spans: Tensor, visible: Tensor | None) -> tuple[Tensor, Tensor]:
    # Lower bounds convert both physical endpoints to compact offsets.
    lo, hi = (spans if visible is None else torch.searchsorted(visible, spans)).unbind(1)
    idx = hi[:, None] - torch.arange(8, 0, -1, device=hidden.device)
    keep = idx >= lo[:, None]
    if not hidden.size(1):
        return hidden.new_zeros((len(spans), hidden.size(-1)), dtype=torch.float32), hi > lo
    # Bound the transient gather, even for a document of one-token units.
    pooled = hidden.new_empty((len(spans), hidden.size(-1)), dtype=torch.float32)
    for out, rows, mask in zip(pooled.split(256), idx.split(256), keep.split(256)):
        values = hidden[0, rows.clamp_min(0)].float().masked_fill_(~mask[..., None], 0)
        out.copy_(values.sum(1) / mask.sum(1, keepdim=True).clamp_min(1))
    return _normalize_summary(pooled), hi > lo


@dataclass
class GenerationResult:
    token_ids: list[int]
    text: str
    selected_pages_last: dict[int, list[list[int]]]
    selected_pages_union: dict[int, list[int]]
    late_layer_query_pages: dict[int, list[list[int]]]
    j_rt: float
    n_eligible_remote: int
    decode_ms_per_tok: float
    prefill_ms: float
    peak_vram_mb: float

    @property
    def selected_pages_per_layer(self) -> dict[int, list[list[int]]]:
        return self.selected_pages_last


def _select_tokens(kv: Tensor, tokens: Tensor | None) -> Tensor:
    return kv if tokens is None else kv.index_select(2, tokens)


def _causal_prefill(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    ampere_plus = (
        q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and torch.cuda.get_device_capability(q.device)[0] >= 8
    )
    if q.size(1) == k.size(1) and (ampere_plus or not q.is_cuda or q.size(2) <= 512):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    if ampere_plus:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    # CPU and pre-Ampere GPUs (e.g. Turing SM75 RTX 2080 / 2080 Ti) can fall back
    # to a quadratic 12 GiB math score tensor on 16K GQA/causal SDPA. Chunk queries
    # per KV group with stride-zero views and bounded causal masks.
    group = q.size(1) // k.size(1)
    q_len = q.size(2)
    q_chunk = 512
    outputs = []
    for g, block in enumerate(q.split(group, dim=1)):
        kg = k[:, g:g+1]
        vg = v[:, g:g+1]
        if q_len <= q_chunk:
            outputs.append(F.scaled_dot_product_attention(
                block, kg.expand_as(block), vg.expand_as(block), is_causal=True,
            ))
            continue
        chunks = []
        for start in range(0, q_len, q_chunk):
            end = min(start + q_chunk, q_len)
            qb = block[:, :, start:end]
            kb = kg[:, :, :end].expand(qb.size(0), qb.size(1), end, qb.size(3))
            vb = vg[:, :, :end].expand(qb.size(0), qb.size(1), end, vb_dim := vg.size(3))
            if start == 0:
                chunks.append(F.scaled_dot_product_attention(qb, kb, vb, is_causal=True))
            else:
                row = torch.arange(start, end, device=q.device)[:, None]
                col = torch.arange(end, device=q.device)[None, :]
                mask = col <= row
                chunks.append(F.scaled_dot_product_attention(qb, kb, vb, attn_mask=mask))
        outputs.append(torch.cat(chunks, dim=2))
    return torch.cat(outputs, dim=1)


def _group_matmul(x: Tensor, matrix: Tensor) -> Tensor:
    """[1,H_q,Q,D] @ [1,H_kv,D,N] without repeating KV heads."""
    grouped = x.reshape(1, matrix.size(1), -1, x.size(-1))
    return (grouped @ matrix).reshape(*x.shape[:-1], matrix.size(-1))


def _snap_pages(
    q: Tensor, layer: PrefixLayer, state: PrefixState, top_k: int, obs_window: int,
    *, raw_importance: dict[int, Tensor] | None = None, layer_idx: int = 0,
) -> Tensor:
    """Dense observation over visible prefix keys, then pooling in physical coordinates."""
    if not top_k and (raw_importance is None or not state.n_remote):
        if raw_importance is not None:
            raw_importance[layer_idx] = q.new_zeros((1, q.size(1), 0), dtype=torch.float32)
        return state.eligible_page_ids[:0].expand(1, q.size(1), 1, 0)
    keys = _select_tokens(layer.k, state.visible_tokens).float().transpose(-1, -2)
    obs = q[:, :, -obs_window:].float()
    weights = 0
    for block in obs.split(_ONLINE_CHUNK, dim=2):
        scores = _group_matmul(block, keys) * (q.size(-1) ** -0.5)
        weights = weights + scores.softmax(-1).sum(2)
    weights = weights / obs.size(2)
    if state.visible_tokens is not None:
        dense = weights.new_zeros((1, q.size(1), state.prefix_len))
        weights = dense.index_copy_(2, state.visible_tokens, weights)
    pooled = F.avg_pool1d(weights, kernel_size=5, stride=1, padding=2)
    remote = pooled[..., :state.n_remote * state.page_size]
    importance = remote.unflatten(-1, (state.n_remote, state.page_size)).sum(-1)
    if raw_importance is not None:
        raw_importance[layer_idx] = importance
    eligible = state.eligible_page_ids
    ranks = importance.index_select(-1, eligible).topk(top_k).indices
    return eligible[ranks].unsqueeze(2)


def _online_attention(
    q: Tensor, layer: PrefixLayer, state: PrefixState, online_k: Tensor, online_v: Tensor,
    pages: Tensor | None, eval_token_masks: TokenMasks | None = None,
    eval_span_masks: TokenMasks | None = None,
) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
    """Dense if pages is None. Otherwise gather only each head's selected remote rows.

    Shared and selected blocks contribute to a single FP32 softmax. The last
    Q online rows are the current block, with all earlier rows fully visible.
    """
    tokens = state.visible_tokens if pages is None else state.fixed_tokens
    query = q.float()
    keys = torch.cat((_select_tokens(layer.k, tokens), online_k), dim=2)
    scores = _group_matmul(query, keys.float().transpose(-1, -2))
    length = q.size(2)
    if length > 1:
        future = torch.ones(length, length, device=q.device, dtype=torch.bool).triu_(1)
        scores[..., -length:].masked_fill_(future, -torch.inf)
    n_shared = scores.size(-1)
    use_remote = pages is not None and pages.size(-1) > 0
    if use_remote:
        groups = _kv_groups(q, layer.k)[:, None, None]
        # Beam padding points only at safe eligible data and has zero weight.
        page_ids = torch.where(pages[0] >= 0, pages[0], state.eligible_page_ids[0])

        def gather(kv):
            remote = kv[0, :, :state.n_remote * state.page_size]
            blocks = remote.unflatten(1, (state.n_remote, state.page_size))
            return blocks[groups, page_ids].flatten(-3, -2).float()

        selected = (query.unsqueeze(-2) @ gather(layer.k).transpose(-1, -2)).squeeze(-2)
        selected.masked_fill_((pages < 0).repeat_interleave(state.page_size, dim=-1), -torch.inf)
        scores = torch.cat((scores, selected), dim=-1)
    weights = (scores * (q.size(-1) ** -0.5)).softmax(-1)
    if eval_token_masks is not None:
        offsets = torch.arange(state.page_size, device=q.device)
        if pages is None:
            # Gather eligible columns only. Sink, tail and online KV stay in Z.
            physical = (state.eligible_page_ids[:, None] * state.page_size + offsets).flatten()
            cols = physical if tokens is None else torch.searchsorted(tokens, physical)
            remote_weights = weights[0].index_select(-1, cols)
        else:
            physical = (pages[0].clamp_min(0)[..., None] * state.page_size + offsets).flatten(-2)
            remote_weights = weights[0, ..., n_shared:]
        mass = {"m_remote": remote_weights.sum(-1)}
        for key, mask in zip(("m_latest", "m_earlier"), eval_token_masks):
            mass[key] = (remote_weights * mask[physical]).sum(-1)
        if eval_span_masks is not None:
            for key, mask in zip(("m_span_latest", "m_span_earlier"), eval_span_masks):
                mass[key] = (remote_weights * mask[physical]).sum(-1)
    values = torch.cat((_select_tokens(layer.v, tokens), online_v), dim=2)
    result = _group_matmul(weights[..., :n_shared], values.float())
    if use_remote:
        result += (weights[..., n_shared:].unsqueeze(-2) @ gather(layer.v)).squeeze(-2)
    output = result.to(q.dtype)
    return (output, mass) if eval_token_masks is not None else output


class _Online:
    """Mutable cache and route telemetry owned by one question only."""

    def __init__(
        self, state: PrefixState, heads: int, method: str, top_k: int,
        forced_pages: Sequence[int] | None, beam_width: int | None,
        dense_early_layers: int | None, obs_window: int,
        *, custom_static_pages: dict[int, Tensor] | None = None,
        quest_leaf_rerank_fn: LeafRerank | None = None, eval_token_masks: TokenMasks | None = None,
        eval_span_masks: TokenMasks | None = None,
        raw_importance: dict[int, Tensor] | None = None, q_content_span: tuple[int, int] | None = None,
    ):
        if method not in METHOD_NAMES:
            raise ValueError(f"unknown sparse attention method {method!r}")
        dense_early_layers, self.beam = _routing_settings(method, top_k, dense_early_layers, beam_width)
        if min(top_k, dense_early_layers) < 0 or min(obs_window, self.beam) < 1:
            raise ValueError("invalid page budget, dense layer count, observation window or beam")
        self.state = state
        self.method = method
        self.top_k = min(top_k, state.n_eligible_remote)
        self.early = dense_early_layers
        self.obs_window = obs_window
        self.kv: dict[int, tuple[Tensor, Tensor]] = {}
        self.static: dict[int, Tensor] = {}
        self.custom_static_pages = custom_static_pages
        self.quest_leaf_rerank_fn = quest_leaf_rerank_fn
        self.eval_token_masks = eval_token_masks
        self.eval_span_masks = eval_span_masks
        self.mass: dict[int, dict[str, Tensor]] = {}
        self.raw_importance = raw_importance
        self.q_content_span = q_content_span
        self.summaries: dict[int, Tensor] = {}
        ids = state.eligible_page_ids
        self.all_pages = ids.expand(1, heads, 1, -1)
        self.fixed = self.all_pages[..., :0]
        if method == "forced_pages" and forced_pages is not None:
            allowed = set(ids.tolist())
            pages = [p for p in dict.fromkeys(forced_pages) if p in allowed]
            self.fixed = ids.new_tensor(pages).expand(1, heads, 1, -1)
        self.last = {i: self.all_pages[0, :, 0, :0] for i in range(len(state.layers))}
        self.late: dict[int, Tensor] = {}
        self.union = ids.new_zeros((len(state.layers), state.n_remote + 1), dtype=torch.bool)
        self.node_count = ids.new_zeros(())
        self.query_count = 0

    def record(self, i: int, pages: Tensor, *, prompt: bool = False) -> None:
        self.last[i] = pages[0, :, -1].clone()
        self.union[i].scatter_(0, pages.flatten() + 1, True)  # slot zero absorbs -1
        if 20 <= i <= 27:
            if prompt:
                self.late[i] = pages[0, :, -1].clone()
            elif i not in self.late:
                self.late[i] = pages[0, :, 0].clone()

    def select(self, i: int, q: Tensor, *, prompt: bool = False) -> Tensor:
        state, layer = self.state, self.state.layers[i]
        if self.method in ("streaming_llm", "forced_pages"):
            return self.fixed
        if self.method == "snapkv":
            if self.custom_static_pages is not None and i in self.custom_static_pages:
                return self.custom_static_pages[i]
            return self.static[i]
        if self.method == "quest_hiertree":
            pages, count = _beam_search(
                q, layer.tree, self.top_k, self.beam, layer_idx=i,
                quest_leaf_rerank_fn=None if prompt else self.quest_leaf_rerank_fn,
            )
            self.node_count += count
            self.query_count += q.size(1) * q.size(2)
            return pages
        if self.method == "mean_key":
            centers = layer.mean_k.index_select(2, state.eligible_page_ids)
            scores = _group_matmul(q.float(), centers.transpose(-1, -2)) * (q.size(-1) ** -0.5)
        else:
            leaves = layer.tree.levels[0]
            scores = quest_envelope_scores(q, leaves.k_min, leaves.k_max)
        return state.eligible_page_ids[scores.topk(self.top_k).indices]

    def attend(self, i: int, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        layer = self.state.layers[i]
        prompt = i not in self.kv
        if not prompt:
            old_k, old_v = self.kv[i]
            k, v = torch.cat((old_k, k), 2), torch.cat((old_v, v), 2)
        self.kv[i] = k, v
        dense = i < self.early and self.method != "streaming_llm"
        if self.method == "full_kv":
            self.record(i, self.all_pages)
            dense = True
        elif self.method == "quest_decode" and prompt and q.size(2) > 1:
            # The first sparse decode step supplies the recall diagnostic.
            dense = True
        elif self.method == "snapkv" and prompt and (not dense or self.raw_importance is not None):
            self.static[i] = _snap_pages(q, layer, self.state, self.top_k, self.obs_window,
                                         raw_importance=self.raw_importance, layer_idx=i)
            if not dense:
                self.record(i, self.select(i, q, prompt=True))
            dense = True

        chunks = []
        end = k.size(2) - q.size(2)
        for block in q.split(_ONLINE_CHUNK, dim=2):
            end += block.size(2)
            pages = None
            if not dense:
                pages = self.select(i, block, prompt=prompt)
                self.record(i, pages, prompt=prompt)
            masks = self.eval_token_masks if end == k.size(2) else None
            output = _online_attention(block, layer, self.state, k[:, :, :end], v[:, :, :end],
                                       pages, eval_token_masks=masks, eval_span_masks=self.eval_span_masks)
            if masks is not None:
                output, mass = output
                self.mass[i] = {key: value[:, -1].clone() for key, value in mass.items()}
            chunks.append(output)
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=2)

    def j_rt(self) -> float:
        if self.method in ("streaming_llm", "forced_pages"):
            return 0.0
        if self.method == "quest_hiertree":
            return self.node_count.item() / max(1, self.query_count)
        return float(self.state.n_eligible_remote)


def _head_lists(pages: dict[int, Tensor]) -> dict[int, list[list[int]]]:
    return {i: [[p for p in head if p >= 0] for head in ids.tolist()] for i, ids in pages.items()}


class SparseQwenEngine:
    """Single-example greedy inference using a frozen Qwen2ForCausalLM in place."""

    def __init__(
        self, model, tokenizer=None, *, page_size: int = 64, sink_pages: int = 1,
        local_window: int = 512,
    ):
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

        if page_size < 1 or sink_pages < 1 or local_window < 0:
            raise ValueError("need positive page_size and sink_pages, and nonnegative local_window")
        self.model = model.requires_grad_(False).eval()
        self.tokenizer = tokenizer
        self.device = model.model.embed_tokens.weight.device
        self.heads = model.config.num_attention_heads
        self.kv_heads = model.config.num_key_value_heads
        self.page_size = page_size
        self.sink_pages = sink_pages
        self.local_window = local_window
        self._apply_rope = apply_rotary_pos_emb

    def _time(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return perf_counter()

    def _inputs(self, token_ids, position_ids, start=0) -> tuple[Tensor, Tensor]:
        def row(tokens):
            ids = torch.as_tensor(tokens, device=self.device, dtype=torch.long)
            if ids.ndim == 1:
                return ids.unsqueeze(0)
            if ids.ndim != 2 or ids.size(0) != 1:
                raise ValueError("expected token IDs with shape [T] or [1,T]")
            return ids

        ids = row(token_ids)
        if position_ids is None:
            positions = start + torch.arange(ids.size(1), device=self.device)[None]
        else:
            positions = row(position_ids)
            if positions.shape != ids.shape:
                raise ValueError("position_ids must match the supplied tokens")
        return ids, positions

    def _project(self, layer, hidden: Tensor, rope) -> tuple[Tensor, Tensor, Tensor]:
        attn = layer.self_attn
        x = layer.input_layernorm(hidden)
        q = attn.q_proj(x).view(1, x.size(1), self.heads, attn.head_dim)
        k = attn.k_proj(x).view(1, x.size(1), self.kv_heads, attn.head_dim)
        v = attn.v_proj(x).view(1, x.size(1), self.kv_heads, attn.head_dim)
        if getattr(attn, "q_norm", None) is not None:
            q = attn.q_norm(q)
        if getattr(attn, "k_norm", None) is not None:
            k = attn.k_norm(k)
        q, k = self._apply_rope(q.transpose(1, 2), k.transpose(1, 2), *rope)
        return q, k, v.transpose(1, 2)

    @staticmethod
    def _finish(layer, hidden: Tensor, attended: Tensor) -> Tensor:
        x = hidden + layer.self_attn.o_proj(attended.transpose(1, 2).flatten(2))
        # Bound the 16K MLP intermediate, which can dwarf the KV metadata.
        if x.size(1) > 4096:
            return torch.cat([y + layer.mlp(layer.post_attention_layernorm(y))
                              for y in x.split(4096, dim=1)], dim=1)
        return x + layer.mlp(layer.post_attention_layernorm(x))

    @torch.inference_mode()
    def prefill_prefix(self, prefix_ids, excluded_pages=None, *, position_ids=None,
                       capture_unit_spans: Sequence[tuple[int, int]] | None = None) -> PrefixState:
        start = self._time()
        ids, pos = self._inputs(prefix_ids, position_ids)
        length, p = ids.size(1), self.page_size
        n_remote = max(0, length - self.local_window) // p
        excluded = frozenset(i for i in (excluded_pages or ()) if 0 <= i < (length + p - 1) // p)
        eligible = ids.new_tensor([i for i in range(self.sink_pages, n_remote) if i not in excluded])
        tokens = torch.arange(length, device=self.device)
        visible = None
        next_position = pos[:, -1:] + 1 if length else ids.new_zeros((1, 1))
        if excluded:
            # Compaction with the original positions is exactly causal for every
            # surviving token and needs no square causal/exclusion tensor.
            tokens = tokens[~torch.isin(tokens // p, ids.new_tensor(sorted(excluded)))]
            visible = tokens
            ids, pos = ids.index_select(1, tokens), pos.index_select(1, tokens)
        fixed = tokens[(tokens < self.sink_pages * p) | (tokens >= n_remote * p)]
        spans = valid = None
        summaries = {}
        if capture_unit_spans is not None:
            if any(not 0 <= lo <= hi <= length for lo, hi in capture_unit_spans):
                raise ValueError("invalid physical unit span")
            spans = ids.new_tensor(capture_unit_spans).reshape(-1, 2)

        def physical(kv):
            if visible is None:
                return kv
            # Permit external cache-perturbation checks outside inference_mode.
            with torch.inference_mode(False):
                zeros = kv.new_zeros((1, self.kv_heads, length, kv.size(-1)))
            return zeros.index_copy_(2, visible, kv)

        decoder = self.model.model
        hidden = decoder.embed_tokens(ids)
        rope = decoder.rotary_emb(hidden, pos) if ids.numel() else None
        layers = []
        for i, layer in enumerate(decoder.layers):
            if ids.numel():
                q, k, v = self._project(layer, hidden, rope)
                if i + 1 < len(decoder.layers) or (spans is not None and i in (11, 19)):
                    attended = _causal_prefill(q, k, v)
                    hidden = self._finish(layer, hidden, attended)
                    del attended
                del q
            else:
                k = hidden.new_empty((1, self.kv_heads, 0, layer.self_attn.head_dim))
                v = torch.empty_like(k)
            if spans is not None and i in (11, 19):
                summaries[i], valid = _pool_units(hidden, spans, visible)
            k, v = physical(k), physical(v)
            if n_remote:
                pages = k[:, :, :n_remote * p].unflatten(2, (n_remote, p)).float()
                lo, hi = torch.aminmax(pages, dim=-2)
                mean = pages.mean(-2)
                del pages
            else:
                lo = hi = mean = k[:, :, :0].float()
            tree = build_quest_hiertree(lo, hi, eligible)
            layers.append(PrefixLayer(k, v, lo, hi, mean, tree))
        backend = self.device.type
        if hidden.is_cuda:
            major = torch.cuda.get_device_capability(self.device)[0]
            if major >= 8 and hidden.dtype in (torch.bfloat16, torch.float16):
                backend = "ampere_gqa" if self.heads != self.kv_heads else "ampere_sdpa"
            elif self.heads == self.kv_heads and ids.size(1) <= 512:
                backend = "cuda_sdpa"
            else:
                backend = "sm75_chunked" if major < 8 else "cuda_chunked"
        return PrefixState(layers, length, p, n_remote, excluded, eligible, visible, fixed,
                           next_position, (self._time() - start) * 1000,
                           summaries.get(11), summaries.get(19), valid, backend)

    def _forward(self, run: _Online, ids: Tensor, positions: Tensor, *, last_only: bool) -> Tensor:
        if not ids.numel():
            raise ValueError("question_ids must be nonempty")
        decoder = self.model.model
        hidden = decoder.embed_tokens(ids)
        rope = decoder.rotary_emb(hidden, positions)
        for i, layer in enumerate(decoder.layers):
            q, k, v = self._project(layer, hidden, rope)
            attended = run.attend(i, q, k, v)
            hidden = self._finish(layer, hidden, attended)
            if run.q_content_span is not None and i in (11, 19):
                lo, hi = run.q_content_span
                run.summaries[i] = _normalize_summary(hidden[0, lo:hi].float().mean(0))
        if last_only:
            hidden = hidden[:, -1:]
        return self.model.lm_head(decoder.norm(hidden))

    @torch.inference_mode()
    def capture_question_pass(
        self, state: PrefixState, question_ids, *, q_content_span=None, obs_window=32,
        top_k=16, dense_early_layers=0, eval_token_masks: TokenMasks | None = None,
        eval_span_masks: TokenMasks | None = None,
    ) -> QuestionPass:
        """One stock dense Snap prompt. Captures can seed independent continuations."""
        ids, pos = self._inputs(question_ids, None, state.next_position)
        lo, hi = q_content_span or (0, ids.size(1))
        if not 0 <= lo < hi <= ids.size(1):
            raise ValueError("empty or invalid question content span")
        raw = {}
        run = _Online(state, self.heads, "snapkv", top_k, None, None, dense_early_layers,
                      obs_window, raw_importance=raw, q_content_span=(lo, hi),
                      eval_token_masks=eval_token_masks, eval_span_masks=eval_span_masks)
        logits = self._forward(run, ids, pos, last_only=True)
        return QuestionPass(logits, run.kv, raw, run.static, run.summaries.get(11),
                            run.summaries.get(19), run.mass if eval_token_masks is not None else None)

    @torch.inference_mode()
    def forward_logits(
        self, prefix_state: PrefixState, question_ids, *, method: str = "full_kv", top_k: int = 4,
        forced_pages: Sequence[int] | None = None, beam_width: int | None = None,
        dense_early_layers: int | None = None, obs_window: int = 32, position_ids=None,
    ) -> Tensor:
        """All [1,Q,vocab] causal question logits with an independent online cache."""
        run = _Online(prefix_state, self.heads, method, top_k, forced_pages,
                      beam_width, dense_early_layers, obs_window)
        ids, pos = self._inputs(question_ids, position_ids, prefix_state.next_position)
        return self._forward(run, ids, pos, last_only=False)

    forward_online_logits = forward_logits

    @torch.inference_mode()
    def generate(
        self, prefix_state: PrefixState, question_ids, *, method: str, top_k: int = 4,
        max_new_tokens: int = 16, forced_pages: Sequence[int] | None = None,
        beam_width: int | None = None, dense_early_layers: int | None = None,
        stop_token_ids: Sequence[int] | None = None, obs_window: int = 32, position_ids=None,
    ) -> GenerationResult:
        """Time the online prompt and greedy decoding together per emitted token."""
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if stop_token_ids is None:
            eos = getattr(self.model.generation_config, "eos_token_id", None)
            if eos is None:
                eos = getattr(self.tokenizer, "eos_token_id", None)
            stop_token_ids = [eos] if isinstance(eos, int) else eos or ()
        stops = set(stop_token_ids)
        start = self._time()
        run = _Online(prefix_state, self.heads, method, top_k, forced_pages,
                      beam_width, dense_early_layers, obs_window)
        ids, pos = self._inputs(question_ids, position_ids, prefix_state.next_position)
        output = []
        for _ in range(max_new_tokens):
            logits = self._forward(run, ids, pos, last_only=True)
            ids = logits.argmax(-1)
            output.append(ids.item())
            if output[-1] in stops:
                break
            pos = pos[:, -1:] + 1
        elapsed = (self._time() - start) * 1000
        peak = torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else 0
        text = ""
        if self.tokenizer is not None:
            # The offline stage-0 tokenizer accepts only a positional ID list.
            if hasattr(self.tokenizer, "all_special_ids"):
                text = self.tokenizer.decode(output, skip_special_tokens=True)
            else:
                text = self.tokenizer.decode([token for token in output if token not in stops])
        union = {i: [p for p, hit in enumerate(row) if hit]
                 for i, row in enumerate(run.union[:, 1:].tolist())}
        return GenerationResult(
            token_ids=output, text=text, selected_pages_last=_head_lists(run.last),
            selected_pages_union=union, late_layer_query_pages=_head_lists(run.late),
            j_rt=run.j_rt(), n_eligible_remote=prefix_state.n_eligible_remote,
            decode_ms_per_tok=elapsed / len(output), prefill_ms=prefix_state.prefill_ms,
            peak_vram_mb=peak / (1024 ** 2),
        )
