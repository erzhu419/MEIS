"""Causal belief revision over publicly segmented Qwen2 features.

Layer numbers here are zero-based decoder block indices. Training and inference
share one public tensor interface. Labels enter only through the loss function.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..r6_kvbind_hier import mode_w_chunk_wy, signed_norm
from .open_domain_policy import PublicDocInput
from .sparse_qwen import SparseQwenEngine, _causal_prefill, _normalize_summary, _pool_units


VARIANTS = ("wy_hier", "pairwise", "wy_current_only")
ROLES = ("current", "previous", "initial", "compare")
ARMS = ("B_Snap", "B_Snap_R", "B_Tree")


def load_truncated_qwen_backbone(model_path: str | Path, device: torch.device, *,
                                 max_layer: int = 20, dtype: torch.dtype | None = None):
    """Drop unused decoder blocks on the host, including for offline smoke runs."""
    from transformers import Qwen2Model

    device = torch.device(device)
    dtype = dtype or (torch.bfloat16 if device.type == "cuda" else torch.float32)
    if str(model_path) == "tiny":
        from .run_sota_eval import _load_model

        _, lm = _load_model("tiny", torch.device("cpu"), "none")
        model = lm.model.to(dtype=dtype)
        del lm
    else:
        model = Qwen2Model.from_pretrained(model_path, local_files_only=True, dtype=dtype,
                                           attn_implementation="sdpa")
    if not 0 <= max_layer < len(model.layers):
        raise ValueError(f"Missing decoder block {max_layer}")
    del model.layers[max_layer + 1:]
    return model.to(device).requires_grad_(False).eval()


class _EarlyExit(Exception):
    """All requested feature blocks have finished."""


def _bounded_encode(backbone, row, last_layer, capture):
    # A lightweight view lets us reuse the exact GQA, RoPE and tiled MLP path.
    view = nn.Module()
    view.model, view.config = backbone, backbone.config
    engine = SparseQwenEngine(view)
    hidden = backbone.embed_tokens(row)
    rope = backbone.rotary_emb(hidden, torch.arange(row.size(1), device=row.device)[None])
    for i, block in enumerate(backbone.layers[:last_layer + 1]):
        q, k, v = engine._project(block, hidden, rope)
        hidden = engine._finish(block, hidden, _causal_prefill(q, k, v))
        capture(i, hidden)


@torch.no_grad()
def extract_l12_l20_features(backbone, input_ids: Tensor,
                            unit_spans: Sequence[tuple[int, int]] | None = None, *,
                            layers: tuple[int, int] = (12, 20), pool_last_k: int = 8,
                            question_span: tuple[int, int] | None = None) -> dict[str, Tensor]:
    """Pool unnormalized block outputs, then apply LayerNorm and L2 normalization.

    Each row has the same physical spans. A single row returns [U,H], [U] bool
    validity and [H] question vectors. Multiple rows add a leading batch axis.
    Without a question span the entire row is treated as a question.
    """
    if input_ids.ndim == 1:
        input_ids = input_ids[None]
    if input_ids.ndim != 2 or not input_ids.numel() or pool_last_k < 1:
        raise ValueError("Expected nonempty [B,T] token IDs and positive pool length")
    if not 0 <= layers[0] < layers[1] < len(backbone.layers):
        raise ValueError("Feature layers must be increasing decoder block indices")
    ids = input_ids.to(backbone.embed_tokens.weight.device)
    spans = list(unit_spans) if unit_spans is not None else []
    start, stop = question_span or (0, ids.size(1))
    if not 0 <= start < stop <= ids.size(1) or any(
            not 0 <= a <= b <= ids.size(1) for a, b in spans):
        raise ValueError("Invalid physical feature span")
    bounds = ids.new_tensor([*spans, (start, stop)])

    def encode(row):
        result = {}

        def capture(i, hidden):
            if i not in layers:
                return
            if pool_last_k == 8:
                pooled, valid = _pool_units(hidden, bounds, None)
            else:
                lo, hi = bounds.unbind(1)
                idx = hi[:, None] - torch.arange(pool_last_k, 0, -1, device=ids.device)
                use = idx >= lo[:, None]
                values = hidden[0, idx.clamp_min(0)].float().masked_fill(~use[..., None], 0)
                pooled = _normalize_summary(values.sum(1) / use.sum(1, keepdim=True).clamp_min(1))
                valid = hi > lo
            result[f"unit_l{i}"] = pooled[:-1]
            result[f"q_l{i}"] = pooled[-1]
            result["unit_valid"] = valid[:-1]
            if i == layers[-1]:
                raise _EarlyExit

        def hook(i):
            def on_output(_block, _args, output):
                capture(i, output[0] if isinstance(output, tuple) else output)
            return on_output

        handles = []
        try:
            if row.is_cuda and row.size(1) > 512 and torch.cuda.get_device_capability(row.device)[0] < 8:
                _bounded_encode(backbone, row, layers[-1], capture)
            else:
                handles = [backbone.layers[i].register_forward_hook(hook(i)) for i in layers]
                backbone(input_ids=row, use_cache=False, output_hidden_states=False)
        except _EarlyExit:
            return result
        finally:
            for handle in handles:
                handle.remove()
        raise RuntimeError("Decoder skipped requested feature block")

    rows = [encode(row) for row in ids.split(1)]
    if len(rows) == 1:
        return rows[0]
    return {key: torch.stack([row[key] for row in rows]) for key in rows[0]}


def _streams(first, second):
    def rms(x):
        x = x.float()
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)

    return torch.cat((rms(first), rms(second)), -1)


def _mlp(features, width, out=1):
    return nn.Sequential(nn.Linear(features, width), nn.SiLU(), nn.Linear(width, out))


def _exclusive_reads(memory, keys, values, gates):
    """Recover every pre-write prediction from the lower triangular WY system.

    The computed update of row t enters only rows strictly after t. In
    particular a closed gate still has a well-defined pre-write prediction.
    """
    with torch.autocast(device_type=memory.device.type, enabled=False):
        keys = keys.float()
        lower = (keys @ keys.mT).tril(-1)
        base = keys @ memory.float().mT
        alpha = gates.float().unsqueeze(-1)
        updates = torch.linalg.solve_triangular(lower * alpha, (values.float() - base) * alpha,
                                               upper=False, unitriangular=True)
        return base + lower @ updates


class KVBindNLRouter(nn.Module):
    """Two independent delta memories and a lagged readout for previous values."""

    def __init__(self, input_dim: int, d_state: int = 64, *, variant: str = "wy_hier",
                 chunk_size: int = 32, grad_checkpoint: bool = False, act_thresh: float = .5):
        super().__init__()
        if variant not in VARIANTS or min(input_dim, d_state, chunk_size) < 1:
            raise ValueError("Unknown variant or invalid router dimensions")
        self.variant, self.input_dim, self.d_state = variant, input_dim, d_state
        self.chunk_size, self.grad_checkpoint, self.act_thresh = chunk_size, grad_checkpoint, act_thresh
        d, h = d_state, 2 * input_dim
        self.key = nn.Linear(h, d, bias=False)
        self.value = nn.Linear(h, d, bias=False)
        self.descriptor = nn.Linear(h, d)
        self.query = nn.Linear(h, d)
        self.live_gate = nn.Linear(h, 1) if variant != "pairwise" else None
        self.init_gate = nn.Linear(h, 1) if variant == "wy_hier" else None
        self.overwrite = _mlp(5 * d + 2, d)
        # Factor the first affine pair layer to avoid [B,U,U,2D] replication.
        self.source = nn.Linear(d, d, bias=False)
        self.destination = nn.Linear(d, d, bias=False)
        self.pair = nn.Linear(5, d)
        self.pair_out = nn.Linear(d, 1)
        self.role = _mlp(3 * d, d, 4)
        self.relevance = _mlp(3 * d + 6, d)
        self.evidence = _mlp(3 * d + 6, d, 4)

    def _advance(self, memory, keys, values, gates):
        if self.grad_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(mode_w_chunk_wy, memory, keys, values, gates,
                              use_reentrant=False, preserve_rng_state=False)
        return mode_w_chunk_wy(memory, keys, values, gates)

    def _scan(self, features, k, v, c, writable, snapshots):
        batch, length, d = k.shape
        shells = 3 if self.init_gate is not None else 1
        memory = k.new_zeros(batch, shells, d, d)
        live = (self.live_gate(features).squeeze(-1).sigmoid() * writable
                if self.live_gate is not None else k.new_zeros(batch, length))
        anchor = (self.init_gate(features).squeeze(-1).sigmoid() * writable
                  if self.init_gate is not None else torch.zeros_like(live))
        conflicts, norms, init, states = [], [], [], []
        for start in range(0, length, self.chunk_size):
            chunk = slice(start, start + self.chunk_size)
            key, value, gate = k[:, chunk], v[:, chunk], live[:, chunk]
            pred = (_exclusive_reads(memory[:, 0], key, value, gate)
                    if self.live_gate is not None else torch.zeros_like(value))
            residual = value - pred
            strength = pred.norm(dim=-1)
            inputs = torch.cat((key, value, pred, residual, (value * pred).sum(-1, keepdim=True),
                                strength[..., None], c[:, chunk]), -1)
            conflict = self.overwrite(inputs).squeeze(-1)
            conflicts.append(conflict)
            norms.append(residual.norm(dim=-1))
            # Resist replacing a populated initial binding. The delayed shell
            # receives the pre-write value only on probable overwrites.
            resistance = torch.exp(-4 * strength) * (1 - conflict.sigmoid())
            init.append(anchor[:, chunk] * resistance)
            if self.live_gate is not None:
                if shells == 3:
                    lag = conflict.sigmoid() * strength.clamp_max(1) * writable[:, chunk]
                    gates = torch.stack((gate, init[-1], lag), 1)
                    vals = torch.stack((value, value, signed_norm(pred)[0]), 1)
                else:
                    gates, vals = gate[:, None], value[:, None]
                keys = key[:, None].mT
                if snapshots:
                    # Audit-only cuts use the same chunk origin as the continuing scan.
                    for end in range(1, key.size(1)):
                        states.append(mode_w_chunk_wy(memory, keys[..., :end], vals[:, :, :end].mT,
                                                      gates[..., :end]))
                memory = self._advance(memory, keys, vals.mT, gates)
                if snapshots:
                    states.append(memory)
        stats = dict(alpha_live=live, alpha_init=torch.cat(init, 1),
                     overwrite_logits=torch.cat(conflicts, 1), conflict_norm=torch.cat(norms, 1))
        if snapshots:
            history = (torch.stack(states, 1) if states else
                       memory[:, None].expand(-1, length, -1, -1, -1))
            stats["M_live"] = history[:, :, 0]
            stats["M_init"] = history[:, :, 1] if shells > 1 else torch.zeros_like(history[:, :, 0])
            stats["M_prev"] = history[:, :, 2] if shells == 3 else torch.zeros_like(history[:, :, 0])
        return memory, stats

    def _pairs(self, k, v, c, stats, writable):
        length = k.size(1)
        positions = torch.arange(length, device=k.device)
        gap = positions[None] - positions[:, None]
        valid = (gap > 0) & writable[:, :, None] & writable[:, None, :]
        src, dst = self.source(c), self.destination(c)
        scores = []
        for start in range(0, length, 128):
            rows = slice(start, start + 128)
            dots = k[:, rows] @ k.mT
            features = torch.stack((
                dots, v[:, rows] @ v.mT, gap[rows].clamp_min(0).log1p().expand_as(dots),
                stats["overwrite_logits"][:, None].expand_as(dots),
                stats["conflict_norm"][:, None].expand_as(dots),
            ), -1)
            hidden = self.pair(features) + src[:, rows, None] + dst[:, None]
            scores.append(self.pair_out(F.silu(hidden)).squeeze(-1))
        return torch.cat(scores, 1).masked_fill(~valid, -30.), valid

    def forward(self, unit_l12: Tensor, unit_l20: Tensor, q_l12: Tensor, q_l20: Tensor,
                can_write: Tensor, page_weights: Tensor, *, unit_valid: Tensor | None = None,
                eligible_mask: Tensor | None = None, return_snapshots: bool = False) -> dict[str, Tensor]:
        """Route a padded batch. Unit features are [B,U,H] and weights [B,U,P].

        role_logits supervise the auxiliary classifier. effective_role is the
        most likely role under the probabilities actually used for routing.
        """
        x, query = _streams(unit_l12, unit_l20), _streams(q_l12, q_l20)
        writable = can_write.bool() if unit_valid is None else can_write.bool() & unit_valid.bool()
        if not x.size(1):
            raise ValueError("Use a masked padding unit for empty documents")
        eligible = page_weights.amax(1) > 0 if eligible_mask is None else eligible_mask.bool()
        weights = page_weights.float() * writable[..., None] * eligible[:, None]
        k, v = signed_norm(self.key(x))[0], signed_norm(self.value(x))[0]
        c = F.silu(self.descriptor(x))
        memory, out = self._scan(x, k, v, c, writable, return_snapshots)
        pair, valid = self._pairs(k, v, c, out, writable)
        supersede = pair.sigmoid() * valid
        q = self.query(query)
        read = (memory @ signed_norm(q)[0][:, None, :, None]).squeeze(-1)
        live = read[:, 0]
        init = read[:, 1] if read.size(1) == 3 else torch.zeros_like(live)
        prev = read[:, 2] if read.size(1) == 3 else torch.zeros_like(live)
        role_logits = self.role(torch.cat((q, live, init), -1))
        role = role_logits.softmax(-1)
        if self.variant == "wy_current_only":
            # The diagnostic role head is supervised, but cannot influence this arm.
            role = torch.zeros_like(role)
            role[:, 0] = 1.
        signals = torch.stack([
            F.cosine_similarity(a, b[:, None], dim=-1, eps=1e-6)
            for a, b in ((unit_l12, q_l12), (unit_l20, q_l20), (k, q),
                         (v, live), (v, init), (v, prev))
        ], -1)
        evidence = torch.cat((c, q[:, None].expand_as(c), c * q[:, None], signals), -1)
        rel = self.relevance(evidence).squeeze(-1)
        relevance = rel.sigmoid() * writable
        stale = (supersede * relevance[:, None]).amax(-1) * relevance * role[:, :1]
        stale_page = (stale[..., None] * weights).amax(1)
        # An additive similarity gives the shell readouts a direct path to the
        # retrieval loss in addition to their learned contribution to relevance.
        current, initial, previous = signals[..., 3:].unbind(-1)
        compare = torch.maximum(current, torch.maximum(initial, previous))
        scores = self.evidence(evidence) + rel[..., None] + 3 * torch.stack(
            (current, previous, initial, compare), -1)

        visible = weights.sum(-1) > 0
        normalized = F.normalize(weights, p=1, dim=-1)

        def page_distribution(logits):
            unit = logits.masked_fill(~visible, -1e4).softmax(-1) * visible
            mass = (unit[:, None] @ normalized).squeeze(1)
            return mass, mass.clamp_min(1e-12).log().masked_fill(~eligible, -1e4)

        boost, target_logits = page_distribution((scores * role[:, None]).sum(-1))
        _, latest_logits = page_distribution(scores[..., 0])
        out.update(writable=writable, pair_valid=valid, supersede_logits=pair, supersede_prob=supersede,
                   role_logits=role_logits, role_prob=role, effective_role=role.argmax(-1),
                   relevance=relevance,
                   stale_logits=torch.logit(stale, eps=1e-6), stale_prob=stale,
                   stale_prob_page=stale_page, boost_prob_page=boost,
                   page_latest_logits=latest_logits, page_target_logits=target_logits,
                   eligible_mask=eligible, act_thresh=stale.new_tensor(self.act_thresh))
        return out


def dense_page_weights(rows: Sequence[dict[int, float]], n_pages: int) -> Tensor:
    """Convert public physical page overlaps to one compact CPU tensor."""
    result = torch.zeros((len(rows), n_pages))
    entries = [(i, p, w) for i, row in enumerate(rows) for p, w in row.items()]
    if entries:
        i, p, weight = zip(*entries)
        result[list(i), list(p)] = torch.tensor(weight, dtype=torch.float32)
    return result


@torch.inference_mode()
def route_public(router: KVBindNLRouter, doc: PublicDocInput) -> dict[str, Tensor]:
    """Project a public document to the same unlabeled inputs used during training."""
    device = next(router.parameters()).device
    count = len(doc.units)
    writable = torch.tensor([u.can_write for u in doc.units] or [False], device=device)
    eligible = torch.zeros(doc.n_remote, dtype=torch.bool, device=device)
    eligible[doc.eligible_page_ids] = True
    weights = dense_page_weights([u.page_weights for u in doc.units] or [{}], doc.n_remote)
    valid = doc.unit_valid if count else None
    units = []
    for tensor in (doc.unit_l12, doc.unit_l20):
        if tensor is None or tensor.shape != (count, router.input_dim):
            raise ValueError("Missing or misaligned public unit features")
        units.append((tensor if count else tensor.new_zeros(1, router.input_dim)).to(device)[None])
    return router(*units, doc.q_l12.to(device)[None], doc.q_l20.to(device)[None],
                  writable[None], weights.to(device)[None],
                  unit_valid=None if valid is None else valid.to(device)[None],
                  eligible_mask=eligible[None])


@dataclass(frozen=True)
class PageModulation:
    slates: dict[int, Tensor]
    delta_scores: dict[int, Tensor]
    excluded_pages: frozenset[int]
    activated: bool
    noop: bool


def _tree_directory(log_scores: Tensor, eligible: Tensor, fanout: int = 4) -> Tensor:
    """Mean-pool physical siblings and average standardized scores along each path."""
    mask = torch.zeros(log_scores.size(-1), device=log_scores.device, dtype=torch.bool)
    mask[eligible] = True
    active = mask
    level = log_scores.masked_fill(~active, 0.)
    path = torch.zeros_like(level)
    stride, levels = 1, 0
    while level.size(-1) > 1:
        mean = level.sum(-1, keepdim=True) / active.sum().clamp_min(1)
        centered = (level - mean).masked_fill(~active, 0.)
        std = (centered.square().sum(-1, keepdim=True) / active.sum().clamp_min(1)).sqrt()
        scaled = centered / std.clamp_min(1e-5)
        path += scaled.repeat_interleave(stride, dim=-1)[..., :path.size(-1)]
        levels += 1
        pad = -level.size(-1) % fanout
        count = F.pad(active, (0, pad)).unflatten(-1, (-1, fanout)).sum(-1)
        level = F.pad(level, (0, pad)).unflatten(-1, (-1, fanout)).sum(-1) / count.clamp_min(1)
        active = count > 0
        stride *= fanout
    return (path / max(1, levels)).masked_fill(~mask, 0.)


def modulate_pages(outputs, raw_importance, eligible_page_ids, top_k, *, arm,
                   act_thresh=None, beta_stale=4., beta_boost=4., hard_evict=False) -> PageModulation:
    """Apply log priors per head. The inactive path uses the stock raw top-k operation.

    B_Tree aggregates scores hierarchically and then takes exhaustive leaf
    top-K. Frozen B1 uses beam pruning during tree traversal.
    """
    if arm not in ARMS or top_k < 0:
        raise ValueError("Invalid modulation or page budget")
    stale, = outputs["stale_prob_page"]
    boost, = outputs["boost_prob_page"]
    threshold = outputs.get("act_thresh", .5) if act_thresh is None else act_thresh
    ids = torch.as_tensor(eligible_page_ids, device=stale.device, dtype=torch.long)
    k = min(top_k, ids.numel())
    active = bool(k and stale[ids].amax() >= threshold)
    excluded = frozenset()
    if active and hard_evict:
        ranks = ids[stale[ids].argsort(descending=True)]
        excluded = frozenset(ranks[stale[ranks] >= threshold][:ids.numel() - k].tolist())
        ids = ids.new_tensor([p for p in ids.tolist() if p not in excluded])
    slates, deltas = {}, {}
    prior = -beta_stale * stale
    if arm != "B_Snap":
        prior = prior + beta_boost * boost
    for i, raw in raw_importance.items():
        if active:
            log_scores = raw.float().clamp_min(1e-30).log()
            delta = prior.expand_as(log_scores)
            if arm == "B_Tree":
                delta = delta + _tree_directory(log_scores, ids)
            score = log_scores + delta
        else:
            score, delta = raw, torch.zeros_like(raw)
        ranks = score.index_select(-1, ids).topk(k).indices
        slates[i], deltas[i] = ids[ranks].unsqueeze(2), delta
    return PageModulation(slates, deltas, excluded, active, not active)


def _balanced_bce(logits, labels, valid):
    """Give negatives at least half the loss even in sparse or all-negative batches."""
    labels = labels.bool()
    error = F.binary_cross_entropy_with_logits(logits, labels.float(), reduction="none")
    positive, negative = valid & labels, valid & ~labels

    def average(mask):
        return (error * mask).sum() / mask.sum().clamp_min(1)

    return (average(positive) + average(negative)) / (
        positive.any().float() + negative.any().float()).clamp_min(1)


def compute_kvbind_nl_loss(outputs, batch_targets, *, weights=None):
    """Supervise causal writes independently from query-specific suppression."""
    y, out = batch_targets, outputs
    writable = out["writable"]
    stale = _balanced_bce(out["stale_logits"], y["stale_unit_mask"], writable)
    overwrite = _balanced_bce(out["overwrite_logits"], y["is_overwrite_unit"], writable)
    pairs = _balanced_bce(out["supersede_logits"], y["supersede"], out["pair_valid"])
    role = F.cross_entropy(out["role_logits"], y["role_id"].long())

    def page_ce(logits, label):
        target = (label.bool() & out["eligible_mask"]).float()
        mass = target.sum(-1)
        per_example = -(logits.log_softmax(-1) * target).sum(-1) / mass.clamp_min(1)
        return per_example.sum() / (mass > 0).sum().clamp_min(1)

    maximum = out["stale_prob"].amax(-1)
    negative = ~y["is_update"].bool()
    margin = (maximum - (out["act_thresh"] - .1)).relu()
    noop = (margin * negative).sum() / negative.sum().clamp_min(1)
    terms = dict(loss_stale=stale, loss_overwrite=overwrite, loss_supersede=pairs, loss_role=role,
                 loss_page_latest=page_ce(out["page_latest_logits"], y["latest_pages"]),
                 loss_page_target=page_ce(out["page_target_logits"], y["target_pages"]),
                 loss_noop=noop)
    scale = dict(loss_stale=2., loss_noop=2., loss_page_latest=.5)
    scale.update(weights or {})
    return sum(value * scale.get(key, 1.) for key, value in terms.items()), {
        key: value.detach() for key, value in terms.items()
    }
