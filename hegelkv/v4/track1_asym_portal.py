"""Track 1 asymmetric routing, public macro answers and physical quotient links."""
from __future__ import annotations

import math
from copy import copy
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hegelkv.executor import HegelKVExecutor, _Archive, _duplicate_purchases, _masked_softmax
from hegelkv.interface import Config, EdgeBank, Kind, PublicBatch, Slate, Snapshot, Telemetry
from hegelkv.modules.m2_hegel import HegelWormholeTree, _Level, _NORM_FLOOR, _TreeBank
from hegelkv.modules.m4_vanilla import PoincareHierarchy
from hegelkv.quotient.equivalence import EquivalencePartitioner
from hegelkv.quotient.m4_quotient import QuotientDirectory, _Rates

PortalMode = Literal["off", "pure", "sham", "sham_wkeep"]
TRACK1_ARMS = (
    "t1_norc5_control", "t1_rc5_only", "t1_rc5_oinner", "t1_full_asym_portal",
    "t1_full_asym_portal_warm", "t1_sham", "t1_sham_wkeep",
)


@dataclass(frozen=True)
class _MacroBank(_TreeBank):
    macro_val: Tensor  # [N, U, d], row-indexed like every field in _TreeBank


class AsymPortalTree(HegelWormholeTree):
    """Retain M2 span IDs and adaptive splits, with an immutable physical ledger."""

    def __init__(
        self, cfg: Config, *, fix_rc5: bool = True, portal_mode: PortalMode = "off",
        init_tau: float = 0.55, portal_warmup_steps: int = 0, allow_stop: bool = True,
    ) -> None:
        if portal_mode not in ("off", "pure", "sham", "sham_wkeep") or portal_warmup_steps < 0:
            raise ValueError("invalid portal mode or warmup")
        # Keep M2's initialization order and its edges-off revision hook.
        super().__init__(cfg, edges_off=True, allow_stop=allow_stop)
        for name in ("sinkhorn_scorer", "relation", "input_gauge", "output_gauge",
                     "scope_guard", "error_head", "edge_bias", "planes", "rank_weights",
                     "pairs", "permutations"):
            delattr(self, name)
        self.fix_rc5 = fix_rc5
        self.portal_mode = portal_mode
        self.portal_warmup_steps = portal_warmup_steps
        self.rates = _Rates()
        self.partitioner: EquivalencePartitioner | None = None
        with torch.random.fork_rng(devices=[]):
            self.macro_summary_proj = nn.Linear(cfg.state_dim, cfg.state_dim)
            if portal_mode != "off":
                self.partitioner = EquivalencePartitioner(cfg, init_tau=init_tau)
                self.set_sham_quotient(portal_mode in ("sham", "sham_wkeep"))
                self.set_training_step(0)

    def set_training_step(self, step: int) -> None:
        self.set_quotient_off(step < self.portal_warmup_steps)

    def set_quotient_off(self, flag: bool) -> None:
        if self.partitioner is not None:
            self.partitioner.set_quotient_off(flag)

    def set_sham_quotient(self, flag: bool) -> None:
        if self.partitioner is not None:
            self.partitioner.set_sham_quotient(flag)

    def reset_quotient_stats(self, counts: _Rates | None = None) -> None:
        self.rates = _Rates() if counts is None else replace(counts)

    def quotient_active_rate(self) -> float:
        return self.rates.active_nodes / max(1, self.rates.eligible_nodes)

    def quotient_override_stats(self) -> dict[str, float]:
        # No vertical score ever sees a peer feature.
        return dict(quotient_active_rate=self.quotient_active_rate(), quotient_override_rate=0.0)

    def _merge(
        self, level: _Level, offset: int, *, semantic: bool,
    ) -> tuple[_Level, Tensor, Tensor, Tensor]:
        if not self.fix_rc5:
            return super()._merge(level, offset, semantic=semantic)
        # The fringe can include raw leaves. Use their unit keys too. M2
        # computes both radii against the normalized parent key and its facts.
        parent, children, keep, aux = super()._merge(
            level._replace(route=level.key), offset, semantic=semantic,
        )
        return parent._replace(route=parent.key), children, keep, aux

    def index(self, redacted_pages: Tensor, complete: Tensor) -> tuple[_MacroBank, EdgeBank | None, Tensor]:
        bank, aux = self._tree(redacted_pages, complete)
        # Span-weighted child means telescope to a sum and count of complete
        # leaves. Prefix reductions work even for directories spanning holes.
        values = self.macro_summary_proj(redacted_pages.masked_fill(~complete[..., None], 0))
        values = values.masked_fill(~complete[..., None], 0)
        # A wide accumulator preserves small late spans in a long archive.
        sums = F.pad(values.cumsum(1, dtype=torch.float64), (0, 0, 1, 0))
        counts = F.pad(complete.cumsum(1), (1, 0))
        lo, hi = (bank.span.clamp_min(0) // self.cfg.page).unbind(-1)
        row = torch.arange(len(lo), device=lo.device)[:, None]
        count = counts[row, hi] - counts[row, lo]
        mean = (sums[row, hi] - sums[row, lo]) / count.clamp_min(1)[..., None]
        result = _MacroBank(**vars(bank), macro_val=mean.to(values.dtype))
        return result, self._edges(result), aux

    def _edges(self, bank: _TreeBank) -> EdgeBank | None:
        part = self.partitioner
        if part is None or not self.cfg.degree:
            return None
        if part.quotient_off or bank.ids.size(1) == 1:
            donors, live, weight = part(bank, [])
        else:
            # Pad each scale to its batch maximum. The partitioner returns
            # indices in the concatenated levels, not M2's packed order.
            pages = (bank.span[..., 1] - bank.span[..., 0]) // self.cfg.page
            bucket = pages.clamp_min(1).float().log2().floor().long().clamp_max(6)
            classes = torch.arange(7, device=pages.device)
            member = bank.postable[..., None] & (bucket[..., None] == classes)
            widths = member.sum(1).amax(0)
            offsets = widths.cumsum(0) - widths
            row, node = bank.postable.nonzero(as_tuple=True)
            scale = bucket[row, node]
            slot = offsets[scale] + member.cumsum(1)[row, node, scale] - 1
            sizes = widths.tolist()
            local = bank.ids.new_full((len(pages), sum(sizes)), -1)
            local[row, slot] = node
            rows = torch.arange(len(pages), device=pages.device)[:, None]
            levels = [(ids, None, None, bank.key[rows, ids.clamp_min(0)], None, None)
                      for ids in local.split(sizes, 1) if ids.size(1)]
            if self.portal_mode == "sham_wkeep" and part.sham_quotient:
                # Legacy sham also reorders the rotated donors by similarity.
                # Keep that exact order, but train the original pure slot weights.
                with torch.no_grad():
                    peers, _, _ = part(bank, levels)
                pure = copy(part)  # Share parameters without changing the live sham flag.
                pure.set_sham_quotient(False)
                _, _, weights = pure(bank, levels)
            else:
                peers, _, weights = part(bank, levels)
            packed = peers[row, slot]
            donors = bank.ids.new_full((*bank.ids.shape, part.degree), -1)
            donors[row, node] = local[row[:, None], packed.clamp_min(0)].masked_fill(packed < 0, -1)
            live = donors >= 0
            weight = weights.new_zeros(donors.shape)
            weight[row, node] = weights[row, slot]
        self.rates.active_nodes += part.last_active_count
        self.rates.eligible_nodes += part.last_eligible_count
        recipient = torch.arange(bank.ids.size(1), device=donors.device)[None, :, None]
        endpoints = torch.stack((donors, recipient.expand_as(donors)), -1).masked_fill(~live[..., None], -1)
        params = dict(peer_weight=weight, err_eps=torch.zeros_like(weight), lip_L=torch.ones_like(weight))
        return EdgeBank(endpoints, live, live.long(), params)

    def propose(
        self, bank: _MacroBank, edges: EdgeBank | None, frontier: Tensor, q: Tensor,
        *, path_err: Tensor | None = None, path_gain: Tensor | None = None,
    ) -> Slate:
        base = super().propose(bank, None, frontier, q, path_err=path_err, path_gain=path_gain)
        if edges is None:
            return base
        row, node = frontier.unbind(-1)
        donor, recipient = edges.endpoints[row, node].unbind(-1)
        weight = edges.params["peer_weight"][row, node]
        safe = donor.clamp(0, bank.ids.size(1) - 1)
        live = (edges.live[row, node] & (node[:, None] >= 0) & (recipient == node[:, None]) & (donor == safe)
                & bank.postable[row, node, None] & bank.postable[row[:, None], safe])
        if self.partitioner is None or self.partitioner.quotient_off:
            live = torch.zeros_like(live)
        # Suppress destinations already open in this query and keep the
        # strongest offer when two members of a triangle share a donor.
        width = bank.ids.size(1)
        live &= ~QuotientDirectory._in_frontier(row, node, donor, width)
        key = (row[:, None] * width + donor).masked_fill(~live, -1)
        order = weight.detach().flatten().argsort(descending=True, stable=True)
        live.view(-1)[order] &= ~_duplicate_purchases(key.flatten()[order])
        f = self.cfg.fanout

        def insert(vertical: Tensor, extra: Tensor) -> Tensor:
            return torch.cat((vertical[:, :f], extra, vertical[:, f:]), 1)

        ids = insert(base.ids, donor.masked_fill(~live, -1))
        valid = insert(base.valid, live)
        kinds = insert(base.kinds, torch.where(live, Kind.EDGE, Kind.PAD))
        keys = bank.key[row[:, None], safe].masked_fill(~live[..., None], 0)
        features = insert(base.features, keys * self.key_scale)
        # Score donors in the same coordinates as children. Cancel the
        # executor's logsigmoid(0) guard for an identity physical hop.
        similarity = (F.normalize(q, dim=-1, eps=_NORM_FLOOR)[:, None] * keys).sum(-1)
        bias = similarity + weight.clamp_min(1e-12).log() + math.log(2)
        bias = insert(base.score_bias, bias.masked_fill(~live, 0))
        cost = insert(base.resource_cost, base.resource_cost.new_zeros(*live.shape, 2))
        is_edge = kinds == Kind.EDGE
        eps = torch.zeros_like(bias)
        params = dict(is_edge=is_edge, err_eps=eps, err=eps, lip_L=torch.ones_like(eps))
        if path_gain is not None:
            params.update({name: base.edge_params[name][:, :1].expand_as(bias)
                           for name in ("path_err", "path_gain")})
        degree = donor.size(1)
        edge_id = bank.ids[row, node, None] * degree + torch.arange(degree, device=row.device)
        edge_id = insert(torch.zeros_like(base.ids), edge_id)
        version = insert(torch.zeros_like(base.ids), edges.version[row, node])
        zero = torch.zeros_like(ids)
        stamp = self._stamps(bank.ids[row[:, None], ids.clamp_min(0)], valid, is_edge,
                             edge_id, zero, zero, version)
        return Slate(ids, kinds, valid, features, cost, params, stamp, bias)


class _StopRecorder:
    """Observe the frozen allocator using its packed row and local node indices."""

    def __init__(self, model: SufficientEarlyStopExecutor, batch: PublicBatch) -> None:
        self.model = model
        self.node = torch.full_like(batch.cut.flatten(), -1)
        self.stopped = torch.zeros_like(self.node, dtype=torch.bool)
        self.purchased = torch.zeros_like(self.stopped)
        self.entropy = torch.zeros_like(self.node, dtype=torch.float32)
        self.remapped: Tensor | None = None

    def candidates(
        self, archive: _Archive, state: Snapshot, rows: Tensor, node: Tensor, path_q: Tensor,
        *args: Tensor | None,
    ) -> tuple:
        if self.remapped is None:
            self.remapped = path_q
        out = self.model._candidates(archive, state, rows, node, path_q, *args)
        self.active, slate, self.local = out[0], out[1], out[5]
        # A multi-page beam may already have bought a leaf on another path.
        # Only an internal node before any such purchase can answer via STOP.
        internal = ~archive.leaf[self.active[:, None], self.local]
        allowed = internal & ~self.purchased[self.active, None]
        valid = slate.valid & ((slate.kinds != Kind.STOP) | allowed)
        return (self.active, replace(slate, valid=valid), *out[2:])

    def allocate(
        self, slate: Slate, scores: Tensor, goals: Tensor, preferences: Tensor,
        groups: Tensor, remaining: Tensor,
    ) -> tuple:
        out = self.model.views.allocate(slate, scores, goals, preferences, groups, remaining)
        choices, mask = out[:2]
        chosen = mask & (choices >= 0)
        kinds = slate.kinds.gather(1, choices.clamp_min(0))
        # The executor stops iff the first accepted choice is STOP.
        first = chosen & (chosen.long().cumsum(1) == 1)
        stopped = (first & (kinds == Kind.STOP)).any(1)
        rows = self.active
        self.purchased[rows] |= ~stopped & (chosen & (kinds == Kind.LEAF)).any(1)
        self.stopped[rows] = stopped
        feasible = slate.valid & (slate.resource_cost <= remaining[:, None]).all(-1)
        stop = feasible & (slate.kinds == Kind.STOP)
        # Retain the earliest feasible frontier for training. An actual
        # stop always supersedes it, including on a later, narrower beam.
        record = stopped | ((self.node[rows] < 0) & stop.any(1) & self.model.training)
        best = scores.masked_fill(~stop, -torch.inf).argmax(1)
        winner = choices.gather(1, first.long().argmax(1, keepdim=True)).squeeze(1)
        col = torch.where(stopped, winner, best)
        dest = self.local.gather(1, col[:, None]).squeeze(1)
        self.node[rows] = torch.where(record, dest, self.node[rows])
        prob = _masked_softmax(scores.float(), feasible)
        entropy = -(prob * prob.clamp_min(1e-30).log()).sum(-1)
        self.entropy = self.entropy.index_copy(0, rows, torch.where(record, entropy, self.entropy[rows]))
        return out

    def gather(self, archive: _Archive, pages: Tensor, *args, **kwargs) -> tuple:
        out = self.model._gather(archive, pages, *args, **kwargs)
        self.public_leaf = (pages >= 0).any(1) & ~out[2].squeeze(-1)
        return out


class SufficientEarlyStopExecutor(HegelKVExecutor):
    """Read public internal answers without changing the frozen beam search."""

    topology: AsymPortalTree

    def __init__(
        self, cfg: Config, *, topology: AsymPortalTree | None = None,
        geometry: PoincareHierarchy | None = None, use_o_inner: bool = True,
        outer_dropout_p: float = 0.25, fix_rc5: bool = True, portal_mode: PortalMode = "off",
        portal_warmup_steps: int = 0, init_tau: float = 0.55, **kwargs,
    ) -> None:
        if not 0 <= outer_dropout_p <= 1:
            raise ValueError("outer_dropout_p must be a probability")

        def tree() -> AsymPortalTree:
            return AsymPortalTree(cfg, fix_rc5=fix_rc5, portal_mode=portal_mode,
                                  init_tau=init_tau, portal_warmup_steps=portal_warmup_steps)

        # Match the frozen M2 constructor order for the default geometry.
        if topology is None and geometry is None:
            topology = tree()
        super().__init__(cfg, topology=topology, geometry=geometry, **kwargs)
        self.use_o_inner = use_o_inner
        self.outer_dropout_p = outer_dropout_p
        d = cfg.state_dim
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            self.macro_head = nn.Sequential(nn.Linear(3 * d + 3, 4 * d), nn.GELU(),
                                            nn.Linear(4 * d, cfg.n_classes))
            if topology is None:
                # Poincaré starts from the exact vanilla RNG stream. M2's key
                # map is identity followed by normalization, so align A only.
                self.topology = tree()
                self.address.weight.copy_(self.context.weight)

    @property
    def portal_warmup_steps(self) -> int:
        return self.topology.portal_warmup_steps

    def set_training_step(self, step: int) -> None:
        self.topology.set_training_step(step)

    def _route(
        self, batch: PublicBatch, archive: _Archive, state: Snapshot, requests: Tensor,
        q: Tensor, prompt: Tensor | None, telemetry: Telemetry, rounds: list | None,
        corrections: list, history: list | None, pricing: tuple,
    ) -> tuple[Tensor, Tensor]:
        args = (batch, archive, state, requests, q, prompt, telemetry, rounds, corrections, history, pricing)
        if not self.use_o_inner:
            return super()._route(*args)

        # As in forward_preencoded, bind hooks to this call only. Replays
        # and untraced inference pass through the same readout as training.
        record = _StopRecorder(self, batch)
        views = SimpleNamespace(condition=self.views.condition, allocate=record.allocate, adapt=self.views.adapt)
        router = SimpleNamespace(
            cfg=self.cfg, training=self.training, views=views, memory=self.memory,
            _candidates=record.candidates, _gather=record.gather, public=self.public,
            mode_gate=self.mode_gate, observation_gain=self.observation_gain,
            use_reopen=self.use_reopen, _reopen=self._reopen, stop_cost=self.stop_cost,
        )
        logits, aux = HegelKVExecutor._route(router, *args)
        bank = archive.bank
        assert isinstance(bank, _MacroBank)
        valid = record.node >= 0
        at = torch.arange(len(valid), device=q.device), record.node.clamp_min(0)
        summary, macro_val, radius = bank.summary[at], bank.macro_val[at], bank.radius[at]
        remapped = record.remapped if record.remapped is not None else q[requests]
        inputs = torch.cat((remapped, summary[requests], macro_val[requests],
                            radius[requests], record.entropy[requests, None]), -1)
        inner = self.macro_head(inputs).to(logits.dtype)
        shape = batch.cut.shape

        def stopped(x: Tensor) -> Tensor:
            return x.detach().masked_fill(~record.stopped[:, None], 0).unflatten(0, shape)

        self._last_stop_node = record.node.masked_fill(~record.stopped, -1).view(shape)
        self._last_stop_summary = stopped(summary)
        self._last_stop_macro_val = stopped(macro_val)
        self._last_stop_radius = stopped(radius)
        self._last_route_entropy = stopped(record.entropy[:, None]).squeeze(-1)
        self._last_inner_valid = valid.view(shape)
        self._last_inner_span = bank.span[at].masked_fill(~valid[:, None], -1).view(*shape, 2)
        self._last_inner_logits = inner.new_zeros(record.node.numel(), self.cfg.n_classes).index_copy(
            0, requests, inner,
        ).view(*shape, self.cfg.n_classes)
        self._last_leaf_valid = torch.zeros_like(valid).index_copy(0, requests, record.public_leaf).view(shape)
        first = torch.where(record.stopped[requests, None], inner, logits[:, 0])
        return torch.cat((first[:, None], logits[:, 1:]), 1), aux


def build_track1_model(
    arm_name: str, cfg: Config, *, geometry: Literal["default", "poincare"] = "default",
    use_poincare: bool = False, stop_cost: float = 0.0, outer_dropout_p: float | None = None,
    portal_warmup_steps: int | None = None, init_tau: float = 0.55,
    use_address_sketch: bool = False, uniform_page_pool: bool = False, use_reopen: bool = False,
) -> SufficientEarlyStopExecutor:
    """Build paired arms with M2 or V_AK initialization in the requested geometry."""
    if arm_name not in TRACK1_ARMS or geometry not in ("default", "poincare"):
        raise ValueError(f"unknown Track 1 arm or geometry: {arm_name}, {geometry}")
    mode: PortalMode = "off"
    if arm_name == "t1_sham":
        mode = "sham"
    elif arm_name == "t1_sham_wkeep":
        mode = "sham_wkeep"
    elif arm_name.startswith("t1_full_asym_portal"):
        mode = "pure"
    if portal_warmup_steps is None:
        # The runner supplies half the schedule. Standalone builds have only the minimum.
        portal_warmup_steps = 1 if arm_name == "t1_full_asym_portal_warm" else 0
    inner = arm_name not in ("t1_rc5_only", "t1_norc5_control")
    dropout = 0.25 if outer_dropout_p is None else outer_dropout_p
    return SufficientEarlyStopExecutor(
        cfg, geometry=PoincareHierarchy(cfg) if geometry == "poincare" or use_poincare else None,
        fix_rc5=arm_name != "t1_norc5_control", portal_mode=mode, init_tau=init_tau,
        portal_warmup_steps=portal_warmup_steps, use_o_inner=inner,
        outer_dropout_p=dropout if inner else 0., stop_cost=stop_cost,
        use_address_sketch=use_address_sketch, uniform_page_pool=uniform_page_pool, use_reopen=use_reopen,
    )
