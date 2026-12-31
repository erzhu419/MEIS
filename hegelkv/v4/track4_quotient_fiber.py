"""Exact quotient allocation over packed physical frontiers for Track 4."""
from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..executor import HegelKVExecutor, _Directory, _Views
from ..interface import Config, DependencyStamp, EdgeBank, Kind, Slate
from ..modules.m4_vanilla import PoincareHierarchy
from ..quotient.m4_quotient import (
    QuotientDirectory, _QuotientNodeBank, _Rates, build_quotient_arm,
)
from .track3b_moe_curvature import expmap0_smooth, poincare_distance_smooth

TRACK4_ARMS = (
    "t4_glued_baseline", "t4_contract_off_matched", "t4_contract_only", "t4_contract_sham",
    "t4_contract_fiber", "t4_contract_fiber_portal",
)


@dataclass(frozen=True)
class _ContractedBank(_QuotientNodeBank):
    # Only batch-major fields may appear in vars(bank) during edit subsetting.
    # The inherited node_level slot remains a shared [U] vector.
    class_id: Tensor


def _permute_classes(
    bank: _QuotientNodeBank, edges: EdgeBank | None,
) -> tuple[_QuotientNodeBank, EdgeBank | None]:
    """Conjugate the mutual graph by a row-, level- and degree-local permutation.

    Cycle the largest member of each clique through the other cliques of the
    same size. A single clique in a stratum has no degree-preserving alternative.
    Each link keeps its differentiable weight when either endpoint moves.
    """
    degree = bank.peer_valid.sum(-1)
    row, node = ((degree > 0) & (bank.ids > bank.peer_ids.amax(-1))).nonzero(as_tuple=True)
    width = bank.ids.size(1)
    group = (row * width + bank.node_level[node]) * 3 + degree[row, node]
    group, order = group.sort(stable=True)
    row, node = row[order], node[order]
    first = torch.searchsorted(group, group)
    dest = torch.where(group == group.roll(-1), node.roll(-1), node[first])
    identity = torch.arange(width, device=row.device).expand_as(bank.ids)
    permutation = identity.clone()
    permutation[row, node] = dest
    # Gather each recipient's original row, then relabel its donors.
    source = identity.clone()
    source[row, dest] = node
    rows = torch.arange(len(bank.ids), device=row.device)[:, None]
    at = (rows, source)
    valid = bank.peer_valid[at]
    peers = permutation[rows[..., None], bank.peer_ids[at].clamp_min(0)].masked_fill(~valid, -1)
    bank = replace(bank, peer_ids=peers, peer_valid=valid, peer_weight=bank.peer_weight[at])
    if edges is not None:
        recipients = bank.ids[..., None].expand_as(peers).masked_fill(~valid, -1)
        edges = EdgeBank(torch.stack((peers, recipients), -1), edges.live[at], edges.version[at],
                         {name: value[at] for name, value in edges.params.items()})
    return bank, edges


@dataclass
class _ContractionRates(_Rates):
    removed: int = 0
    beam_slots: int = 0
    duplicates: int = 0
    contests: int = 0
    switches: int = 0


class QuotientContractedDirectory(QuotientDirectory):
    """Index the original bounded partition without injecting partner children."""

    def __init__(
        self, cfg: Config, *, use_portal: bool = False, share_base: bool = False,
        init_tau: float = .55, allow_stop: bool = False,
    ) -> None:
        super().__init__(cfg, "portal", init_tau=init_tau, allow_stop=allow_stop)
        self.lateral = use_portal and cfg.degree > 0
        self.share_base = share_base
        self.sham_quotient = False
        self.rates = _ContractionRates()

    def set_sham_quotient(self, flag: bool) -> None:
        # EquivalencePartitioner must compute the pure scores and mutual links.
        self.sham_quotient = bool(flag)

    def reset_quotient_stats(self, counts: _ContractionRates | None = None) -> None:
        # The allocator shares this counter object with the directory.
        self.rates.__dict__.update(vars(counts or _ContractionRates()))

    def quotient_override_stats(self) -> dict[str, float]:
        r = self.rates
        # Read detached device counters once per evaluation cell.
        return {
            "quotient_active_rate": self.quotient_active_rate(),
            "quotient_override_rate": int(r.overrides) / max(1, int(r.candidates)),
            "class_contraction_rate": int(r.removed) / max(1, int(r.candidates)),
            "duplicate_class_prevented_rate": int(r.duplicates) / max(1, int(r.beam_slots)),
            "argmax_switch_rate": int(r.switches) / max(1, int(r.contests)),
        }

    def index(self, redacted_pages: Tensor, complete: Tensor):
        bank, edges, aux = super().index(redacted_pages, complete)
        if self.sham_quotient and not self.partitioner.quotient_off:
            bank, edges = _permute_classes(bank, edges)
        members = bank.peer_ids.masked_fill(~bank.peer_valid, bank.ids.size(1))
        class_id = torch.minimum(bank.ids, members.amin(-1))
        bank = _ContractedBank(**vars(bank), node_level=bank.node_level, class_id=class_id)
        return bank, edges, aux

    def propose(self, bank: _ContractedBank, edges: EdgeBank | None, frontier: Tensor, q: Tensor) -> Slate:
        enabled = not self.partitioner.quotient_off
        if enabled and self.lateral:
            slate = super().propose(bank, edges, frontier, q)
            params = {k: slate.edge_params[k] for k in
                      ("err_eps", "err", "lip_L", "is_edge", "glued_slot_weight")}
        else:
            slate = _Directory.propose(self, bank, None, frontier, q)
            params = {}
        row = frontier[:, 0, None]
        at = (row, slate.ids.clamp_min(0))
        route = slate.valid & (slate.kinds != Kind.STOP)
        params["quotient_peer_valid"] = route.new_zeros(*route.shape, bank.peer_ids.size(-1))
        if self.share_base:
            # Keep the local role slots in their original order. The fiber
            # projection can learn a distinct signed mixing for each role.
            params["node_roles"] = bank.roles[at].flatten(-2)[..., :self.cfg.state_dim]
        if not enabled:
            return replace(slate, edge_params=params)
        params["class_id"] = bank.class_id[at].masked_fill(~route, -1)
        if self.share_base:
            # The same sorted set (and summation order) for each member of a
            # triangle, even when only one member is on this physical frontier.
            ids = torch.cat((slate.ids[..., None], bank.peer_ids[at]), -1).sort(-1).values
            live = (ids >= 0) & route[..., None]
            keys = bank.key[row[..., None], ids.clamp_min(0)].float()
            mean = keys.masked_fill(~live[..., None], 0).sum(-2) / live.sum(-1, keepdim=True).clamp_min(1)
            params.update(base_features=mean, share_base=live.sum(-1) > 1)
        return replace(slate, edge_params=params)


@torch.no_grad()
def _group_argmax(
    scores: Tensor, group: Tensor, valid: Tensor, node_id: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Return each slot's index and its group's winning index within the row."""
    masked = scores.masked_fill(~valid, -torch.inf)
    maximum = torch.full_like(scores, -torch.inf).scatter_reduce_(1, group, masked, "amax")
    tied = valid & (scores == maximum.gather(1, group))
    if node_id is not None:
        limit = torch.iinfo(node_id.dtype).max
        best_id = torch.full_like(node_id, limit).scatter_reduce_(
            1, group, node_id.masked_fill(~tied, limit), "amin")
        tied &= node_id == best_id.gather(1, group)
    width = scores.size(1)
    col = torch.arange(width, device=scores.device).expand_as(group)
    first = torch.full_like(group, width).scatter_reduce_(1, group, col.masked_fill(~tied, width), "amin")
    return col, first.gather(1, group)


def scatter_class_max(
    scores: Tensor, class_id: Tensor, node_id: Tensor, valid: Tensor,
    *, rates: _ContractionRates | None = None,
) -> tuple[Tensor, Tensor]:
    """Broadcast each row-local maximum and mark one physical winning slot.

    Compress arbitrary class IDs to the slate width. Ties go to the smallest
    node ID, then to the earliest path to that node. Gather from the winner
    so a tied maximum has the same backward path as the hard decision.
    """
    with torch.autocast(device_type=scores.device.type, enabled=False):
        scores = scores.float()
        valid = valid & (class_id >= 0) & (node_id >= 0)
        if scores.size(1) == 0:
            return scores, valid
        labels, order = class_id.sort(1)
        boundary = F.pad(labels[:, 1:] != labels[:, :-1], (1, 0))
        group = torch.empty_like(order).scatter_(1, order, boundary.long().cumsum(1))
        col, winner = _group_argmax(scores, group, valid, node_id)
        width = scores.size(1)
        values = scores.gather(1, winner.clamp_max(width - 1)).masked_fill(~valid, -torch.inf)
        keep = valid & (col == winner)
        if rates is not None:
            # The allocator supplies offers in ascending physical ID order.
            anchor = torch.full_like(group, width).scatter_reduce_(
                1, group, col.masked_fill(~valid, width), "amin")
            counts = torch.zeros_like(group).scatter_add_(1, group, valid.long())
            contests = (col == anchor.gather(1, group)) & (counts.gather(1, group) > 1)
            # Out-of-place accumulation also supports training after inference_mode.
            rates.candidates = rates.candidates + valid.sum()
            rates.removed = rates.removed + (valid & ~keep).sum()
            rates.contests = rates.contests + contests.sum()
            rates.switches = rates.switches + (contests & (values > scores)).sum()
        return values, keep


class QuotientContractedGeometry(PoincareHierarchy):
    """Score physical members individually. Contract after all parents join."""

    @staticmethod
    def contract(scores: Tensor, slate: Slate, feasible: Tensor, rates: _ContractionRates):
        return scatter_class_max(scores, slate.edge_params["class_id"], slate.ids, feasible, rates=rates)


class BaseFiberQuotientGeometry(QuotientContractedGeometry):
    """Class-isometric chart plus a gated affine displacement in the tangent space."""

    def __init__(self, cfg: Config, r_fiber: int = 8, *, use_portal: bool = False) -> None:
        super().__init__(cfg)
        if r_fiber < 1:
            raise ValueError("r_fiber must be positive")
        self.r_fiber, self.use_portal = r_fiber, use_portal
        # Preserve the RNG stream for the matched directory and backbone.
        with torch.random.fork_rng(devices=[]):
            self.node_roles = nn.Linear(cfg.state_dim, r_fiber, bias=False)
            self.query_roles = nn.Linear(cfg.state_dim, r_fiber, bias=False)
        self.A = nn.Parameter(torch.zeros(cfg.state_dim, r_fiber))
        self.t = nn.Parameter(torch.zeros(cfg.state_dim))
        self.fiber_gate = nn.Parameter(torch.tensor(-2.))

    @property
    def curvature(self) -> Tensor:
        return F.softplus(self.raw_c.float()).clamp(0, 10)

    def fiber_gate_mean(self) -> Tensor:
        return self.fiber_gate.float().sigmoid()

    def _fiber(self, x: Tensor, roles: nn.Linear) -> Tensor:
        z = F.linear(x, roles.weight.float())
        return self.fiber_gate_mean() * F.linear(z, self.A.float(), self.t.float())

    def score(self, q: Tensor, slate: Slate) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        with torch.autocast(device_type=q.device.type, enabled=False):
            q, features = q.float(), slate.features.float()
            params = slate.edge_params
            base = features
            if "base_features" in params:
                base = torch.where(params["share_base"][..., None], params["base_features"], features)
            vq = self._tangent(q, self.query_radius) + self._fiber(q, self.query_roles)
            roles = params.get("node_roles", features).float()
            vf = self._tangent(base, self.feature_radius) + self._fiber(roles, self.node_roles)
            c, temp = self.curvature, self.temperature
            x, y = expmap0_smooth(vq, c), expmap0_smooth(vf, c)
            dist = poincare_distance_smooth(x[:, None], y, c)
            scores = -dist.square() / temp + self.content_scale.float() * (vq[:, None] * vf).sum(-1)
            rq, rf = vq.norm(dim=-1), vf.norm(dim=-1)
            tq = q[:, None] + self._mix(vq, rf)
            # No log(c) penalty at the flat limit.
            aux = 1e-3 * (temp.log().square() + (rq - 1).square().mean()
                          + ((rf - 1).square() * slate.valid).sum() / slate.valid.sum().clamp_min(1))
            guard = torch.zeros_like(scores)
            if self.use_portal and "glued_slot_weight" in params:
                edge = slate.kinds == Kind.EDGE
                weight = params["glued_slot_weight"].float().masked_fill(~edge, 1)
                scores = scores + weight.clamp_min(1e-12).log()
                guard = guard.masked_fill(edge, 12.)
            return scores, tq, guard, aux


class _ContractedViews(_Views):
    """Keep the host's supervision slate intact, deduplicating only for allocation."""

    def __init__(self, cfg: Config, original: _Views, rates: _ContractionRates) -> None:
        with torch.random.fork_rng(devices=[]):
            super().__init__(cfg)
        self.load_state_dict(original.state_dict())
        self.rates, self.beam = rates, cfg.beam

    def allocate(self, slate, scores, goals, preferences, groups, remaining):
        if "class_id" not in slate.edge_params:
            return super().allocate(slate, scores, goals, preferences, groups, remaining)
        # Stable ranking now breaks score ties by node ID across classes too.
        # The frozen allocator works in these coordinates only during this call.
        order = slate.ids.argsort(dim=1, stable=True)
        at = (torch.arange(len(order), device=order.device)[:, None], order)
        dep = slate.provenance
        stamp = DependencyStamp(dep.ids[at], dep.versions[at], dep.valid[at], dep.overflow[at])
        ordered = Slate(slate.ids[at], slate.kinds[at], slate.valid[at], slate.features[at],
                        slate.resource_cost[at], {"class_id": slate.edge_params["class_id"][at]},
                        stamp, slate.score_bias[at])
        scores = scores[at].float()
        fits = ordered.valid & (ordered.resource_cost <= remaining[:, None]).all(-1)
        stop = ordered.kinds == Kind.STOP
        # Equal targets are adjacent in original path order. Only the best
        # affordable path to each target can compete with a different member.
        route = fits & ~stop
        boundary = F.pad(ordered.ids[:, 1:] != ordered.ids[:, :-1], (1, 0))
        col, best_path = _group_argmax(scores, boundary.long().cumsum(1), route)
        physical = route & (col == best_path)
        maxima, winners = QuotientContractedGeometry.contract(scores, ordered, physical, self.rates)

        # Counterfactual duplicate count in the uncontracted feasible top B.
        # STOP is a summary purchase, never a second member of a route class.
        reference = scores.masked_fill(~(physical | (fits & stop)), -torch.inf)
        raw = reference.argsort(dim=1, descending=True, stable=True)[:, :self.beam]
        routes = physical.gather(1, raw)
        self.rates.beam_slots = self.rates.beam_slots + routes.sum()
        self.rates.duplicates = self.rates.duplicates + (routes & ~winners.gather(1, raw)).sum()
        ordered = replace(ordered, valid=winners | (fits & stop))
        indices, mask, stamps, aux = super().allocate(
            ordered, torch.where(stop, scores, maxima), goals, preferences, groups, remaining)
        # Select the original physical slot, including its parent, tq, cost,
        # target, payload and dependencies. Never rewrite an anchor's score.
        return order.gather(1, indices), mask, stamps, aux


class _ContractedExecutor(HegelKVExecutor):
    def _candidates(self, archive, *args, **kwargs):
        result = super()._candidates(archive, *args, **kwargs)
        active, slate, _, _, _, target = result[:6]
        if self.topology.lateral and "class_id" in slate.edge_params:
            # The host can prepend a purchase after landing on a leaf. Its
            # zero-padded metadata must not turn it into a member of class 0.
            classes = archive.bank.class_id[active[:, None], target]
            params = dict(slate.edge_params, class_id=classes)
            return active, replace(slate, edge_params=params), *result[2:]
        return result


def build_track4_arm(arm: str, cfg: Config, *, r_fiber: int = 8) -> HegelKVExecutor:
    if arm not in TRACK4_ARMS:
        raise ValueError(f"unknown Track 4 arm {arm!r}")
    if arm == "t4_glued_baseline":
        return build_quotient_arm("m4_quotient_glued", cfg, {})
    fiber = arm in ("t4_contract_fiber", "t4_contract_fiber_portal")
    portal = arm == "t4_contract_fiber_portal"
    geometry = (BaseFiberQuotientGeometry(cfg, r_fiber, use_portal=portal) if fiber
                else QuotientContractedGeometry(cfg))
    topology = QuotientContractedDirectory(cfg, share_base=fiber, allow_stop=True)
    topology.set_sham_quotient(arm == "t4_contract_sham")
    topology.set_quotient_off(arm == "t4_contract_off_matched")
    model = _ContractedExecutor(cfg, topology=topology, geometry=geometry)
    # Enable physical edges after construction to avoid the executor's
    # lateral-only reinitialization of the matched address and key matrices.
    topology.lateral = portal and cfg.degree > 0
    model.views = _ContractedViews(cfg, model.views, topology.rates)
    return model
