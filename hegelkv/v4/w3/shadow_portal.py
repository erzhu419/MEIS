"""Training-only counterfactual portal gradients for the Track 3B vertical tree."""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...executor import HegelKVExecutor, _Archive, _Views, _duplicate_purchases, _masked_softmax
from ...interface import Config, NodeBank, Slate
from ...quotient.equivalence import EquivalencePartitioner
from ..track3b_moe_curvature import (
    MixedCurvaturePoincareGeometry, _PhysicalPortals, build_track3b_arm,
    expmap0_smooth, poincare_distance_smooth,
)

ARMS = ("mixed_V", "mixed_S", "mixed_Z", "mixed_B", "mixed_SB", "mixed_H", "fixed_V", "fixed_S")


def shadow_increment(
    scores: Tensor, features: Tensor, feasible: Tensor,
    edge_scores: Tensor, edge_features: Tensor, legal: Tensor,
    *, shadow_lambda: float = 1.0, shadow_mode: str = "real",
) -> Tensor:
    """Return a zero-valued correction to the existing straight-through update."""
    if shadow_mode not in ("real", "sham", "null"):
        raise ValueError(f"invalid shadow mode {shadow_mode!r}")

    def u(s: Tensor, f: Tensor, mask: Tensor) -> Tensor:
        values = f.detach().masked_fill(~mask[..., None], 0)
        return (_masked_softmax(s, mask)[..., None] * values).sum(1)

    # Even a padded softmax can round differently. Skip edge-free rows entirely.
    active = legal.any(1).nonzero().flatten()
    zero = scores.new_zeros(len(scores), features.size(-1))
    if not len(active):
        return zero
    s, f, mask = scores[active], features[active], feasible[active]
    union = u(torch.cat((s, edge_scores[active]), 1), torch.cat((f, edge_features[active]), 1),
              torch.cat((mask, legal[active]), 1))
    d = union - u(s, f, mask)
    increment = shadow_lambda * (d - d.detach())
    if shadow_mode == "null":
        increment = increment.detach()
    return zero.index_copy(0, active, increment)


def chart_balance_loss(live_probs: Tensor, coeff: float = 0.01) -> Tensor:
    """KL of the batch's mean routing distribution, in nats."""
    mass = live_probs.float().mean(0)
    return coeff * (mass * (mass.clamp_min(1e-30).log() + math.log(4))).sum()


@dataclass(frozen=True)
class _Index:
    peers: Tensor
    weight: Tensor
    level: Tensor
    eligible: Tensor


@dataclass(frozen=True)
class ShadowSlate:
    """One packed slate per active request, kept separate from the allocator."""

    active: Tensor
    parent: Tensor
    destination: Tensor
    toll: Tensor
    features: Tensor
    scores: Tensor
    degenerate: Tensor

    @property
    def valid(self) -> Tensor:
        return self.destination >= 0


def _permute(
    donors: Tensor, legal: Tensor, pool: Tensor, rows: Tensor,
) -> tuple[Tensor, Tensor]:
    """Rotate a common legal posting list for all parents of a query at this depth."""
    rank = pool.long().cumsum(1)
    count = rank[:, -1:].clamp_min(1)
    pos = rank.gather(1, donors.clamp_min(0)) - 1
    target = (pos + (count + 1) // 2) % count + 1
    sham = torch.searchsorted(rank, target).masked_fill(~legal, -1)
    # Count overlap even if two slots merely traded the same destinations.
    base = rows[:, None] * pool.size(1)
    degenerate = legal & torch.isin(base + sham, (base + donors)[legal])
    return sham, degenerate.sum()


def _edge_scores(
    geometry: MixedCurvaturePoincareGeometry, q: Tensor, weights: Tensor, keys: Tensor, toll: Tensor,
) -> Tensor:
    """Track 3B physical score only. No transport, extra chart samples or radius loss."""
    with torch.autocast(device_type=q.device.type, enabled=False):
        vq = geometry._chart_tangent(q.float(), geometry.query_radius)
        vf = geometry._chart_tangent(keys.float(), geometry.feature_radius)
        c = geometry.curvature
        distance = poincare_distance_smooth(expmap0_smooth(vq, c), expmap0_smooth(vf, c), c)
        content = (vq * vf).sum(-1)
        score = ((geometry.content_scale * content - distance.square() / geometry.temperature) * weights).sum(-1)
        return score + toll.clamp_min(1e-12).log() + F.logsigmoid(score.new_tensor(12.0))


class ShadowPortal(nn.Module):
    """Build the Wave 1 peer index from the cut-specific, redacted node bank only."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.partitioner = EquivalencePartitioner(cfg)

    def index(self, bank: NodeBank, visible: Tensor, pages: int) -> _Index:
        widths = [pages]
        while widths[-1] > 1:
            widths.append((widths[-1] + self.cfg.fanout - 1) // self.cfg.fanout)
        ids = bank.ids.masked_fill(~visible, -1)
        fields = (ids, bank.span, bank.children, bank.key, bank.summary, bank.radius)
        levels = list(zip(*(field.split(widths, dim=1) for field in fields)))
        peers, valid, weight = self.partitioner(bank, levels)
        level = torch.cat([ids.new_full((width,), i) for i, width in enumerate(widths)])
        # A sham destination must itself be an endpoint of a live public portal.
        return _Index(peers, weight, level, visible & valid.any(-1))

    def forward(
        self, bank: NodeBank, index: _Index, rows: Tensor, node: Tensor, visited: Tensor,
        hops: Tensor, path_err: Tensor, q: Tensor, geometry: MixedCurvaturePoincareGeometry,
        weights: Tensor, *, sham: bool = False,
    ) -> ShadowSlate:
        donors = index.peers[rows, node]
        toll = index.weight[rows, node]
        # A vertical beam advances synchronously. Remove every live frontier
        # member and its ancestors before choosing a permutation for this row.
        busy = torch.zeros_like(index.eligible)
        busy[rows[:, None], visited] = True
        pool = (index.eligible & ~busy)[rows] & (index.level == index.level[node, None])
        legal = (donors >= 0) & pool.gather(1, donors.clamp_min(0))
        # Physical portal residual is zero and its Lipschitz bound is one.
        legal &= (hops[:, None] < self.cfg.max_hops) & (path_err[:, None] <= 1.5)
        # As in _PhysicalPortals, a triangle may offer the same destination
        # twice. Retain the highest weight and break ties in frontier order.
        keys = (rows[:, None] * bank.ids.size(1) + donors).masked_fill(~legal, -1)
        order = toll.detach().flatten().argsort(descending=True, stable=True)
        legal.view(-1)[order] &= ~_duplicate_purchases(keys.flatten()[order])
        degenerate = rows.new_zeros(())
        if sham:
            donors, degenerate = _permute(donors, legal, pool, rows)

        # Score only legal edges, then join the per-parent offers by request
        # just as the frozen executor joins vertical siblings before softmax.
        path, slot = legal.nonzero(as_tuple=True)
        target, price = donors[path, slot], toll[path, slot]
        features = bank.key[rows[path], target]
        scores = _edge_scores(geometry, q[path], weights[path], features, price)
        active, inverse, sizes = torch.unique_consecutive(rows, return_inverse=True, return_counts=True)
        group = inverse[path]
        parent_slot = path - (sizes.cumsum(0) - sizes)[group]
        col = parent_slot * donors.size(1) + slot

        def pack(x: Tensor, fill: int = 0) -> Tensor:
            padded = x.new_full((len(active), self.cfg.beam * donors.size(1), *x.shape[1:]), fill)
            return padded.index_put((group, col), x)

        return ShadowSlate(active, pack(node[path], -1), pack(target, -1), pack(price),
                           pack(features), pack(scores), degenerate)


@dataclass
class _ChartRead(_Archive):
    """Track the request responsible for each live gate, including beam siblings."""

    rows: list[Tensor] = field(default_factory=list)
    probabilities: list[Tensor] = field(default_factory=list)

    def capture(self, _head, _args, logits: Tensor) -> None:
        # The original head runs in Track 3B's FP32 region.
        self.probabilities.append(logits.softmax(-1))

    def query_entropy(self, p: Tensor, requests: Tensor) -> Tensor:
        entropy = -(p * p.clamp_min(1e-30).log()).sum(-1)
        rows = torch.cat(self.rows)
        sums = entropy.new_zeros(len(self.bank.ids)).index_add_(0, rows, entropy)
        counts = torch.zeros_like(sums).index_add_(0, rows, torch.ones_like(entropy))
        return sums[requests] / counts[requests].clamp_min(1)


@dataclass
class _ShadowRoute:
    index: _Index
    requests: Tensor
    correction: Tensor
    totals: dict[str, Tensor]
    mode: str
    shadow_lambda: float
    pending: ShadowSlate | None = None


class _ShadowViews(_Views):
    """Observe final vertical feasibility and inject the sum before view adaptation."""

    route: _ShadowRoute | None = None

    def allocate(self, slate: Slate, scores, goals, preferences, groups, remaining):
        choice = super().allocate(slate, scores, goals, preferences, groups, remaining)
        route = self.route
        if route is not None:
            edges = route.pending
            assert edges is not None
            route.pending = None
            feasible = slate.valid & (slate.resource_cost <= remaining[:, None]).all(-1)
            # Navigation offers have zero terminal cost.
            legal = edges.valid & (remaining >= 0).all(-1, keepdim=True)
            delta = shadow_increment(
                scores, slate.features, feasible, edges.scores, edges.features, legal,
                shadow_lambda=route.shadow_lambda, shadow_mode=route.mode,
            )
            route.correction = route.correction.index_add(0, edges.active, delta.to(route.correction.dtype))
            route.totals["shadow_proposals"] += legal.sum()
            route.totals["shadow_rows"] += len(edges.active)
            route.totals["shadow_active_rows"] += legal.any(1).sum()
            route.totals["sham_degenerate"] += edges.degenerate
        return choice

    def adapt(self, features, goals, preferences):
        # executor._route accumulates evidence linearly via index_add, then
        # calls adapt(remapped + evidence[requests]). No earlier use of evidence.
        if self.route is not None:
            features = features + self.route.correction[self.route.requests].to(features.dtype)
        return super().adapt(features, goals, preferences)


class ShadowPortalExecutor(HegelKVExecutor):
    def __init__(
        self, cfg: Config, arm: str, *, shadow_mode: str | None = None,
        shadow_lambda: float = 1.0, balance_coeff: float = 0.01,
    ) -> None:
        if arm not in ARMS:
            raise ValueError(f"unknown shadow arm {arm!r}")
        if not all(math.isfinite(x) and x >= 0 for x in (shadow_lambda, balance_coeff)):
            raise ValueError("shadow and balance coefficients must be finite and nonnegative")
        mode = {"mixed_S": "real", "mixed_SB": "real", "fixed_S": "real", "mixed_Z": "sham"}.get(arm)
        if shadow_mode is not None:
            if mode is None or shadow_mode not in ("real", "sham", "null"):
                raise ValueError("shadow_mode requires a shadow arm and real, sham or null")
            mode = shadow_mode
        physical = arm == "mixed_H"
        geometry = MixedCurvaturePoincareGeometry(cfg, use_portal=physical)
        super().__init__(cfg, geometry=geometry)
        self.arm, self.shadow_mode = arm, mode
        self.shadow_lambda, self.balance_coeff = shadow_lambda, balance_coeff
        self.shadow = None
        # Preserve both V_AK and the RNG position of build_track3b_arm.
        with torch.no_grad():
            self.address.weight.copy_(self.context.weight)
            nn.init.eye_(self.topology.key.weight)
            if arm.startswith("fixed_"):
                geometry.raw_c.fill_(math.log(math.expm1(1.0))).requires_grad_(False)
        with torch.random.fork_rng(devices=[]):
            if physical:
                topology = _PhysicalPortals(cfg, "portal", allow_stop=True)
                topology.key, topology.stop = self.topology.key, self.topology.stop
                self.topology = topology
            elif mode is not None:
                self.shadow = ShadowPortal(cfg)
                views = _ShadowViews(cfg)
                views.load_state_dict(self.views.state_dict())
                self.views = views

    def _candidates(self, archive, state, rows, node, path_q, visited, hops, path_err,
                    path_gain, price, address=None):
        if isinstance(archive, _ChartRead):
            archive.rows.append(rows)
        vertical = super()._candidates(archive, state, rows, node, path_q, visited, hops,
                                       path_err, path_gain, price, address)
        if self.shadow is not None and self.views.route is not None:
            route = self.views.route
            route.pending = self.shadow(
                archive.bank, route.index, rows, node, visited, hops, path_err,
                path_q, self.geometry, archive.probabilities[-1], sham=route.mode == "sham",
            )
        return vertical

    def _route(self, batch, archive, state, requests, q, prompt, telemetry, rounds,
               corrections, history, pricing):
        totals = telemetry.totals
        for name in ("shadow_proposals", "shadow_active_rows", "shadow_rows", "sham_degenerate"):
            totals.setdefault(name, requests.new_zeros(()))
        archive = _ChartRead(**vars(archive))
        enabled = self.training and self.shadow is not None and self.cfg.degree > 0 and self.cfg.max_hops > 0
        if enabled:
            index = self.shadow.index(archive.bank, archive.visible, archive.complete.size(1))
            self.views.route = _ShadowRoute(
                index, requests, torch.zeros_like(q), totals, self.shadow_mode, self.shadow_lambda,
            )
        try:
            with self.geometry.W_chart.register_forward_hook(archive.capture):
                logits, aux = super()._route(batch, archive, state, requests, q, prompt, telemetry,
                                             rounds, corrections, history, pricing)
        finally:
            if enabled:
                self.views.route = None

        if archive.probabilities:
            live = torch.cat(archive.probabilities)
            balance = chart_balance_loss(live, self.balance_coeff)
            if self.training and self.arm in ("mixed_B", "mixed_SB"):
                aux = aux + balance
            p = live.detach()
            telemetry.extra.update(
                kl_balance_loss=balance.detach(), max_chart_mass=p.mean(0).max(),
                chart_entropy=archive.query_entropy(p, requests),
            )
        return logits, aux


def build_shadow_arm(arm: str, cfg: Config, **kwargs) -> ShadowPortalExecutor:
    return ShadowPortalExecutor(cfg, arm, **kwargs)


def export_stripped_vertical(model: ShadowPortalExecutor) -> HegelKVExecutor:
    """Export into the original vertical executor with no training-only modules."""
    if model.arm == "mixed_H":
        raise ValueError("the physical bridge uses actual portals and cannot be stripped losslessly")
    ref = model.context.weight
    with torch.random.fork_rng(devices=[]):
        vertical = build_track3b_arm("t3b_mixed_curv", model.cfg).to(device=ref.device, dtype=ref.dtype)
    vertical.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("shadow.")})
    return vertical.requires_grad_(False).eval()
