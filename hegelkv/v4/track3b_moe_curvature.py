"""Track 3B geometry and public, preference-conditioned view routing."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .. import bench_suite as syntax
from ..executor import HegelKVExecutor, _Archive, _Prefill, _nbytes
from ..interface import Config, DependencyStamp, EdgeBank, Kind, NodeBank, PublicBatch, Slate, Snapshot, Telemetry
from ..modules.m4_vanilla import PoincareHierarchy
from ..modules.m5_hegel import TypedViewContractRouter, _Proposals, _group_sum
from ..quotient.m4_quotient import QuotientDirectory

GEOMETRY_ARMS = ("t3b_mixed_curv", "t3b_mixed_curv_portal")
MOE_ARMS = ("t3b_moe_only", "t3b_moe_learned_bloom", "t3b_moe_decoupled_full")


def _coordinates(x: Tensor, c: Tensor | float) -> tuple[Tensor, Tensor]:
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    return x.to(dtype), torch.as_tensor(c, dtype=dtype, device=x.device)


def project_ball_smooth(x: Tensor, c: Tensor | float) -> Tensor:
    """Project along rays, with identity at nonpositive curvature."""
    x, c = _coordinates(x, c)
    limit = (1 - 1e-4 - 4 * torch.finfo(x.dtype).eps) / c.clamp_min(1e-12).sqrt()
    scale = (torch.linalg.vector_norm(x, dim=-1) / limit).clamp_min(1)
    return torch.where((c > 0).unsqueeze(-1), x / scale.unsqueeze(-1), x)


def expmap0_smooth(v: Tensor, c: Tensor | float) -> Tensor:
    """Use the squared argument directly so its derivative survives at c=0."""
    v, c = _coordinates(v, c)
    s2 = c.clamp_min(0) * v.square().sum(-1) / 4
    # FP32 cancellation in the derivative of tanh(s)/s is severe near the switch.
    s = s2.clamp_min(1e-6).double().sqrt()
    t = s2.clamp_max(1e-6)
    scale = torch.where(s2 < 1e-6, 1 - t / 3 + 2 * t.square() / 15, (s.tanh() / s).to(v.dtype))
    return project_ball_smooth(0.5 * v * scale.unsqueeze(-1), c)


def poincare_distance_smooth(x: Tensor, y: Tensor, c: Tensor | float) -> Tensor:
    """Evaluate 2 r asinh(u)/u, including the Euclidean limit 2 ||x-y||."""
    x, c = _coordinates(x, c)
    y, c = y.to(x.dtype), c.clamp_min(0)
    dx = (1 - c * x.square().sum(-1)).clamp_min(1e-7)
    dy = (1 - c * y.square().sum(-1)).clamp_min(1e-7)
    r = torch.linalg.vector_norm(x - y, dim=-1) / (dx * dy).sqrt()
    u2 = c * r.square()
    u = u2.clamp_min(1e-6).double().sqrt()
    t = u2.clamp_max(1e-6)
    scale = torch.where(u2 < 1e-6, 1 - t / 6 + 3 * t.square() / 40, (u.asinh() / u).to(x.dtype))
    return 2 * r * scale


class _PhysicalPortals(QuotientDirectory):
    """Allow an actual edge traversal only. A peer cannot win a vertical score."""

    def propose(self, bank: NodeBank, edges: EdgeBank | None, frontier: Tensor, q: Tensor) -> Slate:
        slate = super().propose(bank, edges, frontier, q)
        params = dict(slate.edge_params)
        params["quotient_peer_valid"] = torch.zeros_like(params["quotient_peer_valid"])
        self.rates.candidates += int(slate.valid.sum())
        return replace(slate, edge_params=params)


class MixedCurvaturePoincareGeometry(PoincareHierarchy):
    """Chart-specific radii, temperatures and content terms share four radial channels."""

    def __init__(self, cfg: Config, n_charts: int = 4, *, use_portal: bool = False) -> None:
        super().__init__(cfg)
        if n_charts < 1:
            raise ValueError("n_charts must be positive")
        self.n_charts = n_charts
        self.use_portal = use_portal
        initial = torch.tensor([1e-4, 0.1, 1.0, 3.0])
        if n_charts != 4:
            initial = torch.logspace(-4, math.log10(3), n_charts)
        self.raw_c = nn.Parameter(initial.expm1().log())
        self.raw_temp = nn.Parameter(self.raw_temp.detach().repeat(n_charts))
        self.content_scale = nn.Parameter(torch.zeros(n_charts))
        # Replicate the vanilla radius head at initialization. Each row can specialize.
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            for name in ("query_radius", "feature_radius"):
                base = getattr(self, name)
                head = nn.Linear(cfg.state_dim, n_charts)
                head.weight.copy_(base.weight)
                head.bias.copy_(base.bias)
                setattr(self, name, head)
            self.W_chart = nn.Linear(cfg.state_dim, n_charts)
        self.register_buffer("last_chart_weights", torch.empty(0, n_charts), persistent=False)
        self.register_buffer("_chart_mass", torch.zeros(n_charts), persistent=False)

    @property
    def curvature(self) -> Tensor:
        return F.softplus(self.raw_c.float()).clamp(0, 10)

    def curvatures_list(self) -> list[float]:
        return self.curvature.detach().tolist()

    def reset_chart_stats(self) -> None:
        self._chart_mass.zero_()

    def chart_weights_mean(self) -> list[float]:
        return (self._chart_mass / self._chart_mass.sum().clamp_min(1)).tolist()

    @staticmethod
    def _chart_tangent(x: Tensor, head: nn.Linear) -> Tensor:
        direction = x / (1 + torch.linalg.vector_norm(x, dim=-1, keepdim=True))
        return direction.unsqueeze(-2) * (2 + head(direction).tanh()).unsqueeze(-1)

    def score(self, q: Tensor, slate: Slate) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        with torch.autocast(device_type=q.device.type, enabled=False):
            q = q.float()
            weights = self.W_chart(q).softmax(-1)
            self.last_chart_weights = weights.detach()
            self._chart_mass.add_(self.last_chart_weights.sum(0))
            c, temp = self.curvature, self.temperature
            vq = self._chart_tangent(q, self.query_radius)
            vf = self._chart_tangent(slate.features.float(), self.feature_radius)
            x, y = expmap0_smooth(vq, c), expmap0_smooth(vf, c)
            distance = poincare_distance_smooth(x[:, None], y, c)
            content = (vq[:, None] * vf).sum(-1)
            scores = ((self.content_scale * content - distance.square() / temp) * weights[:, None]).sum(-1)

            rq, rf = vq.norm(dim=-1), vf.norm(dim=-1)
            mixed = self._mix(vq.flatten(0, 1), rf.transpose(1, 2).flatten(0, 1))
            mixed = mixed.unflatten(0, (len(q), self.n_charts))
            tq = q[:, None] + (weights[:, :, None, None] * mixed).sum(1)
            q_penalty = (rq - 1).square().sum() / max(1, rq.numel())
            f_penalty = ((rf - 1).square().mean(-1) * slate.valid).sum() / slate.valid.sum().clamp_min(1)
            # No log(c) prior pulling the nearly flat chart away from zero.
            aux = 1e-3 * (temp.log().square().mean() + q_penalty + f_penalty)
            guard = torch.zeros_like(scores)
            if self.use_portal and "glued_slot_weight" in slate.edge_params:
                edge = slate.kinds == Kind.EDGE
                toll = slate.edge_params["glued_slot_weight"].masked_fill(~edge, 1)
                scores = scores + toll.clamp_min(1e-12).log()
                guard = guard.masked_fill(edge, 12)
            return scores, tq, guard, aux


class MultiCenterMoEViewRouter(TypedViewContractRouter):
    """Mix low-rank local adapters and jointly buy up to two distinct physical items."""

    def __init__(
        self, cfg: Config, n_centers: int = 4, *, decouple_budget: bool = True,
        tau_g: float = 1.0, lambda_div: float = 1e-3,
    ) -> None:
        if n_centers < 1 or tau_g <= 0 or lambda_div < 0:
            raise ValueError("invalid center count, temperature or diversity weight")
        # Disable the inherited hard-coded DETAIL rule in both paired arms.
        super().__init__(cfg, no_typing=True)
        del self.W_cond, self.W_adapt
        self.eligible[0, Kind.STOP] = False
        if cfg.n_goals >= 3:
            self.eligible[2, Kind.STOP] = False
        self.n_centers = n_centers
        self.decouple_budget = decouple_budget
        self.tau_g, self.lambda_div = tau_g, lambda_div
        d, rank = cfg.state_dim, min(cfg.state_dim, 8)
        self.goal_emb = nn.Embedding(cfg.n_goals, rank)
        self.W_g = nn.Linear(3 + rank + d, n_centers)
        self.center_cond_U = nn.Parameter(torch.randn(n_centers, d, rank) * (0.25 / math.sqrt(rank)))
        self.center_cond_V = nn.Parameter(torch.randn(n_centers, rank, d) / math.sqrt(d))
        self.center_readout_U = nn.Parameter(torch.randn(n_centers, d, rank) * (0.25 / math.sqrt(rank)))
        self.center_readout_V = nn.Parameter(torch.randn(n_centers, rank, d) / math.sqrt(d))
        self.center_kind_bias = nn.Parameter(torch.randn(n_centers, len(Kind)) * 0.05)
        self.center_benefit_weight = nn.Parameter(torch.randn(n_centers, d) * 0.02)
        self.register_buffer("_center_mass", torch.zeros(n_centers), persistent=False)
        self._required_detail: Tensor | None = None

    def _gate(self, q: Tensor, goals: Tensor, preferences: Tensor) -> Tensor:
        inputs = torch.cat((preferences, self.goal_emb(goals), q), -1)
        return (self.W_g(inputs).float() / self.tau_g).softmax(-1)

    @staticmethod
    def _adapter(x: Tensor, pi: Tensor, u: Tensor, v: Tensor) -> Tensor:
        hidden = torch.einsum("bd,krd->bkr", x, v)
        return torch.einsum("bkr,kdr->bd", hidden * pi[..., None], u)

    def condition(self, q: Tensor, goals: Tensor, preferences: Tensor) -> Tensor:
        pi = self._gate(q, goals, preferences)
        # The payoff head also projects padded proposals. Count real requests only.
        if self._required_detail is None:
            self._center_mass.add_(pi.detach().sum(0))
        base = 2 * q if self.cfg.top_pages > 1 else q
        return base + self._adapter(q, pi, self.center_cond_U, self.center_cond_V)

    def adapt(self, features: Tensor, goals: Tensor, preferences: Tensor) -> Tensor:
        pi = self._gate(features, goals, preferences)
        return features + self._adapter(features, pi, self.center_readout_U, self.center_readout_V)

    def _center_gram(self) -> Tensor:
        with torch.autocast(device_type=self.center_cond_U.device.type, enabled=False):
            params = (self.center_cond_U, self.center_cond_V, self.center_readout_U,
                      self.center_readout_V, self.center_kind_bias, self.center_benefit_weight)
            centers = F.normalize(torch.cat([x.float().flatten(1) for x in params], 1))
            return centers @ centers.T

    def diversity_loss(self) -> Tensor:
        gram = self._center_gram()
        return (gram - torch.eye(self.n_centers, device=gram.device)).square().sum()

    @torch.no_grad()
    def pairwise_center_cos(self) -> float:
        gram = self._center_gram().abs().fill_diagonal_(0)
        return float(gram.sum() / max(1, self.n_centers * (self.n_centers - 1)))

    def reset_center_stats(self) -> None:
        self._center_mass.zero_()

    def center_utilization(self) -> dict[str, float | list[float]]:
        usage = self._center_mass / self._center_mass.sum().clamp_min(1)
        entropy = float(-(usage * usage.clamp_min(1e-12).log()).sum())
        return dict(usage=usage.tolist(), entropy=entropy, effective_centers=math.exp(entropy))

    def _attachments(self, offers: _Proposals, group: Tensor, count: int) -> tuple[Tensor, Tensor]:
        take, feasible = super()._attachments(offers, group, count)
        if self.decouple_budget and self._required_detail is not None:
            # A set must actually attach the first DETAIL bid, even when shared.
            attached = take[..., 0] & self._required_detail[:, None]
            detail = _group_sum(attached.long(), group, count) > 0
            feasible &= detail | ~detail.any(1, keepdim=True)
        return take, feasible

    def _select_sets(
        self, offers: _Proposals, goals: Tensor, preferences: Tensor, group: Tensor,
        sizes: Tensor, cap: Tensor,
    ) -> tuple[Tensor, Tensor]:
        # Scope the extra constraint to this invocation of the v3 set planner.
        self._required_detail = (goals == 0) & (preferences[:, 0] > 0)
        try:
            return super()._select_sets(offers, goals, preferences, group, sizes, cap)
        finally:
            self._required_detail = None

    def _reserve_detail(
        self, slate: Slate, valid: Tensor, detail: Tensor, groups: Tensor, remaining: Tensor,
    ) -> tuple[Slate, Tensor]:
        # Reserve from the tightest copy of the group cap, even on a prior STOP round.
        labels, group = groups.unique(return_inverse=True)
        cap = remaining.new_zeros(len(labels), remaining.size(1))
        cap.scatter_reduce_(0, group[:, None].expand_as(remaining), remaining, "amin", include_self=False)
        remaining = cap[group]
        price = torch.ones_like(remaining)
        cost = slate.resource_cost
        if price.size(1) == 2:
            native = remaining[:, 0] != remaining[:, 1]
            price[:, 1].masked_fill_(native, self.cfg.page)
            # Normalize broadcast unit offers before reducing a native token ceiling.
            cost = torch.where((cost == 1).all(-1, keepdim=True), price[:, None], cost)
        nav = (slate.kinds == Kind.CHILD) | (slate.kinds == Kind.EDGE)
        leaf = valid & (slate.kinds == Kind.LEAF) & (slate.ids >= 0)
        leaf &= ((cost >= 0) & (cost <= remaining[:, None])).all(-1)
        ready = detail & leaf.any(1)
        pending = detail & ~ready & (valid & nav).any(1)
        # The inherited planner takes a group minimum again, propagating the hold.
        remaining = (remaining - pending[:, None] * price).clamp_min(0)
        # Let the leading leaf reach the shortlist even at beam one.
        return replace(slate, resource_cost=cost, valid=slate.valid & ~(ready[:, None] & nav)), remaining

    def allocate(
        self, slate: Slate, scores: Tensor, goals: Tensor, preferences: Tensor,
        groups: Tensor, remaining: Tensor,
    ) -> tuple[Tensor, Tensor, DependencyStamp, Tensor]:
        # Pool public keys under the current query scores without caching query rows.
        valid = slate.valid & torch.isfinite(scores) & torch.isfinite(slate.features).all(-1)
        keys = slate.features.masked_fill(~valid[..., None], 0)
        weights = scores.masked_fill(~valid, torch.finfo(scores.dtype).min).softmax(-1)
        pi = self._gate((weights[..., None] * keys).sum(1), goals, preferences)
        kind = (pi @ self.center_kind_bias).gather(1, slate.kinds.clamp(0, len(Kind) - 1))
        benefit = (keys * (pi @ self.center_benefit_weight)[:, None]).sum(-1)
        logits = scores + kind + benefit / math.sqrt(self.cfg.state_dim)
        if self.decouple_budget:
            detail = (goals == 0) & (preferences[:, 0] > 0)
            slate, remaining = self._reserve_detail(slate, valid, detail, groups, remaining)
        idx, mask, stamps, aux = super().allocate(slate, logits, goals, preferences, groups, remaining)
        if self.training and len(pi):
            balance = (pi.mean(0) - 1 / self.n_centers).square().sum()
            aux = aux + self.lambda_div * (self.diversity_loss() + balance)
        return idx, mask, stamps, aux


class NeuralBloomSketch(nn.Module):
    """Learn a soft public code per token and take its bitwise maximum over each page."""

    def __init__(self, cfg: Config, B_bits: int = 128) -> None:
        super().__init__()
        if B_bits < 1:
            raise ValueError("B_bits must be positive")
        self.page, self.fanout, self.B_bits = cfg.page, cfg.fanout, B_bits
        d = cfg.state_dim
        self.emb_public = nn.Embedding(syntax.NIBBLE, d, padding_idx=0)
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d), nn.Linear(d, B_bits))
        # Sparse initial codes keep the page unions from saturating.
        nn.init.normal_(self.mlp[-1].weight, std=3 / math.sqrt(d))
        nn.init.constant_(self.mlp[-1].bias, -6)
        self.register_buffer("_bit_mass", torch.zeros(()), persistent=False)
        self.register_buffer("_pages", torch.zeros((), dtype=torch.long), persistent=False)

    def _pool(self, tokens: Tensor) -> Tensor:
        redacted = tokens.masked_fill((tokens >= syntax.NIBBLE) | (tokens < 0), 0)
        # Project the small public vocabulary once. Padding contributes no bits.
        codes = self.mlp(self.emb_public.weight).float().sigmoid()
        return F.embedding_bag(redacted, codes, mode="max", padding_idx=0)

    def forward(self, tokens: Tensor) -> Tensor:
        pages = tokens.size(1) // self.page
        flat = tokens[:, :pages * self.page].reshape(-1, self.page)
        return self._pool(flat).view(len(tokens), pages, self.B_bits)

    def directory(self, tokens: Tensor, complete: Tensor, visible: Tensor) -> Tensor:
        """Merge the cut-specific complete leaves in balanced directory order."""
        pages = self(tokens)
        row = torch.arange(len(tokens), device=tokens.device).repeat_interleave(len(complete) // len(tokens))
        level = pages[row].masked_fill(~complete[..., None], 0)
        self._bit_mass.add_(level.detach().sum())
        self._pages.add_(complete.sum())
        levels = [level]
        while level.size(1) > 1:
            padded = F.pad(level, (0, 0, 0, -level.size(1) % self.fanout))
            level = padded.unflatten(1, (-1, self.fanout)).amax(2)
            levels.append(level)
        return torch.cat(levels, 1).masked_fill(~visible[..., None], 0)

    def query_bits(self, batch: PublicBatch, sequence: Tensor) -> Tensor:
        # The two R5 address tokens precede QUERY_CLOSE at the exclusive cut.
        assert batch.tokens is not None
        pos = batch.cut.flatten()[:, None] + sequence.new_tensor([-3, -2])
        valid = (pos >= batch.archive_end[sequence, None]) & (pos < batch.tokens.size(1))
        key = batch.tokens[sequence[:, None], pos.clamp(0, batch.tokens.size(1) - 1)]
        return self._pool(key.masked_fill(~valid, 0))

    def reset_bit_stats(self) -> None:
        self._bit_mass.zero_()
        self._pages.zero_()

    def effective_bits(self) -> float:
        """Mean summed soft bit probabilities per complete physical page."""
        return float(self._bit_mass / self._pages.clamp_min(1))


@dataclass(kw_only=True)
class _BloomRead(_Archive):
    node_bits: Tensor
    query_bits: Tensor
    read_bytes: Tensor


class NeuralBloomExecutor(HegelKVExecutor):
    """Use soft containment in the bounded candidate slate instead of the v3 hash."""

    def __init__(self, cfg: Config, *, views: MultiCenterMoEViewRouter | None = None, B_bits: int = 128) -> None:
        if views is None:
            views = MultiCenterMoEViewRouter(cfg)
        super().__init__(cfg, views=views, use_address_sketch=False)
        self.bloom = NeuralBloomSketch(cfg, B_bits)

    def _prefill(self, batch: PublicBatch) -> _Prefill:
        host = super()._prefill(batch)
        archive = host.archive
        if archive.tokens is not None and archive.tokens.size(1):
            # archive.tokens is the physical prefix of batch.tokens, before redaction.
            bits = self.bloom.directory(archive.tokens, archive.complete, archive.visible)
            archive.address_sketch = bits
            tel = host.telemetry
            size = _nbytes(bits)
            host.telemetry = replace(
                tel, totals={**tel.totals, "build_bytes": tel.totals["build_bytes"] + size},
                peaks={**tel.peaks, "persistent_bytes": tel.peaks["persistent_bytes"] + size},
            )
        return host

    def _route(
        self, batch: PublicBatch, archive: _Archive, state: Snapshot, requests: Tensor,
        q: Tensor, prompt: Tensor | None, telemetry: Telemetry, rounds: list[tuple] | None,
        corrections: list[tuple], history: list[tuple[Tensor, DependencyStamp]] | None,
        pricing: tuple[Tensor, ...],
    ) -> tuple[Tensor, Tensor]:
        # Keep the host's question separate from the archive during KV interchange.
        # Hide the sketch from the frozen two-bit lookup for this read only.
        if archive.address_sketch is not None:
            archive = _BloomRead(
                **vars(replace(archive, address_sketch=None)), node_bits=archive.address_sketch,
                query_bits=self.bloom.query_bits(batch, pricing[0]), read_bytes=telemetry.totals["read_bytes"],
            )
        return super()._route(batch, archive, state, requests, q, prompt, telemetry,
                              rounds, corrections, history, pricing)

    def _candidates(self, archive: _Archive, *args: Tensor | None, **kwargs: Tensor | None) -> tuple:
        result = super()._candidates(archive, *args, **kwargs)
        if not isinstance(archive, _BloomRead):
            return result
        active, slate, scores, _, _, targets = result[:6]
        bits = archive.node_bits[active[:, None], targets]
        archive.read_bytes.add_(_nbytes(bits))
        query = archive.query_bits[active, None]
        overlap = torch.minimum(bits, query).sum(-1) / query.sum(-1).clamp_min(1e-7)
        vertical = (slate.kinds == Kind.CHILD) | (slate.kinds == Kind.LEAF)
        bonus = (8 * overlap.square()).masked_fill(~(vertical & slate.valid), 0)
        return active, slate, scores + bonus, *result[3:]


def build_track3b_arm(arm: str, cfg: Config, *, lambda_div: float = 1e-3) -> HegelKVExecutor:
    """Keep V_AK and the MoE ablations aligned under identical seeds."""
    if arm in GEOMETRY_ARMS:
        portal = arm == "t3b_mixed_curv_portal"
        geometry = MixedCurvaturePoincareGeometry(cfg, use_portal=portal)
        model = HegelKVExecutor(cfg, geometry=geometry)
        with torch.no_grad():
            model.address.weight.copy_(model.context.weight)
            nn.init.eye_(model.topology.key.weight)
        if portal:
            with torch.random.fork_rng(devices=[]):
                topology = _PhysicalPortals(cfg, "portal", allow_stop=True)
            topology.key, topology.stop = model.topology.key, model.topology.stop
            model.topology = topology
        return model
    if arm in MOE_ARMS:
        views = MultiCenterMoEViewRouter(
            cfg, decouple_budget=arm == "t3b_moe_decoupled_full", lambda_div=lambda_div,
        )
        if arm == "t3b_moe_only":
            return HegelKVExecutor(cfg, views=views, use_address_sketch=False)
        return NeuralBloomExecutor(cfg, views=views)
    raise ValueError(f"unknown Track 3B arm {arm!r}")
