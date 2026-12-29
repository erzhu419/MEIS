"""Poincaré scoring and lateral transitions between local orthonormal frames.

The ABI carries features in the origin's orthonormal frame. Ball coordinates
are internal to scoring, so the executor can reuse a transported query at
the next hop without applying a second input transformation.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hegelkv.interface import Config, Kind, Slate

ROLE = "geometry"


def _curvature(c: Tensor | float, x: Tensor) -> Tensor:
    return torch.as_tensor(c, dtype=torch.float32, device=x.device)


def _cap_norm(x: Tensor, limit: Tensor) -> Tensor:
    # Rescale before squaring so even very large finite inputs retain direction.
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1)
    unit = x / scale
    norm = unit.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    bound = limit / norm
    return torch.where(scale > bound, unit * bound, x)


def project_ball(x: Tensor, c: Tensor | float) -> Tensor:
    """Keep a small interior margin, including rounding of the final norm."""
    radius = (1 - 1e-4 - 2 * torch.finfo(torch.float32).eps) / _curvature(c, x).sqrt()
    return _cap_norm(x.float(), radius)


def _gap(x: Tensor, c: Tensor) -> Tensor:
    return 1 - c * x.square().sum(dim=-1, keepdim=True)


def conformal_factor(x: Tensor, c: Tensor | float) -> Tensor:
    """Scalar diagonal of F_x, with a trailing singleton for broadcasting."""
    return 2 / _gap(project_ball(x, c), _curvature(c, x))


def _mobius(x: Tensor, y: Tensor, c: Tensor) -> Tensor:
    # Regroup the rational expression to avoid cancellation when x ≈ -y.
    s = x + y
    r2 = c * s.square().sum(dim=-1, keepdim=True)
    gx = _gap(x, c)
    return (gx * s + r2 * x) / (gx * _gap(y, c) + r2)


def mobius_add(x: Tensor, y: Tensor, c: Tensor | float) -> Tensor:
    """Möbius sum of two points in the ball of curvature -c."""
    c = _curvature(c, x)
    return project_ball(_mobius(project_ball(x, c), project_ball(y, c), c), c)


def _sinh_half_distance(x: Tensor, y: Tensor, c: Tensor) -> Tensor:
    return c.sqrt() * (x - y).norm(dim=-1, keepdim=True) / (_gap(x, c) * _gap(y, c)).sqrt()


def poincare_distance(x: Tensor, y: Tensor, c: Tensor | float) -> Tensor:
    """Geodesic distance between two ball points."""
    c = _curvature(c, x)
    return _distance(project_ball(x, c), project_ball(y, c), c)


def _distance(x: Tensor, y: Tensor, c: Tensor) -> Tensor:
    s = _sinh_half_distance(x, y, c)
    return (2 / c.sqrt()) * torch.asinh(s.squeeze(-1))


def _score_distance2(
    q: Tensor, point: Tensor, standalone_peer: Tensor | bool, distance2: Callable[[Tensor], Tensor]
) -> Tensor:
    # For standalone peers x = b, so measuring from the transported point
    # cancels the donor. Keep that point for expansion. Non-edges already use q.
    if not isinstance(standalone_peer, Tensor):
        return distance2(q if standalone_peer else point)
    peer = standalone_peer.to(device=q.device, dtype=torch.bool)
    if peer.ndim == 3:
        peer = peer.squeeze(-1)
    # Select distances so affine gradients still accumulate directly at point.
    return torch.where(peer, distance2(q), distance2(point))


def log_frame(a: Tensor, x: Tensor, c: Tensor | float) -> Tensor:
    """F_a log_a(x) in the orthonormal frame at a."""
    c = _curvature(c, x)
    return _log_frame(project_ball(a, c), project_ball(x, c), c)


def _log_frame(a: Tensor, x: Tensor, c: Tensor) -> Tensor:
    u = _mobius(-a, x, c)
    # r = sqrt(c)||u|| = s / sqrt(1+s²). Using asinh(s) for atanh(r)
    # preserves long displacements even when r rounds to 1 in FP32.
    s = _sinh_half_distance(a, x, c)
    s2 = s.square()
    ratio = torch.asinh(s) * (1 + s2).sqrt() / s.clamp_min(1e-6)
    return 2 * torch.where(s < 1e-3, 1 + s2 / 3, ratio) * u


def _exp_offset(v: Tensor, c: Tensor) -> Tensor:
    # tanh(10) has already saturated in FP32.
    v = _cap_norm(v.float(), 20 / c.sqrt())
    r = c.sqrt() * v.norm(dim=-1, keepdim=True)
    ratio = torch.tanh(r / 2) / r.clamp_min(1e-6)
    return torch.where(r < 1e-3, 0.5 - r.square() / 24, ratio) * v


def exp_frame(b: Tensor, v: Tensor, c: Tensor | float) -> Tensor:
    """exp_b(F_b^{-1} v) for an orthonormal displacement v."""
    c = _curvature(c, v)
    return _exp_frame(project_ball(b, c), v, c)


def _exp_frame(b: Tensor, v: Tensor, c: Tensor) -> Tensor:
    return project_ball(_mobius(b, _exp_offset(v, c), c), c)


def _ridge_leverage(q: Tensor, a: Tensor) -> Tensor:
    """xᵀ(I + XᵀX)^{-1}x for the visible design row X=[1,a], x=[1,q]."""
    # Rank-one ridge fit. This residual form avoids subtracting large squares.
    alpha = (1 + (q * a).sum(-1)) / (2 + a.square().sum(-1))
    residual = q - alpha.unsqueeze(-1) * a
    return residual.square().sum(-1) + (1 - alpha).square() + alpha.square()


class _PairedGate(nn.Module):
    """Predict paired local-minus-bridge loss from public edge evidence."""

    def __init__(self) -> None:
        super().__init__()
        self.intercept = nn.Parameter(torch.tensor(1.0))
        self.raw_weights = nn.Parameter(torch.tensor([0.5, -2.0, -2.0]))
        self.raw_beta = nn.Parameter(torch.tensor(0.0))
        self.raw_mu = nn.Parameter(torch.tensor(-2.0))
        self.raw_temp = nn.Parameter(torch.tensor(0.0))

    def forward(
        self, slate: Slate, edge: Tensor, distance: Tensor, leverage: Tensor, toll: Tensor
    ) -> Tensor:
        params = slate.edge_params
        err = params.get("err")
        pairs = params.get("paired_deltas")
        n = 0 if pairs is None else pairs.size(-1)
        if err is None and not n:
            # No calibration support. Prefer the local route.
            return -edge.float()

        noise = torch.zeros_like(distance) if err is None else err.float()
        if noise.ndim == 3:
            noise = noise.squeeze(-1)
        noise = noise.masked_fill(~edge, 0)
        w_err, w_dist, w_lev = F.softplus(self.raw_weights.float()).unbind()
        advantage = (
            self.intercept.float() - (w_err + 1e-4) * noise
            - w_dist * distance - w_lev * leverage.log1p()
        )
        # Conservative prediction scale when independent validation pairs
        # are unavailable. Optional held-out loss differences have shape [A,C,K].
        se = (0.1 + noise) * (1 + leverage).sqrt()
        if n:
            pairs = pairs.float()
            # Shrink the empirical mean toward one predicted observation.
            advantage = (pairs.sum(-1) + advantage) / (n + 1)
            if n > 1:
                se = pairs.std(dim=-1) / math.sqrt(n)

        costs = slate.resource_cost.float().sum(-1)
        local = slate.valid & (slate.kinds == Kind.CHILD) & ~edge
        local_cost = costs.masked_fill(~local, 0).sum(-1, keepdim=True)
        local_cost = local_cost / local.sum(-1, keepdim=True).clamp_min(1)
        beta = F.softplus(self.raw_beta.float())
        mu = F.softplus(self.raw_mu.float())
        temp = F.softplus(self.raw_temp.float()) + 1e-4
        # Transport incurs the bridge toll even when both routes read the same resources.
        logits = (advantage - beta * se - mu * (costs - local_cost + toll)) / temp
        return torch.where(edge, logits, 0.0)


class PoincareWormholeBridge(nn.Module):
    def __init__(
        self,
        cfg: Config,
        *,
        euclidean_bridge: bool = False,
        scramble_tangent: bool = False,
        fixed_curvature: float | None = None,
        tau_cal: float = 0.25,
    ) -> None:
        super().__init__()
        self.euclidean_bridge = euclidean_bridge
        self.scramble_tangent = scramble_tangent
        self.tau_cal = tau_cal
        d = cfg.state_dim
        if fixed_curvature is None:
            # Keep sqrt(c) ||q|| near one for layer-normalized queries,
            # away from the saturated region of the exponential map.
            self.raw_c = nn.Parameter(torch.tensor(-math.log(d)))
            self.fixed_curvature = None
        else:
            if not math.isfinite(fixed_curvature) or fixed_curvature <= 0:
                raise ValueError("fixed_curvature must be finite and positive")
            self.register_buffer("fixed_curvature", torch.tensor(float(fixed_curvature)))

        rank = min(4, d)
        self.origin = nn.Parameter(torch.zeros(d))
        self.U_w = nn.Parameter(torch.randn(d, rank) * 0.05)
        self.V_w = nn.Parameter(torch.randn(d, rank) * 0.05)
        # Near the origin, -||q-x||² contributes 2 q·x. Start that
        # interaction at the same scale as scaled dot-product attention.
        self.raw_temp = nn.Parameter(torch.tensor(2 * math.sqrt(d)))
        self.raw_toll = nn.Parameter(torch.tensor(-2.0))
        self.gate = _PairedGate()

    @property
    def c(self) -> Tensor:
        if self.fixed_curvature is not None:
            return self.fixed_curvature.float()
        return F.softplus(self.raw_c.float()) + 1e-5

    def _transport(self, z: Tensor, slate: Slate) -> Tensor:
        params = slate.edge_params
        perm = params.get("perm")
        if perm is not None:
            # Rows are donor slots, columns recipient slots. Change basis once
            # before both the diagonal and low-rank terms in the donor frame.
            roles, d = perm.size(-1), z.size(-1)
            slots = F.pad(z, (0, -d % roles)).unflatten(-1, (roles, -1))
            z = (perm.float() @ slots).flatten(-2)[..., :d]
        scale = params.get("scale")
        if scale is not None and scale.ndim == 2:
            scale = scale.unsqueeze(-1)
        base = z if scale is None else z * scale.float().clamp(-2, 2)
        # ||P||₂ ≤ 2, ||UVᵀ||₂ ≤ ||U||_F ||V||_F ≤ 1. Never form a d×d map.
        u, v = self.U_w.float(), self.V_w.float()
        u = u / u.norm().clamp_min(1)
        v = v / v.norm().clamp_min(1)
        mapped = base + (z @ v) @ u.T
        if self.scramble_tangent:
            mapped = mapped.roll(1, dims=-1)
        shift = params.get("shift")
        return mapped if shift is None else mapped + shift.float()

    def score(self, q: Tensor, slate: Slate) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        # Explicitly exclude autocast for the low-rank matrix products too.
        with torch.autocast(device_type=q.device.type, enabled=False):
            params = slate.edge_params
            edge = slate.kinds == Kind.EDGE
            if "is_edge" in params:
                edge = edge | params["is_edge"].bool()
            edge = edge & slate.valid
            standalone_peer = params.get("standalone_peer", False)
            q, x = q.float().unsqueeze(1), slate.features.float()
            a = params.get("anchor_a", self.origin).float()
            b = params.get("anchor_b", x).float()

            if self.euclidean_bridge:
                z = q - a
                moved = b + self._transport(z, slate)
                transformed = torch.where(edge.unsqueeze(-1), moved, q)
                # Leave headroom for squaring and division by the minimum
                # temperature. Only the metrics need this FP32 overflow guard.
                limit = q.new_tensor(1e16)
                distance2 = _score_distance2(
                    q, transformed, standalone_peer, lambda p: _cap_norm(p - x, limit).square().sum(-1)
                )
                q, a, z = (_cap_norm(t, limit) for t in (q, a, z))
            else:
                c = self.c
                q, x, a, b = (project_ball(_exp_offset(t, c), c) for t in (q, x, a, b))
                z = _log_frame(a, q, c)
                moved = _exp_frame(b, self._transport(z, slate), c)
                point = torch.where(edge.unsqueeze(-1), moved, q)
                distance2 = _score_distance2(q, point, standalone_peer, lambda p: _distance(p, x, c).square())
                transformed = _log_frame(q.new_zeros(()), point, c)

            temp = F.softplus(self.raw_temp.float()) + 1e-4
            toll = params.get("toll", F.softplus(self.raw_toll.float())).float().clamp_min(0)
            guard = self.gate(slate, edge, z.norm(dim=-1), _ridge_leverage(q, a), toll)
            scores = -distance2 / temp - torch.where(edge, toll, 0.0)
            # Supervise valid edges before the executor thresholds the guard.
            aux = scores.new_zeros(())
            err = params.get("err")
            if err is not None:
                target = (err.detach().float().reshape_as(guard) <= self.tau_cal).float()
                loss = F.binary_cross_entropy_with_logits(guard, target, weight=edge, reduction="sum")
                aux = 0.01 * loss / edge.sum().clamp_min(1)
            return scores, transformed, guard, aux


def build(cfg: Config, **kwargs) -> nn.Module:
    return PoincareWormholeBridge(cfg, **kwargs)
