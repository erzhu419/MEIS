"""M4 geometry with a Poincaré hierarchy and four radial timescales."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..interface import Config, Slate

ROLE = "geometry"


def project_ball(x: Tensor, c: Tensor | float) -> Tensor:
    """Project along each ray, leaving room for FP32 rounding at the boundary."""
    x = x.float()
    c = torch.as_tensor(c, dtype=torch.float32, device=x.device)
    limit = (1.0 - 1e-4 - 4 * torch.finfo(torch.float32).eps) / c.sqrt()
    return x / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) / limit).clamp_min(1.0)


def expmap0(v: Tensor, c: Tensor | float) -> Tensor:
    """Map v = r*u with geodesic radius r from the origin."""
    v = v.float()
    c = torch.as_tensor(c, dtype=torch.float32, device=v.device)
    z = 0.5 * c.sqrt() * torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    # tanh(z)/z has limit one. Keep both branches finite for autograd.
    scale = torch.where(z < 1e-3, 1.0 - z.square() / 3.0, z.tanh() / z.clamp_min(1e-3))
    return project_ball(0.5 * v * scale, c)


def poincare_distance(x: Tensor, y: Tensor, c: Tensor | float) -> Tensor:
    """Geodesic distance between broadcastable interior points."""
    x, y = x.float(), y.float()
    c = torch.as_tensor(c, dtype=torch.float32, device=x.device)
    root = c.sqrt()
    dx = (1.0 - c * x.square().sum(-1)).clamp_min(1e-7)
    dy = (1.0 - c * y.square().sum(-1)).clamp_min(1e-7)
    # vector_norm has a finite subgradient at coincident points.
    chord = torch.linalg.vector_norm(x - y, dim=-1)
    return (2.0 / root) * torch.asinh(root * chord / (dx * dy).sqrt())


class PoincareHierarchy(nn.Module):
    """Score every candidate in one chart and mix query channels at its depth."""

    def __init__(
        self,
        cfg: Config,
        *,
        fixed_curvature: float | None = None,
        euclidean_limit: bool = False,
    ) -> None:
        super().__init__()
        self.euclidean_limit = euclidean_limit
        unit = math.log(math.expm1(1.0))
        if fixed_curvature is None:
            self.raw_c = nn.Parameter(torch.tensor(unit))
        else:
            if not math.isfinite(fixed_curvature) or fixed_curvature <= 0:
                raise ValueError("fixed_curvature must be finite and positive")
            self.raw_c = None
            self.register_buffer("fixed_curvature", torch.tensor(float(fixed_curvature)))
        self.raw_temp = nn.Parameter(torch.tensor(unit))
        self.content_scale = nn.Parameter(torch.zeros(()))
        d, channels = cfg.state_dim, 4
        self.query_radius = nn.Linear(d, 1)
        self.feature_radius = nn.Linear(d, 1)
        self.query_channels = nn.Linear(d, channels * d, bias=False)
        # Initially tau = [1, 2, 4, 8].
        self.log_base = nn.Parameter(torch.tensor(-math.log(2.0)))
        self.raw_steps = nn.Parameter(torch.zeros(channels))
        self.centers = nn.Parameter(torch.linspace(0.25, 1.75, channels))
        self.raw_widths = nn.Parameter(torch.zeros(channels))

    @property
    def curvature(self) -> Tensor:
        if self.raw_c is None:
            return self.fixed_curvature.float()
        return F.softplus(self.raw_c.float()).clamp(1e-3, 10.0)

    @property
    def temperature(self) -> Tensor:
        return F.softplus(self.raw_temp.float()).clamp_min(1e-3)

    def log_timescales(self) -> Tensor:
        # Keep adjacent log times distinct in FP32 even for tiny softplus steps.
        increments = F.softplus(self.raw_steps.float()).clamp_min(1e-5)
        return self.log_base.float() + increments.cumsum(0)

    @staticmethod
    def _tangent(x: Tensor, head: nn.Linear) -> Tensor:
        # Slate has no explicit levels. Use 2||x||/(1+||x||) as depth with
        # a learned residual of magnitude < 1. This also maps zero to zero.
        direction = x / (1.0 + torch.linalg.vector_norm(x, dim=-1, keepdim=True))
        residual = F.linear(direction, head.weight.float(), head.bias.float()).tanh()
        return direction * (2.0 + residual)

    def _mix(self, query: Tensor, radii: Tensor) -> Tensor:
        widths = F.softplus(self.raw_widths.float()).clamp_min(1e-3)
        offsets = (radii.unsqueeze(-1) - self.centers.float()) / widths
        weights = torch.softmax(-offsets.square(), dim=-1)
        # The stateless geometry hook uses the response to one admitted event.
        # The response saturates at one well before the inverse time overflows.
        rate = torch.exp(-self.log_timescales().clamp_min(-20.0))
        response = -torch.expm1(-rate)
        channels = F.linear(query, self.query_channels.weight.float())
        channels = channels.unflatten(-1, (response.numel(), query.size(-1)))
        return torch.bmm(weights, channels * response[:, None])

    def score(self, q: Tensor, slate: Slate) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        with torch.autocast(device_type=q.device.type, enabled=False):
            q = q.float()
            c, temp = self.curvature, self.temperature
            vq = self._tangent(q, self.query_radius)
            vf = self._tangent(slate.features.float(), self.feature_radius)
            x = expmap0(vq, c).unsqueeze(1)
            y = expmap0(vf, c)
            if self.euclidean_limit:
                # The conformal factor tends to 2 in these coordinates.
                dist_sq = 4.0 * (x - y).square().sum(-1)
            else:
                dist_sq = poincare_distance(x, y, c).square()
            content = (vq.unsqueeze(1) * vf).sum(-1)
            scores = -dist_sq / temp + self.content_scale.float() * content

            rq = torch.linalg.vector_norm(vq, dim=-1)
            rf = torch.linalg.vector_norm(vf, dim=-1)
            tq = q.unsqueeze(1) + self._mix(vq, rf)
            # Anchor all three scales near one, excluding padded candidates.
            q_penalty = (rq - 1.0).square().sum() / max(rq.numel(), 1)
            f_penalty = ((rf - 1.0).square() * slate.valid).sum() / slate.valid.sum().clamp_min(1)
            aux = 1e-3 * (c.log().square() + temp.log().square() + q_penalty + f_penalty)
            return scores, tq, torch.zeros_like(scores), aux


def build(cfg: Config, **kwargs) -> nn.Module:
    return PoincareHierarchy(cfg, **kwargs)
