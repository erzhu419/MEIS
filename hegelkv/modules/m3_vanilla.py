"""M3 vanilla trigger with bounded scalar surprise and radial write gates."""
from __future__ import annotations

from typing import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hegelkv.interface import Config

ROLE = "trigger"


def _bounded_surprise(value: Tensor, prediction: Tensor) -> Tensor:
    """Symmetric residual per row, with a common scale to avoid norm overflow."""
    eps = 1e-6
    dtype = torch.promote_types(value.dtype, torch.float32)
    v, pred = value.to(dtype), prediction.to(dtype)
    # The scale cancels from the ratio, including the epsilon term.
    scale = torch.maximum(v.abs(), pred.abs()).amax(dim=-1, keepdim=True).clamp_min(1).detach()
    v, pred = v / scale, pred / scale
    residual = torch.linalg.vector_norm(v - pred, dim=-1, keepdim=True)
    size = torch.linalg.vector_norm(v, dim=-1, keepdim=True) + torch.linalg.vector_norm(
        pred, dim=-1, keepdim=True
    )
    return (2 * residual / (size + eps / scale)).clamp(0, 2).to(value.dtype)


class ScalarSurprisePen(nn.Module):
    """Use eligibility and surprise to select shells, then scale each write independently."""

    def __init__(self, cfg: Config, *, hard_eval_threshold: float = 0.0) -> None:
        super().__init__()
        self.state_dim = cfg.state_dim
        self.hard_eval_threshold = hard_eval_threshold
        self.elig_net = nn.Linear(cfg.state_dim + 2, 1)
        self.theta_0 = nn.Parameter(torch.tensor(0.5))
        self.c = nn.Parameter(torch.tensor(0.0))
        self.beta = nn.Parameter(torch.tensor(4.0))
        self.log_eta_s = nn.Parameter(torch.zeros(cfg.shells))
        # Geometric timescales from tau_1 to e * tau_1.
        self.register_buffer("log_tau_ratio", torch.linspace(0, 1, cfg.shells))

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> dict[str, Tensor]:
        return {
            "trigger.last_pred": torch.zeros(batch_size, self.state_dim, device=device, dtype=dtype),
            "trigger.has_pred": torch.zeros(batch_size, device=device, dtype=torch.bool),
            "trigger.seen_count": torch.zeros(batch_size, device=device, dtype=dtype),
        }

    def thresholds(self) -> Tensor:
        return self.theta_0 + F.softplus(self.c) * self.log_tau_ratio

    def trigger(
        self,
        event_k: Tensor,
        event_v: Tensor,
        event_ctx: Tensor,
        state: Mapping[str, Tensor],
        probes: Tensor,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor], Tensor]:
        slow = state.get("memory.slow")
        if slow is None:
            # The cached prediction is key-independent. Keep its zero key derivative explicit.
            prediction = state["trigger.last_pred"] + 0.0 * event_k
        else:
            prediction = torch.bmm(slow, event_k.unsqueeze(-1)).squeeze(-1)

        surprise = _bounded_surprise(event_v, prediction)
        missing = (~state["trigger.has_pred"]).to(event_ctx.dtype).unsqueeze(-1)
        features = torch.cat((event_ctx, surprise, missing), dim=-1)
        raw_elig_logits = self.elig_net(features).squeeze(-1)
        eligibility = raw_elig_logits.sigmoid()
        if not self.training and self.hard_eval_threshold > 0:
            eligibility = eligibility.masked_fill(eligibility < self.hard_eval_threshold, 0.0)

        theta = self.thresholds()
        penetration = eligibility.unsqueeze(-1) * torch.sigmoid(self.beta.abs() * (surprise - theta))
        eta_s = self.log_eta_s.sigmoid()
        gate = (penetration * eta_s).clamp(0, 1)

        # Encourage sparse decisions and a small margin even when adjacent thresholds converge.
        sparsity = penetration.sum() / max(penetration.numel(), 1)
        aux_loss = 1e-4 * (sparsity + F.relu(0.05 - theta.diff()).sum())
        new_state = {
            "trigger.last_pred": event_v.detach().clone(),
            "trigger.has_pred": torch.ones_like(state["trigger.has_pred"]),
            "trigger.seen_count": state["trigger.seen_count"] + 1,
        }
        return gate, raw_elig_logits, new_state, aux_loss


def build(cfg: Config, **kwargs) -> nn.Module:
    return ScalarSurprisePen(cfg, **kwargs)
