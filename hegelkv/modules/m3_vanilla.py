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
    scale = torch.maximum(v.detach().abs(), pred.detach().abs()).amax(-1, keepdim=True).clamp_min_(1)
    v, pred = v / scale, pred / scale
    residual = torch.linalg.vector_norm(v - pred, dim=-1, keepdim=True)
    size = torch.linalg.vector_norm(v, dim=-1, keepdim=True) + torch.linalg.vector_norm(
        pred, dim=-1, keepdim=True
    )
    return (2 * residual / (size + eps / scale)).clamp(0, 2).to(value.dtype)


@torch.jit.script
def _features(value: Tensor, prediction: Tensor, ctx: Tensor, seen: Tensor) -> tuple[Tensor, Tensor]:
    surprise = _bounded_surprise(value, prediction)
    missing = (~seen).to(ctx.dtype).unsqueeze(-1)
    return torch.cat((ctx, surprise, missing), dim=-1), surprise


def _thresholds(theta_0: Tensor, c: Tensor, log_tau_ratio: Tensor) -> Tensor:
    return theta_0 + F.softplus(c) * log_tau_ratio


@torch.jit.script
def _admit(
    logits: Tensor, surprise: Tensor, threshold: float, theta_0: Tensor,
    c: Tensor, log_tau_ratio: Tensor, beta: Tensor, log_eta_s: Tensor,
    value: Tensor, seen: Tensor, count: Tensor,
) -> tuple[Tensor, Tensor, dict[str, Tensor], Tensor]:
    eligibility = logits.sigmoid()
    if threshold > 0.0:
        eligibility = eligibility.masked_fill(eligibility < threshold, 0.0)
    theta = _thresholds(theta_0, c, log_tau_ratio)
    penetration = eligibility.unsqueeze(-1) * torch.sigmoid(beta.abs() * (surprise - theta))
    gate = penetration * log_eta_s.sigmoid()

    # Encourage sparse decisions and a small margin even when adjacent thresholds converge.
    sparsity = penetration.sum() / max(penetration.numel(), 1)
    aux_loss = 1e-4 * (sparsity + F.relu(0.05 - theta.diff()).sum())
    new_state = {
        "trigger.last_pred": value.detach().clone(),
        "trigger.has_pred": torch.ones_like(seen),
        "trigger.seen_count": count + 1,
    }
    return gate, logits, new_state, aux_loss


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
        return _thresholds(self.theta_0, self.c, self.log_tau_ratio)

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

        # Keep bmm eager for autocast backward, and preserve eligibility hooks.
        seen = state["trigger.has_pred"]
        replay = event_k.is_cuda and not self.training and not torch.is_grad_enabled()
        if replay:
            from .m1_hegel import _cuda_eval

            features, surprise = _cuda_eval(_features, event_v, prediction, event_ctx, seen)
        else:
            features, surprise = _features(event_v, prediction, event_ctx, seen)
        raw_elig_logits = self.elig_net(features).squeeze(-1)
        args = (
            raw_elig_logits, surprise, 0. if self.training else self.hard_eval_threshold,
            self.theta_0, self.c, self.log_tau_ratio, self.beta, self.log_eta_s,
            event_v, seen, state["trigger.seen_count"],
        )
        return _cuda_eval(_admit, *args) if replay else _admit(*args)


def build(cfg: Config, **kwargs) -> nn.Module:
    return ScalarSurprisePen(cfg, **kwargs)
