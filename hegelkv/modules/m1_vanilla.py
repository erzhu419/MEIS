"""M1 vanilla memory with a slow core conditioning a fast periphery."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hegelkv.interface import Config


ROLE = "memory"
_MAX_FROB = 16.0
_NORM_FLOOR = 0.25
_HISTORY_SIZE = 4


def _read(memory: Tensor, key: Tensor) -> Tensor:
    return (memory @ key.unsqueeze(-1)).squeeze(-1)


def _write(memory: Tensor, k: Tensor, v: Tensor, alpha: Tensor) -> Tensor:
    error = alpha[:, None] * (v - _read(memory, k))
    candidate = memory + error.unsqueeze(-1) * k.unsqueeze(-2)
    norm = torch.linalg.matrix_norm(candidate, keepdim=True)
    projected = candidate / (norm / _MAX_FROB).clamp_min(1.0)
    # Gates can be higher precision than the stored state. Cast only the write
    # branch so inactive rows retain every bit, including the sign of zero.
    return torch.where(alpha[:, None, None] == 0, memory, projected.to(memory.dtype))


class ConcentricTwoShell(nn.Module):
    """Two delta memories with ordered rates and optional untyped slow history."""

    def __init__(self, cfg: Config, *, untyped_history: bool = False) -> None:
        super().__init__()
        if cfg.shells != 2:
            raise ValueError("ConcentricTwoShell requires fast and slow gates (shells=2)")
        self.d = cfg.state_dim
        self.untyped_history = untyped_history
        self.fast_logit = nn.Parameter(torch.zeros(()))
        self.slow_factor_logit = nn.Parameter(torch.zeros(()))
        self.proj_top = nn.Linear(self.d, self.d, bias=False)
        self.proj_fast = nn.Linear(self.d, self.d, bias=False)
        self.proj_slow = nn.Linear(self.d, self.d, bias=False)
        self.gain_logits = nn.Parameter(torch.zeros(3))

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> dict[str, Tensor]:
        fast = torch.zeros(batch_size, self.d, self.d, device=device, dtype=dtype)
        state = {"memory.fast": fast, "memory.slow": torch.zeros_like(fast)}
        if self.untyped_history:
            state["memory.history"] = fast.new_zeros(batch_size, _HISTORY_SIZE, self.d, self.d)
        return state

    def _rates(self) -> tuple[Tensor, Tensor]:
        # Preserve strict ordering even when a sigmoid rounds to zero or one.
        eps = torch.finfo(self.fast_logit.dtype).eps
        fast = self.fast_logit.sigmoid().clamp_min(eps)
        factor = self.slow_factor_logit.sigmoid().clamp_max(1.0 - eps)
        return fast, fast * factor

    def update(
        self,
        state: Mapping[str, Tensor],
        event_k: Tensor,
        event_v: Tensor,
        event_ctx: Tensor,
        gate: Tensor,
    ) -> tuple[dict[str, Tensor], Tensor, dict[str, Tensor]]:
        k = F.normalize(event_k, dim=-1, eps=1e-6)
        # Smooth radial bound v / sqrt(1 + ||v||²), with unit slope at zero.
        v_norm = event_v.norm(dim=-1, keepdim=True)
        v = event_v / torch.hypot(v_norm, event_v.new_ones(()))
        eta_fast, eta_slow = self._rates()
        alpha_fast = eta_fast * gate[:, 0]
        alpha_slow = eta_slow * gate[:, 1]
        fast = _write(state["memory.fast"], k, v, alpha_fast)
        slow = _write(state["memory.slow"], k, v, alpha_slow)
        new_state = {"memory.fast": fast, "memory.slow": slow}
        if self.untyped_history:
            # Oldest first. Each row advances only on a slow write.
            history = state["memory.history"]
            appended = torch.cat((history[:, 1:], slow[:, None]), dim=1)
            new_state["memory.history"] = torch.where(
                alpha_slow[:, None, None, None] == 0, history, appended
            )

        with torch.no_grad():
            rows = max(1, gate.size(0))
            diag = {
                "fast_norm": torch.linalg.matrix_norm(fast),
                "slow_norm": torch.linalg.matrix_norm(slow),
                "mean_alpha_fast": alpha_fast.sum() / rows,
                "mean_alpha_slow": alpha_slow.sum() / rows,
            }
        return new_state, fast.new_zeros(()), diag

    def remap(
        self,
        state: Mapping[str, Tensor],
        q: Tensor,
        scope_ctx: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        gamma_top, gamma_fast, gamma_slow = self.gain_logits.sigmoid().unbind()
        q_hat = F.normalize(q, dim=-1, eps=1e-6)
        slow = state["memory.slow"]
        if self.untyped_history:
            # The latest slow state is already the newest of the four snapshots.
            slow = state["memory.history"].mean(dim=1)
        r_slow = _read(slow, q_hat)
        z = q_hat + gamma_top * self.proj_top(r_slow).tanh()
        z_norm = z.norm(dim=-1, keepdim=True)
        denom = z_norm.clamp_min(_NORM_FLOOR)
        r_fast = _read(state["memory.fast"], z / denom)
        remapped = q + gamma_fast * self.proj_fast(r_fast) + gamma_slow * self.proj_slow(r_slow)
        return remapped, {
            "z_norm": z_norm.detach().squeeze(-1),
            "normalization_jacobian_bound": denom.detach().squeeze(-1).reciprocal(),
        }


def build(cfg: Config, **kwargs: Any) -> nn.Module:
    return ConcentricTwoShell(cfg, **kwargs)
