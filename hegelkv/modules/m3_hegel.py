"""Decision-relevant write admission for packed, chronological candidate events."""
from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hegelkv.interface import Config

ROLE = "trigger"


class FourStageCUSUMTrigger(nn.Module):
    """Each active row is one scope. Only the executor owns actual memory writes."""

    def __init__(
        self,
        cfg: Config,
        *,
        disable_cusum: bool = False,
        disable_decision_rel: bool = False,
        disable_value_gate: bool = False,
        alpha: float = 1.0,
        lambda_g: float = 1.0,
        kappa: float = 0.25,
        h_thr: float = 4.0,
        temperature: float = 0.5,
    ) -> None:
        super().__init__()
        if lambda_g <= 0 or temperature <= 0:
            raise ValueError("lambda_g and temperature must be positive")
        self.cfg = cfg
        self.disable_cusum = disable_cusum
        self.disable_decision_rel = disable_decision_rel
        self.disable_value_gate = disable_value_gate
        self.alpha = alpha
        self.lambda_g = lambda_g
        self.kappa = kappa
        self.h_thr = h_thr
        self.temperature = temperature

        d = cfg.state_dim
        self.elig_net = nn.Linear(d, 1)
        self.fast_net = nn.Linear(d + 2, 1)
        self.direct_net = nn.Linear(d + 1, 1)
        self.gain_net = nn.Linear(d + 6, 1)
        self.c_w = nn.Parameter(torch.tensor(1.0))

        # Start ambiguous events on the persistence path. Keep the learned
        # context projections free to identify authoritative binding cues.
        with torch.no_grad():
            self.elig_net.bias.fill_(1.0)
            self.direct_net.bias.fill_(-2.0)
            self.direct_net.weight[0, -1] = 1.0
            self.fast_net.bias.fill_(-1.0)
            self.fast_net.weight[0, :2] = torch.tensor([1.0, 0.1])
            self.gain_net.bias.zero_()
            self.gain_net.weight[0, :6] = torch.tensor([0.0, 0.0, 0.5, 0.5, 1.0, 0.25])

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> dict[str, Tensor]:
        shape = (batch_size, self.cfg.state_dim)
        # Keep running statistics in at least FP32 across low-precision steps.
        stats = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        return {
            "trigger.local_pred": torch.zeros(shape, device=device, dtype=dtype),
            "trigger.noise_ema": torch.ones(batch_size, device=device, dtype=stats),
            "trigger.cusum_s": torch.zeros(batch_size, device=device, dtype=stats),
            "trigger.key_gram_diag": torch.zeros(shape, device=device, dtype=stats),
            "trigger.has_pred": torch.zeros(batch_size, device=device, dtype=torch.bool),
        }

    def _decision_relevance(
        self, k: Tensor, residual: Tensor, slow: Tensor, probes: Tensor
    ) -> Tensor:
        if self.disable_decision_rel or probes.size(1) == 0:
            return k.new_zeros(k.size(0))

        # Apply the rank-one delta directly to the addresses, without forming
        # a trial memory matrix or looking at any future question.
        overlap = (probes * k[:, None, :]).sum(-1, keepdim=True)
        shift = self.alpha * overlap * residual[:, None, :]
        norms = shift.norm(dim=-1)
        impact = 0.5 * (norms.amax(dim=1) + norms.mean(dim=1))

        # The hook has no answer head. Use read coordinates as rival scores
        # and track the old winner even when a reversal preserves the gap size.
        if k.size(-1) >= 2:
            before = probes @ slow.transpose(1, 2)
            after = before + shift
            old, winners = before.topk(2, dim=-1)
            new, rivals = after.topk(2, dim=-1)
            incumbent = winners[..., 0]
            rival = torch.where(rivals[..., 0] == incumbent, new[..., 1], new[..., 0])
            old_gap = old[..., 0] - old[..., 1]
            new_gap = after.gather(-1, incumbent.unsqueeze(-1)).squeeze(-1) - rival
            sensitivity = (new_gap - old_gap).abs() / (1.0 + old_gap)
            impact = impact + sensitivity.amax(dim=1)
        return impact / (1.0 + impact)

    @staticmethod
    def _score(head: nn.Linear, features: Tensor) -> Tensor:
        return head(features.to(head.weight.dtype)).squeeze(-1).to(features.dtype)

    def trigger(
        self,
        event_k: Tensor,
        event_v: Tensor,
        event_ctx: Tensor,
        state: Mapping[str, Tensor],
        probes: Tensor,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor], Tensor]:
        """Return fast/slow gates, raw eligibility logits, trigger state and scalar loss."""
        return self._step(event_k, event_v, event_ctx, state, probes, advance_slow=False)

    def _step(
        self,
        event_k: Tensor,
        event_v: Tensor,
        event_ctx: Tensor,
        state: Mapping[str, Tensor],
        probes: Tensor,
        *,
        advance_slow: bool,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor], Tensor]:
        noise = state["trigger.noise_ema"]
        ctx = event_ctx.to(noise.dtype)
        k = F.normalize(event_k.to(noise.dtype), dim=-1, eps=1e-6)
        v = event_v.to(noise.dtype)
        slow = state.get("memory.slow")
        if slow is None:
            # Broadcast an empty map across rows. Its read has a well-defined
            # zero key derivative even when both impact and gain are ablated.
            slow = k.new_zeros(1, self.cfg.state_dim, self.cfg.state_dim)
        else:
            slow = slow.to(noise.dtype)
        raw = self._score(self.elig_net, ctx)
        elig = raw.sigmoid() if self.training else (raw >= 0).to(raw.dtype)

        # 1. The preceding local value challenges the slow prediction. No
        # local history means no discount. Repeated evidence retains a floor.
        core = (slow @ k.unsqueeze(-1)).squeeze(-1)
        residual = v - core
        r_core = residual.norm(dim=-1)
        r_local = (v - state["trigger.local_pred"]).norm(dim=-1)
        r_local = torch.where(state["trigger.has_pred"], r_local, r_core)
        explain_ratio = (r_local / (r_core + 1e-6)).clamp_max(1.0)
        local_weight = 0.5 + 0.5 * explain_ratio

        # 2. Both denominators come from the prefix. Bound the contribution
        # of one shock to Page's statistic before updating the noise model.
        z = local_weight * (r_core / noise.clamp_min(1e-6)).clamp_max(3.0)
        gram = state["trigger.key_gram_diag"]
        k2 = k.square()
        support = (k2 * (gram / (gram + self.lambda_g))).sum(-1).clamp(0.0, 1.0)

        # 3. Counterfactual impact on the prefix probe bank.
        decision_rel = self._decision_relevance(k, residual, slow, probes.to(noise.dtype))

        # 4. Only the ambiguous path pays the persistence and value tests.
        if self.disable_cusum:
            s = torch.zeros_like(z)
            persistence = torch.ones_like(z)
        else:
            s = F.relu(state["trigger.cusum_s"] + z - self.kappa)
            persistence = torch.sigmoid((s - self.h_thr) / self.temperature)
        if self.disable_value_gate:
            value = torch.ones_like(z)
        else:
            stats = torch.stack((r_core, r_local, z, support, decision_rel, s), dim=-1)
            gain = self._score(self.gain_net, torch.cat((stats, ctx), dim=-1))
            value = torch.sigmoid((gain - self.c_w) / self.temperature)
        p_persist = persistence * value
        direct_features = torch.cat((ctx, decision_rel[:, None]), dim=-1)
        p_direct = self._score(self.direct_net, direct_features).sigmoid()
        g_slow = elig * (p_direct + (1.0 - p_direct) * p_persist)
        fast_features = torch.cat((z[:, None], r_local[:, None], ctx), dim=-1)
        g_fast = elig * self._score(self.fast_net, fast_features).sigmoid()
        gate = torch.cat((g_fast[:, None], g_slow[:, None].expand(-1, self.cfg.shells - 1)), dim=1)
        gate = gate.clamp(0.0, 1.0)

        # A majority slow admission commits just this row. Keep the soft
        # gate differentiable, and make rejected inference events exact no-ops.
        next_state = {
            "trigger.local_pred": event_v.clone(),
            "trigger.noise_ema": torch.lerp(noise, r_core, 0.1),
            "trigger.cusum_s": torch.where(g_slow >= 0.5, 0.0, s),
            "trigger.key_gram_diag": gram + k2,
            "trigger.has_pred": torch.ones_like(state["trigger.has_pred"]),
        }
        if not self.training:
            active = raw >= 0
            for name, updated in next_state.items():
                mask = active if updated.ndim == 1 else active[:, None]
                next_state[name] = torch.where(mask, updated, state[name])
        if advance_slow:
            delta = (self.alpha * g_slow[:, None] * residual).unsqueeze(-1) * k[:, None, :]
            next_state["memory.slow"] = slow + delta
        return gate, raw, next_state, gate.new_zeros(())

    def ordered_event_scan(
        self,
        events_k: Tensor,
        events_v: Tensor,
        events_ctx: Tensor,
        init_state: Mapping[str, Tensor],
        probes: Tensor,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor], Tensor]:
        """Scan [N,E,d] events, with fixed [N,I,d] or per-prefix [N,E,I,d] probes.

        Returns gates [N,E,shells], logits [N,E], resumable state and summed
        auxiliary loss. A private gated delta-rule slow memory models the
        intervening writes for this standalone scan. Inputs remain untouched.
        """
        n, count, _ = events_k.shape
        state = dict(init_state)
        gates, logits = [], []
        loss = events_v.new_zeros(())
        for t in range(count):
            prefix_probes = probes[:, t] if probes.ndim == 4 else probes
            gate, raw, updates, aux = self._step(
                events_k[:, t], events_v[:, t], events_ctx[:, t], state, prefix_probes,
                advance_slow=True,
            )
            state.update(updates)
            gates.append(gate)
            logits.append(raw)
            loss = loss + aux
        if not count:
            return events_k.new_empty(n, 0, self.cfg.shells), events_k.new_empty(n, 0), state, loss
        return torch.stack(gates, dim=1), torch.stack(logits, dim=1), state, loss


def build(cfg: Config, **kwargs: Any) -> nn.Module:
    return FourStageCUSUMTrigger(cfg, **kwargs)
