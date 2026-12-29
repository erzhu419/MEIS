"""Decision-relevant write admission for packed, chronological candidate events."""
from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hegelkv.interface import Config

ROLE = "trigger"


def _decision_relevance(
    k: Tensor, residual: Tensor, slow: Tensor, probes: Tensor, alpha: float
) -> Tensor:
    # Apply the rank-one delta directly to the addresses, without forming
    # a trial memory matrix or looking at any future question.
    overlap = (probes * k.unsqueeze(1)).sum(-1, keepdim=True)
    if alpha != 1.0:
        overlap = alpha * overlap
    shift = overlap * residual.unsqueeze(1)
    norms = torch.linalg.vector_norm(shift, dim=-1)
    impact = 0.5 * (norms.amax(dim=1) + norms.mean(dim=1))

    # The hook has no answer head. Use read coordinates as rival scores
    # and track the old winner even when a reversal preserves the gap size.
    if k.size(-1) >= 2:
        before = torch.bmm(probes, slow.transpose(1, 2))
        after = before + shift
        scores, winners = torch.stack((before, after)).topk(2, dim=-1)
        old, new = scores.unbind()
        incumbent, winner = winners.select(-1, 0).unbind()
        best, second = new.unbind(-1)
        rival = torch.where(winner == incumbent, second, best)
        # Under autocast the original scores can be lower precision than shift.
        first, runner_up = old.to(before.dtype).unbind(-1)
        old_gap = first - runner_up
        new_gap = after.gather(-1, incumbent.unsqueeze(-1)).squeeze(-1) - rival
        sensitivity = (new_gap - old_gap).abs() / (1.0 + old_gap)
        impact = impact + sensitivity.amax(dim=1)
    return impact / (1.0 + impact)


def _score(head: tuple[Tensor, Tensor], features: Tensor) -> Tensor:
    weight, bias = head
    return F.linear(features.to(weight.dtype), weight, bias).squeeze(-1).to(features.dtype)


def _trigger_step(
    event_k: Tensor, event_v: Tensor, event_ctx: Tensor, probes: Tensor, memory: Tensor | None,
    noise: Tensor, local: Tensor, gram: Tensor, cusum: Tensor, seen: Tensor,
    elig_head: tuple[Tensor, Tensor], fast_head: tuple[Tensor, Tensor],
    direct_head: tuple[Tensor, Tensor], gain_head: tuple[Tensor, Tensor],
    c_w: Tensor, alpha: float, lambda_g: float, kappa: float, h_thr: float, temperature: float,
    disable_cusum: bool, disable_decision_rel: bool, disable_value_gate: bool,
    shells: int, training: bool, advance_slow: bool,
) -> tuple[Tensor, Tensor, dict[str, Tensor], Tensor]:
    ctx = event_ctx.to(noise.dtype)
    k = F.normalize(event_k.to(noise.dtype), dim=-1, eps=1e-6)
    v = event_v.to(noise.dtype)
    if memory is None:
        # Broadcast an empty map across rows. Its read has a well-defined
        # zero key derivative even when both impact and gain are ablated.
        slow = k.new_zeros((1, k.size(1), k.size(1)))
    else:
        slow = memory.to(noise.dtype)
    if slow.size(0) != k.size(0):
        slow = slow.expand(k.size(0), -1, -1)
    raw = _score(elig_head, ctx)
    elig = raw.sigmoid() if training else (raw >= 0).to(raw.dtype)

    # 1. The preceding local value challenges the slow prediction. No
    # local history means no discount. Repeated evidence retains a floor.
    core = torch.bmm(slow, k.unsqueeze(-1)).squeeze(-1)
    residual = v - core
    r_core = torch.linalg.vector_norm(residual, dim=-1)
    r_local = torch.linalg.vector_norm(v - local, dim=-1)
    r_local = torch.where(seen, r_local, r_core)
    explain_ratio = (r_local / (r_core + 1e-6)).clamp_max(1.0)
    local_weight = 0.5 + 0.5 * explain_ratio

    # 2. Both denominators come from the prefix. Bound the contribution
    # of one shock to Page's statistic before updating the noise model.
    z = local_weight * (r_core / noise.clamp_min(1e-6)).clamp_max(3.0)
    k2 = k.square()

    # 3. Counterfactual impact on the prefix probe bank.
    if disable_decision_rel or probes.size(1) == 0:
        decision_rel = torch.zeros_like(z)
    else:
        decision_rel = _decision_relevance(k, residual, slow, probes.to(noise.dtype), alpha)

    # 4. Only the ambiguous path pays the persistence and value tests.
    if disable_cusum:
        s = torch.zeros_like(z)
        persistence = torch.ones_like(z)
    else:
        s = F.relu(cusum + z - kappa)
        persistence = torch.sigmoid((s - h_thr) / temperature)
    if disable_value_gate:
        value = torch.ones_like(z)
    else:
        support = (k2 * (gram / (gram + lambda_g))).sum(-1).clamp(0.0, 1.0)
        stats = torch.stack((r_core, r_local, z, support, decision_rel, s), dim=-1)
        gain = _score(gain_head, torch.cat((stats, ctx), dim=-1))
        value = torch.sigmoid((gain - c_w) / temperature)
    p_persist = persistence * value
    direct_features = torch.cat((ctx, decision_rel.unsqueeze(-1)), dim=-1)
    p_direct = _score(direct_head, direct_features).sigmoid()
    g_slow = elig * (p_direct + (1.0 - p_direct) * p_persist)
    fast_features = torch.cat((z.unsqueeze(-1), r_local.unsqueeze(-1), ctx), dim=-1)
    g_fast = elig * _score(fast_head, fast_features).sigmoid()
    if shells == 2:
        gate = torch.stack((g_fast, g_slow), dim=-1)
    else:
        gate = torch.cat((g_fast.unsqueeze(-1), g_slow.unsqueeze(-1).expand(-1, shells - 1)), dim=1)
    gate = gate.clamp(0.0, 1.0)

    # A majority slow admission commits just this row. Keep the soft
    # gate differentiable, and make rejected inference events exact no-ops.
    next_noise = torch.lerp(noise, r_core, 0.1)
    next_s = torch.where(g_slow >= 0.5, 0.0, s)
    next_gram = gram + k2
    if training:
        next_local = event_v.clone()
        next_seen = torch.ones_like(seen)
    else:
        active = raw >= 0
        next_local = torch.where(active.unsqueeze(-1), event_v, local)
        next_noise = torch.where(active, next_noise, noise)
        next_s = torch.where(active, next_s, cusum)
        next_gram = torch.where(active.unsqueeze(-1), next_gram, gram)
        next_seen = seen | active
    next_state = {
        "trigger.local_pred": next_local,
        "trigger.noise_ema": next_noise,
        "trigger.cusum_s": next_s,
        "trigger.key_gram_diag": next_gram,
        "trigger.has_pred": next_seen,
    }
    if advance_slow:
        delta = (alpha * g_slow.unsqueeze(-1) * residual).unsqueeze(-1) * k.unsqueeze(1)
        next_state["memory.slow"] = slow + delta
    return gate, raw, next_state, gate.new_zeros(())


# Script only the tensor recurrence. PyTorch 2.8 can specialize scripted
# bmm backward to the first autocast dtype, so AMP uses the same code eagerly.
_scripted_step = torch.jit.script(_trigger_step)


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
        args = (
            event_k, event_v, event_ctx, probes, state.get("memory.slow"),
            state["trigger.noise_ema"], state["trigger.local_pred"],
            state["trigger.key_gram_diag"], state["trigger.cusum_s"], state["trigger.has_pred"],
            (self.elig_net.weight, self.elig_net.bias), (self.fast_net.weight, self.fast_net.bias),
            (self.direct_net.weight, self.direct_net.bias), (self.gain_net.weight, self.gain_net.bias),
            self.c_w, self.alpha, self.lambda_g, self.kappa, self.h_thr, self.temperature,
            self.disable_cusum, self.disable_decision_rel, self.disable_value_gate,
            self.cfg.shells, self.training, advance_slow,
        )
        if event_k.is_cuda and not self.training and not torch.is_grad_enabled():
            from .m1_hegel import _cuda_eval

            return _cuda_eval(_trigger_step, *args)
        step = _trigger_step if torch.is_autocast_enabled(event_k.device.type) else _scripted_step
        return step(*args)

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
