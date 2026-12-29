"""Two-shell memory with a shared slow invariant and versioned scoped deltas."""
from __future__ import annotations

from typing import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hegelkv.interface import Config

ROLE = "memory"


def _mv(matrix: Tensor, vector: Tensor) -> Tensor:
    return (matrix @ vector.unsqueeze(-1)).squeeze(-1)


def _decision(logit: Tensor) -> Tensor:
    """Hard, mutually exclusive writes with a straight-through sigmoid gradient."""
    probability = logit.sigmoid()
    return (logit > 0).to(logit.dtype) + (probability - probability.detach())


class AufhebungShells(nn.Module):
    """Gate 0 writes the fast shell. Gate 1 admits a switch, shared or private write.

    A positive switch logit takes priority and consumes the slow event. Otherwise
    a positive shared logit updates the invariant and a nonpositive one appends
    a private delta. All mutable data is carried by the packed state rows.
    """

    K_lim = 4
    rank = 4
    eps_floor = 0.25

    def __init__(self, cfg: Config, *, full_rollback: bool = False) -> None:
        super().__init__()
        self.d = cfg.state_dim
        self.full_rollback = full_rollback
        self.switch_head = nn.Linear(self.d, 1)
        self.shared_head = nn.Linear(self.d, 1)
        self.scope_selector = nn.Linear(self.d, self.d, bias=False)
        nn.init.constant_(self.switch_head.bias, -2.0)
        nn.init.zeros_(self.shared_head.bias)
        nn.init.eye_(self.scope_selector.weight)

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> dict[str, Tensor]:
        b, d, k, r = batch_size, self.d, self.K_lim, self.rank

        def zeros(*shape: int) -> Tensor:
            return torch.zeros(shape, device=device, dtype=dtype)

        state = {
            "memory.fast": zeros(b, d, d),
            "memory.slow": zeros(b, d, d),
            "memory.res_u": zeros(b, k, d, r),
            "memory.res_v": zeros(b, k, d, r),
            "memory.slot_scope": zeros(b, k, d),
            "memory.slot_valid": torch.zeros(b, k, device=device, dtype=torch.bool),
            "memory.slot_version": torch.zeros(b, k, device=device, dtype=torch.long),
            "memory.active_slot": torch.zeros(b, device=device, dtype=torch.long),
            "memory.prev_margin": zeros(b),
        }
        if self.full_rollback:
            state["memory.snapshots"] = zeros(b, k, d, d)
        return state

    def _slots(self, index: Tensor) -> Tensor:
        return index[:, None] == torch.arange(self.K_lim, device=index.device)

    def _scope_logits(
        self, state: Mapping[str, Tensor], hint: Tensor, *, prefer_active: bool
    ) -> Tensor:
        projected = self.scope_selector(hint.to(self.scope_selector.weight.dtype))
        query = F.normalize(projected.to(hint.dtype), dim=-1, eps=1e-6)
        guards = F.normalize(state["memory.slot_scope"], dim=-1, eps=1e-6)
        scores = _mv(guards, query)
        if prefer_active:
            # A named request bypasses this prior, including during reinstatement.
            scores = scores + 0.75 * self._slots(state["memory.active_slot"]).to(scores.dtype)
        scores = scores.masked_fill(~state["memory.slot_valid"], -torch.inf)
        null = scores.new_full((scores.shape[0], 1), 0.5)
        return 8.0 * torch.cat((scores, null), dim=-1)

    def _slow_read(
        self, state: Mapping[str, Tensor], q: Tensor, scope_ctx: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        hint = q if scope_ctx is None else scope_ctx
        logits = self._scope_logits(state, hint, prefer_active=scope_ctx is None)
        pi = logits.softmax(dim=-1)
        coordinates = _mv(state["memory.res_v"].transpose(-1, -2), q[:, None])
        residuals = _mv(state["memory.res_u"], coordinates)
        h = _mv(state["memory.slow"], q) + (pi[:, :-1, None] * residuals).sum(dim=1)
        return h, pi

    def _bounded(self, x: Tensor) -> Tensor:
        return x / (x.square().sum(dim=-1, keepdim=True) + self.eps_floor**2).sqrt()

    def remap(
        self, state: Mapping[str, Tensor], q: Tensor, scope_ctx: Tensor | None = None
    ) -> tuple[Tensor, dict[str, Tensor]]:
        h, pi = self._slow_read(state, q, scope_ctx)
        conditioned = q + self._bounded(h)
        remapped = conditioned + self._bounded(_mv(state["memory.fast"], conditioned))
        return remapped, {"pi": pi, "h": h}

    def _snapshot(self, state: Mapping[str, Tensor], departing: Tensor) -> Tensor:
        return torch.where(
            departing[..., None, None], state["memory.slow"][:, None], state["memory.snapshots"]
        )

    def reinstate_scope(
        self, state: Mapping[str, Tensor], scope_query: Tensor
    ) -> tuple[dict[str, Tensor], Tensor]:
        """Return the new active version, or -1 and an unchanged row on a miss."""
        logits = self._scope_logits(state, scope_query, prefer_active=False)
        score, index = logits[:, :-1].max(dim=1)
        hit = score > logits[:, -1]
        selected = self._slots(index) & hit[:, None]
        active = state["memory.active_slot"]
        new = dict(state)
        new["memory.active_slot"] = torch.where(hit, index, active)
        new["memory.slot_version"] = state["memory.slot_version"] + selected.long()
        new["memory.prev_margin"] = state["memory.prev_margin"].masked_fill(hit, 0)
        if self.full_rollback:
            change = hit & (index != active)
            new["memory.snapshots"] = self._snapshot(state, self._slots(active) & change[:, None])
            rows = torch.arange(index.shape[0], device=index.device)
            new["memory.slow"] = torch.where(
                change[:, None, None], state["memory.snapshots"][rows, index], state["memory.slow"]
            )
        return new, torch.where(hit, index, -1)

    def revoke_slot(
        self, state: Mapping[str, Tensor], slot_idx: int | Tensor
    ) -> dict[str, Tensor]:
        """An invalid slot with a positive version is permanently retired."""
        active = state["memory.active_slot"]
        index = torch.as_tensor(slot_idx, device=active.device).expand_as(active)
        revoked = self._slots(index)
        new = dict(state)
        new["memory.slot_valid"] = state["memory.slot_valid"] & ~revoked
        new["memory.slot_version"] = state["memory.slot_version"] + revoked.long()
        new["memory.prev_margin"] = state["memory.prev_margin"].masked_fill(revoked.any(1), 0)
        return new

    def _regularizer(self, state: Mapping[str, Tensor]) -> Tensor:
        # Penalize the shared map projected into private input/output subspaces
        # and correlated columns within each factor. Only rank x rank Grams.
        u = F.normalize(state["memory.res_u"], dim=-2, eps=self.eps_floor)
        v = F.normalize(state["memory.res_v"], dim=-2, eps=self.eps_floor)
        shared = F.normalize(state["memory.slow"], dim=(-2, -1), eps=self.eps_floor)
        overlap = u.transpose(-1, -2) @ (shared[:, None] @ v)
        penalty = overlap.square().sum(dim=(-2, -1))
        for factor in (u, v):
            gram = factor.transpose(-1, -2) @ factor
            penalty = penalty + gram.triu(diagonal=1).square().sum(dim=(-2, -1))
        valid = state["memory.slot_valid"]
        return (penalty * valid).sum() / valid.sum().clamp_min(1)

    def update(
        self,
        state: Mapping[str, Tensor],
        event_k: Tensor,
        event_v: Tensor,
        event_ctx: Tensor,
        gate: Tensor,
    ) -> tuple[dict[str, Tensor], Tensor, dict[str, Tensor]]:
        fast_gate, slow_gate = gate[:, :2].to(event_k.dtype).unbind(dim=1)
        # Mask unused inputs before arithmetic: zero times padded NaN is NaN.
        event_ctx = event_ctx.masked_fill((slow_gate == 0)[:, None], 0)
        ctx = event_ctx.to(self.switch_head.weight.dtype)
        switch = self.switch_head(ctx).squeeze(-1).to(event_k.dtype)
        shared = self.shared_head(ctx).squeeze(-1).to(event_k.dtype)
        boundary = (slow_gate > 0) & (switch > 0)
        payload = (slow_gate > 0) & ~boundary
        unused = ((fast_gate == 0) & ~payload)[:, None]
        k = F.normalize(event_k.masked_fill(unused, 0), dim=-1, eps=1e-6)
        event_v = event_v.masked_fill(unused, 0)
        write = slow_gate * (1 - _decision(switch))
        common = _decision(shared)

        new = dict(state)
        fast, slow = state["memory.fast"], state["memory.slow"]
        fast_delta = fast_gate[:, None] * (event_v - _mv(fast, k))
        slow_delta = (write * common)[:, None] * (event_v - _mv(slow, k))
        new["memory.fast"] = fast + fast_delta[:, :, None] * k[:, None, :]
        new["memory.slow"] = slow + slow_delta[:, :, None] * k[:, None, :]

        # Rotate in cyclic order, skipping revoked slots even after wraparound.
        active = state["memory.active_slot"]
        valid = state["memory.slot_valid"]
        versions = state["memory.slot_version"]
        available = valid | (versions == 0)
        current = self._slots(active)
        # With only one live slot, evict its payload before changing regimes.
        slots = torch.arange(self.K_lim, device=k.device)
        distance = (slots - active[:, None] - 1) % self.K_lim
        next_slot = distance.masked_fill(~available, self.K_lim).argmin(dim=1)
        rotate = boundary & available.any(dim=1)
        departing = current & available & rotate[:, None]
        incoming = self._slots(next_slot) & rotate[:, None]
        append = current & available & (payload & (shared <= 0))[:, None]
        changed = departing | incoming | append
        new["memory.active_slot"] = torch.where(rotate, next_slot, active)
        new["memory.slot_valid"] = valid | changed
        new["memory.slot_version"] = versions + changed.long()
        new["memory.slot_scope"] = torch.where(
            (incoming | append)[..., None], event_ctx[:, None], state["memory.slot_scope"]
        )
        if self.full_rollback:
            new["memory.snapshots"] = self._snapshot(state, departing)

        # Predict with the old decomposition, then evict only the oldest pair.
        h, _ = self._slow_read(state, k, event_ctx)
        u = (write * (1 - common))[:, None] * (event_v - h)
        rows = torch.arange(k.shape[0], device=k.device)
        for name, column in (("memory.res_u", u), ("memory.res_v", k)):
            old = state[name]
            shifted = torch.cat((old[rows, active, :, 1:], column[..., None]), dim=-1)
            cleared = old.masked_fill(incoming[..., None, None], 0)
            new[name] = torch.where(append[..., None, None], shifted[:, None], cleared)

        touched = (fast_gate > 0) | rotate | append.any(dim=1) | (payload & (shared > 0))
        margin, diag = self._renewal(state, new, touched, rotate)
        new["memory.prev_margin"] = margin
        return new, self._regularizer(new), diag

    @torch.no_grad()
    def _renewal(
        self, old: Mapping[str, Tensor], new: Mapping[str, Tensor], touched: Tensor, rotate: Tensor
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Measure renewal for a fixed unit probe with identity linear readout.

        The ABI supplies no downstream query or decoder here. The cached gap
        therefore belongs only to fast @ q + h(q), before bounded conditioning.
        Report the fraction of rows written and the fraction of those renewed.
        """
        previous = old["memory.prev_margin"]
        q = previous.new_full((previous.shape[0], self.d), self.d**-0.5)

        def scores(state: Mapping[str, Tensor]) -> Tensor:
            h, _ = self._slow_read(state, q)
            return _mv(state["memory.fast"], q) + h

        before, after = scores(old), scores(new)
        # For a rank-one write delta = u (v^T q). Differencing the projected
        # scores also covers simultaneous writes and eviction of a column.
        delta = after - before
        winner = before.argmax(dim=1, keepdim=True)
        drift = (delta.gather(1, winner) - delta).abs().amax(dim=1)
        same_guard = (
            ~rotate
            & (old["memory.slot_valid"] == new["memory.slot_valid"]).all(dim=1)
            & (old["memory.slot_scope"] == new["memory.slot_scope"]).all(dim=(1, 2))
        )
        renewed = touched & same_guard & (previous > drift)
        if self.d > 1:
            top = after.topk(2, dim=1).values
            fresh = top[:, 0] - top[:, 1]
        else:
            fresh = torch.zeros_like(previous)
        margin = torch.where(renewed, previous - drift, fresh)
        count = touched.sum()
        diag = {
            "blanket_touched_frac": count / max(1, touched.numel()),
            "renewed_frac": renewed.sum() / count.clamp_min(1),
            "drift_bound": drift,
        }
        return torch.where(touched, margin, previous), diag


def build(cfg: Config, **kwargs) -> nn.Module:
    return AufhebungShells(cfg, **kwargs)
