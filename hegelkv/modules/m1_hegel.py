"""Two-shell memory with a shared slow invariant and versioned scoped deltas."""
from __future__ import annotations

import os
from collections import deque
from threading import local
from typing import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils._pytree import tree_flatten, tree_unflatten

from hegelkv.interface import Config

ROLE = "memory"


# The executor calls each stateful hook once per event. On CUDA, replaying the
# same tensor work avoids hundreds of tiny host launches. Keep this helper
# independent of the module instance, checkpoint, and any autograd graph.
_replays = local()


def _cuda_eval(fn, *args):
    """Replay a pure tensor step under no_grad on the default CUDA stream."""
    if os.getenv("HEGELKV_DISABLE_CUDA_GRAPHS") == "1" or isinstance(fn, torch.jit.ScriptFunction):
        return fn(*args)

    stream = torch.cuda.current_stream()
    pair = (fn, stream.device)
    disabled = _replays.__dict__.setdefault("disabled", set())
    if pair in disabled or stream.cuda_stream or torch.cuda.is_current_stream_capturing():
        return fn(*args)

    flat, spec = tree_flatten(args)
    tensors = [x for x in flat if isinstance(x, Tensor)]
    if tensors[0].device != stream.device:
        return fn(*args)
    amp = torch.is_autocast_enabled("cuda")
    dtype = torch.get_autocast_dtype("cuda")
    key = (
        spec, [(x.shape, x.dtype, x.device) if isinstance(x, Tensor) else x for x in flat],
        torch.is_inference_mode_enabled(), amp, dtype, torch.get_float32_matmul_precision(),
    )
    # A few group sizes recur in the router. Evict old shapes on long sweeps.
    cache = _replays.__dict__.setdefault(fn, deque(maxlen=4))
    for signature, graph, inputs, outputs, layout in cache:
        if key == signature:
            break
    else:
        # Use separate storage for all inputs, including the current weights.
        # Warm up on a side stream without a device-wide sync or allocator flush.
        static = [x.clone() if isinstance(x, Tensor) else x for x in flat]
        inputs = [x for x in static if isinstance(x, Tensor)]
        fixed = tree_unflatten(static, spec)
        side = torch.cuda.Stream()
        side.wait_stream(stream)
        with torch.cuda.stream(side), torch.autocast("cuda", enabled=amp, dtype=dtype, cache_enabled=False):
            fn(*fixed)
            started = False
            error = None
            try:
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin(capture_error_mode="thread_local")
                started = True
                out = fn(*fixed)
            except BaseException as exc:
                disabled.add(pair)
                error = exc
                # Only retry plain runtime errors during capture. Device errors
                # and OOMs have their own exception types and must propagate.
                if not started or type(exc) is not RuntimeError:
                    raise
            finally:
                if started:
                    try:
                        graph.capture_end()
                    except BaseException as cleanup:
                        disabled.add(pair)
                        if error is not None:
                            raise error from cleanup
                        raise
        stream.wait_stream(side)
        if error is not None:
            return fn(*args)
        outputs, layout = tree_flatten(out)
        cache.append((key, graph, inputs, outputs, layout))

    for dst, src in zip(inputs, tensors):
        dst.copy_(src)
    graph.replay()
    # Later replays must never overwrite a previous state, logit or diagnostic.
    return tree_unflatten([x.clone() if isinstance(x, Tensor) else x for x in outputs], layout)


def _mv(matrix: Tensor, vector: Tensor) -> Tensor:
    return torch.bmm(matrix, vector.unsqueeze(-1)).squeeze(-1)


def _decision(logit: Tensor) -> Tensor:
    """Hard, mutually exclusive writes with a straight-through sigmoid gradient."""
    if not torch.is_grad_enabled():
        return (logit > 0).to(logit.dtype)
    probability = logit.sigmoid()
    return (logit > 0).to(logit.dtype) + (probability - probability.detach())


def _project(hint: Tensor, weight: Tensor) -> Tensor:
    projected = F.linear(hint.to(weight.dtype), weight)
    return F.normalize(projected.to(hint.dtype), dim=-1, eps=1e-6)


def _logits(guards: Tensor, query: Tensor, valid: Tensor, active: Tensor | None = None) -> Tensor:
    scores = _mv(guards, query)
    if active is not None:
        scores = scores + 0.75 * active.to(scores.dtype)
    return 8.0 * F.pad(scores.masked_fill(~valid, -torch.inf), (0, 1), value=0.5)


def _residual(u: Tensor, v: Tensor, q: Tensor, pi: Tensor) -> Tensor:
    # Each slot uses the same address. Batch the rank-r products over rows and slots.
    batch, slots, d, _ = v.shape
    probes = q.unsqueeze(1).expand(batch, slots, d).reshape(batch * slots, d, 1)
    coordinates = torch.bmm(v.flatten(0, 1).transpose(1, 2), probes)
    residuals = torch.bmm(u.flatten(0, 1), coordinates).view(batch, slots, d)
    return (pi[:, :-1].unsqueeze(-1) * residuals).sum(dim=1)


def _regularizer(factors: Tensor, slow: Tensor, valid: Tensor, lower: Tensor, floor: float) -> Tensor:
    # Normalize both sets of columns and compute their rank x rank Grams together.
    normalized = F.normalize(factors, dim=-2, eps=floor)
    u, v = normalized.unbind(0)
    shared = slow / torch.linalg.vector_norm(slow, dim=(-2, -1), keepdim=True).clamp_min(floor)
    # Apply the shared map to all private columns in one read per row.
    batch, slots, d, rank = v.shape
    inputs = v.transpose(1, 2).reshape(batch, d, slots * rank)
    projected = torch.bmm(shared, inputs).view(batch, d, slots, rank).transpose(1, 2)
    overlap = torch.bmm(u.flatten(0, 1).transpose(1, 2), projected.flatten(0, 1))
    overlap = overlap.view(batch, slots, rank, rank)
    flat = normalized.flatten(0, 2)
    gram = torch.bmm(flat.transpose(1, 2), flat)
    penalties = gram.masked_fill(lower, 0).square().sum(dim=(1, 2))
    pu, pv = penalties.view(2, batch, slots).unbind(0)
    penalty = overlap.square().sum(dim=(-2, -1)) + pu + pv
    return (penalty * valid).sum() / valid.sum().clamp_min(1)


def _renewal(
    old: dict[str, Tensor], new: dict[str, Tensor], touched: Tensor, rotate: Tensor,
    guards: Tensor, selector: Tensor, current: Tensor, incoming: Tensor,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Debit the cached gap of fast @ q + h(q) for a fixed unit probe."""
    previous = old["memory.prev_margin"]
    batch, d = old["memory.fast"].shape[:2]
    q = previous.new_full((1, d), float(d) ** -0.5).expand(batch, d)
    # The probe and its projection are identical in both reads. Batch the old
    # and new states, retaining the original order of the three score terms.
    query = _project(q, selector)
    guards_after = F.normalize(new["memory.slot_scope"], dim=-1, eps=1e-6)
    active_after = torch.where(rotate.unsqueeze(1), incoming, current)
    logits = _logits(
        torch.cat((guards, guards_after)), torch.cat((query, query)),
        torch.cat((old["memory.slot_valid"], new["memory.slot_valid"])),
        torch.cat((current, active_after)),
    )
    probes = q[:1].expand(2 * batch, d)
    residual = _residual(
        torch.cat((old["memory.res_u"], new["memory.res_u"])),
        torch.cat((old["memory.res_v"], new["memory.res_v"])), probes, logits.softmax(dim=-1),
    )
    before_res, after_res = residual.chunk(2)
    before = _mv(old["memory.fast"], q) + (_mv(old["memory.slow"], q) + before_res)
    after = _mv(new["memory.fast"], q) + (_mv(new["memory.slow"], q) + after_res)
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
    if d > 1:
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


def _update(
    state: dict[str, Tensor], event_k: Tensor, event_v: Tensor, event_ctx: Tensor, gate: Tensor,
    switch_weight: Tensor, switch_bias: Tensor, shared_weight: Tensor, shared_bias: Tensor,
    selector: Tensor, slots: Tensor, distance: Tensor, lower: Tensor, floor: float,
    full_rollback: bool,
) -> tuple[dict[str, Tensor], Tensor, dict[str, Tensor]]:
    fast_gate, slow_gate = gate[:, :2].to(event_k.dtype).unbind(dim=1)
    # Mask unused inputs before arithmetic: zero times padded NaN is NaN.
    event_ctx = event_ctx.masked_fill((slow_gate == 0)[:, None], 0)
    ctx = event_ctx.to(switch_weight.dtype)
    switch = F.linear(ctx, switch_weight, switch_bias).squeeze(-1).to(event_k.dtype)
    shared = F.linear(ctx, shared_weight, shared_bias).squeeze(-1).to(event_k.dtype)
    enabled = slow_gate > 0
    boundary = enabled & (switch > 0)
    payload = enabled & ~boundary
    unused = ((fast_gate == 0) & ~payload)[:, None]
    k = F.normalize(event_k.masked_fill(unused, 0), dim=-1, eps=1e-6)
    event_v = event_v.masked_fill(unused, 0)
    write = slow_gate * (1 - _decision(switch))
    common = _decision(shared)

    new = state.copy()
    fast, slow = state["memory.fast"], state["memory.slow"]
    slow_read = _mv(slow, k)
    fast_delta = fast_gate.unsqueeze(1) * (event_v - _mv(fast, k))
    slow_delta = (write * common).unsqueeze(1) * (event_v - slow_read)
    new["memory.fast"] = fast + fast_delta.unsqueeze(2) * k.unsqueeze(1)
    new["memory.slow"] = slow + slow_delta.unsqueeze(2) * k.unsqueeze(1)

    # Rotate in cyclic order, skipping revoked slots even after wraparound.
    active = state["memory.active_slot"]
    valid = state["memory.slot_valid"]
    versions = state["memory.slot_version"]
    available = valid | (versions == 0)
    current = slots == active.unsqueeze(1)
    # With only one live slot, evict its payload before changing regimes.
    next_slot = distance.index_select(0, active).masked_fill(~available, slots.numel()).argmin(1)
    rotate = boundary & available.any(dim=1)
    live = current & available
    departing = live & rotate.unsqueeze(1)
    incoming = (slots == next_slot.unsqueeze(1)) & rotate.unsqueeze(1)
    append = live & (payload & (shared <= 0)).unsqueeze(1)
    changed = departing | incoming | append
    new["memory.active_slot"] = torch.where(rotate, next_slot, active)
    new["memory.slot_valid"] = valid | changed
    new["memory.slot_version"] = versions + changed.long()
    scope = state["memory.slot_scope"]
    new["memory.slot_scope"] = torch.where((incoming | append).unsqueeze(-1), event_ctx.unsqueeze(1), scope)
    if full_rollback:
        new["memory.snapshots"] = torch.where(
            departing[..., None, None], slow.unsqueeze(1), state["memory.snapshots"]
        )

    # Predict with the old decomposition. The private and shared writes use
    # the same slow read, and both factors advance in the same FIFO operation.
    guards = F.normalize(scope, dim=-1, eps=1e-6)
    pi = _logits(guards, _project(event_ctx, selector), valid).softmax(dim=-1)
    u, v = state["memory.res_u"], state["memory.res_v"]
    h = slow_read + _residual(u, v, k, pi)
    column = (write * (1 - common)).unsqueeze(1) * (event_v - h)
    factors = torch.stack((u, v))
    tail = torch.stack((column, k))[:, :, None, :, None].expand_as(factors[..., :1])
    shifted = torch.cat((factors[..., 1:], tail), dim=-1)
    cleared = factors.masked_fill(incoming[..., None, None], 0)
    factors = torch.where(append[..., None, None], shifted, cleared)
    new["memory.res_u"], new["memory.res_v"] = factors.unbind(0)

    with torch.no_grad():
        touched = (fast_gate > 0) | rotate | append.any(dim=1) | (payload & (shared > 0))
        margin, diag = _renewal(state, new, touched, rotate, guards, selector, current, incoming)
        new["memory.prev_margin"] = margin
    return new, _regularizer(factors, new["memory.slow"], new["memory.slot_valid"], lower, floor), diag


_scripted_update = torch.jit.script(_update)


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

        slots = torch.arange(self.K_lim)
        self.register_buffer("_slot_ids", slots, persistent=False)
        self.register_buffer("_distance", (slots - slots[:, None] - 1) % self.K_lim, persistent=False)
        columns = torch.arange(self.rank)
        self.register_buffer("_lower", columns[:, None] >= columns, persistent=False)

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
        return index[:, None] == self._slot_ids

    def _scope_logits(
        self, state: Mapping[str, Tensor], hint: Tensor, *, prefer_active: bool
    ) -> Tensor:
        query = _project(hint, self.scope_selector.weight)
        guards = F.normalize(state["memory.slot_scope"], dim=-1, eps=1e-6)
        # A named request bypasses the prior, including during reinstatement.
        active = self._slots(state["memory.active_slot"]) if prefer_active else None
        return _logits(guards, query, state["memory.slot_valid"], active)

    def _slow_read(
        self, state: Mapping[str, Tensor], q: Tensor, scope_ctx: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        hint = q if scope_ctx is None else scope_ctx
        logits = self._scope_logits(state, hint, prefer_active=scope_ctx is None)
        pi = logits.softmax(dim=-1)
        residual = _residual(state["memory.res_u"], state["memory.res_v"], q, pi)
        return _mv(state["memory.slow"], q) + residual, pi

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
            slot = index[:, None, None, None].expand(-1, 1, self.d, self.d)
            restored = state["memory.snapshots"].gather(1, slot).squeeze(1)
            new["memory.slow"] = torch.where(change[:, None, None], restored, state["memory.slow"])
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

    def update(
        self,
        state: Mapping[str, Tensor],
        event_k: Tensor,
        event_v: Tensor,
        event_ctx: Tensor,
        gate: Tensor,
    ) -> tuple[dict[str, Tensor], Tensor, dict[str, Tensor]]:
        args = (
            state if isinstance(state, dict) else dict(state), event_k, event_v, event_ctx, gate,
            self.switch_head.weight, self.switch_head.bias, self.shared_head.weight,
            self.shared_head.bias, self.scope_selector.weight, self._slot_ids, self._distance,
            self._lower, self.eps_floor, self.full_rollback,
        )
        if event_k.is_cuda and not self.training and not torch.is_grad_enabled():
            return _cuda_eval(_update, *args)
        # PyTorch 2.8 can reuse the first autocast dtype in scripted bmm backward.
        update = _update if torch.is_autocast_enabled(event_k.device.type) else _scripted_update
        return update(*args)


def build(cfg: Config, **kwargs) -> nn.Module:
    return AufhebungShells(cfg, **kwargs)
