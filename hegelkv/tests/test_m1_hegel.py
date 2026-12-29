"""Scoped memory tests with independent private, shared, and regime cues."""

import pytest
import torch

from hegelkv.interface import build_plugin
from hegelkv.modules.m1_hegel import ROLE, build
from hegelkv.testing import assert_plugin_contract, make_tiny_config


KEY, PRIVATE, COMMON_KEY, COMMON, A, B, SWITCH, SHARED = torch.eye(8).split(1)


def _memory(batch=1, *, full_rollback=False):
    model = build(make_tiny_config(state_dim=8), full_rollback=full_rollback)
    # Make the event cues unambiguous without bypassing either learned head.
    with torch.no_grad():
        for head, cue in ((model.switch_head, SWITCH), (model.shared_head, SHARED)):
            head.weight.copy_(cue)
            head.bias.fill_(-0.5)
    return model, model.init_state(batch, torch.device("cpu"), torch.float32)


def _write(model, state, key, value, ctx, slow=1.0):
    batch = state["memory.active_slot"].numel()
    gate = key.new_tensor([[0.0, slow]]).expand(batch, -1)
    return model.update(state, key.expand(batch, -1), value.expand(batch, -1),
                        ctx.expand(batch, -1), gate)[0]


def test_plugin_contract():
    cfg = make_tiny_config()
    assert ROLE == "memory"
    assert_plugin_contract(build(cfg), "memory", cfg)
    assert_plugin_contract(build_plugin("m1_hegel", cfg, full_rollback=True), "memory", cfg)


def test_initial_state_and_null_read():
    cfg = make_tiny_config(n_slots=2)
    model = build(cfg).double()
    state = model.init_state(3, torch.device("cpu"), torch.float64)
    d = cfg.state_dim
    shapes = {
        "memory.fast": (3, d, d),
        "memory.slow": (3, d, d),
        "memory.res_u": (3, 4, d, 4),
        "memory.res_v": (3, 4, d, 4),
        "memory.slot_scope": (3, 4, d),
        "memory.slot_valid": (3, 4),
        "memory.slot_version": (3, 4),
        "memory.active_slot": (3,),
        "memory.prev_margin": (3,),
    }
    assert {name: tuple(t.shape) for name, t in state.items()} == shapes
    dtypes = {"memory.slot_valid": torch.bool, "memory.slot_version": torch.int64,
              "memory.active_slot": torch.int64}
    for name, tensor in state.items():
        assert tensor.dtype == dtypes.get(name, torch.float64)
    q = torch.ones(3, d, dtype=torch.float64)
    remapped, diag = model.remap(state, q)
    torch.testing.assert_close(remapped, q)
    torch.testing.assert_close(diag["pi"], torch.eye(5, dtype=q.dtype)[-1:].expand(3, -1))


@pytest.mark.parametrize("full_rollback", [False, True])
def test_reinstate_a_recovers_private_field_with_current_or_rolled_back_invariant(full_rollback):
    model, state = _memory(full_rollback=full_rollback)
    state = _write(model, state, COMMON_KEY, -COMMON, SHARED)
    state = _write(model, state, KEY, PRIVATE, A)
    old = state["memory.slow"].clone()
    version = state["memory.slot_version"][0, 0].item()
    factors = {name: state[name][:, 0].clone() for name in ("memory.res_u", "memory.res_v")}

    # A boundary carries no new invariant, even if both heads fire.
    state = _write(model, state, KEY, -PRIVATE, B + SWITCH + SHARED)
    assert state["memory.active_slot"].item() == 1
    assert state["memory.slot_valid"][0, 0]
    assert state["memory.slot_version"][0, 0] > version
    assert torch.equal(state["memory.slow"], old)
    state = _write(model, state, B, -PRIVATE, B)
    state = _write(model, state, COMMON_KEY, COMMON, SHARED)
    current = state["memory.slow"].clone()
    assert not torch.equal(current, old)
    torch.testing.assert_close(current, (COMMON.T @ COMMON_KEY).unsqueeze(0))

    q = KEY + COMMON_KEY
    _, before = model.remap(state, q)
    version = state["memory.slot_version"][0, 0].item()
    restored, selected = model.reinstate_scope(state, A)
    assert selected.item() == restored["memory.active_slot"].item() == 0
    assert restored["memory.slot_version"][0, 0] > version
    for name, factor in factors.items():
        assert torch.equal(restored[name][:, 0], factor)
    assert torch.equal(restored["memory.slow"], old if full_rollback else current)

    # One read, no restated payload. Fast writes were disabled throughout.
    remapped, diag = model.remap(restored, q)
    assert diag["pi"][0, 0] > before["pi"][0, 0]
    sign = -1 if full_rollback else 1
    torch.testing.assert_close(diag["h"], diag["pi"][:, :1] * PRIVATE + sign * COMMON)
    assert remapped[0, 1] > 0
    assert sign * remapped[0, 3] > 0


def test_revoke_masks_reads_and_reinstatement_per_row():
    model, state = _memory(batch=2, full_rollback=True)
    state = _write(model, state, KEY, PRIVATE, A)
    state = _write(model, state, KEY, PRIVATE, B + SWITCH)
    state = _write(model, state, KEY, -PRIVATE, B)
    revoked = torch.tensor([0, 1])
    rows = torch.arange(2)
    versions = state["memory.slot_version"][rows, revoked].clone()
    state = model.revoke_slot(state, revoked)
    assert not state["memory.slot_valid"][rows, revoked].any()
    assert (state["memory.slot_version"][rows, revoked] > versions).all()

    result, idx = model.reinstate_scope(state, A.expand(2, -1))
    assert idx.tolist() == [-1, 0]
    for name in state:
        assert torch.equal(result[name][0], state[name][0])
    _, diag = model.remap(result, KEY.expand(2, -1), scope_ctx=torch.cat((A, B)))
    assert torch.equal(diag["pi"][rows, revoked], torch.zeros(2))
    torch.testing.assert_close(diag["pi"].sum(-1), torch.ones(2))
    for _ in range(5):
        result = _write(model, result, KEY, PRIVATE, B + SWITCH)
        result = _write(model, result, KEY, PRIVATE, B)
        assert not result["memory.slot_valid"][rows, revoked].any()


def test_zero_gate_freezes_every_tensor_and_mixed_gates_are_row_local():
    model, state = _memory(batch=4, full_rollback=True)
    state = _write(model, state, KEY, PRIVATE, A)
    state = _write(model, state, COMMON_KEY, COMMON, SHARED)
    original = {name: t.clone() for name, t in state.items()}
    k = (2 * KEY).expand(4, -1)
    v = PRIVATE.expand(4, -1)
    ctx = torch.cat((SWITCH, SWITCH, SHARED, SWITCH))
    padding = torch.full_like(k, torch.nan)
    idle, _, _ = model.update(state, padding, padding, padding, torch.zeros(4, 2))
    gate = torch.tensor([[0., 0.], [1., 0.], [0., 0.5], [0., 1.]])
    result, _, _ = model.update(state, k, v, ctx, gate)
    for name, old in original.items():
        assert torch.equal(idle[name], old)
        assert torch.equal(state[name], old)
        assert torch.equal(result[name][0], old[0])
    delta = PRIVATE.T @ KEY
    torch.testing.assert_close(result["memory.fast"][1], delta)
    assert not result["memory.fast"][[0, 2, 3]].any()
    assert result["memory.active_slot"].tolist() == [0, 0, 0, 1]
    expected = original["memory.slow"].clone()
    expected[2] += 0.5 * delta
    torch.testing.assert_close(result["memory.slow"], expected)
    for name in ("memory.res_u", "memory.res_v"):
        assert torch.equal(result[name], original[name])


def test_private_delta_and_fifo_rank_limit():
    model, state = _memory()
    state = _write(model, state, KEY, COMMON, SHARED)
    state = _write(model, state, 3 * KEY, PRIVATE, A, slow=0.5)
    torch.testing.assert_close(state["memory.res_u"][:, 0, :, -1], 0.5 * (PRIVATE - COMMON))
    torch.testing.assert_close(state["memory.res_v"][:, 0, :, -1], KEY)
    keys = torch.eye(8)[1:5]
    for key in keys.split(1):
        state = _write(model, state, key, PRIVATE, A)
    torch.testing.assert_close(state["memory.res_v"][0, 0], keys.T)
    torch.testing.assert_close(state["memory.res_u"][0, 0], PRIVATE.T.expand(-1, 4))
    assert not state["memory.res_u"][:, 1:].any()
    assert not state["memory.res_v"][:, 1:].any()


def test_private_delta_uses_both_scopes_in_the_old_soft_read():
    model, state = _memory()
    state = _write(model, state, KEY, PRIVATE, A)
    state = _write(model, state, KEY, COMMON, B + SWITCH)
    state = _write(model, state, KEY, COMMON, B)
    hint = A + B
    _, diag = model.remap(state, KEY, scope_ctx=hint)
    weights = diag["pi"][0]
    assert weights[0] > 0 and weights[1] > 0 and weights[-1] > 0
    first, second = state["memory.res_u"][0, :2, :, -1]
    prediction = weights[0] * first + weights[1] * second
    torch.testing.assert_close(diag["h"][0], prediction)
    updated = _write(model, state, KEY, COMMON, hint)
    torch.testing.assert_close(updated["memory.res_u"][0, 1, :, -1], COMMON[0] - prediction)
    for name in ("memory.res_u", "memory.res_v"):
        assert torch.equal(updated[name][:, 0], state[name][:, 0])


def test_remap_gradient_reaches_shared_and_private_writes_and_selector():
    model, state = _memory()
    key = KEY.clone().requires_grad_()
    value = PRIVATE.clone().requires_grad_()
    shared = COMMON.clone().requires_grad_()
    state = _write(model, state, key, value, A)
    state = _write(model, state, COMMON_KEY, shared, SHARED)
    q = (KEY + COMMON_KEY + B).requires_grad_()
    scope = (A + B).requires_grad_()
    remapped, diag = model.remap(state, q, scope_ctx=scope)
    assert 0 < diag["pi"][0, 0] < 1
    targets = (state["memory.slow"], state["memory.res_u"], state["memory.res_v"],
               model.scope_selector.weight, key, value, shared, q, scope)
    for grad in torch.autograd.grad(remapped[0, 1], targets):
        assert torch.isfinite(grad).all()
        assert grad.abs().sum() > 0


def test_renewal_debits_the_cached_gap_and_checks_even_a_distant_rival():
    model, state = _memory(batch=2)
    value = 4 * PRIVATE + 3 * COMMON + 2 * B
    state = _write(model, state, KEY, value, SHARED)
    # Every coordinate of the fixed unit probe is 1 / sqrt(d).
    unit = 8 ** -0.5
    torch.testing.assert_close(state["memory.prev_margin"], torch.full((2,), unit))
    gate = torch.tensor([[0., 1.], [0., 0.]])
    k, ctx = KEY.expand(2, -1), SHARED.expand(2, -1)
    stronger = (value + 0.25 * PRIVATE).expand(2, -1)
    state, _, diag = model.update(state, k, stronger, ctx, gate)
    assert diag["blanket_touched_frac"].item() == 0.5
    assert diag["renewed_frac"].item() == 1
    torch.testing.assert_close(diag["drift_bound"], torch.tensor([0.25 * unit, 0.]))
    # The true gap grew, but renewal must spend the absolute drift allowance.
    torch.testing.assert_close(state["memory.prev_margin"], torch.tensor([0.75 * unit, unit]))

    # The runner-up stays fixed while the third class overtakes the winner.
    state, _, diag = model.update(state, k, stronger + 4 * B, ctx, gate)
    assert diag["renewed_frac"].item() == 0
    torch.testing.assert_close(diag["drift_bound"], torch.tensor([4 * unit, 0.]))
    torch.testing.assert_close(state["memory.prev_margin"], torch.tensor([1.75 * unit, unit]))

    # A different guard forces a rebuild even with no score drift.
    state, _, diag = model.update(state, k, stronger, SWITCH.expand(2, -1), gate)
    assert diag["renewed_frac"].item() == 0
    assert not diag["drift_bound"].any()
    _, _, idle = model.update(state, k, stronger, ctx, torch.zeros_like(gate))
    assert idle["blanket_touched_frac"].item() == idle["renewed_frac"].item() == 0


def test_fast_read_uses_bounded_slow_conditioning():
    model, state = _memory()
    state = _write(model, state, KEY, 100 * COMMON, SHARED)
    # Fast responds only to the slow field, never to KEY itself.
    state, _, _ = model.update(state, COMMON, PRIVATE, A, torch.tensor([[1., 0.]]))
    remapped, diag = model.remap(state, KEY)
    torch.testing.assert_close(diag["h"], 100 * COMMON)
    assert model.eps_floor == 0.25
    assert 0 < remapped[0, 3] <= 1
    assert 0 < remapped[0, 1] <= 1


def test_disentanglement_penalizes_projection_onto_the_private_map():
    model, state = _memory()
    state = _write(model, state, KEY, PRIVATE, A)
    gate = torch.tensor([[0., 1.]])
    _, separate, _ = model.update(state, COMMON_KEY, COMMON, SHARED, gate)
    mixed = (PRIVATE + COMMON).requires_grad_()
    _, overlap, _ = model.update(state, KEY, mixed, SHARED, gate)
    assert separate.item() == 0 < overlap.item()
    gradient, = torch.autograd.grad(overlap, mixed)
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0


def test_last_remaining_slot_evicts_the_old_regime_on_switch():
    model, state = _memory()
    state = _write(model, state, KEY, PRIVATE, A)
    for slot in (1, 2, 3):
        state = model.revoke_slot(state, slot)
    state = _write(model, state, KEY, PRIVATE, B + SWITCH)
    assert state["memory.slot_valid"].tolist() == [[True, False, False, False]]
    assert not state["memory.res_u"].any()
    assert not state["memory.res_v"].any()
    _, idx = model.reinstate_scope(state, A)
    assert idx.item() == -1
