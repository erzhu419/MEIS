"""Contract and numerical checks for the two-shell delta memory."""

import pytest
import torch

from hegelkv.interface import build_plugin
from hegelkv.modules.m1_vanilla import ROLE, ConcentricTwoShell, build
from hegelkv.testing import assert_plugin_contract, make_tiny_config


def test_memory_contract() -> None:
    cfg = make_tiny_config()
    assert ROLE == "memory"
    assert_plugin_contract(build(cfg), "memory", cfg)


def test_untyped_history_contract() -> None:
    cfg = make_tiny_config()
    memory = build_plugin("m1_vanilla", cfg, untyped_history=True)
    assert isinstance(memory, ConcentricTwoShell)
    assert_plugin_contract(memory, "memory", cfg)


def test_closed_gates_preserve_bits_and_open_gates_project_per_row() -> None:
    memory = build(make_tiny_config(state_dim=2))
    state = memory.init_state(3, torch.device("cpu"), torch.float32)
    # Oversized matrices and signed zeros expose projection or arithmetic on filler.
    original = torch.tensor([[20.0, -0.0], [0.0, 20.0]]).repeat(3, 1, 1)
    for matrix in state.values():
        matrix.copy_(original)
    key = torch.tensor([[1.0, 0.0]]).expand(3, -1)
    gate = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    updated, _, diag = memory.update(state, key, key, key, gate)

    for column, shell in enumerate(("fast", "slow")):
        name = f"memory.{shell}"
        closed = gate[:, column] == 0
        assert torch.equal(state[name].view(torch.int32), original.view(torch.int32))
        assert torch.equal(updated[name][closed].view(torch.int32), original[closed].view(torch.int32))
        norms = torch.linalg.matrix_norm(updated[name])
        torch.testing.assert_close(norms[~closed], torch.tensor([16.0]))
        torch.testing.assert_close(diag[f"{shell}_norm"], norms)


def test_zero_float32_gates_preserve_bfloat16_state_and_history() -> None:
    memory = build(make_tiny_config(state_dim=2), untyped_history=True).bfloat16()
    state = memory.init_state(2, torch.device("cpu"), torch.bfloat16)
    event = torch.eye(2, dtype=torch.bfloat16)
    state, _, _ = memory.update(state, event, event, event, torch.ones(2, 2))
    before = {name: tensor.clone() for name, tensor in state.items()}
    updated, _, _ = memory.update(state, event, -event, event, torch.zeros(2, 2))
    for name, original in before.items():
        assert updated[name].dtype == torch.bfloat16
        assert torch.equal(updated[name].view(torch.int16), original.view(torch.int16))


@pytest.mark.parametrize("fast, factor", [(0.0, 0.0), (100.0, 100.0), (-1000.0, 100.0)])
def test_rates_stay_strictly_ordered(fast: float, factor: float) -> None:
    memory = build(make_tiny_config(state_dim=2))
    with torch.no_grad():
        memory.fast_logit.fill_(fast)
        memory.slow_factor_logit.fill_(factor)
    state = memory.init_state(1, torch.device("cpu"), torch.float32)
    event = torch.ones(1, 2)
    _, _, diag = memory.update(state, event, event, event, torch.ones(1, 2))
    assert 0 <= diag["mean_alpha_slow"] < diag["mean_alpha_fast"] <= 1


def test_signed_delta_write_with_partial_gates() -> None:
    memory = build(make_tiny_config(state_dim=2))
    with torch.no_grad():
        memory.fast_logit.zero_()
        memory.slow_factor_logit.zero_()
    state = memory.init_state(1, torch.device("cpu"), torch.float32)
    for matrix in state.values():
        matrix[0].copy_(torch.eye(2))
    key = torch.tensor([[-3.0, 4.0]])
    value = torch.tensor([[0.0, 2.0]])
    gate = torch.tensor([[0.25, 0.75]])
    updated, _, diag = memory.update(state, key, value, torch.zeros_like(key), gate)

    k = key[0] / 5
    v = value[0] / 5**0.5
    for shell, alpha in (("fast", 0.5 * 0.25), ("slow", 0.25 * 0.75)):
        expected = torch.eye(2) + alpha * torch.outer(v - k, k)
        torch.testing.assert_close(updated[f"memory.{shell}"][0], expected)
        torch.testing.assert_close(diag[f"mean_alpha_{shell}"], torch.tensor(alpha))


def test_packed_writes_match_independent_shells_and_gradients() -> None:
    torch.manual_seed(41)
    memory = build(make_tiny_config(state_dim=8))
    state = memory.init_state(3, torch.device("cpu"), torch.float32)
    for matrix in state.values():
        matrix.normal_()
        matrix[1].mul_(5)  # Exercise the active projection as well as the no-op.
        matrix.requires_grad_()
    key, value, ctx = torch.randn(3, 24, requires_grad=True).chunk(3, dim=1)
    gate = torch.tensor([[0., 1.], [.7, .3], [.2, 0.]], requires_grad=True)
    actual, _, _ = memory.update(state, key, value, ctx, gate)

    k = torch.nn.functional.normalize(key, dim=-1, eps=1e-6)
    v = value / torch.hypot(value.norm(dim=-1, keepdim=True), value.new_ones(()))
    fast = memory.fast_logit.sigmoid()
    rates = (fast, fast * memory.slow_factor_logit.sigmoid())
    expected = {}
    for i, (name, matrix) in enumerate(state.items()):
        alpha = rates[i] * gate[:, i]
        error = alpha[:, None] * (v - (matrix @ k.unsqueeze(-1)).squeeze(-1))
        candidate = matrix + error.unsqueeze(-1) * k.unsqueeze(1)
        scale = (torch.linalg.matrix_norm(candidate, keepdim=True) / 16).clamp_min(1)
        expected[name] = torch.where(alpha[:, None, None] == 0, matrix, candidate / scale)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)
    inputs = (*state.values(), key, value, gate, memory.fast_logit, memory.slow_factor_logit)
    weights = tuple(torch.randn_like(x) for x in state.values())
    got = torch.autograd.grad(tuple(actual.values()), inputs, weights)
    want = torch.autograd.grad(tuple(expected.values()), inputs, weights)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=0)


def test_packed_writes_across_autocast_dtypes() -> None:
    memory = build(make_tiny_config(state_dim=4))
    for dtype in (torch.float16, torch.bfloat16):
        state = memory.init_state(2, torch.device("cpu"), dtype)
        event = torch.ones(2, 4, dtype=dtype, requires_grad=True)
        with torch.autocast("cpu", dtype=dtype):
            for _ in range(3):
                state, _, _ = memory.update(state, event, event, event, torch.ones(2, 2))
        loss = sum(matrix.float().sum() for matrix in state.values())
        assert torch.isfinite(torch.autograd.grad(loss, event)[0]).all()
        assert all(matrix.dtype == dtype for matrix in state.values())


def test_jacobian_floor_at_exact_top_down_cancellation() -> None:
    memory = build(make_tiny_config(state_dim=2))
    with torch.no_grad():
        memory.proj_top.weight.copy_(-torch.eye(2))
        memory.proj_fast.weight.copy_(torch.eye(2))
        memory.proj_slow.weight.copy_(torch.eye(2))
        memory.gain_logits.copy_(torch.tensor([100.0, 0.0, 0.0]))
    state = memory.init_state(1, torch.device("cpu"), torch.float32)
    state["memory.fast"][0].copy_(torch.eye(2))
    state["memory.slow"][0, 0, 0] = 1e4
    q = torch.tensor([[1.0, 0.0]], requires_grad=True)
    remapped, _ = memory.remap(state, q)
    torch.testing.assert_close(remapped, torch.tensor([[5001.0, 0.0]]))
    remapped.sum().backward()
    # At z = 0 the transverse derivative is 1 + gamma_fast / 0.25.
    torch.testing.assert_close(q.grad, torch.tensor([[1.0, 3.0]]))


def test_history_keeps_last_four_slow_writes_and_reads_their_mean() -> None:
    cfg = make_tiny_config(state_dim=2)
    memory = build(cfg, untyped_history=True)
    state = memory.init_state(2, torch.device("cpu"), torch.float32)
    assert state["memory.history"].shape == (2, 4, 2, 2)
    assert all(torch.count_nonzero(t) == 0 for t in state.values())
    events = torch.eye(2)
    snapshots = []
    for step in range(5):
        gate = torch.ones(2, 2)
        if step:
            gate[1, 1] = 0
        state, _, _ = memory.update(state, events, events, events, gate)
        snapshots.append(state["memory.slow"][0].clone())
        if step == 0:
            first_history = state["memory.history"][1].clone()

    torch.testing.assert_close(state["memory.history"][0], torch.stack(snapshots[-4:]))
    torch.testing.assert_close(state["memory.history"][1], first_history)
    plain = build(cfg)
    plain.load_state_dict(memory.state_dict())
    averaged = {"memory.fast": state["memory.fast"], "memory.slow": state["memory.history"].mean(1)}
    expected, _ = plain.remap(averaged, events)
    actual, _ = memory.remap(state, events)
    torch.testing.assert_close(actual, expected)
