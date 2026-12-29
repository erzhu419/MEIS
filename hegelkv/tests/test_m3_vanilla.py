"""Contract and numerical tests for the M3 scalar surprise trigger."""

import math

import pytest
import torch

from hegelkv.interface import build_plugin
from hegelkv.modules.m3_vanilla import ROLE, build
from hegelkv.testing import assert_plugin_contract, make_tiny_config


@pytest.mark.parametrize("shells", [1, 2, 4])
def test_trigger_contract(shells: int) -> None:
    cfg = make_tiny_config(shells=shells)
    assert ROLE == "trigger"
    assert_plugin_contract(build(cfg), "trigger", cfg)


def test_bounded_surprise_missing_bit_and_gate_gradients() -> None:
    model = build(make_tiny_config(state_dim=2))
    value = torch.tensor([[1., 0.], [1., 0.], [0., 0.], [1., 0.], [3e38, 0.]], requires_grad=True)
    ctx = torch.arange(10, dtype=value.dtype).reshape(5, 2) / 10
    state = model.init_state(5, value.device, value.dtype)
    state["trigger.has_pred"][1:] = True
    state["trigger.last_pred"][1] = torch.tensor([-9., 0.])
    state["trigger.last_pred"][3] = torch.tensor([0., 1.])
    state["trigger.last_pred"][4] = torch.tensor([-3e38, 0.])

    # Inspect the features that actually reach the eligibility head.
    inputs = []
    with model.elig_net.register_forward_pre_hook(lambda _, args: inputs.append(args[0])):
        gate, logits, _, aux = model.trigger(torch.ones_like(value), value, ctx, state, ctx[:, None])
    features, = inputs
    torch.testing.assert_close(features[:, :2], ctx)
    surprise = features[:, -2]
    assert ((0 <= surprise) & (surprise <= 2.0 + 1e-6)).all()
    torch.testing.assert_close(
        surprise, torch.tensor([2., 2., 0., math.sqrt(2), 2.]), atol=3e-6, rtol=0
    )
    torch.testing.assert_close(features[:, -1], torch.tensor([1., 0., 0., 0., 0.]))
    assert all(torch.isfinite(t).all() for t in (gate, logits, aux))

    # Only first binding and contradiction contribute, without help from the auxiliary loss.
    gate[:2].sum().backward()
    for param in (*model.elig_net.parameters(), model.theta_0, model.c, model.beta, model.log_eta_s):
        assert param.grad is not None and torch.isfinite(param.grad).all()
        assert param.grad.abs().sum() > 0
    assert value.grad is not None and torch.isfinite(value.grad).all()


def test_slow_memory_prediction_and_radial_penetration() -> None:
    model = build(make_tiny_config(state_dim=2))
    key = torch.tensor([[1., 0.]] * 3, requires_grad=True)
    value = torch.tensor([[0., 1.], [0., -1.], [2., 0.]])
    state = model.init_state(3, key.device, key.dtype)
    state["trigger.has_pred"].fill_(True)
    # M @ k = [0, 1] differs from both M.T @ k and the cached prediction.
    state["memory.slow"] = torch.tensor([[0., 0.], [1., 0.]]).expand(3, -1, -1)
    with torch.no_grad():
        model.elig_net.weight.zero_()
        model.log_eta_s.copy_(torch.tensor([1., -1.]))

    gate, logits, updated, _ = model.trigger(key, value, torch.zeros_like(key), state, key[:, None])
    theta = model.thresholds()
    assert theta[1] > theta[0]
    assert gate[0, 1] < gate[1, 1]
    assert (gate[:, 1] < gate[:, 0]).all()
    surprise = torch.tensor([0., 4 / (2 + 1e-6), 2 * math.sqrt(5) / (3 + 1e-6)])
    radial = torch.sigmoid(model.beta * (surprise[:, None] - theta))
    torch.testing.assert_close(gate, logits.sigmoid()[:, None] * radial * model.log_eta_s.sigmoid())
    assert "memory.slow" not in updated
    gate[2].sum().backward()
    assert key.grad is not None and torch.isfinite(key.grad).all()
    assert key.grad[2].abs().sum() > 0


def test_threshold_margin_with_no_active_rows() -> None:
    model = build(make_tiny_config(state_dim=2, shells=4))
    empty = torch.empty(0, 2)
    state = model.init_state(0, empty.device, empty.dtype)
    # With no writes, only the penalty for nearly coincident thresholds contributes.
    with torch.no_grad():
        model.c.fill_(-6.0)
    gate, logits, _, aux = model.trigger(empty, empty, empty, state, empty[:, None])
    assert gate.shape == (0, 4) and logits.shape == (0,)
    assert (model.thresholds().diff() > 0).all()
    assert 0 < aux < 1e-4
    aux.backward()
    assert model.c.grad is not None and model.c.grad < 0


def test_fallback_caches_detached_value_without_mutating_state() -> None:
    model = build(make_tiny_config(state_dim=2)).double()
    value = torch.tensor([[1., -2.]], dtype=torch.float64, requires_grad=True)
    state = model.init_state(1, value.device, value.dtype)
    assert set(state) == {"trigger.last_pred", "trigger.has_pred", "trigger.seen_count"}
    torch.testing.assert_close(state["trigger.last_pred"], torch.zeros_like(value))
    torch.testing.assert_close(state["trigger.has_pred"], torch.zeros(1, dtype=torch.bool))
    torch.testing.assert_close(state["trigger.seen_count"], torch.zeros(1, dtype=value.dtype))

    ctx = torch.zeros_like(value)
    _, _, first, _ = model.trigger(ctx, value, ctx, state, ctx[:, None])
    assert first["trigger.has_pred"].all()
    assert not first["trigger.last_pred"].requires_grad
    torch.testing.assert_close(first["trigger.last_pred"], value)
    assert all(torch.count_nonzero(t) == 0 for t in state.values())
    gate, logits, second, _ = model.trigger(ctx, value, ctx, first, ctx[:, None])
    assert first["trigger.seen_count"].item() == 1
    assert second["trigger.seen_count"].item() == 2
    # An identical second value has zero residual against the cached first value.
    radial = torch.sigmoid(-model.beta * model.thresholds())
    torch.testing.assert_close(gate, logits.sigmoid()[:, None] * radial * model.log_eta_s.sigmoid())


def test_hard_threshold_only_masks_ineligible_eval_writes() -> None:
    cfg = make_tiny_config(state_dim=2)
    model = build_plugin("m3_vanilla", cfg, hard_eval_threshold=0.5)
    ctx = torch.tensor([[-1., 0.], [0., 0.], [1., 0.]])
    state = model.init_state(3, ctx.device, ctx.dtype)
    with torch.no_grad():
        model.elig_net.weight.zero_()
        model.elig_net.weight[0, 0] = 1
        model.elig_net.bias.zero_()
    args = (ctx, torch.ones_like(ctx), ctx, state, ctx[:, None])
    train_gate, train_logits, _, _ = model.trigger(*args)
    assert (train_gate > 0).all()
    torch.testing.assert_close(train_logits, ctx[:, 0])

    gate, logits, _, _ = model.eval().trigger(*args)
    torch.testing.assert_close(logits, train_logits)
    assert (gate[0] == 0).all()
    torch.testing.assert_close(gate[1:], train_gate[1:])  # Includes equality at 0.5.
    model.hard_eval_threshold = 0.0
    torch.testing.assert_close(model.trigger(*args)[0], train_gate)


def test_scripted_features_match_eager_gate_and_gradients() -> None:
    torch.manual_seed(73)
    model = build(make_tiny_config(state_dim=8))
    k, v, ctx = (torch.randn(3, 8, requires_grad=True) for _ in range(3))
    slow = torch.randn(3, 8, 8, requires_grad=True)
    state = model.init_state(3, k.device, k.dtype)
    state["memory.slow"] = slow
    state["trigger.has_pred"][0] = True
    gate, raw, _, _ = model.trigger(k, v, ctx, state, k[:, None])

    pred = torch.bmm(slow, k.unsqueeze(-1)).squeeze(-1)
    scale = torch.maximum(v.abs(), pred.abs()).amax(-1, keepdim=True).clamp_min(1).detach()
    value, pred = v / scale, pred / scale
    denom = value.norm(dim=-1, keepdim=True) + pred.norm(dim=-1, keepdim=True) + 1e-6 / scale
    surprise = (2 * (value - pred).norm(dim=-1, keepdim=True) / denom).clamp(0, 2)
    missing = (~state["trigger.has_pred"]).float().unsqueeze(-1)
    logits = model.elig_net(torch.cat((ctx, surprise, missing), dim=1))
    radial = (model.beta.abs() * (surprise - model.thresholds())).sigmoid()
    expected = (logits.sigmoid() * radial * model.log_eta_s.sigmoid()).clamp(0, 1)
    torch.testing.assert_close(raw, logits.squeeze(-1), atol=1e-6, rtol=0)
    torch.testing.assert_close(gate, expected, atol=1e-6, rtol=0)
    inputs = (k, v, ctx, slow, *model.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(gate.sum(), inputs), torch.autograd.grad(expected.sum(), inputs),
        atol=1e-6, rtol=0,
    )
