"""CPU contract and causal behavior tests for the M3 Hegel trigger."""

from itertools import product

import pytest
import torch
from torch.nn import functional as F

from hegelkv.interface import build_plugin
from hegelkv.modules.m3_hegel import ROLE, FourStageCUSUMTrigger, _decision_relevance, build
from hegelkv.testing import assert_plugin_contract, make_tiny_config


@torch.no_grad()
def _set_head(head, bias, weights=None):
    head.bias.fill_(bias)
    head.weight.zero_()
    if weights is not None:
        head.weight[0] = torch.tensor(weights)


def test_contract():
    cfg = make_tiny_config()
    assert ROLE == "trigger"
    assert_plugin_contract(build(cfg), "trigger", cfg)


@pytest.mark.parametrize("cusum,decision,value", list(product((False, True), repeat=3))[1:])
def test_ablated_contract(cusum, decision, value):
    cfg = make_tiny_config()
    model = build(cfg, disable_cusum=cusum, disable_decision_rel=decision, disable_value_gate=value)
    assert_plugin_contract(model, "trigger", cfg)


def test_initial_state():
    cfg = make_tiny_config()
    model = build_plugin("m3_hegel", cfg)
    assert isinstance(model, FourStageCUSUMTrigger)
    state = model.init_state(3, torch.device("cpu"), torch.float64)
    assert {name: tuple(x.shape) for name, x in state.items()} == {
        "trigger.local_pred": (3, cfg.state_dim),
        "trigger.noise_ema": (3,),
        "trigger.cusum_s": (3,),
        "trigger.key_gram_diag": (3, cfg.state_dim),
        "trigger.has_pred": (3,),
    }
    assert state["trigger.has_pred"].dtype == torch.bool
    assert not state["trigger.has_pred"].any()
    assert (state["trigger.noise_ema"] > 0).all()


def test_ordered_double_flip_and_prefix_replay():
    model = build(make_tiny_config(state_dim=2), h_thr=100.0).eval()
    _set_head(model.direct_net, 30.0)
    _set_head(model.gain_net, -30.0)
    # Read standardized surprise directly through the fast gate.
    _set_head(model.fast_net, -5.0, [8.0, 0.0, 0.0, 0.0])
    a, b = torch.eye(2)
    keys = a.expand(1, 3, 2)
    values = torch.stack((a, b, a))[None]
    ctx = torch.zeros_like(values)
    probes = keys[:, :1]
    initial = model.init_state(1, keys.device, keys.dtype)
    initial["memory.slow"] = torch.outer(a, a)[None]
    gates, logits, final, aux = model.ordered_event_scan(keys, values, ctx, initial, probes)
    assert gates.shape == (1, 3, 2) and logits.shape == (1, 3) and aux.shape == ()
    assert gates[0, 0, 0] < 0.01
    assert (gates[0, 1:, 0] > 0.99).all()
    assert (gates[0, :, 1] > 0.99).all()

    # Inspect each exclusive cut, then resume the last edit from the B cut.
    for cut in (1, 2):
        prefix, _, state, _ = model.ordered_event_scan(
            keys[:, :cut], values[:, :cut], ctx[:, :cut], initial, probes
        )
        torch.testing.assert_close(prefix, gates[:, :cut])
        torch.testing.assert_close(state["memory.slow"] @ a, values[:, cut - 1])
    tail, _, resumed, _ = model.ordered_event_scan(
        keys[:, 2:], values[:, 2:], ctx[:, 2:], state, probes
    )
    torch.testing.assert_close(tail, gates[:, 2:])
    torch.testing.assert_close(resumed, final)
    torch.testing.assert_close(final["memory.slow"] @ a, a[None])
    torch.testing.assert_close(initial["memory.slow"] @ a, a[None])
    assert not initial["trigger.has_pred"].any()

    stale, _, _, _ = model.trigger(keys[:, 2], values[:, 2], ctx[:, 2], initial, probes)
    assert stale[0, 0] < 0.01


def test_isolated_spike_vs_three_sustained_ambiguous_events():
    model = build(make_tiny_config(state_dim=2))
    key = torch.tensor([[1.0, 0.0]]).expand(2, -1)
    ctx = torch.zeros_like(key)
    state = model.init_state(2, key.device, key.dtype)
    _, _, state, _ = model.trigger(key, 2 * key, ctx, state, key[:, None])
    spike = state["trigger.cusum_s"][0].item()
    values = torch.tensor([[0.0, 0.0], [2.0, 0.0]])
    for _ in range(2):
        gate, _, state, _ = model.trigger(key, values, ctx, state, key[:, None])
    isolated, sustained = state["trigger.cusum_s"]
    assert 0 < isolated < spike < sustained
    assert gate[0, 1] < gate[1, 1]


def test_current_shock_uses_only_lagged_noise():
    model = build(make_tiny_config(state_dim=2))
    k = torch.tensor([[1.0, 0.0]]).expand(3, -1)
    state = model.init_state(3, k.device, k.dtype)
    # The first two innovations are equal after standardization and below
    # the cap. The same large event under low prior noise saturates the cap.
    state["trigger.noise_ema"] = torch.tensor([0.5, 500_000.0, 0.5])
    v = torch.tensor([[1.0, 0.0], [1_000_000.0, 0.0], [1_000_000.0, 0.0]])
    _, _, new, _ = model.trigger(k, v, torch.zeros_like(k), state, k[:, None])
    torch.testing.assert_close(new["trigger.cusum_s"], torch.tensor([2., 2., 3.]) - model.kappa)
    torch.testing.assert_close(new["trigger.noise_ema"], torch.tensor([0.55, 550_000., 100_000.45]))
    torch.testing.assert_close(state["trigger.noise_ema"], torch.tensor([0.5, 500_000., 0.5]))


def test_local_prediction_discounts_only_explained_surprise():
    model = build(make_tiny_config(state_dim=2), h_thr=2.0)
    k = torch.tensor([[1.0, 0.0]]).expand(3, -1)
    state = model.init_state(3, k.device, k.dtype)
    state["trigger.has_pred"] = torch.tensor([True, True, False])
    state["trigger.local_pred"] = torch.tensor([[2.0, 0.0], [0.0, 0.0], [2.0, 0.0]])
    gate, _, new, _ = model.trigger(k, 2 * k, torch.zeros_like(k), state, k[:, None])
    assert 0 < new["trigger.cusum_s"][0] < new["trigger.cusum_s"][1]
    assert gate[0, 1] < gate[1, 1]
    torch.testing.assert_close(gate[1], gate[2])


def test_directional_support_uses_pre_event_gram():
    model = build(make_tiny_config(state_dim=2), disable_cusum=True).eval()
    _set_head(model.direct_net, -30.0)
    _set_head(model.gain_net, 0.0, [0, 0, 0, 1, 0, 0, 0, 0])
    k = torch.eye(2)
    state = model.init_state(2, k.device, k.dtype)
    state["trigger.key_gram_diag"][:, 0] = 3
    gate, _, new, _ = model.trigger(k, k, torch.zeros_like(k), state, k[:, None])
    expected = torch.sigmoid((torch.tensor([0.75, 0.0]) - model.c_w) / model.temperature)
    torch.testing.assert_close(gate[:, 1], expected)
    torch.testing.assert_close(new["trigger.key_gram_diag"], torch.tensor([[4., 0.], [3., 1.]]))


def test_probe_impact_distinguishes_reversal_common_shift_and_orthogonal_address():
    cfg = make_tiny_config(state_dim=2)
    model = build(cfg, h_thr=100.0).eval()
    _set_head(model.direct_net, -2.0, [0, 0, 1])
    a, b = torch.eye(2)
    k = a.expand(3, -1)
    # Both aligned updates have norm sqrt(2). Only the first reverses the winner.
    v = torch.stack((b, 2 * a + b, b))
    ctx = torch.zeros_like(k)
    state = model.init_state(3, k.device, k.dtype)
    state["memory.slow"] = torch.outer(a, a).expand(3, -1, -1)
    probes = torch.stack((a, b)).repeat(3, 1, 1)
    probes[2, 0] = b
    gate, _, updated, _ = model.trigger(k, v, ctx, state, probes)
    assert gate[0, 1] > gate[1, 1] > gate[2, 1]
    assert "memory.slow" not in updated
    ablated = build(cfg, disable_decision_rel=True, h_thr=100.0).eval()
    ablated.load_state_dict(model.state_dict())
    blind, _, _, _ = ablated.trigger(k, v, ctx, state, probes)
    empty, _, _, _ = model.trigger(k, v, ctx, state, probes[:, :0])
    torch.testing.assert_close(blind, empty)
    torch.testing.assert_close(blind[:, 1], gate[2, 1].expand(3))


def test_direct_bypasses_both_tests_and_resets_only_committed_eligible_row():
    model = build(make_tiny_config(state_dim=2), h_thr=100.0).eval()
    _set_head(model.elig_net, 1.0, [0, 4])
    _set_head(model.direct_net, 0.0, [30, 0, 0])
    _set_head(model.gain_net, -30.0)
    k = torch.tensor([[1.0, 0.0]]).expand(3, -1)
    ctx = torch.tensor([[1., 0.], [-1., 0.], [1., -1.]])
    state = model.init_state(3, k.device, k.dtype)
    state["trigger.cusum_s"].fill_(0.5)
    gate, raw, new, _ = model.trigger(k, k, ctx, state, k[:, None])
    torch.testing.assert_close(raw, torch.tensor([1., 1., -3.]))
    torch.testing.assert_close(gate[:, 1], torch.tensor([1., 0., 0.]))
    assert gate[2, 0] == 0
    torch.testing.assert_close(new["trigger.cusum_s"], torch.tensor([0., 1.25, 0.5]))
    for name in state:
        torch.testing.assert_close(new[name][2], state[name][2])


def test_persistent_commit_requires_both_updated_cusum_and_positive_net_gain():
    model = build(make_tiny_config(state_dim=2)).eval()
    _set_head(model.elig_net, 1.0)
    _set_head(model.direct_net, -30.0)
    _set_head(model.gain_net, 0.0, [0, 0, 0, 0, 0, 0, 10, 0])
    k = torch.tensor([[1.0, 0.0]]).expand(3, -1)
    ctx = torch.tensor([[1., 0.], [1., 0.], [-1., 0.]])
    state = model.init_state(3, k.device, k.dtype)
    state["trigger.cusum_s"] = torch.tensor([3.5, 0., 3.5])
    gate, _, new, _ = model.trigger(k, k, ctx, state, k[:, None])
    # Only the first row has enough evidence and a benefit above cost.
    assert gate[0, 1] > 0.5
    assert (gate[1:, 1] < 0.01).all()
    torch.testing.assert_close(new["trigger.cusum_s"], torch.tensor([0., 0.75, 4.25]))


@pytest.mark.parametrize("disable_cusum", [False, True])
@pytest.mark.parametrize("disable_value_gate", [False, True])
def test_soft_admission_and_independent_ablations(disable_cusum, disable_value_gate):
    model = build(
        make_tiny_config(state_dim=2), h_thr=1.0,
        disable_cusum=disable_cusum, disable_value_gate=disable_value_gate,
    )
    _set_head(model.elig_net, -1.0)
    _set_head(model.fast_net, 0.0)
    _set_head(model.direct_net, 0.0)
    _set_head(model.gain_net, 0.0)
    k = torch.tensor([[1., 0.]])
    state = model.init_state(1, k.device, k.dtype)
    state["trigger.cusum_s"].fill_(1.0)
    gate, raw, new, _ = model.trigger(k, torch.zeros_like(k), k, state, k[:, None])
    s = torch.tensor([0.0 if disable_cusum else 0.75])
    torch.testing.assert_close(new["trigger.cusum_s"], s)
    persist = 1.0 if disable_cusum else torch.sigmoid((s - model.h_thr) / model.temperature)
    value = 1.0 if disable_value_gate else torch.sigmoid(-model.c_w / model.temperature)
    torch.testing.assert_close(gate[:, 0], raw.sigmoid() * 0.5)
    torch.testing.assert_close(gate[:, 1], raw.sigmoid() * (0.5 + 0.5 * persist * value))


def test_scan_gradients_through_probes_memory_and_all_trainable_heads():
    torch.manual_seed(17)
    model = build(make_tiny_config(state_dim=4))
    k, v, ctx = (torch.randn(2, 3, 4, requires_grad=True) for _ in range(3))
    probes = torch.randn(2, 3, 2, 4, requires_grad=True)
    state = model.init_state(2, k.device, k.dtype)
    slow = torch.randn(2, 4, 4, requires_grad=True)
    state["memory.slow"] = slow
    gates, raw, final, aux = model.ordered_event_scan(k, v, ctx, state, probes)
    assert ((0 <= gates) & (gates <= 1)).all()
    targets = torch.tensor([[0., 1., 0.], [1., 0., 1.]])
    loss = gates.sum() + F.binary_cross_entropy_with_logits(raw, targets) + aux
    loss.backward()
    for tensor in (k, v, ctx, probes, slow, *model.parameters()):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0
    assert final["memory.slow"].requires_grad


def test_batched_probe_ranking_matches_separate_topk_values_and_gradients():
    torch.manual_seed(137)
    key, residual = (torch.randn(3, 8, requires_grad=True) for _ in range(2))
    slow = torch.randn(3, 8, 8, requires_grad=True)
    with torch.no_grad():
        slow[0].zero_()
    probes = torch.randn(3, 4, 8, requires_grad=True)
    inputs = key, residual, slow, probes
    actual = _decision_relevance(*inputs, alpha=0.7)

    # Replay the two original rankings, including a tie for the old winner.
    shift = 0.7 * (probes * key[:, None]).sum(-1, keepdim=True) * residual[:, None]
    norms = shift.norm(dim=-1)
    impact = 0.5 * (norms.amax(1) + norms.mean(1))
    before = probes @ slow.transpose(1, 2)
    after = before + shift
    old, winners = before.topk(2)
    new, rivals = after.topk(2)
    incumbent = winners[..., 0]
    rival = torch.where(rivals[..., 0] == incumbent, new[..., 1], new[..., 0])
    gap = old[..., 0] - old[..., 1]
    new_gap = after.gather(-1, incumbent.unsqueeze(-1)).squeeze(-1) - rival
    impact = impact + ((new_gap - gap).abs() / (1 + gap)).amax(1)
    expected = impact / (1 + impact)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), inputs), torch.autograd.grad(expected.sum(), inputs),
        atol=1e-6, rtol=0,
    )
