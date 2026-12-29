"""CPU tests for training, evaluation and native arm construction."""
from __future__ import annotations

import inspect
import json
import math
import random
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from hegelkv import interface, train_eval
from hegelkv.interface import ForwardResult, Kind, Trace
from hegelkv.metrics import (
    TelemetryAccumulator,
    compute_summary_metrics,
    edge_single_summary,
    interchange_summary,
    pareto_hypervolume_3d,
    r3_causal_contrast,
    worst_goal_floor,
)
from hegelkv.testing import make_dummy_public_batch, make_tiny_config, make_zero_telemetry


def test_reduce_telemetry_by_count_and_peak() -> None:
    acc = TelemetryAccumulator()
    for queries, reads, route, local, confidence in [(2, 2, 8, 3, 0.25), (6, 46, 4, 16, 0.75)]:
        tel = make_zero_telemetry()
        tel.totals["queries"].fill_(queries)
        tel.totals["token_reads"].fill_(reads)
        tel.totals["read_bytes"].fill_(2**55 + queries)
        tel.peaks["joint_route"].fill_(route)
        tel.peaks["joint_local"].fill_(local)
        tel.peaks["executed_tile"].fill_(32)
        tel.extra["confidence"] = torch.tensor(confidence)
        tel.extra["trunc_err"] = torch.tensor(queries - 1)
        acc.update(tel)

    assert acc.totals["queries"] == 8
    assert acc.totals["token_reads"] == 48
    assert acc.totals["read_bytes"] == 2**56 + 8
    assert acc.peaks["joint_route"] == 8
    assert acc.peaks["joint_local"] == 16
    metrics = compute_summary_metrics(acc, b0_joint_route=64)
    assert metrics["mean_tokens_read"] == 6
    assert metrics["confidence"] == 0.625
    assert metrics["trunc_err"] == 6
    assert metrics["max_width_envelope"] == 16
    assert metrics["block_shrink_ratio"] == 4
    assert metrics["depth_mean"] == metrics["depth_std"] == 0
    assert all(math.isfinite(x) for x in metrics.values())

    # Two terminals at depths 1 and 3.
    tel = make_zero_telemetry()
    tel.totals["queries"].fill_(2)
    tel.totals["terminal_count"].fill_(2)
    tel.totals["terminal_depth_sum"].fill_(4)
    tel.totals["terminal_depth_sq_sum"].fill_(10)
    acc.update(tel)
    metrics = compute_summary_metrics(acc)
    assert metrics["depth_mean"] == 2
    assert metrics["depth_std"] == 1


def test_pareto_volume_and_floor() -> None:
    assert pareto_hypervolume_3d([]) == 0
    assert pareto_hypervolume_3d([(1, 1, 1)]) == 1
    points = [(0.5, 1, 1), (1, 0.5, 1)]
    assert pareto_hypervolume_3d(points) == 0.75
    # A third box leaves only the upper octant uncovered. Redundant boxes add nothing.
    points.extend([(1, 1, 0.5), (0.25, 0.5, 0.5), points[0]])
    assert pareto_hypervolume_3d(points) == 0.875
    assert worst_goal_floor(points) == 0.5


def test_r3_causal_contrast() -> None:
    metrics = r3_causal_contrast(
        torch.tensor([True, True, False, True]),
        torch.tensor([False, True, False, False]),
        torch.tensor([True, False, False, True]),
    )
    assert metrics == {
        "live_change_rate": 0.75, "copy_spurious_rate": 0.25,
        "causal_contrast": 0.5, "joint_exact_rate": 0.5,
    }


def _predictions(pred: torch.Tensor) -> ForwardResult:
    logits = nn.functional.one_hot(pred, num_classes=3).float()
    tel = make_zero_telemetry()
    tel.totals["queries"].fill_(pred.shape[0] * pred.shape[1])
    return ForwardResult(logits, None, None, None, torch.zeros(()), tel)


def test_r3_matches_crossed_edits_and_scores_controls_jointly() -> None:
    public = make_dummy_public_batch(make_tiny_config(n_slots=1, n_classes=3), n_queries=12)
    # D,E,F,B at each source state, then E,B again with the local edit.
    branch = torch.tensor([2, 1, 3, 0, 1, 0] * 2).repeat(2, 1)
    source = torch.tensor([0] * 6 + [1] * 6).repeat(2, 1)
    local = torch.tensor([0, 0, 0, 0, 1, 1] * 2).repeat(2, 1)
    live = branch < 2
    live[1] = False
    answers = (source * live + local * (live | (branch == 0))).unsqueeze(-1)
    targets = SimpleNamespace(
        answers=answers, slot_mask=answers != -100, is_public=public.valid, slice_id=branch,
        meta={"crossed_sl": torch.stack((source, local), -1), "live_vs_copy": live},
    )
    pred = answers.clone()
    pred[1, 6, 0] = 1  # A spurious flip on D invalidates the whole pair.
    cell = train_eval._Evaluation("r3")
    cell.update(public, targets, _predictions(pred))
    metrics = cell.summary()
    assert metrics["live_count"] == metrics["copy_count"] == 4
    assert metrics["causal_contrast"] == metrics["r3_causal_contrast"] == 1
    assert metrics["joint_exact_rate"] == 0


def test_r5_hypervolume_uses_separate_preferences() -> None:
    public = make_dummy_public_batch(make_tiny_config(n_classes=3), n_queries=6)
    answers = torch.zeros(2, 6, 4, dtype=torch.long)
    answers[..., 1:][public.goal_id != 0] = -100
    targets = SimpleNamespace(
        answers=answers, slot_mask=answers != -100, is_public=public.goal_id != 0,
        slice_id=torch.zeros_like(public.goal_id),
    )
    cell = train_eval._Evaluation("r5")
    for pref, missed_goal, slot in [([1, 0, 0], 1, 0), ([0, 1, 0], 0, 3)]:
        public.preference.copy_(torch.tensor(pref))
        pred = torch.zeros_like(answers)
        pred[0, missed_goal::3, slot] = 1
        cell.update(public, targets, _predictions(pred))
    metrics = cell.summary()
    assert metrics["goal_accuracy"] == [0.75, 0.75, 1.0]
    assert metrics["pareto_hypervolume_3d"] == 0.75  # Boxes (1,.5,1) and (.5,1,1)
    assert metrics["worst_goal_floor"] == 0.5
    assert metrics["rand50_pareto_hv"] == 0.25
    assert metrics["rand50_worst_floor"] == 0.5


def test_private_metrics_distinguish_page_record_type_and_exact() -> None:
    public = make_dummy_public_batch(make_tiny_config(n_classes=3), n_queries=3)
    gold = torch.tensor([[1, 1, -1], [4, 0, -1]])
    answers = torch.zeros(2, 3, 4, dtype=torch.long)
    answers[:, 2, 1:] = -100
    targets = SimpleNamespace(
        answers=answers, slot_mask=answers != -100, is_public=gold < 0,
        gold_pages=gold, slice_id=public.goal_id,
    )
    # Four private probes. The last three miss their type, record and page respectively.
    pred = torch.zeros_like(answers)
    pred[0, 1, 0] = pred[1, 0, 3] = pred[1, 1, 0] = 1
    result = _predictions(pred)
    result.telemetry.extra.update(
        paid_pages=torch.tensor([[[2, 1], [1, 3], [-1, -1]], [[3, 4], [3, 4], [0, 3]]]),
        record_page=torch.tensor([[1, 1, -1], [3, 3, 3]]),
        type_private=torch.tensor([[True, False, True], [True, True, False]]),
    )
    cell = train_eval._Evaluation("r1")
    cell.update(public, targets, result)
    metrics = cell.summary()
    assert metrics["pg_hit_rate"] == 3 / 4
    assert metrics["record_given_pg_hit"] == 2 / 3
    assert metrics["type_acc"] == 4 / 6
    assert metrics["priv_given_pg_hit"] == 1 / 3
    assert metrics["priv_given_type_record"] == 1.0
    assert "paid_pages" not in metrics["telemetry"]["extra"]


def test_interchange_distinguishes_redirects_and_collateral_flips() -> None:
    host = torch.tensor([0, 0, 0, 0, 0])
    metrics = interchange_summary(host, torch.tensor([1, 0, 0, 0, 1]), host, torch.tensor([1, 1, 0, 0, 0]))
    assert metrics["redirect_rate"] == 0.5
    assert metrics["collateral_flip_rate"] == pytest.approx(1 / 3)
    assert metrics["exact_match"] == pytest.approx(3 / 5)


def test_single_edge_redirect_requires_correct_host_and_separates_df() -> None:
    metrics = edge_single_summary(
        host=torch.tensor([0, 0, 1, 0, 0, 0, 0]),
        hybrid=torch.tensor([1, 0, 1, 0, 1, 0, 1]),
        labels=torch.tensor([0, 0, 0, 0, 0, 0, -100]),
        expected=torch.tensor([1, 1, 1, 0, 0, 0, -100]),
        branch=torch.tensor([0, 1, 1, 0, 2, 3, 3]),
    )
    assert metrics["eligible_changed"] == 3
    assert metrics["host_correct_changed"] == 2
    assert metrics["redirect_rate"] == 0.5
    assert metrics["collateral_flip_rate"] == 1 / 3
    assert metrics["df_collateral_flip_rate"] == 0.5


@torch.no_grad()
def test_interchange_crosses_archives_and_sham_rotates_scenes(monkeypatch) -> None:
    from hegelkv.bench_suite import sample_batch

    torch.manual_seed(1)
    cfg = make_tiny_config(vocab_size=512, n_classes=256)
    batch = sample_batch("r1", batch_pairs=2, seq_len=256, cfg=cfg, seed=7, split="test")
    model = train_eval.build_arm("b0_flat", cfg).eval()
    # Inspect the memory-sensitive public output. A hard copy from the same
    # physical page would legitimately stay identical under a sham state swap.
    model.mode_gate.weight.zero_()
    model.mode_gate.bias.fill_(-12)
    cell = train_eval._Evaluation("r1")
    pred, labels = cell.update(batch.public, batch.targets, model(batch.public))
    compute = model.compute_interchange

    def check(host, donor, *, mode):
        assert torch.equal(host.cut, donor.cut)
        assert torch.equal(host.tokens, batch.public.tokens)
        result = compute(host, donor, mode=mode)
        if mode == "sham":
            order = torch.arange(4).roll(2)
            unrelated = train_eval._rows(donor, order)
            expected = compute(host, unrelated, mode="state")
            torch.testing.assert_close(result["sham"], expected["state"])
            for changed, original in (("kv", "identity"), ("state+kv", "state"), ("sham", "identity")):
                assert (result[changed] != result[original]).flatten(1).any(1).all()
        return result

    monkeypatch.setattr(model, "compute_interchange", check)
    cell.interchange(model, batch.public, pred, labels, 2, seed=19)
    assert cell.swap_pairs == 2 and cell.unaligned_pairs == 0
    donors = sample_batch(
        "r1", batch_pairs=2, seq_len=256, cfg=cfg, seed=19, split="test", align_to=batch.public,
    )
    expected = donors.targets.answers[torch.tensor([1, 0, 3, 2])].flatten(0, 1)
    assert torch.equal(cell.columns["donor"][0], expected)

    # The original split-halves layout makes a two-row roll reconstruct
    # the host exactly. The sham must find the other aligned scene.
    order = torch.tensor([0, 2, 1, 3])
    host = train_eval._rows(batch.public, order)
    donor = train_eval._rows(batch.public, order ^ 1)
    assert torch.equal(donor.tokens.roll(2, 0), host.tokens)
    result = compute(host, donor, mode="sham")
    assert (result["sham"] != result["identity"]).flatten(1).any(1).all()


def _trace(ids: torch.Tensor) -> Trace:
    valid = ids >= 0
    return Trace(
        ids=ids, kind=torch.full_like(ids, Kind.LEAF), valid=valid,
        scores=torch.zeros_like(ids, dtype=torch.float32).masked_fill(~valid, -torch.inf).requires_grad_(),
        chosen=torch.zeros_like(valid), cost=torch.zeros(*ids.shape, 2),
    )


@pytest.mark.parametrize("topology, left, right", [
    ("executor", 8, 9),
    ("m2_vanilla", 6, 32),
    ("m2_hegel", 4 << 24, (1 << 48) + (4 << 24) + 4),
])
def test_internal_route_spans(topology, left, right) -> None:
    cfg = make_tiny_config()
    public = make_dummy_public_batch(cfg, batch_size=1, seq_len=256, n_queries=1)
    # Two four-page subtrees, a physical leaf, and a stop on the left.
    trace = _trace(torch.tensor([[[[left, right, 2, left]]]]))
    trace.kind[:] = torch.tensor([Kind.CHILD, Kind.CHILD, Kind.LEAF, Kind.STOP])
    spans = train_eval._candidate_spans(trace, cfg, public, topology)
    assert spans.tolist() == [[[[[0, 64], [64, 128], [32, 48], [-1, -1]]]]]
    loss = train_eval._route_loss(trace, torch.tensor([[[[36, 39]]]]), cfg.page, spans)
    assert loss.item() == pytest.approx(math.log(2))
    loss.backward()
    torch.testing.assert_close(trace.scores.grad.flatten(), torch.tensor([-.25, .25, -.25, .25]))


@pytest.mark.parametrize("compact", [False, True])
def test_total_loss_masks_and_normalizes_per_query(compact: bool) -> None:
    cfg = make_tiny_config(n_slots=2, n_classes=2, page=16)
    targets = SimpleNamespace(
        answers=torch.tensor([[[1, 1], [0, -100]]]),
        slot_mask=torch.tensor([[[True, False], [True, True]]]),
        accept_spans=torch.tensor([[[[15, 17], [-1, -1]], [[16, 32], [-1, -1]]]]),
        event_labels=torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
    )
    trace = _trace(torch.tensor([[[[0, 1, 2], [1, 2, -1]], [[0, 1, 2], [2, 0, -1]]]]))
    logits = torch.tensor([0.0, math.log(3)]).repeat(1, 2, 2, 1).requires_grad_()
    events = math.log(3) * torch.tensor([[1.0, -1.0, 0.0]] if compact else [[-1.0, -1.0, -1.0, 1.0]])
    pos = torch.tensor([[3, 1, -1]]) if compact else None
    aux = torch.tensor(0.125, requires_grad=True)
    result = ForwardResult(logits, trace, events.requires_grad_(), pos, aux, make_zero_telemetry())
    loss = train_eval.compute_total_loss(result, targets, cfg)

    # Two supervised steps for query 0, one for query 1. The last slate misses.
    route = (math.log(3 / 2) + math.log(2) + math.log(3)) / 2
    ce = (math.log(4 / 3) + math.log(4)) / 2
    assert loss.item() == pytest.approx(ce + 0.3 * route + 0.2 * math.log(4 / 3) + 0.125)
    loss.backward()
    for tensor in (logits, trace.scores, events, aux):
        assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0
    assert logits.grad[:, :, 1].count_nonzero() == 0
    assert trace.scores.grad[0, 1, 1].count_nonzero() == 0
    if compact:
        assert events.grad[0, -1] == 0


@pytest.mark.parametrize("capacity", [0, 3])
def test_empty_slate_and_masked_slots(capacity: int) -> None:
    cfg = make_tiny_config(n_slots=1, n_classes=2)
    targets = SimpleNamespace(
        answers=torch.zeros(1, 1, 1, dtype=torch.long),
        slot_mask=torch.zeros(1, 1, 1, dtype=torch.bool),
        accept_spans=torch.tensor([[[[0, cfg.page]]]]),
    )
    trace = _trace(torch.full((1, 1, 1, capacity), -1))
    logits = torch.full((1, 1, 1, 2), -torch.inf, requires_grad=True)
    result = ForwardResult(logits, trace, None, None, torch.zeros(()), make_zero_telemetry())
    loss = train_eval.compute_total_loss(result, targets, cfg)
    assert loss.item() == 0.0
    loss.backward()
    assert logits.grad.count_nonzero() == 0
    assert trace.scores.grad is None or trace.scores.grad.count_nonzero() == 0


@pytest.mark.parametrize("alternatives", [False, True])
def test_role_coverage_keeps_separate_required_decisions(alternatives: bool) -> None:
    cfg = make_tiny_config(n_slots=1, n_classes=2)
    trace = _trace(torch.tensor([[[[0, 1, 2]]]]))
    spans = torch.tensor([[[[0, 16], [16, 32], [64, 80], [32, 48]]]])
    required = torch.tensor([[[True, True, True, False]]])
    # The third role is missing from this slate. The fourth is optional.
    roles = spans
    if alternatives:
        roles = torch.stack((spans, torch.full_like(spans, -1)), -2)
        roles[0, 0, 0, 1] = spans[0, 0, 3]  # The first role accepts either page 0 or 2.
    targets = SimpleNamespace(
        answers=torch.zeros(1, 1, 1, dtype=torch.long), slot_mask=torch.ones(1, 1, 1, dtype=torch.bool),
        accept_spans=spans, event_labels=None, meta={"role_spans": roles, "role_required": required},
    )
    result = ForwardResult(torch.zeros(1, 1, 1, 2), trace, None, None, torch.zeros(()), make_zero_telemetry())
    loss = train_eval.compute_total_loss(result, targets, cfg, lambda_route=1.0)
    assert loss.item() == pytest.approx(math.log(2) + math.log(3) - alternatives * math.log(2) / 2)
    loss.backward()
    expected = [1 / 12, -1 / 6, 1 / 12] if alternatives else [-1 / 6, -1 / 6, 1 / 3]
    torch.testing.assert_close(trace.scores.grad.flatten(), torch.tensor(expected))


def test_r5_goal_loss_normalizes_slots_and_matches_goals_by_cut() -> None:
    cfg = make_tiny_config(n_classes=2)
    public = make_dummy_public_batch(cfg, batch_size=1, n_queries=6)
    cut = torch.tensor([[40, 96, 96, 40, 96, 40]])
    goal = torch.tensor([[2, 0, 1, 1, 2, 0]])
    preference = torch.tensor([[0., 0., 1.], [.3, .2, .5]])[(cut == 96).long()]
    public = replace(public, cut=cut, goal_id=goal, preference=preference)
    slots = (goal[..., None] == 0) | (torch.arange(4) == 0)
    targets = SimpleNamespace(
        regime="r5", answers=torch.zeros_like(slots, dtype=torch.long), slot_mask=slots,
        accept_spans=None, event_labels=None, meta={},
    )
    # Request i has per-slot CE log(i+2). Each cut contributes one weighted mean.
    odds = torch.arange(1., 7.)
    logits = torch.stack((torch.zeros_like(odds), odds.log()), -1)
    logits = logits[None, :, None].expand(1, 6, 4, 2).clone().requires_grad_()
    result = ForwardResult(logits, None, None, None, torch.zeros(()), make_zero_telemetry())
    loss = train_eval.compute_total_loss(result, targets, cfg, public=public, use_r5_goal_loss=True)
    w = 0.9 * preference.gather(-1, goal[..., None]).squeeze(-1) + 0.1 / 3
    torch.testing.assert_close(loss, (odds.log1p() * w).sum() / 2)
    loss.backward()
    assert not logits.grad[~slots].any()
    assert (logits.grad[slots].abs().sum(-1) > 0).all()


def test_checkpoint_roundtrip(tmp_path) -> None:
    model = nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    path = tmp_path / "ckpt_latest.pt"
    train_eval.save_checkpoint(path, model, optimizer, step=7, elapsed_sec=12.25)
    expected_python = random.random()
    expected_numpy = np.random.random()
    expected_torch = torch.rand(4)

    restored = nn.Linear(2, 1)
    new_optimizer = torch.optim.AdamW(restored.parameters())
    assert train_eval.load_checkpoint(path, restored, new_optimizer) == (7, 12.25)
    assert random.random() == expected_python
    assert np.random.random() == expected_numpy
    assert torch.equal(torch.rand(4), expected_torch)
    assert new_optimizer.param_groups[0]["lr"] == 0.01
    for actual, expected in zip(restored.parameters(), model.parameters()):
        assert torch.equal(actual, expected)
        for key, value in optimizer.state[expected].items():
            assert torch.equal(new_optimizer.state[actual][key], value)


def test_build_arm_plugins(monkeypatch) -> None:
    cfg = make_tiny_config()
    monkeypatch.setattr(interface, "build_plugin", lambda slug, cfg, **flags: (slug, flags))
    executor = SimpleNamespace(HegelKVExecutor=lambda cfg, **roles: roles)
    monkeypatch.setitem(sys.modules, "hegelkv.executor", executor)
    single = train_eval.build_arm("m2_vanilla", cfg, {"disable_edges": True})
    assert single["topology"] == ("m2_vanilla", {"disable_edges": True})
    assert "enable_lateral_scaffold" not in single
    for slug in ("m4_vanilla", "m4_hegel"):
        geometry = train_eval.build_arm(slug, cfg)
        assert geometry == {"geometry": (slug, {}), "enable_lateral_scaffold": slug == "m4_hegel"}
    unified = train_eval.build_arm("m6_unified", cfg)
    assert "enable_lateral_scaffold" not in unified
    for i, role in enumerate(interface.ROLES, start=1):
        assert unified[role] == (f"m{i}_hegel", {})
    custom = train_eval.build_arm("m6_unified", cfg, {"components": ["m1_vanilla", "m4_hegel"]})
    assert custom["memory"] == ("m1_vanilla", {})
    assert custom["geometry"] == ("m4_hegel", {})
    assert custom["enable_lateral_scaffold"] is True
    assert "trigger" not in custom


@pytest.mark.parametrize("euclidean", [False, True])
def test_m4_hegel_proposes_from_bounded_visible_edge_bank(euclidean: bool) -> None:
    cfg = make_tiny_config(degree=2)
    pages = torch.randn(2, 16, cfg.state_dim)
    complete = torch.arange(16) < torch.tensor([[16], [9]])
    directory = train_eval.build_arm("m4_hegel", cfg, {"euclidean_bridge": euclidean}).topology
    bank, edges, _ = directory.index(pages, complete)
    assert edges is not None
    assert edges.live.shape == (*bank.ids.shape, cfg.degree)
    row, recipient, slot = edges.live.nonzero(as_tuple=True)
    donor, dst = edges.endpoints[row, recipient, slot].unbind(-1)
    assert torch.equal(dst, recipient)
    assert (donor < dst).any() and (donor > dst).any()
    for endpoint in (donor, dst):
        assert (bank.ids[row, endpoint] >= 0).all()
        assert (bank.span[row, endpoint, 1] <= complete.sum(1)[row] * cfg.page).all()
    frontier = (bank.ids >= 0).nonzero()
    q = torch.zeros(len(frontier), cfg.state_dim)
    slate = directory.propose(bank, edges, frontier, q)
    edge = (slate.kinds == Kind.EDGE) & slate.valid
    assert edge.sum(1).max() == cfg.degree
    assert torch.equal(edge, slate.edge_params["is_edge"])
    assert {"anchor_a", "anchor_b", "err", "err_eps", "lip_L", "scale", "shift"} <= slate.edge_params.keys()
    disabled = replace(edges, live=torch.zeros_like(edges.live))
    after = directory.propose(bank, disabled, frontier, q)
    assert not (after.valid & (after.kinds == Kind.EDGE)).any()
    assert (after.valid & (after.kinds == Kind.CHILD)).any()


def test_m4_vanilla_is_vertical_only() -> None:
    cfg = make_tiny_config()
    directory = train_eval.build_arm("m4_vanilla", cfg).topology
    bank, edges, _ = directory.index(torch.randn(1, 16, cfg.state_dim), torch.ones(1, 16, dtype=torch.bool))
    assert edges is None
    frontier = (bank.ids >= 0).nonzero()
    slate = directory.propose(bank, edges, frontier, torch.zeros(len(frontier), cfg.state_dim))
    assert not (slate.valid & (slate.kinds == Kind.EDGE)).any()
    assert (slate.valid & (slate.kinds == Kind.CHILD)).any()


def test_auto_amp(monkeypatch) -> None:
    assert train_eval._resolve_amp(torch.device("cpu"), "auto") == "none"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (7, 5))
    assert train_eval._resolve_amp(torch.device("cuda"), "auto") == "fp16"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 0))
    assert train_eval._resolve_amp(torch.device("cuda"), "auto") == "bf16"


@pytest.mark.parametrize("regime,variant", [("r5", "packed"), ("r3", "compact")])
def test_cli_two_phase_smoke(tmp_path, monkeypatch, regime, variant) -> None:
    from hegelkv import bench_suite

    calls, updates = [], []
    sample = bench_suite.sample_batch

    def sample_batch(regime, *, variant="native", curriculum_phase=None, **kwargs):
        calls.append((kwargs["split"], kwargs["seq_len"], kwargs["seed"], variant, curriculum_phase))
        assert kwargs["cfg"].top_pages == 2
        options = {"variant": variant, "curriculum_phase": curriculum_phase}
        kwargs.update({k: v for k, v in options.items() if k in inspect.signature(sample).parameters})
        return sample(regime, **kwargs)

    unscale = torch.amp.GradScaler.unscale_
    clip = nn.utils.clip_grad_norm_

    def check_unscale(scaler, optimizer):
        updates.append("unscale")
        return unscale(scaler, optimizer)

    def check_clip(parameters, max_norm, **kwargs):
        updates.append(max_norm)
        return clip(parameters, max_norm, **kwargs)

    monkeypatch.setattr(bench_suite, "sample_batch", sample_batch)
    monkeypatch.setattr(torch.amp.GradScaler, "unscale_", check_unscale)
    monkeypatch.setattr(nn.utils, "clip_grad_norm_", check_clip)
    args = [
        "--arm", "b0_flat", "--regime", regime, "--device", "cpu", "--seed", "3",
        "--width", "16", "--state-dim", "8", "--variant", variant, "--top-pages", "2",
        "--phases", "1:256:direct,1:512:one_hop", "--steps", "99", "--train-len", "1024",
        "--grad-clip", "0.75", "--lambda-route", "0.8", "--lambda-event", "0.1", "--r5-goal-loss",
        "--batch-pairs", "1", "--eval-lens", "256", "--eval-pairs", "1", "--eval-split", "dev",
        "--interchange-pairs", "0", "--ckpt-dir", str(tmp_path),
    ]
    parsed = train_eval._parse_args(args)
    assert parsed.steps == 2 and parsed.train_len == 512
    assert parsed.r5_goal_loss and parsed.grad_clip == 0.75 and parsed.top_pages == 2
    assert parsed.lambda_route == 0.8 and parsed.lambda_event == 0.1
    train_eval.main(args)
    assert calls[:2] == [
        ("train", 256, 3 << 32, variant, "direct" if regime == "r3" else None),
        ("train", 512, (3 << 32) + 1, variant, "one_hop" if regime == "r3" else None),
    ]
    assert calls[2][:4] == ("dev", 256, (3 << 32) + 1_000_000, variant)
    assert updates == ["unscale", 0.75, "unscale", 0.75]
    state = torch.load(tmp_path / "ckpt_latest.pt", weights_only=True)
    assert state["step"] == 2
    assert max(s["step"] for s in state["optimizer"]["state"].values()) == 2
    report = json.loads((tmp_path / "results.json").read_text())
    assert report["config"]["top_pages"] == 2
    metrics = report["eval_results"]["256"][regime]
    if regime == "r5":
        for key in ("pg_hit_rate", "priv_given_pg_hit", "type_acc", "rand50_pareto_hv", "rand50_worst_floor"):
            assert 0 <= metrics[key] <= 1
    else:
        assert metrics["r3_causal_contrast"] == metrics["live_change_rate"] - metrics["copy_spurious_rate"]
    for key in ("trunc_cycle", "trunc_hops", "trunc_err", "trunc_depth_fuse"):
        assert metrics[key] == 0


def test_cli_diagnostic_prefix_and_resume(tmp_path, monkeypatch, capsys) -> None:
    output = tmp_path / "metrics.json"
    diagnostic = tmp_path / "metrics.diag_64.json"
    eval_pairs = 0

    def sample_batch(regime, *, batch_pairs, seq_len, cfg, seed, split, device, align_to=None):
        public = make_dummy_public_batch(cfg, 2 * batch_pairs, seq_len, 1, seed=seed, device=device)
        answers = torch.zeros(2 * batch_pairs, 1, cfg.n_slots, dtype=torch.long)
        targets = SimpleNamespace(
            regime=regime, answers=answers, slot_mask=torch.ones_like(answers, dtype=torch.bool),
            accept_spans=torch.full((2 * batch_pairs, 1, 1, 2), -1),
            gold_pages=torch.full_like(public.cut, -1), event_labels=torch.zeros(2 * batch_pairs, seq_len),
            is_public=public.valid, slice_id=public.goal_id, meta={},
        )
        return SimpleNamespace(public=public, targets=targets)

    class TinyModel(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.bias = nn.Parameter(torch.zeros(cfg.n_slots, cfg.n_classes))

        def forward(self, batch, **kwargs):
            nonlocal eval_pairs
            batch.check_shapes()
            bias = self.bias
            if self.training:
                # Resume must restore the RNG used in a stochastic forward.
                bias = bias + torch.rand_like(bias)
            else:
                if eval_pairs:
                    assert diagnostic.is_file()
                eval_pairs += batch.valid.shape[0] // 2
            tel = make_zero_telemetry()
            tel.totals["queries"].copy_(batch.valid.sum())
            logits = bias.expand(*batch.valid.shape, -1, -1)
            return ForwardResult(logits, None, None, None, torch.zeros(()), tel)

        def compute_interchange(self, host, donor, *, mode):
            assert diagnostic.is_file()
            assert torch.equal(host.cut, donor.cut)
            assert not torch.equal(host.tokens.flip(0), donor.tokens)
            return {"logits": self.bias.expand(*host.valid.shape, -1, -1)}

    bench = SimpleNamespace(sample_batch=sample_batch, REGIMES=("r1", "r2", "r3", "r4", "r5"))
    monkeypatch.setitem(sys.modules, "hegelkv.bench_suite", bench)
    baselines = SimpleNamespace(build_b0_flat=TinyModel, build_b1_symtree=TinyModel)
    monkeypatch.setitem(sys.modules, "hegelkv.baselines", baselines)
    args = [
        "--arm", "b0_flat", "--regime", "r1", "--seed", "42", "--device", "cpu",
        "--train-len", "256", "--eval-lens", "256", "--batch-pairs", "2",
        "--eval-pairs", "3", "--diag-prefix-pairs", "1", "--interchange-pairs", "1",
        "--ckpt-dir", str(tmp_path), "--output-json", str(output),
    ]
    checkpoint = tmp_path / "ckpt_latest.pt"
    train_eval.main([*args, "--steps", "1"])
    assert "SCHEDULEURM_PROGRESS step=1/1 loss=" in capsys.readouterr().out
    assert checkpoint.is_file()
    assert eval_pairs == 3
    for path, pairs in [(diagnostic, 1), (output, 3)]:
        report = json.loads(path.read_text())
        assert report["eval_pairs"] == pairs
        result = report["eval_results"]["256"]["r1"]
        assert result["pairs"] == pairs
        assert result["telemetry"]["totals"]["queries"] == 2 * pairs
        assert result["accuracy"] == 1.0
        if path == output:
            assert result["interchange_pairs"] == 1
            assert result["interchange"]["state"]["exact_match"] == 1.0
            assert result["interchange"]["identity"]["collateral_flip_rate"] == 0.0

    train_eval.main([*args, "--steps", "2", "--resume-from", str(checkpoint)])
    resumed = torch.load(checkpoint, weights_only=True)
    train_eval.main([*args, "--steps", "2"])
    continuous = torch.load(checkpoint, weights_only=True)
    assert resumed["step"] == continuous["step"] == 2
    for key in ("model", "optimizer"):
        torch.testing.assert_close(resumed[key], continuous[key], atol=0, rtol=0)
