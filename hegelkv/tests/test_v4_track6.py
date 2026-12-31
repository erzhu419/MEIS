"""Deterministic CPU checks of the Track 6 hook, streams and native training path."""
import json
import math
from pathlib import Path
import subprocess

import pytest
import torch
from torch.nn import functional as F

from hegelkv.bench_suite import sample_batch
from hegelkv.executor import HegelKVExecutor
from hegelkv.interface import Config
from hegelkv.modules.m3_hegel import FourStageCUSUMTrigger
from hegelkv.testing import assert_plugin_contract
from hegelkv.v4 import run_track6
from hegelkv.v4.track6_m3_revival import (
    ARMS, SLICES, Condition7Noise1000, RevivedM3CUSUMTrigger, build_r2_model,
    build_trigger, sample_stream,
)
from remapkv.benchmark import Context, D_CTX
from remapkv.core import diagonal_support, gram_support_cholesky


@pytest.fixture(autouse=True)
def deterministic_cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            yield
    finally:
        torch.set_num_threads(threads)


def _same_bits(x, y):
    assert torch.equal(x, y)
    assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))


@torch.no_grad()
def _constant(head, bias):
    head.weight.zero_()
    head.bias.fill_(bias)


def test_hook_contract_and_clean_ablations():
    cfg = Config(state_dim=8)
    legacy = build_trigger(ARMS[0], cfg)
    assert type(legacy) is FourStageCUSUMTrigger
    assert not any(p.requires_grad for p in legacy.parameters())
    for arm in ARMS[1:]:
        trigger = build_trigger(arm, cfg)
        assert trigger.disable_deadzone == (arm == "t6_m3_no_deadzone")
        assert trigger.use_diag_gram == (arm == "t6_m3_diag_gram")
        assert trigger.disable_cusum == (arm == "t6_m3_no_cusum")
        assert_plugin_contract(trigger, "trigger", cfg)
        for dtype in (torch.float16, torch.bfloat16):
            state = trigger.init_state(3, torch.device("cpu"), dtype)
            assert state["trigger.gram_full"].shape == (3, 8, 8)
            assert state["trigger.gram_full"].dtype == torch.float32


@torch.no_grad()
def test_thousand_closed_writes_preserve_every_bit():
    trigger = RevivedM3CUSUMTrigger(Config(state_dim=8)).eval()
    _constant(trigger.elig_net[-1], 0)
    _constant(trigger.direct_net, 100)  # Exactly on tau=0.5
    batch = sample_stream("noise_1000_to_1", 1, seed=27, dim=8)
    k0, v0, k, v, cues = batch.public
    assert batch.labels.shape == (2, 1001)
    assert not batch.labels[:, :-1].any() and batch.labels[:, -1].all()
    state = trigger.init_state(2, k.device, k.dtype)
    state["memory.slow"] = v0[:, :, None] * k0[:, None]
    state["trigger.gram_full"] = k0[:, :, None] * k0[:, None]
    state["trigger.gram_full"][:, 0, :] = -0.0
    state["trigger.gram_full"][:, :, 0] = -0.0
    state["memory.slow"][:, 0, 0] = -0.0
    state["trigger.cusum_s"] = torch.tensor([-0.0, 2.0])
    state["trigger.noise_ema"] = torch.tensor([0.3, 1.5])
    state["trigger.local_pred"][:, 0] = -0.0
    initial = {name: t.clone() for name, t in state.items()}
    gates, _, final, _ = trigger.ordered_event_scan(
        k[:, :-1], v[:, :-1], cues[:, :-1, :8], state, k0[:, None],
    )
    _same_bits(gates, torch.zeros_like(gates))
    for name, original in initial.items():
        _same_bits(state[name], original)
        _same_bits(final[name], original)


def test_closed_subgradient_and_rowwise_gram_updates():
    trigger = RevivedM3CUSUMTrigger(Config(state_dim=4)).eval()
    _constant(trigger.elig_net[-1], 0)
    _constant(trigger.direct_net, 100)
    k, v = torch.randn(3, 4), torch.randn(3, 4)
    state = trigger.init_state(3, k.device, k.dtype)
    gate, raw, _, _ = trigger.trigger(k, v, v, state, k[:, None])
    assert (raw == 0).all() and (gate == 0).all()
    gate.sum().backward()
    assert trigger.elig_net[-1].bias.grad.item() == 0
    _constant(trigger.elig_net[-1], 2)
    k[1].zero_()
    v[2].zero_()
    gate, _, after, _ = trigger.trigger(k, v, v, state, k[:, None])
    alpha = gate[:, -1]
    assert alpha[0] > 0 and not gate[1:].any()
    key = F.normalize(k, dim=-1)
    expected = alpha[:, None, None] * key[:, :, None] * key[:, None]
    torch.testing.assert_close(after["trigger.gram_full"], expected)
    assert "memory.slow" not in after  # The executor owns this write.
    for name in state:
        _same_bits(after[name][1:], state[name][1:])


def test_actual_mlp_inputs_have_guarded_directional_innovation():
    trigger = RevivedM3CUSUMTrigger(Config(state_dim=8)).eval()
    k, v, ctx = (torch.randn(9, 8) for _ in range(3))
    state = trigger.init_state(9, k.device, k.dtype)
    state["memory.slow"] = torch.zeros(9, 8, 8)
    features = []
    trigger.elig_net.register_forward_pre_hook(lambda _, args: features.append(args[0]))
    trigger.trigger(k, v, ctx, state, k[:, None])
    _same_bits(features[-1][:, -2:], torch.zeros(9, 2))
    state["memory.slow"] = torch.eye(8).expand(9, -1, -1)
    v = -k
    v[0].zero_()
    v[1] *= 1e-9
    v[2, 0] = torch.nan
    v[3, 2] = torch.inf
    gates, raw, _, _ = trigger.trigger(k, v, ctx, state, k[:, None])
    assert raw.isfinite().all() and not gates[:4].any()
    _same_bits(features[-1][:4, -1], torch.zeros(4))
    torch.testing.assert_close(features[-1][4:, -1], torch.ones(5))


@torch.no_grad()
def test_cholesky_projection_and_diagonal_tie():
    u, orthogonal = torch.tensor([[1., 1.], [1., -1.]], dtype=torch.float64) / math.sqrt(2)
    k = torch.stack((u, 0.6 * u + 0.8 * orthogonal))
    gram = 3 * torch.outer(u, u).expand(2, -1, -1)
    # G(G+I)^-1 = (3/4) uu^T. Dropping the cross terms gives (3/5) I.
    full = 0.75 * (k @ u).square()
    diag = torch.full_like(full, 0.6)
    torch.testing.assert_close(gram_support_cholesky(gram, k[..., None])[:, 0], full)
    torch.testing.assert_close(diagonal_support(gram.diagonal(dim1=-2, dim2=-1), k[..., None])[:, 0], diag)
    for ablate, expected in ((False, full), (True, diag)):
        trigger = RevivedM3CUSUMTrigger(Config(state_dim=2), use_diag_gram=ablate).double()
        state = trigger.init_state(2, k.device, k.dtype)
        state["trigger.gram_full"] = gram
        features = []
        trigger.elig_net.register_forward_pre_hook(lambda _, args: features.append(args[0]))
        trigger.trigger(k, k, k, state, k[:, None])
        torch.testing.assert_close(features[0][:, -3], expected)


@pytest.mark.parametrize("split", ["train", "test"])
def test_antipodal_classes_and_halfspace_ceiling(split):
    batch = sample_stream("cond7_quoted_hyp_rej", 6, split=split, seed=7)
    x = batch.public.cues[:, 0]
    assert set(batch.context.flatten().tolist()) == set(range(Context.ASSERTION, Context.MENTION + 1))
    for group in batch.context.unique():
        rows = x[batch.context[:, 0] == group]
        _same_bits(rows[::2], -rows[1::2])
        torch.testing.assert_close(rows.double().mean(0), torch.zeros(D_CTX, dtype=torch.float64))
    for field in (batch.public.k, batch.public.v):
        worlds = field.reshape(6, 10, -1)
        assert torch.equal(worlds, worlds[:, :1].expand_as(worlds))
    # Check every threshold on every coordinate and on arbitrary projections.
    # For all other projections, pairing already proves the same bound.
    axes = torch.cat((torch.eye(D_CTX), torch.randn(100, D_CTX)))
    scores = x @ axes.T
    accepted = scores[:, None, :] >= scores[None, :, :]
    y = batch.labels[:, 0]
    tpr, fpr = accepted[y].float().mean(0), accepted[~y].float().mean(0)
    assert ((tpr + 1 - fpr) / 2).max() <= 0.750001
    other = sample_stream("cond7_quoted_hyp_rej", 6, split="test" if split == "train" else "train", seed=7)
    assert (x != other.public.cues[:, 0]).any(-1).all()


@torch.no_grad()
def test_labels_never_enter_inference():
    model = Condition7Noise1000(ARMS[-1], Config(state_dim=32)).eval()
    batch = sample_stream("cond7_quoted_hyp_rej", 2, seed=13)
    before = model(batch.public)
    batch.labels.logical_not_()
    batch.context.fill_(999)
    after = model(batch.public)
    for x, y in zip(before[:-1], after[:-1]):
        _same_bits(x, y)
    for name in before.state:
        _same_bits(before.state[name], after.state[name])


def test_abs_coord_rule_maximizes_training_balanced_accuracy():
    args = run_track6._parse_args(["--suite", "cond7_noise1000", "--arm", ARMS[-1],
                                   "--steps", "2", "--batch-size", "2", "--device", "cpu"])
    axis, threshold, below = run_track6._fit_abs_coord(args, 32)
    batches = [sample_stream("cond7_quoted_hyp_rej", args.batch_size, split="train",
                             seed=run_track6._scene_seed(args, i)) for i in range(args.steps)]
    x = torch.cat([b.public.cues[:, 0].abs() for b in batches])
    y = torch.cat([b.labels[:, 0] for b in batches])
    # Brute force every attainable threshold, including the antipodal ties.
    pred = x[:, None] <= x[None]
    gap = pred[y].float().mean(0) - pred[~y].float().mean(0)
    fitted = (x[:, axis] <= threshold) == below
    torch.testing.assert_close(fitted[y].float().mean() - fitted[~y].float().mean(), gap.abs().max())


def test_learned_gate_rejects_held_out_foils_and_preserves_noise_prefix():
    args = run_track6._parse_args(["--suite", "cond7_noise1000", "--arm", ARMS[-1],
                                   "--steps", "48", "--device", "cpu"])
    torch.manual_seed(args.seed)
    model = Condition7Noise1000(args.arm, Config(width=64, state_dim=32))
    run_track6._train(model, args, torch.device("cpu"))
    model.eval()
    with torch.no_grad():
        for name in ("cond7_quoted_hyp_rej", "noise_1000_to_1", "sustained_vs_spike"):
            batch = sample_stream(name, 3, seed=173)
            out = model(batch.public)
            assert torch.equal(out.alpha > 0, batch.labels)
            assert (out.alpha[batch.labels] >= 0.5).all()
            if name == "noise_1000_to_1":
                assert not out.gram_drift.any() and not out.memory_drift.any()
        rule = run_track6._fit_abs_coord(args, model.cfg.state_dim)
        noise = run_track6._stream_metrics(model, args, "noise_1000_to_1", rule)
        assert noise["episode_false_commit_rate"] == 0
        assert noise["abs_coord_baseline_episode_false_commit_rate"] == 1
        assert noise["abs_coord_baseline_acc"] < 0.75 < noise["balanced_acc"]
        args.eval_episodes = 128
        rotated = run_track6._stream_metrics(model, args, "cond7_quoted_hyp_rej", rule)
        assert rotated["abs_coord_baseline_acc"] < 0.6 and rotated["balanced_acc"] > 0.99


@torch.no_grad()
def test_isolated_final_spike_vs_corroboration_and_resumption():
    cfg = Config(state_dim=16)
    batch = sample_stream("sustained_vs_spike", 1, seed=65, dim=16)
    k0, v0, k, v, cues = batch.public
    for field in (k, v, cues):
        _same_bits(field[:2, -1], field[2:, -1])
    trigger = RevivedM3CUSUMTrigger(cfg).eval()
    _constant(trigger.elig_net[-1], 8)
    _constant(trigger.direct_net, -10)
    initial = trigger.init_state(4, k.device, k.dtype)
    initial["memory.slow"] = v0[:, :, None] * k0[:, None]
    prefix, _, pending, _ = trigger.ordered_event_scan(k[:, :2], v[:, :2], cues[:, :2], initial, k0[:, None])
    assert not prefix.any()
    # BA has already discarded its incompatible B. BB retains both shocks.
    occupied = pending["trigger.pending"].ne(0).any(-1)
    assert occupied.tolist() == [[False, True]] * 2 + [[True, True]] * 2
    for name in initial.keys() - {"trigger.pending"}:
        _same_bits(initial[name], pending[name])
    final, _, state, _ = trigger.ordered_event_scan(k[:, 2:], v[:, 2:], cues[:, 2:], pending, k0[:, None])
    assert not final[:2].any() and (final[2:, 0, -1] >= 0.5).all()
    assert not state["trigger.pending"][:2, 0].any()
    assert not state["trigger.pending"][2:].any()
    _same_bits(state["memory.slow"][:2], initial["memory.slow"][:2])
    assert not torch.equal(state["memory.slow"][2:], initial["memory.slow"][2:])
    trigger.h_thr = 100  # Matching alone cannot override insufficient Page evidence.
    blocked, _, _, _ = trigger.ordered_event_scan(k, v, cues, initial, k0[:, None])
    assert not blocked.any()
    trigger.disable_cusum = True
    bypass, _, _, _ = trigger.ordered_event_scan(k, v, cues, initial, k0[:, None])
    assert (bypass[:, 0, -1] >= 0.5).all()


@torch.no_grad()
def test_probe_reversal_matters_and_empty_bank_is_safe():
    trigger = RevivedM3CUSUMTrigger(Config(state_dim=2)).eval()
    _constant(trigger.elig_net[-1], 8)
    _constant(trigger.direct_net, 0)
    trigger.direct_net.weight[0, -1] = 1
    a, b = torch.eye(2)
    k = a.expand(3, -1)
    v = torch.stack((b, 2 * a + b, b))
    state = trigger.init_state(3, k.device, k.dtype)
    state["memory.slow"] = torch.outer(a, a).expand(3, -1, -1)
    probes = torch.stack((a, a, b))[:, None]
    gate, _, _, _ = trigger.trigger(k, v, v, state, probes)
    assert gate[0, -1] > gate[1, -1] > gate[2, -1] == 0
    blind, _, _, _ = trigger.trigger(k, v, v, state, probes[:, :0])
    assert not blind.any()


@torch.no_grad()
def test_native_memory_mask_and_public_only_inference():
    cfg = Config(width=32, state_dim=16)
    model = build_r2_model(ARMS[-1], cfg).eval()
    assert isinstance(model, HegelKVExecutor) and isinstance(model.trigger, RevivedM3CUSUMTrigger)
    k = torch.ones(2, cfg.state_dim)
    mem = model.memory.init_state(2, k.device, k.dtype)
    for t in mem.values():
        t.fill_(-0.0)
    out, _, _ = model.memory.update(mem, k, k, k, torch.tensor([[0., 0.], [1., 1.]]))
    for name in out:
        _same_bits(out[name][0], mem[name][0])
        assert out[name][1].abs().sum() > 0
    batch = sample_batch("r2", batch_pairs=1, seq_len=512, cfg=cfg, seed=11)
    before = model(batch.public)
    batch.targets.answers.zero_()
    batch.targets.event_labels.fill_(100)
    batch.targets.meta["sustained"].logical_not_()
    model.scored_forward(batch.public, zero_persistence=True)
    after, _ = model.scored_forward(batch.public)
    assert not model.trigger.zero_persistence and model.trigger.native_steps is None
    _same_bits(before.logits, after.logits)
    _same_bits(before.event_logits, after.event_logits)


def test_native_held_out_bbb_requires_persistence_and_bab_resets():
    args = run_track6._parse_args([
        "--arm", ARMS[-1], "--suite", "r2_native", "--device", "cpu", "--steps", "24",
        "--lr", "0.002", "--train-len", "256", "--eval-lens", "512", "--batch-size", "2",
        "--eval-episodes", "4", "--seed", "1",
    ])
    torch.manual_seed(args.seed)
    model = build_r2_model(args.arm, Config(width=64, state_dim=32))
    report = run_track6._train(model, args, torch.device("cpu"))
    model.eval()
    with torch.no_grad():
        cell = run_track6._r2_metrics(model, args, 512)
        # The matched update immediately before query 5 tests authority.
        for count, seed in run_track6._batches(args):
            batch = sample_batch("r2", batch_pairs=count, seq_len=512, cfg=model.cfg, seed=seed, split="test")
            result, trace = model.scored_forward(batch.public)
            update = result.event_pos == batch.public.cut[:, 5:6] - 4
            binding = batch.targets.meta["binding"]
            assert torch.equal(trace.direct[update] > 0, binding)
            assert torch.equal(trace.alpha[update] >= 0.5, binding)
            assert not trace.alpha[update][~binding].any()
    assert report["train_diagnostics"]["native_observe_count"] == 24 * 2 * 6
    assert cell["native_observe_count"] == 24
    assert cell["native_observe_pending_count"] == 20  # BB and all three BAB observations per pair
    assert cell["native_observe_direct_prob_max"] < 0.5
    assert cell["native_bbb_three_way_match_count"] == cell["native_three_way_match_count"] == 4
    assert cell["native_bab_three_way_match_count"] == 0
    assert cell["native_persistence_commit_count"] == 4
    assert cell["native_bbb_commit_rate"] == cell["native_bab_reject_rate"] == 1
    assert cell["native_persistence_ablation_logit_diff"] >= cell["native_bbb_shift_logit_diff"] > 0
    assert cell["native_persistence_ablation_logit_diff_mean"] > 0
    assert cell["native_bab_shift_logit_diff"] == 0


@pytest.mark.parametrize("suite", ["cond7_noise1000", "r2_native"])
@pytest.mark.parametrize("arm", ARMS)
def test_two_step_train_and_eval(arm, suite, capsys):
    run_track6.main(["--arm", arm, "--suite", suite, "--device", "cpu", "--steps", "2",
                     "--batch-size", "1", "--eval-episodes", "1", "--eval-lens", "512", "--seed", "5"])
    report = json.loads(capsys.readouterr().out, parse_constant=pytest.fail)
    json.dumps(report, allow_nan=False)
    assert report["optimizer_steps"] == 2 and math.isfinite(report["last_loss"])
    assert report["param_count"] > report["trigger_param_count"] > 0
    cells = report["eval_results"]
    for cell in cells.values():
        assert cell["param_count"] == report["param_count"] and cell["peak_vram_bytes"] == 0
        assert cell["train_sec"] > 0 and cell["eval_sec"] > 0
    if suite == "cond7_noise1000":
        assert set(cells) == set(SLICES)
        for cell in cells.values():
            for key in ("precision", "revision_recall", "false_write_rate", "write_sparsity",
                        "balanced_acc", "abs_coord_baseline_acc"):
                assert 0 <= cell[key] <= 1
        assert cells["noise_1000_to_1"]["candidates"] == 2002
        assert 0 <= cells["noise_1000_to_1"]["episode_false_commit_rate"] <= 1
        for what in ("gram", "memory"):
            assert cells["noise_1000_to_1"][f"{what}_drift_under_1000_distractors"] >= 0
        full = arm not in ("t6_m3_legacy", "t6_m3_diag_gram")
        assert cells["correlated_keys_contradiction"]["correlated_separation_acc"] == (1 if full else 0.5)
    else:
        cell = cells["512"]
        assert cell["queries"] == 20 and cell["j_rt"] > 0
        if arm != "t6_m3_legacy":
            assert cell["native_observe_count"] == 6
            assert cell["native_event_count"] >= cell["native_three_way_match_count"] >= 0
            if arm == "t6_m3_no_cusum":
                assert cell["native_persistence_commit_count"] == 0
        for key in ("accuracy", "binding_acc", "aba_acc", "sustained_acc", "collateral_acc", "trigger_write_rate"):
            assert 0 <= cell[key] <= 1


def test_protected_paths_against_baseline():
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists() or subprocess.run(
        ["git", "rev-parse", "--git-dir"], cwd=root, capture_output=True,
    ).returncode:
        pytest.skip("protected-path comparisons require a Git checkout")
    protected = ["remapkv", "paper*", "phase*", "hegelkv/interface.py", "hegelkv/__init__.py",
                 "hegelkv/modules", "hegelkv/quotient", "hegelkv/sota_bench", "hegelkv/executor.py",
                 "hegelkv/train_eval.py", "hegelkv/r6_qwen_adapter.py"]
    # Compare the two authorized Cell C files against 9727a15 and remaining Wave 1 files against d308264.
    cell_c = {"hegelkv/v4/run_track2.py", "hegelkv/v4/track2_recompress.py"}
    wave1 = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", "d308264", "--", "hegelkv/v4"],
        cwd=root, text=True,
    ).splitlines()
    other_tracks = [p for p in wave1 if p not in cell_c]
    cell_c_tracks = [p for p in wave1 if p in cell_c]
    for base, paths in (("744ff24", protected), ("d308264", other_tracks), ("9727a15", cell_c_tracks)):
        for flags in ([], ["--cached"]):
            subprocess.run(["git", "diff", "--exit-code", *flags, base, "--", *paths], cwd=root, check=True)
