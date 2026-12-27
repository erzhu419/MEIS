"""Opt-in Path A diagnostics. No test trains on or writes to the archived runs."""

import hashlib
import json
import math
import shlex
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from remapkv import phase2_experiment as experiment
from remapkv import triton_scans
from remapkv.core import gdn_write_gate
from remapkv.phase2_benchmark import BIND_OPEN, PAGE_SIZE, generate_batch
from remapkv.phase2_models import Phase2Model, RecurrentMixer
from remapkv.scripts import build_pilot_manifest as manifest
from remapkv.scripts import eval_margin_decomposition as evaluator
from remapkv.tests.test_triton_and_sharding import _part_files


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_deadzone_boundary_and_logit_derivative():
    p = torch.tensor([0., .2, .4, .55, .7, 1.])
    logits = p.logit().requires_grad_()
    assert torch.equal(gdn_write_gate(logits), logits.sigmoid())
    beta = gdn_write_gate(logits, gdn_deadzone=True)
    torch.testing.assert_close(beta, torch.tensor([0., 0., 0., .25, .5, 1.]))
    assert beta[:3].count_nonzero() == 0 and beta[-1] == 1
    beta.sum().backward()
    torch.testing.assert_close(logits.grad, (p > .4) * p * (1 - p) / .6)


@torch.no_grad()
def test_deadzone_eager_chunk_and_decode_keep_decay_and_raw_logits():
    torch.manual_seed(20)
    model = Phase2Model("A2", gdn_deadzone=True, use_read_norm=False)
    torch.manual_seed(20)
    baseline = Phase2Model("A2", use_read_norm=False)
    for name, value in model.state_dict().items():
        assert torch.equal(value, baseline.state_dict()[name])

    memory = model.memory
    memory.write.weight.zero_()
    memory.write.bias.fill_(.5)
    batch = generate_batch(1, seq_len=512)
    cache = model.prefill(batch.tokens[:, :-1], num_pages=batch.num_pages)
    before, = cache.recurrent.state
    assert before.norm() > 0
    memory.write.bias.fill_(-1.)
    step = model.decode_step(batch.tokens[:, -1], cache)
    decay = torch.exp(-memory.log_rate.exp() * F.softplus(memory.decay.bias))
    expected = before * decay[None, :, None, None]
    assert torch.equal(cache.recurrent.state[0], expected)
    assert torch.equal(step.event_logits, torch.full_like(step.event_logits, -1.))

    # The same closed gate throughout a chunk keeps the decay active.
    _, logits, _, updated = memory(torch.randn(2, 16, model.width), cache=cache.recurrent)
    torch.testing.assert_close(updated.state[0], expected * decay[None, :, None, None] ** 16)
    assert torch.equal(logits, torch.full_like(logits, -1.))
    out = model(batch.tokens, batch.query_positions)
    assert out.correction.count_nonzero() == 0
    event = experiment.loss_terms(out, batch, "route_plus_event")["event"]
    targets = batch.event_labels.float().unsqueeze(-1).expand_as(out.event_logits)
    assert torch.equal(event, F.binary_cross_entropy_with_logits(out.event_logits, targets))


@torch.no_grad()
def test_nuisance_mass_uses_applied_gate():
    args = experiment.parse_args(["--smoke", "--device", "cpu", "--seq-len", "512", "--arms", "A2",
                                  "--gdn-deadzone", "--eval-pairs", "2", "--eval-batch-size", "2"])
    model = Phase2Model("A2", gdn_deadzone=True)
    model.memory.write.weight.zero_()
    model.memory.write.bias.copy_(torch.tensor([.2, .4, .7, 1.]).logit())
    _, _, mass = experiment._final_evaluation(model, args, "standard_revision", 7)
    batch = generate_batch(2, seq_len=512, seed=7)
    mean_gate = (0 + 0 + .5 + 1) / 4
    valid = batch.event_labels.float().sum(1).mean().item()
    assert mass["archive_header"] == pytest.approx(256 * mean_gate)
    assert mass["nuisance_total"] == pytest.approx((512 - valid) * mean_gate)
    assert mass["valid_event"] == pytest.approx(valid * mean_gate)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA device")
def test_deadzone_triton_forward_backward_and_interchange(monkeypatch):
    torch.manual_seed(47)
    mixer = RecurrentMixer("A2", 128, 4, 16, gdn_deadzone=True, use_read_norm=False).cuda()
    with torch.no_grad():
        # Exercise the open and closed branches even at initialization.
        mixer.write.bias.copy_(torch.tensor([-2., -.4, .1, 1.]))
    x = torch.randn(2, 96, 128, device="cuda", requires_grad=True)

    def forward(swap=False):
        reads, events, other, cache = mixer(x, swap=swap)
        return (reads, events, *cache.state, *(other or ()))

    before, fallbacks, _ = triton_scans.backend_snapshot("gdn")
    monkeypatch.setenv("REMAPKV_DISABLE_TRITON", "1")
    reference = forward()
    with torch.no_grad():
        reference_swap = forward(True)
    assert triton_scans.launch_counts()["gdn"] == before["gdn"]
    monkeypatch.delenv("REMAPKV_DISABLE_TRITON")
    actual = forward()
    with torch.no_grad():
        swapped = forward(True)
    inputs = (x, *mixer.parameters())
    cotangents = tuple(torch.randn_like(t) * .1 for t in actual)
    gradients = torch.autograd.grad(actual, inputs, cotangents)
    expected = torch.autograd.grad(reference, inputs, cotangents)
    launches, after, _ = triton_scans.backend_snapshot("gdn")
    assert launches["gdn"] - before["gdn"] == 2
    assert not (after - fallbacks)
    for label, outputs, refs in (("forward", actual, reference), ("backward", gradients, expected),
                                 ("swap", swapped, reference_swap)):
        errors = torch.stack([(a - b).abs().max() for a, b in zip(outputs, refs)])
        print(f"A2-DZ {label} max_abs_diff={errors.max().item():.9g}")
        assert errors.max() <= 1e-5


@pytest.mark.parametrize("arm", ["A2", "A3", "A7"])
def test_clean_context_per_query_displacements_and_gradients(arm):
    torch.manual_seed(34)
    # Prefix blocks give the two QUERY_CLOSE positions different clean contexts.
    options = dict(d_model=32, n_heads=2, ffn_hidden=64, num_local_prefix_blocks=2, use_read_norm=False)
    model = Phase2Model(arm, clean_context_va_loss=True, **options)
    legacy = Phase2Model(arm, **options)
    legacy.load_state_dict(model.state_dict())
    batch = generate_batch(2, seq_len=512, seed=28)
    positions = batch.query_positions
    clean, shifted, projections = [], [], []
    with (model.first_norm.register_forward_pre_hook(lambda m, args: clean.append(args[0])),
          model.first_ffn.register_forward_pre_hook(lambda m, args: shifted.append(args[0])),
          model.memory.qkv.register_forward_hook(lambda m, args, y: projections.append(y))):
        out = model(batch.tokens, positions)
    x = clean[0][:, positions].detach()
    assert torch.equal(out.query_context, x) and not out.query_context.requires_grad
    assert not torch.equal(x[:, 0], x[:, 1])
    assert not torch.equal(x, shifted[0][:, positions])
    assert torch.equal(x + out.correction, shifted[0][:, positions])
    previous = legacy(batch.tokens, positions)
    assert torch.equal(previous.query_context, shifted[0][:, positions])
    assert torch.equal(out.route_logits, previous.route_logits)
    centered = experiment.lexical_alignment_losses(legacy, batch, previous, projections[0], centered_va=True)
    calls = []
    with model.reader.remote_q.register_forward_hook(lambda m, args, y: calls.append(y)):
        losses = experiment.lexical_alignment_losses(model, batch, out, projections[0])
    assert torch.equal(losses["qk"], centered["qk"])
    assert not torch.isclose(losses["va"], centered["va"], rtol=1e-6, atol=1e-7)
    candidate, baseline = calls
    displacement = candidate - baseline

    # Enumerate just the real clauses (including rejections) and each query
    # separately. No averaging of contexts and no padding in this reference.
    def query(t):
        return model.reader.remote_q(model.second_norm(model.first_ffn(t)))

    values = projections[0].chunk(3, -1)[2].unflatten(-1, (model.heads, -1))
    reference = []
    with torch.no_grad():
        for i, tokens in enumerate(batch.tokens):
            pages = tokens[:batch.num_pages * PAGE_SIZE].view(-1, PAGE_SIZE)
            headers = {tuple(row[1:3].tolist()): page for page, row in enumerate(pages)}
            writes = (tokens == BIND_OPEN).nonzero().flatten() + 4
            labels = torch.tensor([headers[tuple(tokens[t-1:t+1].tolist())] for t in writes])
            v = values[i, writes]
            if arm == "A3":
                v = F.normalize(v, dim=-1)
            shifts = model.memory.out(v.flatten(-2))
            # Match the order of the fixed-size candidate buffer for vector comparisons.
            indices = (tokens.roll(4) == BIND_OPEN).int().topk(64).indices
            slots = (indices[None] == writes[:, None]).long().argmax(-1)
            for j, context in enumerate(x[i]):
                expected = query(context + shifts) - query(context)
                torch.testing.assert_close(displacement[i, j, slots], expected, rtol=0, atol=1e-6)
                logits = expected @ out.addresses[i].mT / math.sqrt(model.width)
                reference.append(F.cross_entropy(logits, labels, reduction="none"))
    torch.testing.assert_close(losses["va"], torch.cat(reference).mean(), atol=1e-6, rtol=0)
    for t in calls:
        t.retain_grad()
    losses["va"].backward()
    for t in (*calls, model.first_ffn.net[1].weight, model.second_norm.weight,
              model.reader.remote_q.weight, model.memory.qkv.weight, model.memory.out.weight):
        assert torch.isfinite(t.grad).all() and t.grad.norm() > 0


@pytest.mark.parametrize("flag,arms", [("--gdn-deadzone", "A2"), ("--clean-context-va-loss", "A2,A3,A7")])
def test_diagnostic_guards_and_manifest_dry_run(tmp_path, flag, arms):
    name = flag[2:].replace("-", "_")
    for mode in ("--smoke", "--pilot"):
        args = experiment.parse_args([mode, flag, "--arms", arms])
        assert getattr(args, name)
        assert args.lexical_align == (flag == "--clean-context-va-loss")
        assert experiment._protocol(vars(args))[name] is True
        assert "diagnostic only" in experiment._gate_protocol_error([], args, False)
        assert "diagnostic only" in experiment._gate_protocol_error([{name: True}], {}, False)
        assert "diagnostic only" in experiment._gate_protocol_error([{"arguments": {name: True}}], {}, False)
    for parse in (manifest.parse_args, experiment.parse_args):
        with pytest.raises(SystemExit):
            parse(["--confirm", flag, "--arms", arms])
        with pytest.raises(SystemExit):
            parse(["--pilot", flag, "--arms", "A2,A4"])
        with pytest.raises(SystemExit):
            parse(["--pilot", "--clean-context-va-loss", "--centered-va-loss", "--arms", "A2"])
    with pytest.raises(SystemExit):
        experiment.parse_args(["--merge-shards", "*.json", "--merged-out", "merged.json", flag])
    path = tmp_path / "jobs.jsonl"
    manifest.main(["--pilot", "--regime", "residual_contention", "--arms", arms, "--seeds", "11",
                   "--out", str(path), flag])
    jobs = list(map(json.loads, path.read_text().splitlines()))
    assert len(jobs) == len(arms.split(","))
    for job in jobs:
        assert "require_node" not in job and job["allowed_nodes"]
        assert flag in shlex.split(job["cmd"])
        for key in ("ckpt_dir", "result_dir", "signature"):
            assert Path(job[key]).parent.name.endswith("_" + name)


def test_legacy_confirmation_protocol_and_load_prior(tmp_path):
    path = tmp_path / "prior.json"
    legacy = experiment.merge_shards(_part_files(tmp_path, 4096), path)
    args = experiment.parse_args(["--confirm", "--seq-len", "16384", "--prior-4k", str(path),
                                  "--steps", "1", "--reader-warmup", "--device", "cpu",
                                  "--regime", "standard_revision"])
    current = {**experiment._ledger_metadata(args.seq_len), "torch_version": legacy["torch_version"]}
    previous = experiment.load_prior(args, legacy["hardware"], current=current)
    assert previous["eligible_at_length"]
    config = legacy["arguments"]
    protocol = experiment._protocol(config)
    for name in ("gdn_deadzone", "clean_context_va_loss"):
        assert config.pop(name) is False
    assert experiment._protocol(config) == protocol
    path.write_text(json.dumps(legacy))
    assert experiment.load_prior(args, legacy["hardware"], current=current) == previous
    for name in ("gdn_deadzone", "clean_context_va_loss"):
        config[name] = True
        path.write_text(json.dumps(legacy))
        with pytest.raises(ValueError, match="matching 4K"):
            experiment.load_prior(args, legacy["hardware"], current=current)
        del config[name]


def _smoke_options(directory, arms):
    return ["--smoke", "--device", "cpu", "--regime", "residual_contention", "--no-read-norm",
            "--seq-len", "512", "--seeds", "3", "--arms", arms, "--steps", "1",
            "--eval-pairs", "3", "--eval-batch-size", "2", "--stress-pairs", "1", "--sweep-pairs", "1",
            "--ckpt-dir", str(directory), "--shard-out", str(directory / "ledger.json")]


def test_combined_diagnostics_recorded_and_not_resumable_as_baseline(tmp_path):
    options = _smoke_options(tmp_path, "A2")
    experiment.main([*options, "--gdn-deadzone", "--clean-context-va-loss"])
    report = json.loads((tmp_path / "ledger.json").read_text())
    run, = report["runs"]
    saved = torch.load(next(tmp_path.glob("ckpt_*.pt")), map_location="cpu", weights_only=True)
    for name in ("gdn_deadzone", "clean_context_va_loss"):
        assert report["arguments"][name] is run[name] is saved["protocol"][name] is True
    assert {"qk", "va"} <= run["training"][0]["terms"].keys()
    with pytest.raises(ValueError, match="protocol"):
        experiment.main([*options, "--resume-from", str(tmp_path)])


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    directory = tmp_path_factory.mktemp("path_a")
    experiment.main(_smoke_options(directory, "A2,A3,A4,A7"))
    return directory


@torch.inference_mode()
def _manual_margins(model, batch):
    base = model(batch.tokens, batch.query_positions)
    swaps = model.interventions(batch.tokens, batch.fork, batch.query_positions)
    assert "no_correction" not in swaps
    with model.memory.register_forward_hook(lambda m, args, out: (torch.zeros_like(out[0]), *out[1:])):
        zero = model(batch.tokens, batch.query_positions)
    for name, output in (("full", base), ("no_correction", zero),
                         ("state_interchange", swaps["swap_recurrent_state"])):
        for c in range(0, len(batch.tokens), 2):
            g, old = batch.gold_target_page[c + 1].item(), batch.gold_target_page[c].item()
            assert g != old and old == batch.stale_page[c + 1]
            ctrl, rev = output.route_logits[c:c+2, 0]
            for suffix, r, u in (("", rev, ctrl), ("_donor", ctrl, rev)):
                other = max(s for j, s in enumerate(r) if j not in (g, old))
                distractor = max(s for j, s in enumerate(u) if j != old)
                yield name, "m_stale" + suffix, (r[g] - r[old]).item()
                yield name, "m_other" + suffix, (r[g] - other).item()
                yield name, "m_other_ctrl" + suffix, (u[old] - distractor).item()


def test_four_arm_read_only_margin_replay(checkpoints, tmp_path):
    report = tmp_path / "margins.json"
    archive = tmp_path / "pairs.npz"
    ledger = checkpoints / "ledger.json"
    paths = [*checkpoints.glob("ckpt_*.pt"), ledger]
    assert len(paths) == 5
    before = {path: hashlib.sha256(path.read_bytes()).digest() for path in paths}
    evaluator.main(["--ckpt-root", str(checkpoints), "--device", "cpu", "--eval-pairs", "3",
                    "--seq-len", "512", "--regime", "residual_contention", "--seeds", "3",
                    "--eval-batch-size", "1", "--out-json", str(report), "--out-npz", str(archive),
                    "--ledger", str(ledger)])
    assert before == {path: hashlib.sha256(path.read_bytes()).digest() for path in paths}
    result = json.loads(report.read_text())
    assert result.keys() == {"schema_version", "runs"} and result["schema_version"] == 1
    assert sorted(r["arm"] for r in result["runs"]) == sorted(experiment.SERIAL)
    conditions = {"full", "no_correction", "state_interchange", "delta_full_minus_no_corr",
                  "delta_swap_minus_full"}
    metrics = {key + suffix for key in ("m_stale", "m_other", "m_other_ctrl") for suffix in ("", "_donor")}
    metadata = {"checkpoint", "step", "protocol", "arm", "regime", "seed", "seq_len", "primary_seed",
                "num_pages", "eval_pairs", "eval_batch_size", "panel_batch_size", "paired_both_correct"}
    with np.load(archive) as pairs:
        for i, run in enumerate(result["runs"]):
            assert run.keys() == metadata | conditions
            assert run["primary_seed"] == experiment._data_seeds(3, 512, False)["primary"]
            assert run["num_pages"] == 16 and run["step"] == 1
            assert run["panel_batch_size"] == 2 and run["eval_batch_size"] == 1
            np.testing.assert_array_equal(pairs[f"run_{i}/moved_pair_index"], [0, 1, 2])
            saved = torch.load(run["checkpoint"], map_location="cpu", weights_only=True)
            model = Phase2Model(run["arm"], local_probe=True, use_read_norm=False).eval()
            model.load_state_dict(saved["model_state"])
            manual = {}
            for start in (0, 2):
                batch = generate_batch(min(2, 3 - start), seed=run["primary_seed"] + start, seq_len=512,
                                       regime=run["regime"])
                for condition, metric, value in _manual_margins(model, batch):
                    manual.setdefault((condition, metric), []).append(value)
            for condition in conditions:
                assert run[condition].keys() == metrics
                for metric in metrics:
                    values = pairs[f"run_{i}/{condition}/{metric}"]
                    assert values.dtype == np.float32 and np.isfinite(values).all()
                    if condition == "delta_full_minus_no_corr":
                        expected = pairs[f"run_{i}/full/{metric}"] - pairs[f"run_{i}/no_correction/{metric}"]
                    elif condition == "delta_swap_minus_full":
                        expected = pairs[f"run_{i}/state_interchange/{metric}"] - pairs[f"run_{i}/full/{metric}"]
                    else:
                        expected = manual[condition, metric]
                    np.testing.assert_allclose(values, expected, rtol=0, atol=1e-6)
                    v = values.astype(np.float64)
                    stats = dict(n=3, mean=v.mean(), std=v.std(), neg_rate=(v <= 0).mean())
                    stats.update({f"q{p:02d}": np.quantile(v, p / 100) for p in (1, 5, 10, 25, 50, 75, 90)})
                    assert run[condition][metric] == pytest.approx(stats)


def test_checkpoint_glob_filtering_and_output_guards(checkpoints, tmp_path):
    path = tmp_path / "margins.json"
    options = ["--ckpt", str(checkpoints / "ckpt_*A[23]*.pt"), "--ckpt", str(checkpoints / "ckpt_*A7*.pt"),
               "--arms", "A2,A7", "--device", "cpu", "--eval-pairs", "1"]
    evaluator.main([*options, "--out-json", str(path)])
    assert [run["arm"] for run in json.loads(path.read_text())["runs"]] == ["A2", "A7"]
    checkpoint = next(checkpoints.glob("ckpt_*A2*.pt"))
    with pytest.raises(SystemExit):
        evaluator.parse_args([*options, "--out-json", str(checkpoint)])
    with pytest.raises(SystemExit):
        evaluator.parse_args([*options, "--out-json", str(path), "--ledger", str(path)])
    with pytest.raises(ValueError, match="No Phase-II checkpoints"):
        evaluator.main([*options, "--confirm", "--out-json", str(path)])
    renamed = tmp_path / "checkpoint.bin"
    renamed.write_bytes(checkpoint.read_bytes())
    with pytest.raises(ValueError, match="overwrite"):
        evaluator.main(["--ckpt", str(renamed), "--out-json", str(renamed)])
    assert renamed.read_bytes() == checkpoint.read_bytes()


def test_margin_ties_and_unmoved_revision_mask():
    scores = torch.tensor([[2., 2., 1.], [3., 5., 5.], [0., 4., 2.], [1., 2., 3.]])
    gold, stale = torch.tensor([0, 1, 1, 1]), torch.tensor([0, 1])
    margins = evaluator._margins(scores, gold, stale, gold[1::2] != stale)
    np.testing.assert_array_equal(margins["m_stale"], [2.])
    np.testing.assert_array_equal(margins["m_other"], [0.])
    np.testing.assert_array_equal(margins["m_other_ctrl"], [0., 2.])
    assert evaluator._summary(margins["m_other_ctrl"])["neg_rate"] == .5


def test_legacy_checkpoint_resume_requires_disabled_controls(checkpoints, tmp_path):
    saved = torch.load(next(checkpoints.glob("ckpt_*A2*.pt")), map_location="cpu", weights_only=True)
    for name in ("gdn_deadzone", "clean_context_va_loss"):
        del saved["protocol"][name]
    legacy = tmp_path / "legacy.pt"
    torch.save(saved, legacy)
    args = experiment.parse_args([*_smoke_options(tmp_path, "A2"), "--resume-from", str(legacy)])

    def resume():
        return experiment._TrainingProgress(args, args.regime, "A2", 3, saved["training_seed"],
                                            initial_hash=saved["initial_state_sha256"])

    assert resume().checkpoint["step"] == 1
    args.gdn_deadzone = True
    with pytest.raises(ValueError, match="Checkpoint does not match"):
        resume()
