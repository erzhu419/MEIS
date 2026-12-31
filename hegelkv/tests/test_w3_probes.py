"""CPU contracts for the Wave 3 bounded geometry and persistence probes."""

from dataclasses import replace
from itertools import combinations
import json

import pytest
import torch

from hegelkv.interface import Config
from hegelkv.v4 import run_track5 as t5, run_track6 as t6
from hegelkv.v4.w3 import run_t8c_probes
from hegelkv.v4.w3.probes_t5_t6 import (
    NativeSlowGainProbe, SlowGainMemory, TwoStoredReflector, build_h4,
    correlated_support_ranking, native_diagnostics, native_measurements, rebind_activations,
    semantic_gradient_norms, three_match_vs_cusum,
)
from remapkv.benchmark import BenchmarkConfig, generate_pair_batch


CFG = BenchmarkConfig(seq_len=320, num_pages=16, dim=24)


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(401)
            yield
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("condition,rank", [(t5.COND10B, 1), (t5.TWO_RULE, 2)])
def test_two_stored_reflector_causal_swaps(condition, rank):
    pair = t5.evaluation_batch(CFG, 8, condition, seed=33, device="cpu")
    model = TwoStoredReflector(CFG).eval()
    assert not any(p.requires_grad for p in model.parameters())
    x, pages = pair.inputs, pair.archive.addresses
    out = model(x, pages)
    assert torch.equal(out.indices, pair.gold_pages)
    assert not out.reflector[0].any()
    assert (model.effective_metric_rank(out, pair.fork) == rank).all()
    assert rebind_activations(out) == rank * len(pair.fork)

    before = model(replace(x, query_at=pair.fork), pages)
    assert not model.correction(x.raw_q, before.reflector).any()
    assert torch.equal(before.indices[1], pair.gold_pages[0])
    if rank == 2:
        first = model(replace(x, query_at=pair.fork + 1), pages)
        expected = torch.where(x.probe_id == 0, pair.gold_pages[1], pair.gold_pages[0])
        assert torch.equal(first.indices[1], expected)
        assert (model.effective_metric_rank(first, pair.fork) == 1).all()

    # Keep both symbols visible, but remove authority from all revision events.
    time = torch.arange(CFG.stream_len)
    denied = x.utterance_features.masked_fill((time >= pair.fork[:, None])[..., None], 0)
    assert not model(replace(x, utterance_features=denied), pages).reflector.any()
    future = time >= x.query_at[:, None]
    poison = replace(
        pair, event_labels=~pair.event_labels, gold_pages=-1 - pair.gold_pages, fork=pair.fork + 1,
        inputs=replace(x, key_id=x.key_id.masked_fill(future, 999),
                       value_id=x.value_id.masked_fill(future, 999),
                       utterance_features=x.utterance_features.masked_fill(future[..., None], torch.nan),
                       context=-1 - x.context, template=-1 - x.template),
    )
    after = model(poison.inputs, poison.archive.addresses)
    for field in ("M", "G", "scores", "indices", "alpha", "reflector"):
        assert torch.equal(getattr(out, field), getattr(after, field))


def test_pseudoinverse_handles_dependent_and_nonorthogonal_columns():
    eye = torch.eye(4, dtype=torch.float64)
    a, b = eye[:2]
    for rank, second in ((1, -a), (2, a + b)):
        delta = TwoStoredReflector.correction(eye, torch.stack((a, second), -1))
        assert torch.linalg.matrix_rank(delta) == rank <= 2
        torch.testing.assert_close(delta, -2 * eye[:, :rank] @ eye[:rank])


def test_reflector_keeps_only_two_latest_actual_changes():
    pair = t5.evaluation_batch(CFG, 1, t5.TWO_RULE, seed=33, device="cpu")
    x = pair.inputs
    # Admit 0,1,2,2,3 on a single subject. The rejected 0 between 1 and 2
    # cannot change the source of the next edit, and the repeated 2 is idle.
    values = torch.zeros_like(x.value_id)
    values[..., :6] = CFG.num_pages + torch.tensor([0, 1, 0, 2, 2, 3])
    surfaces = x.utterance_features[1, 0, pair.fork[0]].expand_as(x.utterance_features).clone()
    surfaces[..., 2, :] = 0
    x = replace(x, key_id=torch.zeros_like(x.key_id), value_id=values,
                utterance_features=surfaces, query_at=torch.tensor([6]))
    model = TwoStoredReflector(CFG)
    out = model(x, pair.archive.addresses)
    symbols = x.objects[0, CFG.num_pages:] @ model.U_obj
    expected = torch.stack((symbols[3] - symbols[2], symbols[2] - symbols[1]), -1)
    torch.testing.assert_close(out.reflector, expected.expand_as(out.reflector))
    assert rebind_activations(out) == 6  # Three changes in each world.


def test_h4_ablations_and_active_semantic_gradients():
    frozen = build_h4(CFG, "h4_frozen_analytic")
    gains = build_h4(CFG, "h4_random_gains")
    model = build_h4(CFG, "h4_indep_ortho_random_gains")
    for name, param in frozen.named_parameters():
        assert param.requires_grad == name.startswith("admission.")
    for name in ("beta", "gamma"):
        values = getattr(gains, name)
        assert (values != 0).all() and (values != getattr(frozen, name)).all()
        assert torch.equal(values, getattr(model, name))
    for name in ("W_K", "W_V", "W_Q", "P_Q"):
        assert torch.equal(getattr(frozen, name), getattr(gains, name))
        maps = getattr(model, name)
        torch.testing.assert_close(maps @ maps.mT, torch.eye(CFG.dim).expand_as(maps))
        assert all(not torch.allclose(a, b) for a, b in combinations(maps, 2))
    assert all(not torch.allclose(v, p.T) for v, p in zip(model.W_V, model.P_Q))

    # The native deadzone starts closed. Fit admission on an independent local batch.
    train = generate_pair_batch(CFG, 8, "single_alias_flip", seed=42)
    optimizer = torch.optim.SGD(model.admission.parameters(), lr=0.25)
    t5.training_loss(model(train.inputs, train.archive.addresses), train).backward()
    optimizer.step()
    model.zero_grad(set_to_none=True)
    pair = t5.evaluation_batch(CFG, 8, t5.TWO_RULE, seed=33, device="cpu")
    out = model(pair.inputs, pair.archive.addresses)
    t5.training_loss(out, pair).backward()
    assert rebind_activations(out) > 0
    norms = semantic_gradient_norms(model)
    assert torch.isfinite(norms).all() and (norms > 0).all()
    assert (model.W_Q.grad.flatten(1).norm(dim=1) > 0).all()


def test_native_gain_replays_gates_on_real_bbb_commits():
    args = t6._parse_args([
        "--suite", "r2_native", "--arm", "t6_m3_revived_full", "--device", "cpu", "--seed", "1",
        "--steps", "24", "--lr", "0.002", "--batch-size", "2", "--train-len", "256",
        "--eval-lens", "512", "--eval-episodes", "2",
    ])
    torch.random.default_generator.manual_seed(args.seed)
    model = t6.build_r2_model(args.arm, Config(width=64, state_dim=32))
    t6._train(model, args, torch.device("cpu"))
    model.eval()
    count, seed = next(t6._batches(args))
    batch = t6.sample_batch("r2", batch_pairs=count, seq_len=512, cfg=model.cfg, seed=seed, split="dev")
    passes = NativeSlowGainProbe(model)(batch.public)
    base, full, off = (passes[key] for key in ("0.15", "1.0", "persistence_off"))
    with torch.no_grad():
        native, trace = model.scored_forward(batch.public)
    assert torch.equal(base.logits, native.logits[:, :, 0])
    assert torch.equal(base.gates.alpha, trace.alpha)
    assert torch.equal(base.gates.match, trace.three)
    assert base.gates.pending.any()
    for field in ("shells", "alpha", "pending", "waiting", "match", "raw"):
        assert torch.equal(getattr(base.gates, field), getattr(full.gates, field))

    bbb = batch.targets.meta["sustained"]
    alpha = base.gates.alpha.gather(1, base.observe_steps)
    assert not alpha[:, :2].any() and torch.equal(alpha[:, -1] >= 0.5, bbb)
    assert not off.gates.alpha.gather(1, off.observe_steps).any()
    assert not off.write_before.any() and not off.write_after.any() and not off.query.any()
    assert not torch.equal(full.query[bbb, 6:8], base.query[bbb, 6:8])

    def growth(out):
        return out.write_after[bbb].norm(dim=-1) - out.write_before[bbb].norm(dim=-1)

    assert (growth(full) > growth(base)).all()
    assert (growth(full) > 0).all()

    # Force opposite answer changes at the two cuts so a logit shift alone
    # cannot qualify as a fix. Each pair shares the old and new shift IDs.
    answers = batch.targets.answers[:, :, 0]
    old, new = answers[~bbb, 6], answers[bbb, 6]
    baseline = torch.zeros_like(base.logits)
    baseline[:, 6, :].scatter_(1, old.repeat_interleave(2)[:, None], 1)
    baseline[:, 7, :].scatter_(1, new.repeat_interleave(2)[:, None], 2)
    changed = baseline.clone()
    changed[:, 6:8] = baseline[:, 6:8].flip(1)
    rows = {
        "0.15": native_measurements(base._replace(logits=baseline), batch.targets),
        "1.0": native_measurements(full._replace(logits=changed), batch.targets),
    }
    report = native_diagnostics([rows], 401)["interventions"]["1.0"]
    shift = report["bbb"]["by_query"]
    assert shift["6"]["new_minus_old_margin"] == 2 and shift["7"]["new_minus_old_margin"] == -1
    assert shift["6"]["fixes"] == shift["7"]["regressions"] == count
    assert report["bab"]["by_query"]["6"]["answer_flips"] == count
    assert report["bbb"]["net_change_pp"] == 0


def test_slow_gain_preserves_fast_rate_and_nonzero_off_state():
    memory = SlowGainMemory(Config(state_dim=4))
    state = memory.init_state(1, torch.device("cpu"), torch.float32)
    key, old, new, _ = torch.eye(4)
    state["memory.slow"][0] = old.outer(key)
    for gain in (0.0, 0.15, 1.0):
        memory.slow_gain = gain
        out, _, _ = memory.update(state, key[None], new[None], key[None], torch.ones(1, 2))
        torch.testing.assert_close(out["memory.fast"][0], 0.8 * new.outer(key))
        torch.testing.assert_close(out["memory.slow"][0], (old + gain * (new - old)).outer(key))
        if gain == 0:
            assert torch.equal(out["memory.slow"], state["memory.slow"])


def test_three_match_isolates_page_threshold_and_correlated_ranking():
    cells = three_match_vs_cusum(4, 401, "cpu")
    for fixtures in cells.values():
        assert not any(row["early_commit_count"] for row in fixtures.values())
        assert fixtures["weak_triples"]["match_count"] == 4
        assert fixtures["strong_triples"]["commit_rate"] == 1
        for case in ("interleaved", "spikes"):
            assert fixtures[case]["match_count"] == fixtures[case]["commit_rate"] == 0
    assert cells["full_cusum"]["weak_triples"]["commit_rate"] == 0
    assert cells["three_match_only"]["weak_triples"]["commit_rate"] == 1
    assert correlated_support_ranking(4, 401, "cpu") == {"full_gram": 1.0, "diagonal": 0.5}


@pytest.mark.parametrize("probe", run_t8c_probes.PROBES)
def test_cpu_cli_finite_json(probe, tmp_path):
    path = tmp_path / "probe.json"
    run_t8c_probes.main([
        "--probe", probe, "--steps", "2", "--batch-size", "1", "--eval-pairs", "1",
        "--eval-episodes", "1", "--eval-lens", "256", "--device", "cpu", "--output-json", str(path),
    ])
    report = json.loads(path.read_text(), parse_constant=pytest.fail)
    json.dumps(report, allow_nan=False)
    assert report["probe"] == probe
    if probe == "t5_two_reflector":
        assert report["optimizer_steps"] == 0
        assert report["eval_results"][t5.TWO_RULE]["all_4_probes_exact"] == 1
    elif probe.startswith("t5_h4_"):
        assert report["optimizer_steps"] == 2
        assert report["eval_results"][t5.TWO_RULE]["rebind_activation_count"] == 2
        gradients = report["mean_pre_clip_semantic_gradient_norms"]
        assert len(gradients) == 4
        assert all(g == 0 for g in gradients) if probe == "t5_h4_frozen_analytic" else min(gradients) > 0
    elif probe == "t6_native_slow_gain":
        assert report["optimizer_steps"] == 2
        cell = report["eval_results"]["256"]
        assert cell["identical_frozen_gates"] and not cell["extension_screen_passed"]
        assert set(cell["interventions"]) == {"0.15", "1.0", "persistence_off"}
    else:
        assert report["optimizer_steps"] == 0
        assert set(report["eval_results"]) == {"three_match_only", "full_cusum"}
