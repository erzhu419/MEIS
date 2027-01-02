"""Week-1c pairing, reader interventions and timing canaries on synthetic data."""

import hashlib
import json
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from meis_v5 import train_week1c as runner
from meis_v5.arms import build_model
from meis_v5.benchmarks.f1_binding import make_f1_isolated_access_sample
from meis_v5.benchmarks.f2_interference import make_f2_sample
from meis_v5.config import (
    WEEK1C_CONFIGS, WEEK1C_LONG_PROBE_OFFSETS, WEEK1C_SEEDS, WEEK1C_SLOTS_33, WEEK1C_TIMING_SEED,
    ModelConfig, TrainConfig, build_week1c_cfg, get_week1c_config,
)
from meis_v5.data_mix import RegimeSDataMixer
from meis_v5.eval_regime_s import EVAL_BENCHMARK_SEED, evaluate_model, to_device
from meis_v5.train_regime_s import _restore_rng, _rng_state


CPU = torch.device("cpu")
DEVICES = [CPU]
if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
    DEVICES.append(torch.device("cuda"))


@pytest.fixture(scope="module", autouse=True)
def _tiny_cpu():
    state, threads = _rng_state(DEVICES[-1]), torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        _restore_rng(state, DEVICES[-1])
        torch.set_num_threads(threads)


def test_matrix_and_reader_contract():
    assert [c.config_id for c in WEEK1C_CONFIGS] == [f"A{i}" for i in range(11)]
    assert WEEK1C_SEEDS == (511, 512, 513)
    assert len(WEEK1C_SLOTS_33) == 33
    assert {s.slot_id for s in WEEK1C_SLOTS_33} == {
        f"{c.config_id}_{c.name}_s{seed}" for c in WEEK1C_CONFIGS for seed in WEEK1C_SEEDS
    }
    for tiny in (False, True):
        base = ModelConfig.tiny() if tiny else ModelConfig()
        for i, spec in enumerate(WEEK1C_CONFIGS):
            cfg = build_week1c_cfg(spec.config_id, tiny)
            if i < 4:
                assert cfg == base
                continue
            assert cfg.header_encoder_mode == "rel_attn"
            assert cfg.role_specific_matching and cfg.gate_genuine_bindings
            if i >= 8:
                assert cfg.page_directory_mode == "norm_additive"
                assert cfg.page_directory_train_layout == "random_balanced"
                assert cfg.page_directory_supervision == "exhaustive_balanced"
                assert cfg.page_directory_num_prototypes == ((1, 2, 4) if tiny else (1, 4, 8))[i - 8]
                assert cfg.page_directory_dim == ((16 if tiny else 64) if i == 10 else None)
                assert cfg.page_directory_singleton_ce_weight == math.sqrt(2) / 15
                assert cfg.page_directory_singleton_ce_scale == 16.0


def test_paired_weights_and_rng():
    states, hashes, rng = {}, {}, {}
    for spec in WEEK1C_CONFIGS:
        key = spec.config_id
        model, hashes[key] = runner.build_paired_week1c_model(key, 511, True, CPU)
        states[key], rng[key] = model.state_dict(), torch.get_rng_state()
        assert set(hashes[key]) == {"full_sha256", "backbone_sha256", "rng_sha256"}
        assert all(len(bytes.fromhex(v)) == 32 for v in hashes[key].values())
    assert len({h["backbone_sha256"] for h in hashes.values()}) == 1
    for name, param in states["A0"].items():
        assert all(torch.equal(state[name], param) for state in states.values())
    assert states["A5"].keys() - states["A4"].keys() == {"reader.cross_attention.diff_lambda"}
    for name, param in states["A4"].items():
        assert torch.equal(states["A5"][name], param)
    assert hashes["A8"] == hashes["A9"]
    assert hashes["A8"]["rng_sha256"] == hashes["A10"]["rng_sha256"]
    assert hashes["A8"]["full_sha256"] != hashes["A10"]["full_sha256"]
    for key in ("A9", "A10"):
        assert torch.equal(rng["A8"], rng[key])
        assert states["A8"].keys() == states[key].keys()
        for name, param in states["A8"].items():
            if key == "A10" and name in ("reader.page_key.weight", "reader.q_bucket.weight"):
                param = param[:16]
            assert torch.equal(param, states[key][name]), name


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("config_id", ["A4", "A5"])
def test_native_c1_answer_gradients(config_id, device):
    model, _ = runner.build_paired_week1c_model(config_id, 511, True, device)
    samples = [make_f2_sample(7, condition=f"M{i}") for i in range(1, 6)]
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        rows = model.forward_train_batch(samples, teacher_route=True, native_c1_f2=True)
        answer = F.cross_entropy(torch.cat([r["answer_logits"] for r in rows]),
                                 torch.cat([r["answer_targets"] for r in rows]))
    for row, count in zip(rows, (1, 2, 16, 16, 16)):
        info = row["extras"]
        assert info["train_payload_count"] == len(row["selected_terminal_indices"]) == count
        assert info["train_used_log_prior"] and info["value_log_prior"].requires_grad
        order = [info["terminal_shortlist_indices"].index(i) for i in row["selected_terminal_indices"]]
        torch.testing.assert_close(info["value_log_prior"].exp(), row["pass1_probs"][order])
    answer.backward()
    params = [model.reader.q1.weight, model.reader.addr.weight]
    if config_id == "A5":
        params.append(model.reader.cross_attention.diff_lambda)
    for p in params:
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
    teacher, = model.forward_train_batch([samples[3]])
    assert teacher["extras"]["train_payload_count"] == 1
    assert not teacher["extras"]["train_used_log_prior"]


def _evaluate(model, *, run_long_probes=False, **options):
    return evaluate_model(
        model, model.cfg, None, 511, model.arm, "test", {}, n_eval_families=2,
        n_text_batches=1, quick_smoke=True, allow_synthetic_text=True, run_long_probes=run_long_probes,
        strict_na_unsupported=True, **options,
    )


EMPTY = {"acc": None, "family_ids": [], "per_family": []}
NA = {**EMPTY, "status": "N/A", "applicable": False}


@pytest.mark.parametrize("i", range(11))
def test_strict_evaluation_by_arm(i):
    key = f"A{i}"
    model, _ = runner.build_paired_week1c_model(key, 511, True, CPU)
    result = _evaluate(model, config_id=key, directory_bf16=i >= 8)
    assert result["config_id"] == key and result["directory_bf16"] == (i >= 8)
    controlled = result["f2_interference_controlled"]
    if i <= 5:
        assert controlled == {"status": "N/A", "applicable": False,
                              "reason": "no_single_record_oracle_route_intervention"}
    else:
        assert controlled["M4"]["family_ids"] == result["f2_interference"]["M4"]["family_ids"]
    cutoffs = {"no_binding": 7, "oracle_route": 4, "force_k16": 8, "payload_budget_2": 6,
               "lww": 4, "no_quarantine": 4, "shuffle_proofs": 4}
    assert result["ablations"].keys() == cutoffs.keys()
    for name, first_supported in cutoffs.items():
        cell = result["ablations"][name]
        if i < first_supported:
            assert cell == NA
        else:
            assert len(cell["per_family"]) == 2 and cell["acc"] is not None
    f1 = result["f1_binding"]
    assert (f1["no_binding_isolated"] == NA) == (i < 7)
    if i >= 6:
        iso = f1["isolated_access"]
        hits = []
        with torch.inference_mode():
            model.eval()
            for j in range(2):
                sample = make_f1_isolated_access_sample(EVAL_BENCHMARK_SEED, family_index=j)
                out = model.forward_sample(sample, directory_bf16=i >= 8)
                indices = out.extras["terminal_shortlist_indices"]
                if any(sample.memory.records[k].record_id in sample.memory.valid_terminal_ids for k in indices):
                    hits.append(iso["per_family"][j])
        assert iso["shortlist_hit_rate"] == len(hits) / 2
        assert iso["em_given_shortlist_hit"] == (sum(hits) / len(hits) if hits else None)


@pytest.mark.parametrize("skip", [False, True])
def test_family_manifest_and_depth_separation(skip, monkeypatch):
    model = build_model("full_causal", ModelConfig.tiny())
    evaluate_batch = model.forward_eval_batch
    deep_rows = []

    def split_outcomes(samples, variants):
        results = evaluate_batch(samples, variants)
        for j, sample in enumerate(samples):
            if sample.kind == "f1_binding":
                deep = sample.meta["depth"] >= 3
                if deep:
                    deep_rows.append(sample.family_id)
                _, gold, *other = results[j, 0]
                results[j, 0] = ([] if deep else gold, gold, *other)
        return results

    monkeypatch.setattr(model, "forward_eval_batch", split_outcomes)
    offsets = {"fineweb_val": 256, "wikitext103_val": 512}
    result = _evaluate(model, skip_f1_depth3_4=skip, text_val_offsets=offsets, forbid_text_wrap=True)
    f1 = result["f1_binding"]
    assert f1["std"]["acc"] == f1["reord"]["acc"] == 1
    assert deep_rows == ([] if skip else f1["std"]["family_ids"])
    if skip:
        assert f1["depth3_4"] == EMPTY
    else:
        assert f1["depth3_4"]["acc"] == 0
    manifest = result["family_manifest"]
    assert manifest["split"] == "eval" and manifest["eval_benchmark_seed"] == EVAL_BENCHMARK_SEED
    assert manifest["n_families"] == 2
    for panel in ("f1_std", "f1_reord", "f1_depth3_4", "f1_isolated", "f2", "f3_typed", "f3_learned"):
        ids = [f"{panel[:2]}_ev_{i:06d}" for i in range(2)]
        if skip and panel == "f1_depth3_4":
            ids = []
        digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        assert manifest[panel] == {"count": len(ids), "sha256": digest}
    mixer = RegimeSDataMixer(None, model.cfg, TrainConfig(), EVAL_BENCHMARK_SEED, True)
    for split, start in offsets.items():
        span = result["lm_eval"]["text_span_manifest"][split]
        assert span == mixer.val_span_manifest(split, 128, 1, start_offset=start)


def test_validation_spans_count_the_last_target():
    mixer = RegimeSDataMixer(None, ModelConfig.tiny(), TrainConfig(), 511, True)
    split = "fineweb_val"
    tokens = mixer._tokens[split]
    last = len(tokens) - 65
    rows = mixer.get_val_text_batches(split, 32, 2, start_offset=last, forbid_wrap=True)
    assert [b.meta["offset"] for b in rows] == [last, last + 32]
    assert torch.cat([b.input_ids for b in rows], -1).flatten().tolist() == tokens[last:-1].tolist()
    span = mixer.val_span_manifest(split, 32, 2, start_offset=last)
    assert span == dict(split=split, start_offset=last, end_offset=len(tokens), seq_len=32,
                        n_batches=2, span_tokens=65, corpus_tokens=len(tokens), wrapped=False,
                        sha256=hashlib.sha256(tokens[last:].tobytes()).hexdigest())
    assert span["sha256"] != mixer.val_span_manifest(split, 32, 2)["sha256"]
    for offset in (-1, last + 1):
        with pytest.raises(ValueError):
            mixer.get_val_text_batches(split, 32, 2, start_offset=offset, forbid_wrap=True)
    wrapped = mixer.val_span_manifest(split, 32, 2, start_offset=last + 1)
    raw = np.concatenate([tokens[-64:], tokens[:1]]).tobytes()
    assert wrapped["wrapped"] and wrapped["sha256"] == hashlib.sha256(raw).hexdigest()
    for args in (("fineweb_train", 32, 1, 0), (split, 0, 1, 0), (split, 32, 0, 0), (split, 32, 1, -1)):
        with pytest.raises(ValueError):
            mixer.val_span_manifest(*args[:3], start_offset=args[3])


def test_long_probe_manifests_include_last_target_even_on_oom(monkeypatch):
    model = build_model("full_causal", ModelConfig.tiny())
    forward = model.forward_sample

    def probe_forward(sample, **kwargs):
        if sample.input_ids.size(1) == 32768:
            raise torch.cuda.OutOfMemoryError("synthetic CUDA out of memory")
        if sample.input_ids.size(1) == 16384:
            return SimpleNamespace(logits=torch.zeros(1, 1, 1))
        return forward(sample, **kwargs)

    monkeypatch.setattr(model, "forward_sample", probe_forward)
    size = WEEK1C_LONG_PROBE_OFFSETS[32768] + 32768 + 1
    result = _evaluate(model, run_long_probes=True, long_probe_offsets=WEEK1C_LONG_PROBE_OFFSETS,
                       forbid_text_wrap=True, synthetic_val_tokens=size)
    assert result["systems"]["eval_16k_ok"] is True
    assert result["systems"]["eval_32k_ok"] == "oom"
    mixer = RegimeSDataMixer(None, model.cfg, TrainConfig(), EVAL_BENCHMARK_SEED, True,
                             synthetic_val_tokens=size)
    for length, start in WEEK1C_LONG_PROBE_OFFSETS.items():
        span = mixer.val_span_manifest("fineweb_val", length, 1, start_offset=start)
        assert result["lm_eval"]["long_probe_manifests"][f"{length // 1024}k"] == dict(
            corpus="fineweb_val", start_offset=start, length=length, end_exclusive=span["end_offset"],
            forbid_wrap=True, sha256=span["sha256"],
        )


def test_timing_and_confirmation_spans(monkeypatch):
    model = SimpleNamespace(cfg=ModelConfig(), arm="full_causal")
    monkeypatch.setattr(runner, "evaluate_model", lambda *args, **kwargs: kwargs)
    flags = ["--config-id", "A0", "--data-dir", "."]
    confirm = runner._parse_args([*flags, "--confirm-eval"])
    assert runner._evaluate(confirm, model, "test", {})["long_probe_offsets"] == WEEK1C_LONG_PROBE_OFFSETS
    timing = runner._parse_args([*flags, "--eval-timing-fixture", "--text-batches", "31"])
    assert runner._evaluate(timing, model, "test", {})["long_probe_offsets"] == {16384: 0, 32768: 0}
    timing.text_batches = 32  # The last target is the first confirmation token.
    with pytest.raises(ValueError, match="--text-batches"):
        runner._evaluate(timing, model, "test", {})


def test_tiny_validation_fixture_beyond_default_corpus():
    args = runner._parse_args(["--config-id", "A0", "--tiny", "--eval-timing-fixture",
                               "--eval-families", "5", "--text-batches", "3"])
    model = build_model("full_causal", ModelConfig.tiny())
    result = runner._evaluate(args, model, "test", {})
    assert result["family_manifest"]["n_families"] == 5
    for span in result["lm_eval"]["text_span_manifest"].values():
        assert span["end_offset"] == span["corpus_tokens"] == 3 * model.cfg.max_seq_len + 1
        assert span["n_batches"] == 3 and not span["wrapped"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("config_id", ["A8", "A9", "A10"])
@torch.inference_mode()
def test_bf16_pages_drive_routing(config_id, device, monkeypatch):
    model, _ = runner.build_paired_week1c_model(config_id, 511, True, device)
    model.eval()
    reader = model.reader
    sample = to_device(make_f1_isolated_access_sample(5), device)
    # Sorted isolated keys are 16..31. The first page is aligned and the second opposed.
    emb = model.backbone.embedding.weight
    emb[16:32].zero_()
    emb[16:24, 0], emb[24:32, 0] = 1, -1
    reader.page_key.weight.copy_(torch.eye(reader.page_key.out_features, model.cfg.d_model))
    reader.null_bias.fill_(-100)
    address = emb.new_zeros(reader.q_bucket.out_features)
    address[0] = 1
    seen = []
    score = reader._score_pages

    def capture(summaries, query):
        seen.append(getattr(summaries, "vectors", summaries).dtype)
        logits = score(summaries, query)
        assert logits.dtype == torch.float32
        return logits

    monkeypatch.setattr(reader, "_score_pages", capture)
    with reader.q_bucket.register_forward_hook(lambda *_: address), torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda",
    ):
        fp = model.forward_sample(sample)
        bf = model.forward_sample(sample, directory_bf16=True)
        batch = model.forward_eval_batch([sample], [(None, None, "sorted"), (None, None, "sorted", True)])
    assert seen == [torch.float32, torch.bfloat16] * 2
    assert fp.extras["directory_bf16"] is False and bf.extras["directory_bf16"] is True
    for out in (fp, bf):
        assert out.extras["bucket_index"] == 0
        assert out.extras["terminal_shortlist_indices"] == tuple(range(8, 16))
        assert out.selected_terminal_indices[0] in range(8, 16)
    assert batch[0, 0] == batch[0, 1]
    assert fp.selected_terminal_indices == bf.selected_terminal_indices


@torch.inference_mode()
def test_bf16_flat_top8_changes_membership_on_rounding():
    # F1 has eight terminals per page even on the tiny decoder.
    cfg = replace(build_week1c_cfg("A10", True), terminal_header_budget=8, page_directory_num_prototypes=8)
    model = build_model("c4_rtr", cfg).eval()
    sample = make_f1_isolated_access_sample(5)
    emb = model.backbone.embedding.weight
    emb[16:32].zero_()
    emb[16:24, :2] = torch.tensor([0.8, 0.6])
    emb[24:32, :2] = torch.tensor([0.802, 0.5973])
    model.reader.page_key.weight.copy_(torch.eye(cfg.page_directory_dim, cfg.d_model))
    # Both first coordinates round to the same BF16 value. The larger second
    # coordinate wins only when the keys are stored in BF16.
    address = emb[24, :cfg.page_directory_dim]
    with model.reader.q_bucket.register_forward_hook(lambda *_: address):
        for bf16, expected in [(False, range(16, 24)), (True, range(8, 16))]:
            out = model.forward_sample(sample, ablation="flat_top8", directory_bf16=bf16)
            assert out.extras["directory_bf16"] == bf16
            assert set(out.extras["terminal_shortlist_indices"]) == set(expected)


@pytest.mark.parametrize("key", [c.config_id for c in WEEK1C_CONFIGS])
def test_timing_canary_and_resume(key, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    spec = get_week1c_config(key)
    slot = f"{key}_{spec.name}_s511"
    args = ["--config-id", key, "--tiny", "--lr-total-updates", "2",
            "--eval-families", "1", "--text-batches", "1", "--eval-timing-fixture"]

    def run(path, steps, *extra):
        runner.main([*args, "--out-dir", str(path), "--ckpt-dir", str(path), "--updates", str(steps), *extra])
        result = json.loads((path / f"{slot}_result.json").read_text())
        checkpoint = torch.load(path / f"{slot}_final_model.pt", map_location=CPU, weights_only=True)
        assert checkpoint["step"] == steps and checkpoint["cfg"] == build_week1c_cfg(key, True).to_dict()
        assert result["is_diagnostic_canary"] == (steps < 2)
        assert result["slot_id"] == slot and result["config_id"] == key and result["arm"] == spec.arm
        assert result["seed"] == 511 and result["init_hashes"] and result["systems"]
        assert result["allocated_wall_sec"] >= result["eval_wall_sec"] > 0 and result["t_75"] > 0
        return result, checkpoint["model"]

    result, weights = run(tmp_path, 2)
    timing = json.loads((tmp_path / f"{slot}_timing_fixture.json").read_text())
    assert timing["directory_bf16"] is (key in ("A8", "A9", "A10"))
    assert timing["family_manifest"]["split"] == "train"
    assert timing["eval_benchmark_seed"] == WEEK1C_TIMING_SEED == 202799
    assert timing["f1_binding"]["depth3_4"] == EMPTY
    for span in timing["lm_eval"]["text_span_manifest"].values():
        assert span["start_offset"] == 0 and not span["wrapped"]
    rows = result["train_meta"]["updates_log"]
    assert len(rows) == 2
    for row in rows:
        assert math.isfinite(row["loss"]) and row["answer_tok_count"] == 216
        if key not in ("A0", "A1", "A2", "A3"):
            assert {"lambda_scope", "lambda_entity", "eq_bias_abs_mean"} <= row["reader_metrics"].keys()
        if key in ("A8", "A9", "A10"):
            assert {"dir_grad_norm", "bucket_tau"} <= row["reader_metrics"].keys()
        if key in ("A4", "A5"):
            assert row["c1_f2_payload_counts_mean"] == (12 + 8 * 2 + 12 * 16) / 32
            assert row["c1_f2_used_log_prior_count"] == 32
        if key == "A5":
            assert math.isfinite(row["diff_lambda"])
    if key != "A10":
        return

    resume = tmp_path / "resume"
    opt = resume / f"{slot}.opt.pt"
    evaluate = runner.evaluate_model

    def timing_with_rng_use(*args, **kwargs):
        # A stochastic timing probe must not change the saved training stream.
        saved = torch.load(opt, map_location=CPU, weights_only=True)
        assert saved["step"] == 1 and saved["optimizer"]["state"]
        assert torch.equal(saved["rng"]["torch"], torch.get_rng_state())
        torch.rand(32)
        return evaluate(*args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(runner, "evaluate_model", timing_with_rng_use)
        run(resume, 1, "--keep-opt-ckpt")
    resumed, resumed_weights = run(resume, 2, "--resume-from", str(opt))
    assert result["init_hashes"] == resumed["init_hashes"]
    assert resumed["train_meta"]["updates_log"][-1]["loss"] == pytest.approx(rows[-1]["loss"], abs=1e-7)
    torch.testing.assert_close(resumed_weights, weights, rtol=0, atol=1e-7)


def test_confirmation_guard_before_training(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(runner, "evaluate_model", lambda *a, **k: pytest.fail("unexpected evaluation"))
    flags = ["--config-id", "A6", "--updates", "1", "--out-dir", str(tmp_path), "--ckpt-dir", str(tmp_path)]
    with pytest.raises(ValueError):
        runner.main([*flags, "--confirm-eval", "--lr-total-updates", "2", "--data-dir", str(tmp_path)])
    with pytest.raises(ValueError, match="--lr-total-updates"):
        runner._parse_args([*flags, "--confirm-eval", "--tiny", "--lr-total-updates", "2"])
    with pytest.raises(ValueError, match="512"):
        runner._parse_args(["--config-id", "A6", "--data-dir", str(tmp_path), "--confirm-eval",
                            "--updates", "96", "--lr-total-updates", "96"])
    with pytest.raises(ValueError):
        runner.main([*flags, "--confirm-eval", "--tiny", "--lr-total-updates", "1", "--eval-timing-fixture"])
    runner.main([*flags, "--tiny", "--lr-total-updates", "1"])
    assert not list(tmp_path.glob("*_timing_fixture.json"))
