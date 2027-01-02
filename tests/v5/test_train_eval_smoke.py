"""Exercise the Week-1 entry points without weights, downloads or GPU access."""

import json
import math
import random
import sys
from types import ModuleType

import numpy as np
import pytest
import torch
from torch import nn

from meis_v5 import aggregate_regime_s as aggregate
from meis_v5 import eval_regime_s as evaluate
from meis_v5 import train_regime_s as train
from meis_v5.config import ModelConfig, SLOTS_12, TrainConfig
from meis_v5.contracts import BatchSample, ForwardOutput, MemoryContext, StructuredRecord


def _sample(kind, index, length=8, **meta):
    ids = torch.full((1, length), 9, dtype=torch.long)
    targets = ids.clone()
    targets[0, 0] = -100
    sample = BatchSample(kind, ids, targets, family_id=f"{kind}_{index}", meta=meta,
                         doc_ids=torch.zeros_like(ids),
                         boundary_pos=torch.arange(length)[None, :] % 16)
    if kind == "text":
        return sample
    sample.answer_mask = torch.zeros_like(ids, dtype=torch.bool)
    sample.answer_mask[0, -1] = True
    records = tuple(
        StructuredRecord(
            record_id=str(i), role="terminal", canonical_role="value", scope_id="s",
            entity_id=str(i), relation="value", epoch=0, physical_pos=i, binding_key=str(i),
            header_token_ids=(20 + i,), payload_token_ids=(256 + i,), support_node=str(i),
            is_terminal_record=True, is_valid_gt=i == 0,
        ) for i in range(2)
    )
    sample.memory = MemoryContext(
        records, eligible_mask=(True, False), valid_terminal_ids=("0",),
        isolate_query_segment=True, query_start_idx=length - 3,
    )
    if meta.get("condition") in ("M6", "M7"):
        sample.cf_preserves_answer = meta["condition"] == "M6"
        twin = ids.clone()
        twin[0, 0] = 12
        if not sample.cf_preserves_answer:
            twin[0, -1] = 10
        sample.cf_input_ids = twin
        sample.cf_memory = sample.memory
        sample.meta["cf_answer_ids"] = (int(twin[0, -1]),)
    return sample


class _Mixer:
    def __init__(self, data_dir, cfg, train_cfg, seed, allow_synthetic_text_for_unit_test=False):
        assert allow_synthetic_text_for_unit_test and data_dir is None

    def next_sample(self, seq_len, step):
        if step % 4 == 0:
            sample = _sample("text", step, seq_len)
            sample.target_ids[0, -1] = random.randrange(12, 18)
            sample.input_ids[0, 1] = int(np.random.randint(12, 18))
            return sample
        condition = ("M1", "M6", "M7", "M4")[step % 4]
        return _sample("f2_interference", step, seq_len, condition=condition)

    def get_val_text_batches(self, split, seq_len, n_batches):
        assert split in ("fineweb_val", "wikitext103_val")
        return [_sample("text", i, seq_len) for i in range(n_batches)]


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(3 * torch.eye(32))
        self.calls = []

    def count_params(self):
        return {"total": self.weights.numel()}

    def forward_sample(self, sample, ablation=None, payload_budget=None,
                       force_expansion=False, replay_raw_ids=False):
        self.calls.append((ablation, payload_budget, replay_raw_ids))
        if sample.input_ids.size(1) >= 32768:
            raise torch.cuda.OutOfMemoryError("synthetic CUDA out of memory")
        if self.training:
            assert force_expansion
            if sample.meta.get("condition") == "M7":
                assert sample.input_ids[0, -1] == 9, "authority swap used as a consistency twin"
        logits = self.weights[sample.input_ids % 32]
        if self.training:
            logits = logits + torch.rand_like(logits) * 0.01
        if ablation == "no_binding":
            logits = logits.roll(1, dims=-1)
        if sample.kind == "text":
            return ForwardOutput(logits)
        return ForwardOutput(
            logits, route_loss=self.weights[0, 0].square(), valid_logits=self.weights[1, :2],
            valid_targets=self.weights.new_tensor([1.0, 0.0]), selected_terminal_indices=(0,),
            state_bits=128, distractor_sensitivity=self.weights.new_tensor(0.125), diff_lambda=0.25,
        )


@pytest.fixture
def adapters(monkeypatch):
    def module(name, **items):
        stub = ModuleType("meis_v5." + name)
        vars(stub).update(items)
        monkeypatch.setitem(sys.modules, stub.__name__, stub)

    def f1(split, n_families, cfg, seed):
        return [_sample("f1_binding", i, depth=d, layout=layout)
                for i in range(n_families) for d, layout in ((1, "std"), (2, "reord"), (4, "std"))]

    def isolated(split, n_families, cfg, seed):
        return [_sample("f1_binding", i, depth=1, layout="isolated_access")
                for i in range(n_families)]

    def f2(split, n_families, cfg, seed, retrieval_controlled=False):
        return [_sample("f2_interference", i, condition=f"M{m}", retrieval_controlled=retrieval_controlled)
                for i in range(n_families) for m in range(1, 8)]

    def f3(split, n_families, tier, cfg, seed):
        events = (("alternative", 2), ("alternative", 6), ("circular", 2), ("aliasing", 1))
        return [_sample("f3_atms", i, case=case, step=step, tier=tier)
                for i in range(n_families) for case, step in events]

    def sweep(n_records_list, alphabet_size, seed):
        return [_sample("f3_atms", seed, N=n, info_bits=n * math.log2(alphabet_size))
                for n in n_records_list]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    module("arms", build_model=lambda arm, cfg: _Model())
    module("data_mix", RegimeSDataMixer=_Mixer)
    module("atms", compute_record_eligibility=lambda records, graph: tuple(r.is_valid_gt for r in records))
    module("benchmarks", __path__=[])
    module("benchmarks.f1_binding", generate_f1_eval_set=f1, make_f1_isolated_access_set=isolated,
           simultaneous_access_ceiling=lambda: 31 / 256)
    module("benchmarks.f2_interference", generate_f2_eval_set=f2)
    module("benchmarks.f3_atms_revision", generate_f3_eval_set=f3, make_c3_capacity_sweep=sweep)


def test_train_resume_and_opt_cleanup(adapters, tmp_path, capsys, monkeypatch):
    args = ["--tiny", "--slot-id", "slot_08", "--stage1-end-update", "3",
            "--global-tokens-per-update", "512", "--out-dir", str(tmp_path),
            "--ckpt-dir", str(tmp_path)]
    train.main([*args, "--updates", "4", "--keep-opt-ckpt", "--eval-every", "2,4"])
    opt = tmp_path / "slot_08.opt.pt"
    saved = torch.load(opt, map_location="cpu", weights_only=True)
    assert saved["step"] == 4 and saved["optimizer"]["state"] and saved["rng"]["torch"].numel()
    assert (tmp_path / "slot_08_step_2_result.json").is_file()

    def interrupted(*args, **kwargs):
        raise RuntimeError("interrupted evaluation")

    resume = [*args, "--updates", "6", "--resume-from", str(opt)]
    with monkeypatch.context() as patch:
        patch.setattr(train, "evaluate_model", interrupted)
        with pytest.raises(RuntimeError, match="interrupted evaluation"):
            train.main(resume)
    assert torch.load(opt, weights_only=True)["step"] == 6
    assert json.loads((tmp_path / "slot_08_result.json").read_text())["train_meta"]["step"] == 4
    train.main(resume)
    assert not opt.exists() and not list(tmp_path.glob("*.tmp"))
    assert "SCHEDULEURM_PROGRESS: 6/6" in capsys.readouterr().out
    result = json.loads((tmp_path / "slot_08_result.json").read_text())
    assert (result["slot_id"], result["arm"], result["seed"]) == ("slot_08", "c4_rtr", 501)
    assert {"lm_eval", "gate_g1_replay", "f1_binding", "f2_interference",
            "f3_atms", "ablations", "systems"} <= result.keys()
    meta = result["train_meta"]
    assert meta["step"] == 6 and meta["train_wall_sec"] > saved["elapsed_sec"]
    rows = meta["updates_log"]
    assert [r["seq_len"] for r in rows] == [64] * 3 + [128] * 3
    assert meta["final_32_tokens_per_sec"] == pytest.approx(6 * 512 / sum(r["wall_sec"] for r in rows))
    diag = meta["gradient_diagnostics"]["6"]
    assert set(diag["norms"]) == {"text", "synth_ntp", "answer", "route", "valid", "counterfactual"}
    assert len(diag["cosines"]) == 15
    assert rows[0]["losses"]["route"] == pytest.approx(9.0)
    assert rows[0]["losses"]["counterfactual"] > 0
    assert aggregate.aggregate(tmp_path, n_boot=32)["n_slots"] == 1

    path = tmp_path / "slot_08_final_model.pt"
    resumed = torch.load(path, weights_only=True)
    assert "optimizer" not in resumed and resumed["step"] == 6
    train.main([*args, "--updates", "6"])
    uninterrupted = torch.load(path, weights_only=True)
    torch.testing.assert_close(resumed["model"]["weights"], uninterrupted["model"]["weights"],
                               rtol=0, atol=0)
    canary = train._parse_args(["--arm", "c4_rtr", "--hot-canary"])[1]
    assert canary.updates == 96 and canary.stage1_end_update == 0
    assert train.learning_rate(32, TrainConfig()) == pytest.approx(6e-4)
    assert train.learning_rate(512, TrainConfig()) == pytest.approx(6e-5)

    bad = _Model()
    with torch.no_grad():
        bad.weights.fill_(float("nan"))
    monkeypatch.setattr(sys.modules["meis_v5.arms"], "build_model", lambda arm, cfg: bad)
    with pytest.raises(FloatingPointError, match="NaN/Inf loss at step 1.*text_0"):
        train.main([*args, "--updates", "1"])


def test_cosine_horizon_and_canary_budget(adapters, tmp_path, monkeypatch):
    # Keep the real optimizer and checkpoint loop, with a scalar loss per update.
    def loss(model, sample, force_expansion):
        key = "text" if sample.kind == "text" else "synth_ntp"
        return {key: model.weights[0, 0].square()}, {}

    monkeypatch.setattr(train, "_loss_sums", loss)
    args = ["--tiny", "--slot-id", "slot_08", "--out-dir", str(tmp_path),
            "--ckpt-dir", str(tmp_path), "--global-tokens-per-update", "8",
            "--seq-len-stage1", "8", "--seq-len-stage2", "8"]
    early = train.main([*args, "--updates", "96", "--lr-total-updates", "512", "--keep-opt-ckpt"])
    opt = tmp_path / "slot_08.opt.pt"
    with pytest.raises(ValueError, match="--lr-total-updates"):
        train.main([*args, "--updates", "256", "--resume-from", str(opt)])
    full = train.main([*args, "--updates", "512", "--keep-opt-ckpt"])
    lr96 = full["train_meta"]["updates_log"][95]["lr"]
    assert lr96 == train.learning_rate(96, TrainConfig())
    assert early["train_meta"]["updates_log"][-1]["lr"] == lr96
    assert early["planned_total_updates"] == 512

    train.main([*args, "--hot-canary"])
    canary = json.loads((tmp_path / "canary_c4_rtr_s501.json").read_text())
    assert canary["is_diagnostic_canary"] is True and canary["planned_total_updates"] == 512
    meta = canary["train_meta"]
    assert meta["step"] == 96 and meta["updates_log"][-1]["lr"] == lr96
    assert canary["projected_full_gpu_h"] == 512 * 8 / (meta["final_32_tokens_per_sec"] * 3600)
    assert json.loads((tmp_path / "slot_08_result.json").read_text())["train_meta"]["step"] == 512
    assert torch.load(opt, weights_only=True)["step"] == 512
    assert torch.load(tmp_path / "slot_08_final_model.pt", weights_only=True)["step"] == 512


def test_eval_schema_and_oom_safety(adapters):
    model = _Model()
    result = evaluate.evaluate_model(
        model, ModelConfig.tiny(), None, 501, "c4_rtr", "slot_08", {"train_wall_sec": 12.0},
        n_eval_families=2, n_text_batches=1, allow_synthetic_text=True, quick_smoke=True,
    )
    assert model.training
    json.dumps(result, allow_nan=False)
    lm = result["lm_eval"]
    assert set(lm["boundary_nll"]) == {"0-3", "4-7", "8-15", "16-31", "32-63"}
    assert lm["boundary_nll"]["32-63"] is None
    for split in ("fineweb_val", "wikitext103_val"):
        assert lm[f"{split}_ppl"] == pytest.approx(math.exp(lm[f"{split}_loss"]))
    assert result["gate_g0_causality"]["pass"]
    replay = result["gate_g1_replay"]
    assert replay["pass"] and replay["max_abs_diff"] == replay["mean_abs_diff"] == 0
    assert any(replayed for _, _, replayed in model.calls)
    f1 = result["f1_binding"]
    assert f1["isolated_access"]["ceiling"] == 31 / 256
    assert f1["std"]["per_family"] == [True, True] and f1["no_binding"]["acc"] == 0
    f2 = result["f2_interference"]
    assert f2["invariance_rate"] == f2["responsiveness_rate"] == 1
    assert f2["D_m"] == 0 and f2["distractor_sensitivity"] == 0.125 and f2["diff_lambda"] == 0.25
    f3 = result["f3_atms"]
    assert f3["typed_closure_n"] == 2 and f3["typed_closure_errors"] == f3["stale_exposure_count"] == 0
    assert f3["restoration_pass_rate"] == f3["aliasing_detection_rate"] == 1
    assert f3["learned_tier"]["per_family"] == [True, True]
    assert all(row["chi"] == row["info_bits"] / 128 for row in f3["c3_chi_sweep"])
    assert set(result["ablations"]) == {
        "no_binding", "lww", "no_quarantine", "shuffle_proofs", "force_k16", "oracle_route",
        "payload_budget_2",
    }
    assert (None, 2, False) in model.calls
    systems = result["systems"]
    assert systems["eval_16k_ok"] is True and systems["eval_32k_ok"] == "oom"
    assert systems["state_bits"] == 128 and systems["train_wall_sec"] == 12


def _slot_result(slot, ordinary_correct=16):
    arm = slot.arm
    flagship = arm == "c4_rtr"

    def cell(correct):
        order = list(range(32))
        if not flagship:
            order.reverse()
        return {"family_ids": [str(i) for i in order], "per_family": [i < correct for i in order],
                "acc": correct / 32}

    loss = math.log(10.2 if arm == "local4_swa12" else 10.0)
    competing = {"c4_rtr": 31, "c1_diff": 24, "c1_sparse": ordinary_correct}.get(arm, 16)
    return {
        "slot_id": slot.slot_id, "seed": slot.seed, "arm": arm,
        "eval_benchmark_seed": evaluate.EVAL_BENCHMARK_SEED,
        "gate_g0_causality": {"pass": True}, "gate_g1_replay": {"pass": True},
        "lm_eval": {
            "fineweb_val_ppl": math.exp(loss), "boundary_nll": {"0-3": loss},
            "fineweb_val_batches": [{"family_id": str(i), "nll_sum": 32 * loss, "tokens": 32}
                                    for i in range(8)],
        },
        "f1_binding": {
            "std": cell(31 if flagship else 16), "reord": cell(30 if flagship else 20),
            "isolated_access": cell(32 if flagship else 2), "no_binding_isolated": cell(3),
        },
        "f2_interference": {
            "M1": cell(32), "M4": cell(competing), "M5": cell(32), "M6": cell(32), "M7": cell(32),
            "D_m": 1 - competing / 32,
        },
        "f3_atms": {
            "typed_tier": cell(32), "learned_tier": cell(31 if flagship else 24),
            "typed_closure_errors": 0, "typed_closure_n": 32, "stale_exposure_count": 0,
            "stale_exposure_n": 32, "collateral_invalidation_count": 0, "collateral_invalidation_n": 32,
            "circular_trap_pass_rate": 1, "surviving_proof_pass_rate": 1, "restoration_pass_rate": 1,
            "aliasing_detection_rate": 1,
        },
        "systems": {"train_wall_sec": 1800, "peak_vram_mib": 9700, "final_32_tokens_per_sec": 9000},
    }


def test_aggregate_paired_bootstrap_holm_and_gates(tmp_path):
    for slot in SLOTS_12:
        (tmp_path / f"{slot.slot_id}_result.json").write_text(json.dumps(_slot_result(slot)))
    md = tmp_path / "02_regime_s_scoreboard.md"
    out = tmp_path / "02_regime_s_summary.json"
    aggregate.main(["--results-dir", str(tmp_path), "--out-json", str(out), "--out-md", str(md)])
    summary = json.loads(out.read_text())
    assert summary["n_slots"] == 12 and "12/12" in md.read_text()
    assert summary["gpu_hours"] == {"training": 6, "overhead": 4, "total": 10}
    assert summary["zero_error_upper_95_512"] == pytest.approx(1 - 0.05 ** (1 / 512))
    assert summary["zero_error_upper_95_512"] == pytest.approx(0.0058, abs=0.00005)
    tests = summary["contrasts"]
    assert len(tests) == 14 and summary["n_boot"] == 10_000
    std = tests["c4_rtr_vs_direct_ptr.f1_std"]
    assert std["n_families"] == 32 and (std["wins"], std["losses"]) == (15, 0)
    assert std["p_raw"] == 2 / (2**15) and std["estimate"] == 15 / 32
    assert std["ci95"] == pytest.approx([10 / 32, 21 / 32], abs=1 / 32)
    assert tests["c4_rtr_vs_direct_ptr.f1_isolated"]["p_holm"] == 14 * 2 / (2**30)
    assert aggregate.holm_adjust([0.04, 0.01, 0.03, 0.005]) == pytest.approx([0.06, 0.03, 0.06, 0.02])
    assert tests["c4_rtr_vs_c1_diff.f2_R_m"]["estimate"] == pytest.approx(7 / 16)
    assert tests["local4_swa12_vs_full_causal.ppl_ratio"]["ci95"] == pytest.approx([1.02, 1.02])
    assert [summary["gates"][f"G{i}"]["status"] for i in range(8)] == ["PASS"] * 7 + ["PENDING"]
    assert [summary["kill_switches"][f"F{i}"]["status"] for i in (1, 2, 3)] == ["PASS"] * 3

    (tmp_path / "slot_05_result.json").write_text(json.dumps(_slot_result(SLOTS_12[4], 31)))
    (tmp_path / "slot_12_result.json").unlink()
    partial = aggregate.aggregate(tmp_path, n_boot=64)
    assert partial["missing_slots"] == ["slot_12"] and partial["slots"]["slot_12"]["status"] == "MISSING"
    assert partial["gates"]["G7"]["status"] == "MISSING"
    assert partial["gates"]["G4"]["status"] == "UNINFORMATIVE"
    assert partial["contrasts"]["c4_rtr_vs_c1_diff.f2_R_m"]["status"] == "UNINFORMATIVE"


def test_gpu_telemetry_uuid_prefix(monkeypatch):
    from types import SimpleNamespace

    bare_uuid = "35e219d6-005a-d858-7362-2822e62c35a0"
    prefixed_uuid = f"GPU-{bare_uuid}"
    calls = []

    def fake_props(device):
        return SimpleNamespace(name="NVIDIA GeForce RTX 3080 Ti", uuid=bare_uuid)

    def fake_check_output(cmd, text=True, timeout=5):
        calls.append(list(cmd))
        return f"{prefixed_uuid}, 4096, 61, 210.5, 1890\n"

    monkeypatch.setattr(torch.cuda, "get_device_properties", fake_props)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 2048 * 2**20)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 2560 * 2**20)
    monkeypatch.setattr(train.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(train.subprocess, "check_output", fake_check_output)

    meta = {"gpu_samples": [], "peak_vram_mib": 0.0, "gpu_model": None,
            "gpu_uuid": None, "peak_temp_c": None}
    train._sample_gpu(meta, 1, torch.device("cuda", 0))
    assert calls[0][1:3] == ["-i", prefixed_uuid]
    assert meta["gpu_uuid"] == prefixed_uuid
    assert meta["peak_temp_c"] == 61.0
    assert "telemetry_error" not in meta["gpu_samples"][0]

    # Already-prefixed UUID must not be double-prefixed.
    monkeypatch.setattr(
        torch.cuda, "get_device_properties",
        lambda device: SimpleNamespace(name="NVIDIA GeForce RTX 3080 Ti", uuid=prefixed_uuid),
    )
    train._sample_gpu(meta, 2, torch.device("cuda", 0))
    assert calls[1][1:3] == ["-i", prefixed_uuid]
    assert meta["gpu_uuid"] == prefixed_uuid

    # Even if nvidia-smi fails, gpu_uuid stays populated.
    def fake_fail(cmd, text=True, timeout=5):
        raise train.subprocess.CalledProcessError(6, cmd)

    monkeypatch.setattr(train.subprocess, "check_output", fake_fail)
    meta_fail = {"gpu_samples": [], "peak_vram_mib": 0.0, "gpu_model": None,
                 "gpu_uuid": None, "peak_temp_c": None}
    train._sample_gpu(meta_fail, 1, torch.device("cuda", 0))
    assert meta_fail["gpu_uuid"] == prefixed_uuid
    assert "telemetry_error" in meta_fail["gpu_samples"][0]


def test_m6_causal_decode_short_circuit():
    class _PrefixModel(nn.Module):
        def __init__(self, first_mismatch_at: int | None):
            super().__init__()
            self.first_mismatch_at = first_mismatch_at
            self.calls = 0

        def forward_sample(self, sample, **options):
            self.calls += 1
            ids = sample.input_ids
            b, t = ids.shape
            logits = torch.zeros((b, t, 16), dtype=torch.float32)
            # Positions 2, 3, 4, 5 predict gold tokens 3, 4, 5, 6 when fed gold.
            for p in range(2, 6):
                target = p + 1
                if self.first_mismatch_at is not None and p == 2 + self.first_mismatch_at:
                    target = 9
                elif self.first_mismatch_at is not None and p > 2 + self.first_mismatch_at:
                    # Depend on the previously fed token to verify autoregressive feedback.
                    prev_tok = int(ids[0, p].item())
                    target = (prev_tok + 2) % 16
                logits[0, p, target] = 10.0
            return ForwardOutput(logits)

    def _naive_decode(model, sample):
        mask = sample.answer_mask & (sample.target_ids != -100)
        positions = mask[0].nonzero().flatten().tolist()
        ids = sample.input_ids.clone()
        pred = []
        for i, pos in enumerate(positions):
            if i:
                ids[0, positions[i - 1] + 1] = pred[-1]
            out = model.forward_sample(sample if i == 0 else type(sample)(**{**vars(sample), "input_ids": ids}))
            pred.append(out.logits[0, pos].argmax().item())
        return pred

    ids = torch.tensor([[1, 2, 0, 3, 4, 5, 6]], dtype=torch.long)
    sample = BatchSample(
        "f2_interference", ids[:, :-1], ids[:, 1:].clone(),
        answer_mask=torch.tensor([[False, False, True, True, True, True]]),
        family_id="sc_test",
    )

    # Exact gold prefix: strictly 1 forward pass.
    m_exact = _PrefixModel(first_mismatch_at=None)
    pred, gold, _ = evaluate._answers(m_exact, sample, decode=True)
    assert pred == gold == [3, 4, 5, 6]
    assert m_exact.calls == 1

    # Mismatches at token 0, 1, 2: identical to naive step-by-step decoding.
    for mismatch_at, expected_calls in ((0, 4), (1, 3), (2, 2)):
        m_sc = _PrefixModel(first_mismatch_at=mismatch_at)
        m_naive = _PrefixModel(first_mismatch_at=mismatch_at)
        pred_sc, gold_sc, _ = evaluate._answers(m_sc, sample, decode=True)
        pred_naive = _naive_decode(m_naive, sample)
        assert pred_sc == pred_naive
        assert gold_sc == [3, 4, 5, 6]
        assert m_sc.calls == expected_calls


def test_batched_eval_exact_equivalence_all_9_arms():
    from meis_v5.arms import build_model
    from meis_v5.config import ALL_ARMS

    cfg = ModelConfig.tiny()
    for arm in ALL_ARMS:
        torch.manual_seed(1234)
        model = build_model(arm, cfg).to("cpu").eval()
        seq = evaluate.evaluate_model(
            model, cfg, None, 501, arm, f"eq_{arm}", {"train_wall_sec": 1.0},
            n_eval_families=4, n_text_batches=1, allow_synthetic_text=True,
            quick_smoke=True, _force_sequential=True,
        )
        bat = evaluate.evaluate_model(
            model, cfg, None, 501, arm, f"eq_{arm}", {"train_wall_sec": 1.0},
            n_eval_families=4, n_text_batches=1, allow_synthetic_text=True,
            quick_smoke=True, _force_sequential=False,
        )
        assert bat["f1_binding"] == seq["f1_binding"], f"{arm}: f1 mismatch"
        assert bat["f3_atms"] == seq["f3_atms"], f"{arm}: f3 mismatch"
        assert bat["ablations"] == seq["ablations"], f"{arm}: ablations mismatch"
        for panel in ("f2_interference", "f2_interference_controlled"):
            s_p, b_p = seq[panel], bat[panel]
            assert b_p.keys() == s_p.keys(), f"{arm}: {panel} keys mismatch"
            for k in s_p:
                if k in ("distractor_sensitivity", "diff_lambda") and s_p[k] is not None:
                    assert b_p[k] == pytest.approx(s_p[k], abs=1e-5), f"{arm}: {panel}.{k} mismatch"
                else:
                    assert b_p[k] == s_p[k], f"{arm}: {panel}.{k} mismatch"
