"""Check matched evaluation worlds, controlled retrieval and registered budgets."""

import json

import numpy as np
import pytest

from meis_v5 import aggregate_regime_s as aggregate
from meis_v5 import data_mix, eval_regime_s as evaluate
from meis_v5.config import ModelConfig, SLOTS_12
from meis_v5.contracts import ForwardOutput

from .test_train_eval_smoke import _Mixer, _Model, _slot_result


def test_fixed_worlds_and_controlled_f2_twins(monkeypatch):
    monkeypatch.setattr(data_mix, "RegimeSDataMixer", _Mixer)

    class Reader(_Model):
        def forward_sample(self, sample, **options):
            if sample.memory is not None:
                trace.append((sample.family_id, sample.input_ids.tolist(), options))
            if sample.kind != "f2_interference":
                return super().forward_sample(sample, **options)
            controlled = sample.meta["retrieval_controlled"]
            assert controlled == (options.get("ablation") == "oracle_route")
            logits = self.weights.new_zeros(1, sample.input_ids.size(1), 512)
            if controlled:
                rid, = sample.memory.valid_terminal_ids
                assert rid == sample.meta["authorized_record_id"]
                record = next(r for r in sample.memory.records if r.record_id == rid)
                positions = sample.answer_mask[0].nonzero().flatten()
                logits[0, positions, list(record.payload_token_ids)] = 1
            return ForwardOutput(logits)

    worlds = []
    for seed in (501, 502):
        trace = []
        result = evaluate.evaluate_model(
            Reader(), ModelConfig.tiny(), None, seed, "direct_ptr", f"run_{seed}", {},
            n_eval_families=1, n_text_batches=1, allow_synthetic_text=True, quick_smoke=True,
        )
        assert result["eval_benchmark_seed"] == 202601 and result["seed"] == seed
        assert result["f2_interference"]["M4"]["acc"] == 0
        assert result["f2_interference"]["M7"]["acc"] == 0
        controlled = result["f2_interference_controlled"]
        assert all(controlled[f"M{i}"]["acc"] == 1 for i in range(1, 8))
        worlds.append(trace)
    assert worlds[0] == worlds[1]


def test_contrasts_match_training_seed_and_world_before_pooling():
    def run(ids, outcomes, world=202601):
        return {"eval_benchmark_seed": world,
                "f1_binding": {"std": {"family_ids": ids, "per_family": outcomes}}}

    matrix = {
        501: {"a": run(["x", "y"], [1, 1]), "b": run(["x"], [0])},
        502: {"a": run(["x"], [0]), "b": run(["x", "y"], [1, 0])},
    }

    def contrast():
        return aggregate._contrast(matrix, "a", "b", "f1_std", 32, np.random.default_rng(1))

    result = contrast()
    assert result["by_seed"] == {"501": 1, "502": -1}
    assert result["ci95_by_seed"] == {"501": [1, 1], "502": [-1, -1]}
    assert result["n_families"] == 1 and result["ci95"] == [0, 0]
    matrix[502]["a"]["eval_benchmark_seed"] = 502
    assert contrast()["by_seed"] == {"501": 1}
    matrix[502]["b"]["eval_benchmark_seed"] = 502
    assert contrast()["n_families"] == 2


def test_scoreboard_forecasts_planned_budget_and_excludes_canaries(tmp_path):
    for slot in SLOTS_12:
        run = _slot_result(slot)
        run["train_meta"] = {"updates": 96, "planned_total_updates": 512,
                             "global_tokens_per_update": 32768}
        run["systems"]["final_32_tokens_per_sec"] = 2500
        f2 = run["f2_interference"]
        run["f2_interference_controlled"] = dict(f2, M4=f2["M5"], D_m=0)
        (tmp_path / f"{slot.slot_id}_result.json").write_text(json.dumps(run))
    summary = aggregate.aggregate(tmp_path, n_boot=32)
    g6 = summary["gates"]["G6"]
    assert g6["forecast_gpu_h"] == pytest.approx(4 + 12 * 512 * 32768 / (2500 * 3600))
    assert g6["status"] == "FAIL"
    slot = summary["slots"]["slot_08"]
    assert slot["f2_interference"]["M4"] == 31 / 32
    assert slot["f2_interference_controlled"]["M4"] == 1
    md = aggregate._markdown(summary)
    assert "End-to-end" in md and "Retrieval-controlled" in md
    assert "Seed 501" in md and "Seed 502" in md and "Pooled" in md

    # A misnamed diagnostic must have the same effect as an absent slot.
    path = tmp_path / "slot_08_result.json"
    canary = json.loads(path.read_text())
    canary["is_diagnostic_canary"] = True
    canary["gate_g0_causality"]["pass"] = False
    path.write_text(json.dumps(canary))
    excluded = aggregate.aggregate(tmp_path, n_boot=32)
    assert excluded["missing_slots"] == ["slot_08"]
    assert excluded["gpu_hours"]["training"] == 5.5
    assert excluded["gates"]["G0"]["status"] == excluded["gates"]["G6"]["status"] == "MISSING"
    assert excluded["contrasts"]["c4_rtr_vs_direct_ptr.f1_std"]["by_seed"] == {"502": 15 / 32}
