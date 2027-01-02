"""Synthetic confirmation panels for the Week-1c scoreboard."""

import json
import math

import numpy as np
import pytest

from meis_v5 import aggregate_week1c as agg
from meis_v5.config import WEEK1C_CONFIRM_TEXT_OFFSETS, WEEK1C_EVAL_SEED, WEEK1C_SLOTS_33


SLOTS = {(s.config_id, s.seed): s for s in WEEK1C_SLOTS_33}
IDS = [f"family_{i:02}" for i in range(16)]
MANIFEST = {
    "split": "eval", "eval_benchmark_seed": WEEK1C_EVAL_SEED, "n_families": 16,
    **{k: {"count": 16, "sha256": "a" * 64} for k in (
        "f1_std", "f1_reord", "f1_depth3_4", "f1_isolated", "f2", "f3_typed", "f3_learned",
    )},
}


def _cell(n):
    return {"acc": n / 16, "family_ids": IDS, "per_family": [i < n for i in range(16)]}


def _result(slot):
    cid = slot.config_id
    lm = {"text_span_manifest": {}}
    for split, local_ratio in (("fineweb_val", 1.02), ("wikitext103_val", 1.06)):
        ratio = {"A2": local_ratio, "A9": 1.01, "A10": 1.05 + (slot.seed - 511) / 10}.get(cid, 1)
        loss = math.log(10 * ratio)
        lm["text_span_manifest"][split] = {"start_offset": WEEK1C_CONFIRM_TEXT_OFFSETS[split], "sha256": "b" * 64}
        lm[f"{split}_ppl"] = math.exp(loss)
        lm[f"{split}_boundary_nll"] = {"0-3": loss}
        lm[f"{split}_batches"] = [
            {"family_id": i, "tokens": 32, "nll_sum": loss * 32} for i in IDS
        ]
    std = {"A10": 15, "A9": 12}.get(cid, 10)
    iso = {"A10": 16, "A6": 2, "A7": 8}.get(cid, 10)
    m4 = {"A10": 15, "A4": 8, "A5": 12}.get(cid, 10)
    f2 = {"M1": _cell(16), "M4": _cell(m4), "M5": _cell(16), "M6": _cell(16), "M7": _cell(16)}
    nb = {"status": "N/A"} if int(cid[1:]) <= 6 else _cell(2)
    return {
        "slot_id": slot.slot_id, "arm": slot.arm, "config_id": cid, "seed": slot.seed,
        "directory_bf16": cid in ("A8", "A9", "A10"), "budget_stop": False,
        "step": 512, "train_meta": {"planned_total_updates": 512},
        "eval_benchmark_seed": WEEK1C_EVAL_SEED, "family_manifest": MANIFEST, "lm_eval": lm,
        "gate_g0_causality": {"pass": True, "future_max_abs_diff": 0, "cross_doc_max_abs_diff": 0,
                              "rejected_payload_max_abs_diff": 0},
        "gate_g1_replay": {"applicable": cid not in ("A0", "A1"), "pass": cid not in ("A0", "A1")},
        "f1_binding": {"std": _cell(std), "reord": _cell(std), "isolated_access": _cell(iso),
                       "no_binding": nb, "no_binding_isolated": nb},
        "ablations": {"no_binding": nb},
        "f2_interference": f2,
        "f2_interference_controlled": {"status": "N/A"} if int(cid[1:]) <= 5 else f2,
        "f3_atms": {"typed_tier": _cell(16), "learned_tier": _cell(16),
                    "typed_closure_errors": 0, "typed_closure_n": 16,
                    "stale_exposure_count": 0, "stale_exposure_n": 16,
                    "collateral_invalidation_count": 0, "collateral_invalidation_n": 16},
        "allocated_wall_sec": 900,
        "systems": {"peak_vram_mib": 9700, "train_wall_sec": 750, "eval_16k_ok": True, "eval_32k_ok": True},
    }


def _diagnostic(slot):
    # Opposite row orders make index pairing produce a spurious spread in the CI.
    order = range(15, -1, -1) if slot.config_id == "A9" else range(16)
    base = {"A8": 0.70, "A9": 0.80, "A10": 0.93 + (slot.seed - 511) / 100}[slot.config_id]
    panel = {"family_ids": [IDS[i] for i in order], "bf16_exh_partition_flips": 5,
             "bf16_exh_partition_total": 16 * 6435, "singleton_top1_acc": 0.875, "flat_top8_hit_rate": 1}
    em = {"em_acc": 1, "family_ids": IDS, "per_family": [True] * 16}
    paged, flat = {}, {}
    for precision, delta in (("fp32", 0), ("bf16", -0.01)):
        scores = [base + delta + i / 1000 for i in order]
        panel[f"{precision}_per_family_acc"] = scores
        panel[f"{precision}_exh_acc"] = sum(scores) / 16
        paged[precision] = dict(em, bkt_acc=1)
        flat[precision] = dict(em, tHit=1, shortlist_hit_rate=1)
    paged["bf16_vs_fp32"] = {"fp32_only": 0, "bf16_only": 0}
    panels = ("f1_std_d1", "f1_std_d2", "f1_isolated", "f2_M4")
    shuffled = dict(em, em_acc=0.125, per_family=_cell(2)["per_family"])
    flagship = slot.config_id == "A10"
    identity = dict(split="eval", benchmark_seed=WEEK1C_EVAL_SEED, n_families=16)
    manifest = {**identity, **{k: v for k, v in MANIFEST.items() if k.startswith("f1_")},
                "f2_M4": MANIFEST["f2"]}
    return {
        **identity, "slot_id": slot.slot_id, "step": 512, "family_manifest": manifest,
        "config_id": slot.config_id, "arm": slot.arm, "seed": slot.seed,
        "exhaustive": dict.fromkeys(panels, panel),
        "layouts": {k: dict.fromkeys(panels, paged) for k in ("sorted", "random_balanced", "rank_stratified")},
        "flat_top8": dict.fromkeys(panels, flat) if flagship else {},
        "shuffled_binding": {"f1_isolated": shuffled, "f1_std": shuffled} if flagship else {},
        "physical_m7": {"overall_acc": 1, "within_page_acc": 1, "cross_page_acc": 1},
        "directory_costs": {"bf16_vec_bytes_per_page": 1024, "est_meta_bytes_per_page": 48,
                            "dot_macs_per_page": 512, "build_microsec_per_2page": 39,
                            "lookup_microsec_per_2page": 97},
    }


def _write(root, slot, data, kind="result"):
    folder = root / slot.slot_id if slot.seed == 512 else root
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{slot.slot_id}_{kind}.json").write_text(json.dumps(data))


def _matrix(root, diagnostics=None):
    for slot in WEEK1C_SLOTS_33:
        _write(root, slot, _result(slot))
        if slot.arm == "c4_rtr":
            _write(diagnostics or root, slot, _diagnostic(slot), "diagnostics")


def test_complete_confirmation_cli(tmp_path):
    _matrix(tmp_path, tmp_path / "diag")
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps({"total_gpu_s": 33 * 900}))
    out, md = tmp_path / "summary.json", tmp_path / "score.md"
    agg.main(["--results-dir", str(tmp_path), "--diagnostics-dir", str(tmp_path / "diag"),
              "--ledger-json", str(ledger), "--out-json", str(out), "--out-md", str(md)])
    summary = json.loads(out.read_text())
    assert summary["n_slots"] == 33 and summary["manifest_parity"]["ok"]
    assert summary["gpu_hours"]["total"] == pytest.approx(33 * 900 / 3600)
    assert sum(d["status"] == "OK" for d in summary["diagnostics"].values()) == 9
    for gate in [*(f"G{i}" for i in range(8)), "F1", "F2", "F3", "Directory"]:
        assert summary["gates"][gate]["status"] == "PASS", gate
    contrasts = summary["contrasts"]
    assert len(contrasts) == 25 and summary["n_boot"] == 10_000
    ranked = sorted(contrasts.values(), key=lambda r: r["p_raw"])
    assert all(r["n_families"] == r["n_clusters"] == 16 for r in ranked)
    assert all(r["p_raw"] <= r["p_holm"] <= 1 for r in ranked)
    assert [r["p_holm"] for r in ranked] == sorted(r["p_holm"] for r in ranked)
    paired = contrasts["A10_vs_A9.exh_6435_d2_bf16"]
    assert paired["by_seed"] == pytest.approx({"511": 0.13, "512": 0.14, "513": 0.15})
    assert paired["ci95_by_seed"]["511"] == pytest.approx([0.13, 0.13])
    assert paired["ci95"] == pytest.approx([0.14, 0.14])
    assert (paired["wins"], paired["losses"]) == (16, 0)
    assert paired["p_raw"] == 2 / 2**16 and paired["p_holm"] == 25 * paired["p_raw"]
    assert contrasts["A10_vs_A5.f2_R_m"]["estimate"] == pytest.approx(3 / 8)
    assert contrasts["A2_vs_A0.fineweb_ppl_ratio"]["estimate"] == pytest.approx(1.02)
    lm = summary["lm_diagnostics"]
    pooled = (1.05 * 1.15 * 1.25) ** (1 / 3)
    assert lm["ratios"]["A10_vs_A2.wikitext_ppl_ratio"]["estimate"] == pytest.approx(pooled / 1.06)
    assert lm["ratios"]["A10_vs_A9.fineweb_ppl_ratio"]["estimate"] == pytest.approx(pooled / 1.01)
    assert lm["boundary_nll"]["fineweb_val"]["A10"]["511"]["0-3"] == pytest.approx(math.log(10.5))
    text = md.read_text()
    assert all(k in text for k in ("33/33", "REGIME_M_HOLD", "PAPER_OFF", "Directory", "BF16", "N/A"))
    assert "None" not in text and "nan" not in text.lower()


def test_m6_m7_are_reported_only_and_g6_requires_ledger(tmp_path):
    _matrix(tmp_path)
    slot = SLOTS["A10", 511]
    run = _result(slot)
    run["f2_interference"].update(M6=_cell(14), M7=_cell(12))
    _write(tmp_path, slot, run)
    summary = agg.aggregate(tmp_path, n_boot=32)
    gates = summary["gates"]
    assert gates["G4"]["status"] == gates["F2"]["status"] == "PASS"
    assert "M6/M7 87.5%/75.0%" in gates["G4"]["evidence"]
    assert summary["gpu_hours"] == {"source": "results", "total": 8.25}
    assert gates["G6"]["status"] == "MISSING"
    assert "ledger missing" in gates["G6"]["evidence"]


@pytest.mark.parametrize("missing", ["diagnostic", "shuffled_binding", "mismatched_ids"])
def test_f1_requires_matching_shuffled_evidence(tmp_path, missing):
    for seed in (511, 512, 513):
        for cid in ("A6", "A7", "A10"):
            slot = SLOTS[cid, seed]
            _write(tmp_path, slot, _result(slot))
        slot = SLOTS["A10", seed]
        diag = _diagnostic(slot)
        if seed == 511:
            if missing == "diagnostic":
                continue
            if missing == "shuffled_binding":
                del diag["shuffled_binding"]
            else:
                diag["shuffled_binding"]["f1_isolated"]["family_ids"] = IDS[:-1] + ["other"]
        _write(tmp_path, slot, diag, "diagnostics")
    assert agg.aggregate(tmp_path, n_boot=32)["gates"]["F1"]["status"] == "MISSING"


def test_one_small_ordinary_gap_precludes_recovery(tmp_path):
    _matrix(tmp_path)
    slot = SLOTS["A4", 512]
    run = _result(slot)
    run["f2_interference"]["M4"] = _cell(16)
    _write(tmp_path, slot, run)
    summary = agg.aggregate(tmp_path, n_boot=32)
    for gate in ("G4", "F2"):
        assert summary["gates"][gate]["status"] == "UNINFORMATIVE"
    for right in ("A4", "A5"):
        assert summary["contrasts"][f"A10_vs_{right}.f2_R_m"]["status"] == "UNINFORMATIVE"


def test_weak_gap_with_an_unevaluated_flagship(tmp_path):
    for cid in ("A4", "A5", "A10"):
        slot = SLOTS[cid, 511]
        _write(tmp_path, slot, _result(slot))
    ref, stopped = SLOTS["A4", 512], SLOTS["A10", 512]
    run = _result(ref)
    run["f2_interference"]["M4"] = _cell(16)
    _write(tmp_path, ref, run)
    _write(tmp_path, stopped, {"slot_id": stopped.slot_id, "arm": stopped.arm, "seed": stopped.seed,
                              "budget_stop": True, "systems": {"train_wall_sec": 720}})
    summary = agg.aggregate(tmp_path, n_boot=32)
    assert summary["slots"][stopped.slot_id]["status"] == "MISSING"
    assert summary["gpu_hours"]["total"] == pytest.approx(1.2)
    assert summary["gates"]["G4"]["status"] == "UNINFORMATIVE"
    assert summary["contrasts"]["A10_vs_A5.f2_R_m"]["status"] == "UNINFORMATIVE"


def test_exhaustive_net_ties_and_unmatched_worlds(tmp_path):
    for seed, n, delta in ((511, 6000, 1), (512, 6200, -1), (513, 6300, 0)):
        for cid in ("A9", "A10"):
            slot = SLOTS[cid, seed]
            run, diag = _result(slot), _diagnostic(slot)
            if seed == 513 and cid == "A9":
                run["eval_benchmark_seed"] += 1
                diag["benchmark_seed"] += 1
            score = float(np.float32((n + (delta if cid == "A10" else 0)) / 6435))
            panel = diag["exhaustive"]["f1_std_d1"]
            panel.update(fp32_per_family_acc=[score] * 16, fp32_exh_acc=score)
            _write(tmp_path, slot, run)
            _write(tmp_path, slot, diag, "diagnostics")
    summary = agg.aggregate(tmp_path, n_boot=32)
    contrast = summary["contrasts"]["A10_vs_A9.exh_6435_d1_fp32"]
    assert set(contrast["by_seed"]) == {"511", "512"}
    assert contrast["discordances_by_seed"]["511"] == {"wins": 16, "losses": 0}
    assert contrast["discordances_by_seed"]["512"] == {"wins": 0, "losses": 16}
    assert contrast["wins"] == contrast["losses"] == 0
    assert contrast["p_raw"] == 1
    assert summary["gates"]["Directory"]["status"] == "FAIL"


def test_unsupported_cells_and_canary(tmp_path):
    ref, canary = SLOTS["A0", 511], SLOTS["A10", 511]
    _write(tmp_path, ref, _result(ref))
    _write(tmp_path, canary, dict(_result(canary), is_diagnostic_canary=True, family_manifest={}))
    summary = agg.aggregate(tmp_path, n_boot=32)
    assert summary["n_slots"] == 1 and summary["manifest_parity"]["ok"]
    assert summary["slots"][canary.slot_id]["status"] == "CANARY_EXCLUDED"
    slot = summary["slots"][ref.slot_id]
    assert slot["f2_interference_controlled"]["status"] == slot["no_binding"] == "N/A"
    assert summary["gates"]["G3"]["status"] == "MISSING"


@pytest.mark.parametrize("name", ["family_manifest", "text_span_manifest"])
def test_manifest_mismatch(tmp_path, name):
    ref, other = SLOTS["A0", 511], SLOTS["A2", 511]
    _write(tmp_path, ref, _result(ref))
    run = _result(other)
    if name == "family_manifest":
        run[name] = dict(MANIFEST, f1_std={"count": 16, "sha256": "c" * 64})
    else:
        run["lm_eval"][name]["fineweb_val"]["sha256"] = "c" * 64
    _write(tmp_path, other, run)
    parity = agg.aggregate(tmp_path, n_boot=32)["manifest_parity"]
    assert not parity["ok"]
    assert any(m["slot_id"] == other.slot_id and m["manifest"] == name for m in parity["mismatches"])


@pytest.mark.parametrize("change", [
    {"split": "dev"}, {"benchmark_seed": WEEK1C_EVAL_SEED + 1}, {"n_families": 8},
    {"f1_std": {"count": 15, "sha256": "a" * 64}},
    {"f2_M4": {"count": 16, "sha256": "c" * 64}},
])
def test_diagnostic_manifest_mismatch_excludes_diagnostic(tmp_path, change):
    for cid in ("A9", "A10"):
        slot = SLOTS[cid, 511]
        diag = _diagnostic(slot)
        if cid == "A10":
            diag["family_manifest"].update(change)
        _write(tmp_path, slot, _result(slot))
        _write(tmp_path, slot, diag, "diagnostics")
    summary = agg.aggregate(tmp_path, n_boot=32)
    sid = SLOTS["A10", 511].slot_id
    assert summary["slots"][sid]["status"] == "OK"
    assert summary["diagnostics"][sid]["status"] == "INVALID_MANIFEST"
    assert summary["contrasts"]["A10_vs_A9.exh_6435_d1_fp32"]["status"] == "MISSING"
    parity = summary["manifest_parity"]
    assert not parity["ok"] and any(m["slot_id"] == sid for m in parity["mismatches"])


def test_paired_rows_require_identical_families_in_both_arms_and_ordinary_gap():
    arms = {cid: _result(SLOTS[cid, 511]) for cid in ("A4", "A5", "A10")}
    arms["A5"]["f2_interference"]["M4"]["family_ids"] = IDS[:-1] + ["other"]
    assert agg._paired_rows(arms, "A10", "A5", "f2_M4") == {}
    arms["A5"] = _result(SLOTS["A5", 511])
    for panel in ("M4", "M5"):
        arms["A4"]["f2_interference"][panel]["family_ids"] = IDS[:-1] + ["other"]
    assert agg._paired_rows(arms, "A10", "A5", "f2_R_m") == {}


def test_recovery_rejects_the_same_missing_m5_family_in_all_arms():
    arms = {cid: _result(SLOTS[cid, 511]) for cid in ("A4", "A5", "A10")}
    for run in arms.values():
        run["f2_interference"]["M5"]["family_ids"] = IDS[:-1] + ["other"]
    assert agg._paired_rows(arms, "A10", "A5", "f2_R_m") == {}


def test_empty_matrix(tmp_path):
    summary = agg.aggregate(tmp_path, n_boot=32)
    assert summary["n_slots"] == 0 and "0/33" in agg._markdown(summary)
    for group in ("slots", "gates", "contrasts"):
        assert all(item["status"] == "MISSING" for item in summary[group].values())


def test_single_seed_gate_failures_and_ledger_precedence(tmp_path):
    _matrix(tmp_path)
    slot = SLOTS["A10", 513]
    run, diag = _result(slot), _diagnostic(slot)
    run["gate_g0_causality"]["rejected_payload_max_abs_diff"] = 0.01
    run["f3_atms"]["collateral_invalidation_count"] = 1
    diag["shuffled_binding"]["f1_isolated"]["em_acc"] = 0.875
    _write(tmp_path, slot, run)
    _write(tmp_path, slot, diag, "diagnostics")
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps({"total_gpu_s": 57601}))
    summary = agg.aggregate(tmp_path, ledger_json=ledger, n_boot=32)
    assert summary["gpu_hours"]["total"] == pytest.approx(57601 / 3600)
    for gate in ("G0", "G5", "F3", "G6", "F1"):
        assert summary["gates"][gate]["status"] == "FAIL", gate


def test_pooled_scores_cannot_hide_a_failed_seed(tmp_path):
    _matrix(tmp_path)
    local, flagship = SLOTS["A2", 513], SLOTS["A10", 513]
    run = _result(local)
    run["lm_eval"]["fineweb_val_ppl"] = 10.4
    for batch in run["lm_eval"]["fineweb_val_batches"]:
        batch["nll_sum"] = batch["tokens"] * math.log(10.4)
    run["gate_g1_replay"]["pass"] = False
    run["systems"]["eval_32k_ok"] = "oom"
    _write(tmp_path, local, run)
    run, diag = _result(flagship), _diagnostic(flagship)
    run["f1_binding"]["no_binding"] = run["f1_binding"]["std"]
    run["f2_interference"]["M1"] = _cell(15)
    panel = diag["exhaustive"]["f1_std_d2"]
    diag["exhaustive"]["f1_std_d2"] = dict(panel, bf16_per_family_acc=[0.78] * 16, bf16_exh_acc=0.78)
    _write(tmp_path, flagship, run)
    _write(tmp_path, flagship, diag, "diagnostics")
    summary = agg.aggregate(tmp_path, n_boot=32)
    assert summary["contrasts"]["A2_vs_A0.fineweb_ppl_ratio"]["estimate"] < 1.03
    assert summary["contrasts"]["A10_vs_A9.exh_6435_d2_bf16"]["estimate"] > 0
    for gate in ("G1", "G2", "G3", "G4", "F2", "G6", "G7", "Directory"):
        assert summary["gates"][gate]["status"] == "FAIL", gate


@pytest.mark.parametrize("field,value", [
    ("config_id", None), ("config_id", "A10"), ("eval_benchmark_seed", WEEK1C_EVAL_SEED + 1),
    ("directory_bf16", False), ("budget_stop", True), ("step", 96), ("start_offset", 0),
])
def test_invalid_confirmation_excluded_from_matrix(tmp_path, field, value):
    slot = SLOTS["A9", 511]
    run = _result(slot)
    if value is None:
        del run[field]
    elif field == "start_offset":
        run["lm_eval"]["text_span_manifest"]["fineweb_val"][field] = value
    else:
        run[field] = value
    _write(tmp_path, slot, run)
    flagship = SLOTS["A10", 511]
    _write(tmp_path, flagship, _result(flagship))
    summary = agg.aggregate(tmp_path, n_boot=32)
    rejected = summary["slots"][slot.slot_id]
    assert rejected["status"] == "INVALID_CONFIRMATION" and rejected["reason"]
    assert summary["n_slots"] == 1 and not summary["manifest_parity"]["ok"]
    assert summary["gpu_hours"]["total"] == 2 * 900 / 3600
    assert summary["contrasts"]["A10_vs_A9.f1_std"]["status"] == "MISSING"
