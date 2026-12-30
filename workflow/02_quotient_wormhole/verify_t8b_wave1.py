#!/usr/bin/env python3
"""Strict Step 2 Wave-1 canary verification for Option-B (s301)."""
import json
import math
from pathlib import Path

WT = Path("/home/erzhu419/mine_code/MEIS/.meis_v3_quotient_wt")
BASE = WT / "hegelkv/runs/quotient_T8b"
VAK_301 = json.loads((WT / "hegelkv/runs/quotient_T7/R3_V_AK_s301/audit.json").read_text())["aligned_initial"]

def finite_check(obj, path=""):
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            finite_check(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            finite_check(v, f"{path}[{i}]")

for name, expected_arm in [
    ("R3_VAK_pure_s301", "m4_vak_portal_pure"),
    ("R3_VAK_pure_warm_s301", "m4_vak_portal_pure_warmup"),
]:
    res = json.loads((BASE / name / "result.json").read_text())
    aud = json.loads((BASE / name / "audit.json").read_text())
    q_lines = (BASE / name / "queries.jsonl").read_text().splitlines()
    finite_check(res, name)
    assert res["steps"] == 1600, (name, res["steps"])
    assert res["eval_pairs"] == 128, (name, res["eval_pairs"])
    assert res["arm"] == expected_arm, (name, res["arm"])
    assert aud["train_calls"] == 1600, (name, aud["train_calls"])
    assert len(q_lines) == 6144, (name, len(q_lines))

    # Bit-identical V_AK init check vs R3_V_AK_s301
    init_fp = aud["aligned_initial"]
    assert init_fp == VAK_301, f"{name}: aligned_initial differs from R3_V_AK_s301!"

    print(f"=== [PASS] {name} ({expected_arm}) ===")
    for L in ("4096", "16384"):
        c = res["eval_results"][L]["r3"]
        b = aud["blocks"][f"{L}/0-128/BEDF"]
        df = aud["blocks"][f"{L}/0-128/DF"]
        assert c["quotient_override_rate"] == 0.0, (name, L, c["quotient_override_rate"])
        assert b["baseline_mismatch"] == 0, (name, L, b["baseline_mismatch"])
        assert b["no_hop_flips"] == 0, (name, L, b["no_hop_flips"])
        print(
            f"  L={L}: acc={c['accuracy']*100:.2f}% E={c['slice_accuracy']['1']*100:.2f}% "
            f"q_off={c['quotient_off_accuracy']*100:.2f}% q_drop={c['quotient_drop']*100:+.2f}pp "
            f"act={c['quotient_active_rate']*100:.2f}% ovr={c['quotient_override_rate']:.6f} "
            f"hops={b['hop_queries']} b-a={(b['before_correct']-b['after_correct'])/3072*100:+.2f}pp "
            f"b-A={(b['before_correct']-b['all_off_correct'])/3072*100:+.2f}pp "
            f"A_vs_Q={aud['all_off_vs_q_off_diffs'][L]} df_flips={df['after_flips']} "
            f"t_cyc={c['trunc_cycle']} j_rt={c['telemetry']['peaks']['joint_route']}"
        )

print("ALL T8B WAVE-1 CANARY CHECKS PASSED 100%.")
