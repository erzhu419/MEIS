#!/usr/bin/env python3
"""Strict Step 2 Wave-1 canary verification for Turn-9 reviewer-proof pack."""
import json
import math
from pathlib import Path

WT = Path("/home/erzhu419/mine_code/MEIS/.meis_v3_quotient_wt")
BASE = WT / "hegelkv/runs/quotient_T9"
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


# 1. R3_VAK_pure_sham_s301
r3 = json.loads((BASE / "R3_VAK_pure_sham_s301/result.json").read_text())
a3 = json.loads((BASE / "R3_VAK_pure_sham_s301/audit.json").read_text())
q3 = (BASE / "R3_VAK_pure_sham_s301/queries.jsonl").read_text().splitlines()
finite_check(r3, "R3_sham")
assert r3["arm"] == "m4_vak_portal_pure_sham" and r3["steps"] == 1600
assert a3["aligned_initial"] == VAK_301 and a3["sham_quotient"] is True
assert a3["train_calls"] == 1600 and len(q3) == 6144
print("=== [PASS] R3_VAK_pure_sham_s301 ===")
for L in ("4096", "16384"):
    c = r3["eval_results"][L]["r3"]
    b = a3["blocks"][f"{L}/0-128/BEDF"]
    assert c["quotient_override_rate"] == 0.0 and c["quotient_active_rate"] > 0.0
    assert b["baseline_mismatch"] == 0 and b["no_hop_flips"] == 0 and a3["all_off_vs_q_off_diffs"][L] == 0
    print(f"  L={L}: acc={c['accuracy']*100:.2f}% E={c['slice_accuracy']['1']*100:.2f}% act={c['quotient_active_rate']*100:.2f}% ovr={c['quotient_override_rate']:.6f} hops={b['hop_queries']} q_drop={c['quotient_drop']*100:+.2f}pp j_rt={c['telemetry']['peaks']['joint_route']}")

# 2. R4_VAK_pure_s301
r4 = json.loads((BASE / "R4_VAK_pure_s301/result.json").read_text())
a4 = json.loads((BASE / "R4_VAK_pure_s301/audit.json").read_text())
finite_check(r4, "R4_pure")
assert r4["arm"] == "m4_vak_portal_pure" and r4["steps"] == 1000 and a4["train_calls"] == 1000
print("=== [PASS] R4_VAK_pure_s301 ===")
for L in ("4096", "16384"):
    c = r4["eval_results"][L]["r4"]
    assert c["quotient_override_rate"] == 0.0
    print(f"  L={L}: acc={c['accuracy']*100:.2f}% q_drop={c['quotient_drop']*100:+.2f}pp act={c['quotient_active_rate']*100:.2f}% ovr={c['quotient_override_rate']:.6f} hop={c['hop_rate']:.3f} t_cyc={c['trunc_cycle']} j_rt={c['telemetry']['peaks']['joint_route']}")

# 3. R6v4_opt1_VAK_pure_s1
r6 = json.loads((BASE / "R6v4_opt1_VAK_pure_s1/result.json").read_text())
a6 = json.loads((BASE / "R6v4_opt1_VAK_pure_s1/audit.json").read_text())
finite_check(r6, "R6_pure")
assert r6["arm"] == "m4_vak_portal_pure" and r6["base_arm"] == "m4_vanilla"
print("=== [PASS] R6v4_opt1_VAK_pure_s1 ===")
for L in ("4096", "16384"):
    c = r6["eval_results"][L]
    assert c["quotient_override_rate"] == 0.0
    print(f"  L={L}: paired={c['paired_route_acc']*100:.2f}% sw={c['paired_switch_rate']*100:.2f}% exact={c['route_exact_acc']*100:.2f}% q_drop={c['quotient_drop']*100:+.2f}pp act={c['quotient_active_rate']*100:.2f}% ovr={c['quotient_override_rate']:.6f} hop={c['hop_rate']:.3f} j_rt={c['joint_route_peak']}")

print("ALL T9 WAVE-1 CANARY CHECKS PASSED 100%.")
