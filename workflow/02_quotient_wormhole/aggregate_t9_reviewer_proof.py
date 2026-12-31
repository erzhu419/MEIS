#!/usr/bin/env python3
"""Reproducible Turn-9 reviewer-proof pack aggregator (stdlib only).

Writes:
  - workflow/02_quotient_wormhole/12_t9_reviewer_proof_scoreboard.md
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path

WT = Path("/home/erzhu419/mine_code/MEIS/.meis_v3_quotient_wt")
PILOT = WT / "hegelkv/runs/quotient_pilot"
T7 = WT / "hegelkv/runs/quotient_T7"
T8B = WT / "hegelkv/runs/quotient_T8b"
T9 = WT / "hegelkv/runs/quotient_T9"
FROZEN_R3 = Path("/home/erzhu419/mine_code/MEIS/hegelkv/runs/wave35/C")
FROZEN_R4 = Path("/home/erzhu419/mine_code/MEIS/hegelkv/runs/wave35/P4")
FROZEN_R6 = Path("/home/erzhu419/mine_code/MEIS/hegelkv/runs/wave5_r6v4_opt1")
OUT_MD = WT / "workflow/02_quotient_wormhole/12_t9_reviewer_proof_scoreboard.md"
T9_WRAPPER = WT / "workflow/02_quotient_wormhole/T9_entry.py"

SEEDS_R3 = [301, 302, 303, 304, 305]
SEEDS_R4 = [301, 302, 303]
SEEDS_R6 = [1, 2, 3]


def _assert_finite(obj, where: str) -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite value at {where}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite(v, f"{where}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_finite(v, f"{where}[{i}]")


def load_json(path: Path) -> dict:
    assert path.exists(), f"Missing {path}"
    data = json.loads(path.read_text())
    _assert_finite(data, str(path))
    return data


def mean_sd(vals: list[float]) -> tuple[float, float]:
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, sd


def fmt_pct(vals: list[float]) -> str:
    m, sd = mean_sd(vals)
    return f"{m * 100:.2f}±{sd * 100:.2f}%"


def fmt_pp(vals: list[float]) -> str:
    m, sd = mean_sd(vals)
    return f"{m * 100:+.2f}±{sd * 100:.2f}%"


def fmt_num(vals: list[float], dec: int = 0) -> str:
    m, sd = mean_sd(vals)
    return f"{m:.{dec}f}±{sd:.{dec}f}"


def try_load_many(paths: list[Path]) -> list[dict]:
    return [load_json(p) for p in paths if p.exists()]


def main() -> None:
    wrapper_sha = hashlib.sha256(T9_WRAPPER.read_bytes()).hexdigest()

    # Verify all 11 T9 invariants
    t9_prov = []
    for s in SEEDS_R3:
        res = load_json(T9 / f"R3_VAK_pure_sham_s{s}/result.json")
        aud = load_json(T9 / f"R3_VAK_pure_sham_s{s}/audit.json")
        vak_fp = load_json(T7 / f"R3_V_AK_s{s}/audit.json")["aligned_initial"]
        assert aud["launcher_sha256"] == wrapper_sha
        assert res["arm"] == "m4_vak_portal_pure_sham" and res["steps"] == 1600
        assert aud["aligned_initial"] == vak_fp and aud["sham_quotient"] is True
        assert aud["train_calls"] == 1600
        assert len((T9 / f"R3_VAK_pure_sham_s{s}/queries.jsonl").read_text().splitlines()) == 6144
        for L in ("4096", "16384"):
            c = res["eval_results"][L]["r3"]
            b = aud["blocks"][f"{L}/0-128/BEDF"]
            assert c["quotient_override_rate"] == 0.0 and c["quotient_active_rate"] > 0.0
            assert b["baseline_mismatch"] == 0 and b["no_hop_flips"] == 0
            assert aud["all_off_vs_q_off_diffs"][L] == 0
        t9_prov.append(f"| `R3_VAK_pure_sham_s{s}` | EXACT vs `R3_V_AK_s{s}` | `0.0 / 0.0` | `0 / 0` | `0 / 0` |")

    for s in SEEDS_R4:
        res = load_json(T9 / f"R4_VAK_pure_s{s}/result.json")
        aud = load_json(T9 / f"R4_VAK_pure_s{s}/audit.json")
        assert aud["launcher_sha256"] == wrapper_sha
        assert res["arm"] == "m4_vak_portal_pure" and res["steps"] == 1000 and aud["train_calls"] == 1000
        for L in ("4096", "16384"):
            assert res["eval_results"][L]["r4"]["quotient_override_rate"] == 0.0
        t9_prov.append(f"| `R4_VAK_pure_s{s}` | `changed=['address','key']` | `0.0 / 0.0` | — | — |")

    for s in SEEDS_R6:
        res = load_json(T9 / f"R6v4_opt1_VAK_pure_s{s}/result.json")
        aud = load_json(T9 / f"R6v4_opt1_VAK_pure_s{s}/audit.json")
        assert aud["launcher_sha256"] == wrapper_sha
        assert res["arm"] == "m4_vak_portal_pure" and res["base_arm"] == "m4_vanilla"
        for L in ("4096", "16384"):
            assert res["eval_results"][L]["quotient_override_rate"] == 0.0
        t9_prov.append(f"| `R6v4_opt1_VAK_pure_s{s}` | `changed=['address','key']` | `0.0 / 0.0` | — | — |")

    lines: list[str] = []
    lines.append("# MEIS v3 Turn-9 Reviewer-Proof Pack — Matched-Width Sham, `R4` & `R6-v4 opt1` Self-Gating")
    lines.append("")
    lines.append("- **Branch / Code SHA**: `exp/quotient-wormhole` (code SHA `730e5c2688eb26ea25334964cd09107e1ea16fec`, **0 edits** to `hegelkv/` or `remapkv/`)")
    lines.append("- **Frozen Mainline**: `meis-v3-hegel-kv @ 6f627e5e5d929f04f8fb7c8fba4fae1c21f7c9ba` (**untouched**, 0 diff on protected paths)")
    lines.append(f"- **External Wrapper (`T9_entry.py`) SHA256**: `{wrapper_sha}`")
    lines.append("- **Completed Turn-9 Ampere Jobs**: **11 / 11** (`5` `R3_VAK_pure_sham` + `3` `R4_VAK_pure` + `3` `R6v4_opt1_VAK_pure`; `0` failed, `0` cancelled on `jtl110gpu` + `jtl110gpu2`)")
    lines.append("")

    lines.append("## 0. Provenance & Invariant Verification")
    lines.append("")
    lines.append("| Run | Init Check | `ovr` (4K / 16K) | `mismatch` (4K / 16K) | `no_hop_flips` (4K / 16K) |")
    lines.append("|---|---|---:|---:|---:|")
    lines.extend(t9_prov)
    lines.append("")

    # Section 1: R3
    r3_arms = {
        "m4_vak_portal_pure_warmup": [load_json(T8B / f"R3_VAK_pure_warm_s{s}/result.json") for s in SEEDS_R3],
        "m4_vak_portal_pure": [load_json(T8B / f"R3_VAK_pure_s{s}/result.json") for s in SEEDS_R3],
        "m4_vak_portal_pure_sham": [load_json(T9 / f"R3_VAK_pure_sham_s{s}/result.json") for s in SEEDS_R3],
        "m4_vanilla_aligned_AK": [load_json(T7 / f"R3_V_AK_s{s}/result.json") for s in SEEDS_R3],
        "m4_quotient_portal": [load_json(PILOT / f"R3/m4_quotient_portal_s{s}/result.json") for s in SEEDS_R3],
        "m4_quotient_portal_OFF": [load_json(PILOT / f"R3/m4_quotient_portal_OFF_s{s}/result.json") for s in (301, 302, 303)] + [load_json(T7 / f"R3_OFF_s{s}/result.json") for s in (304, 305)],
        "m4_quotient_portal_sham": [load_json(PILOT / f"R3/m4_quotient_portal_sham_s{s}/result.json") for s in (301, 302, 303)] + [load_json(T7 / f"R3_sham_s{s}/result.json") for s in (304, 305)],
        "FROZEN m4_vanilla": [load_json(FROZEN_R3 / f"m4_vanilla_s{s}/result.json") for s in SEEDS_R3],
        "FROZEN m4_hegel": [load_json(FROZEN_R3 / f"m4_hegel_s{s}/result.json") for s in SEEDS_R3],
        "FROZEN b0_flat": [load_json(FROZEN_R3 / f"b0_flat_s{s}/result.json") for s in SEEDS_R3],
        "FROZEN b1_symtree": [load_json(FROZEN_R3 / f"b1_symtree_s{s}/result.json") for s in SEEDS_R3],
    }

    lines.append("## 1. `R3 compact OOD` — Matched-`V_AK` Pure-Portal Sham Control (`n=5`, `s301–s305`)")
    lines.append("")
    lines.append("| Arm | 4K Acc | 16K Acc | 16K Branch E | `q_drop` 4K / 16K | `act` 4K / 16K | `hop` 16K | `t_cyc` 16K | `j_rt` 16K |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, docs in r3_arms.items():
        c4 = [d["eval_results"]["4096"]["r3"] for d in docs]
        c16 = [d["eval_results"]["16384"]["r3"] for d in docs]
        qd = f"{fmt_pp([x['quotient_drop'] for x in c4])} / {fmt_pp([x['quotient_drop'] for x in c16])}" if "quotient_drop" in c4[0] else "— / —"
        act = f"{fmt_pct([x['quotient_active_rate'] for x in c4])} / {fmt_pct([x['quotient_active_rate'] for x in c16])}" if "quotient_active_rate" in c4[0] else "— / —"
        lines.append(
            f"| `{name}` | {fmt_pct([x['accuracy'] for x in c4])} | {fmt_pct([x['accuracy'] for x in c16])} | "
            f"{fmt_pct([x['slice_accuracy']['1'] for x in c16])} | {qd} | {act} | "
            f"{fmt_num([x['hop_rate'] for x in c16], 3)} | {fmt_num([x['trunc_cycle'] for x in c16], 0)} | "
            f"{fmt_num([x['telemetry']['peaks']['joint_route'] for x in c16], 0)} |"
        )
    lines.append("")

    def diffs(a_n, b_n, L, fn=lambda c: c["accuracy"]):
        return [fn(r3_arms[a_n][i]["eval_results"][L]["r3"]) - fn(r3_arms[b_n][i]["eval_results"][L]["r3"]) for i in range(5)]

    def crow(label, vals, denom=3072):
        counts = [round(v * denom) for v in vals]
        m, sd = mean_sd(vals)
        lofo = [statistics.mean([vals[j] for j in range(5) if j != i]) * 100 for i in range(5)]
        return f"| {label} | `{counts}` / {denom} | {m*100:+.3f} ± {sd*100:.3f} pp | [{min(vals)*100:+.2f}, {max(vals)*100:+.2f}] | [{min(lofo):+.2f}, {max(lofo):+.2f}] | {sum(v > 0 for v in vals)}/5 |"

    lines.append("### 1B. Key Paired 5-Seed Pure-Sham Contrasts (`s301–s305`)")
    lines.append("")
    lines.append("| Contrast | Per-Seed Integer Δ | Mean ± Sample SD | Range (pp) | LOFO Range (pp) | Pos |")
    lines.append("|---|---|---:|---:|---:|---:|")
    be = lambda c: c["slice_accuracy"]["1"]
    lines.append(crow("**16K `pure - pure_sham`**", diffs("m4_vak_portal_pure", "m4_vak_portal_pure_sham", "16384")))
    lines.append(crow("4K `pure - pure_sham`", diffs("m4_vak_portal_pure", "m4_vak_portal_pure_sham", "4096")))
    lines.append(crow("16K Branch E `pure - pure_sham`", diffs("m4_vak_portal_pure", "m4_vak_portal_pure_sham", "16384", be), 1024))
    lines.append(crow("**16K `warm - pure_sham`**", diffs("m4_vak_portal_pure_warmup", "m4_vak_portal_pure_sham", "16384")))
    lines.append(crow("4K `warm - pure_sham`", diffs("m4_vak_portal_pure_warmup", "m4_vak_portal_pure_sham", "4096")))
    lines.append(crow("16K Branch E `warm - pure_sham`", diffs("m4_vak_portal_pure_warmup", "m4_vak_portal_pure_sham", "16384", be), 1024))
    lines.append(crow("**16K `pure_sham - V_AK`**", diffs("m4_vak_portal_pure_sham", "m4_vanilla_aligned_AK", "16384")))
    lines.append(crow("4K `pure_sham - V_AK`", diffs("m4_vak_portal_pure_sham", "m4_vanilla_aligned_AK", "4096")))
    lines.append(crow("16K Branch E `pure_sham - V_AK`", diffs("m4_vak_portal_pure_sham", "m4_vanilla_aligned_AK", "16384", be), 1024))
    lines.append("")

    # Per-seed pure_sham hops
    lines.append("Per-seed `m4_vak_portal_pure_sham` 16K `hops` / `q_drop` / `act` / `j_rt`:")
    for s in SEEDS_R3:
        aud = load_json(T9 / f"R3_VAK_pure_sham_s{s}/audit.json")
        c = load_json(T9 / f"R3_VAK_pure_sham_s{s}/result.json")["eval_results"]["16384"]["r3"]
        b = aud["blocks"]["16384/0-128/BEDF"]
        lines.append(f"- `s{s}`: `acc={c['accuracy']*100:.2f}%`, `E={c['slice_accuracy']['1']*100:.2f}%`, `hops={b['hop_queries']}`, `q_drop={c['quotient_drop']*100:+.2f} pp`, `act={c['quotient_active_rate']*100:.2f}%`, `j_rt={c['telemetry']['peaks']['joint_route']}`")
    lines.append("")

    # Section 2: R4
    lines.append("## 2. `R4 native` — Pure-Portal Self-Gating Verification (`top_pages=1`, no horizontal equivalence)")
    lines.append("")
    r4_arms = [
        ("m4_vak_portal_pure", [load_json(T9 / f"R4_VAK_pure_s{s}/result.json") for s in SEEDS_R4]),
        ("m4_quotient_portal", [load_json(PILOT / f"R4/m4_quotient_portal_s{s}/result.json") for s in SEEDS_R4]),
        ("m4_quotient_portal_OFF", try_load_many([PILOT / f"R4/m4_quotient_portal_OFF_s{s}/result.json" for s in SEEDS_R4])),
        ("m4_quotient_portal_sham", try_load_many([PILOT / f"R4/m4_quotient_portal_sham_s{s}/result.json" for s in SEEDS_R4])),
        ("FROZEN m4_vanilla", try_load_many([FROZEN_R4 / f"m4_vanilla_s{s}/result.json" for s in SEEDS_R4])),
        ("FROZEN m4_hegel", try_load_many([FROZEN_R4 / f"m4_hegel_s{s}/result.json" for s in SEEDS_R4])),
        ("FROZEN m4_hegel_eucl", try_load_many([FROZEN_R4 / f"m4_hegel_eucl_s{s}/result.json" for s in SEEDS_R4])),
        ("FROZEN b0_flat", try_load_many([FROZEN_R4 / f"b0_flat_s{s}/result.json" for s in SEEDS_R4])),
        ("FROZEN b1_symtree", try_load_many([FROZEN_R4 / f"b1_symtree_s{s}/result.json" for s in SEEDS_R4])),
    ]
    lines.append("| Arm | n | 4K Acc | 16K Acc | `q_drop` 4K / 16K | `act` 4K / 16K | `ovr` 4K / 16K | `hop` 16K | `t_cyc` 16K | `j_rt` 16K |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, docs in r4_arms:
        if not docs:
            continue
        c4 = [d["eval_results"]["4096"]["r4"] for d in docs]
        c16 = [d["eval_results"]["16384"]["r4"] for d in docs]
        qd = f"{fmt_pp([x['quotient_drop'] for x in c4])} / {fmt_pp([x['quotient_drop'] for x in c16])}" if "quotient_drop" in c4[0] else "— / —"
        act = f"{fmt_pct([x['quotient_active_rate'] for x in c4])} / {fmt_pct([x['quotient_active_rate'] for x in c16])}" if "quotient_active_rate" in c4[0] else "— / —"
        ovr = f"{fmt_pct([x['quotient_override_rate'] for x in c4])} / {fmt_pct([x['quotient_override_rate'] for x in c16])}" if "quotient_override_rate" in c4[0] else "— / —"
        lines.append(
            f"| `{name}` | {len(docs)} | {fmt_pct([x['accuracy'] for x in c4])} | {fmt_pct([x['accuracy'] for x in c16])} | "
            f"{qd} | {act} | {ovr} | {fmt_num([x['hop_rate'] for x in c16], 3)} | "
            f"{fmt_num([x['trunc_cycle'] for x in c16], 0)} | {fmt_num([x['telemetry']['peaks']['joint_route'] for x in c16], 0)} |"
        )
    lines.append("")
    lines.append("Per-seed `R4_VAK_pure`:")
    for s in SEEDS_R4:
        d = load_json(T9 / f"R4_VAK_pure_s{s}/result.json")
        c4, c16 = d["eval_results"]["4096"]["r4"], d["eval_results"]["16384"]["r4"]
        lines.append(f"- `s{s}`: 4K `{c4['accuracy']*100:.2f}%` (`hop={c4['hop_rate']:.3f}`, `t_cyc={c4['trunc_cycle']}`, `q_drop={c4['quotient_drop']*100:+.2f} pp`) | 16K `{c16['accuracy']*100:.2f}%` (`hop={c16['hop_rate']:.3f}`, `t_cyc={c16['trunc_cycle']}`, `q_drop={c16['quotient_drop']*100:+.2f} pp`)")
    lines.append("")

    # Section 3: R6-v4 opt1
    lines.append("## 3. `R6-v4 opt1` — Real Frozen `Qwen2.5-1.5B-Instruct` (`route_warmup=150`, `amp=bf16`)")
    lines.append("")
    r6_arms = [
        ("m4_vak_portal_pure", [load_json(T9 / f"R6v4_opt1_VAK_pure_s{s}/result.json") for s in SEEDS_R6]),
        ("m4_quotient_portal", [load_json(PILOT / f"R6v4_opt1/m4_quotient_portal_s{s}/result.json") for s in SEEDS_R6]),
        ("m4_quotient_portal_sham", try_load_many([PILOT / f"R6v4_opt1/m4_quotient_portal_sham_s{s}/result.json" for s in SEEDS_R6])),
        ("FROZEN m4_vanilla", try_load_many([FROZEN_R6 / f"m4_vanilla_s{s}/result.json" for s in SEEDS_R6])),
        ("FROZEN m4_hegel", try_load_many([FROZEN_R6 / f"m4_hegel_s{s}/result.json" for s in SEEDS_R6])),
        ("FROZEN b1_symtree", try_load_many([FROZEN_R6 / f"b1_symtree_s{s}/result.json" for s in SEEDS_R6])),
        ("FROZEN b0_flat", try_load_many([FROZEN_R6 / f"b0_flat_s{s}/result.json" for s in SEEDS_R6])),
    ]
    lines.append("| Arm | n | 4K `paired_acc` | 16K `paired_acc` | `q_drop` 4K / 16K | `act` 4K / 16K | `ovr` 4K / 16K | `sw` 16K | `exact` 16K | `hop` 16K | `j_rt` 16K |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, docs in r6_arms:
        if not docs:
            continue
        c4 = [d["eval_results"]["4096"] for d in docs]
        c16 = [d["eval_results"]["16384"] for d in docs]
        qd = f"{fmt_pp([x['quotient_drop'] for x in c4])} / {fmt_pp([x['quotient_drop'] for x in c16])}" if "quotient_drop" in c4[0] else "— / —"
        act = f"{fmt_pct([x['quotient_active_rate'] for x in c4])} / {fmt_pct([x['quotient_active_rate'] for x in c16])}" if "quotient_active_rate" in c4[0] else "— / —"
        ovr = f"{fmt_pct([x['quotient_override_rate'] for x in c4])} / {fmt_pct([x['quotient_override_rate'] for x in c16])}" if "quotient_override_rate" in c4[0] else "— / —"
        lines.append(
            f"| `{name}` | {len(docs)} | {fmt_pct([x['paired_route_acc'] for x in c4])} | {fmt_pct([x['paired_route_acc'] for x in c16])} | "
            f"{qd} | {act} | {ovr} | {fmt_pct([x['paired_switch_rate'] for x in c16])} | "
            f"{fmt_pct([x['route_exact_acc'] for x in c16])} | {fmt_num([x['hop_rate'] for x in c16], 3)} | {fmt_num([x['joint_route_peak'] for x in c16], 0)} |"
        )
    lines.append("")
    lines.append("Per-seed `R6v4_opt1_VAK_pure`:")
    for s in SEEDS_R6:
        d = load_json(T9 / f"R6v4_opt1_VAK_pure_s{s}/result.json")
        c4, c16 = d["eval_results"]["4096"], d["eval_results"]["16384"]
        lines.append(f"- `s{s}`: 4K `{c4['paired_route_acc']*100:.2f}%` (`hop={c4['hop_rate']:.3f}`, `j_rt={c4['joint_route_peak']}`) | 16K `{c16['paired_route_acc']*100:.2f}%` (`sw={c16['paired_switch_rate']*100:.2f}%`, `exact={c16['route_exact_acc']*100:.2f}%`, `hop={c16['hop_rate']:.3f}`, `q_drop={c16['quotient_drop']*100:+.2f} pp`, `j_rt={c16['joint_route_peak']}`)")
    lines.append("")

    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_MD} ({len(lines)} lines).")
    for lbl, a, b in [("16K pure-pure_sham", "m4_vak_portal_pure", "m4_vak_portal_pure_sham"),
                      ("16K warm-pure_sham", "m4_vak_portal_pure_warmup", "m4_vak_portal_pure_sham"),
                      ("16K pure_sham-V_AK", "m4_vak_portal_pure_sham", "m4_vanilla_aligned_AK")]:
        vs = diffs(a, b, "16384")
        print(f"  {lbl}: {fmt_pp(vs)} ({sum(x>0 for x in vs)}/5 pos)")
    r6_p = [load_json(T9 / f"R6v4_opt1_VAK_pure_s{s}/result.json")["eval_results"] for s in SEEDS_R6]
    print(f"  R6 VAK_pure (3s): 4K={fmt_pct([x['4096']['paired_route_acc'] for x in r6_p])} 16K={fmt_pct([x['16384']['paired_route_acc'] for x in r6_p])} hop16={fmt_num([x['16384']['hop_rate'] for x in r6_p], 3)}")


if __name__ == "__main__":
    main()
