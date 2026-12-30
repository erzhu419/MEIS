#!/usr/bin/env python3
"""Reproducible 5-seed Option-B aggregator (stdlib only).

Reads exact saved JSON/JSONL artifacts from:
  - quotient_T8b:   R3_VAK_pure_s301..305, R3_VAK_pure_warm_s301..305
  - quotient_T7:    R3_V_AK_s301..305, R3_OFF_s304..305, R3_sham_s304..305, R3_replay_s301..305
  - quotient_pilot: m4_quotient_portal_s301..305, OFF_s301..303, sham_s301..303
  - frozen wave35:  m4_vanilla, m4_hegel, b0_flat, b1_symtree

Writes:
  - workflow/02_quotient_wormhole/11_t8b_pure_portal_scoreboard.md
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

WT = Path("/home/erzhu419/mine_code/MEIS/.meis_v3_quotient_wt")
PILOT_R3 = WT / "hegelkv/runs/quotient_pilot/R3"
T7_DIR = WT / "hegelkv/runs/quotient_T7"
T8B_DIR = WT / "hegelkv/runs/quotient_T8b"
FROZEN_R3 = Path("/home/erzhu419/mine_code/MEIS/hegelkv/runs/wave35/C")
OUT_MD = WT / "workflow/02_quotient_wormhole/11_t8b_pure_portal_scoreboard.md"
T8B_WRAPPER = WT / "workflow/02_quotient_wormhole/T8b_entry.py"

SEEDS = [301, 302, 303, 304, 305]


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


def r3_cell(doc: dict, length: str) -> dict:
    return doc["eval_results"][length]["r3"]


def branch_e(cell: dict) -> float:
    return cell["slice_accuracy"]["1"]


def outcome_class(before: int, after: int, truth: int) -> str:
    b_ok, a_ok = (before == truth), (after == truth)
    if b_ok and not a_ok:
        return "helped"
    if not b_ok and a_ok:
        return "hurt"
    if not b_ok and not a_ok:
        return "w2w"
    return "both_ok"


def main() -> None:
    wrapper_sha = hashlib.sha256(T8B_WRAPPER.read_bytes()).hexdigest()

    arms: dict[str, dict[int, dict]] = {
        "m4_vak_portal_pure": {s: load_json(T8B_DIR / f"R3_VAK_pure_s{s}/result.json") for s in SEEDS},
        "m4_vak_portal_pure_warmup": {s: load_json(T8B_DIR / f"R3_VAK_pure_warm_s{s}/result.json") for s in SEEDS},
        "m4_vanilla_aligned_AK": {s: load_json(T7_DIR / f"R3_V_AK_s{s}/result.json") for s in SEEDS},
        "m4_quotient_portal": {s: load_json(PILOT_R3 / f"m4_quotient_portal_s{s}/result.json") for s in SEEDS},
        "m4_quotient_portal_OFF": {
            **{s: load_json(PILOT_R3 / f"m4_quotient_portal_OFF_s{s}/result.json") for s in (301, 302, 303)},
            **{s: load_json(T7_DIR / f"R3_OFF_s{s}/result.json") for s in (304, 305)},
        },
        "m4_quotient_portal_sham": {
            **{s: load_json(PILOT_R3 / f"m4_quotient_portal_sham_s{s}/result.json") for s in (301, 302, 303)},
            **{s: load_json(T7_DIR / f"R3_sham_s{s}/result.json") for s in (304, 305)},
        },
        "FROZEN m4_vanilla": {s: load_json(FROZEN_R3 / f"m4_vanilla_s{s}/result.json") for s in SEEDS},
        "FROZEN m4_hegel": {s: load_json(FROZEN_R3 / f"m4_hegel_s{s}/result.json") for s in SEEDS},
        "FROZEN b0_flat": {s: load_json(FROZEN_R3 / f"b0_flat_s{s}/result.json") for s in SEEDS},
        "FROZEN b1_symtree": {s: load_json(FROZEN_R3 / f"b1_symtree_s{s}/result.json") for s in SEEDS},
    }

    audits: dict[str, dict[int, dict]] = {
        "m4_vak_portal_pure": {s: load_json(T8B_DIR / f"R3_VAK_pure_s{s}/audit.json") for s in SEEDS},
        "m4_vak_portal_pure_warmup": {s: load_json(T8B_DIR / f"R3_VAK_pure_warm_s{s}/audit.json") for s in SEEDS},
        "m4_quotient_portal": {s: load_json(T7_DIR / f"R3_replay_s{s}/audit.json") for s in SEEDS},
    }

    prov_rows = []
    df_flips = []
    for tag, arm_name in [("VAK_pure", "m4_vak_portal_pure"), ("VAK_pure_warm", "m4_vak_portal_pure_warmup")]:
        for s in SEEDS:
            res = arms[arm_name][s]
            aud = audits[arm_name][s]
            vak_fp = load_json(T7_DIR / f"R3_V_AK_s{s}/audit.json")["aligned_initial"]
            assert aud["launcher_sha256"] == wrapper_sha
            assert res["arm"] == arm_name and res["base_arm"] == "m4_vanilla"
            assert res["steps"] == 1600 and res["eval_pairs"] == 128
            assert aud["train_calls"] == 1600 and not aud["partitioner_off_after_eval"]
            assert aud["aligned_initial"] == vak_fp, (arm_name, s, "init mismatch vs V_AK")

            q_path = T8B_DIR / f"R3_{tag}_s{s}/queries.jsonl"
            q_lines = q_path.read_text().splitlines()
            assert len(q_lines) == 6144, (arm_name, s, len(q_lines))
            for line in q_lines:
                row = json.loads(line)
                if row["branch"] in ("D", "F") and row["before"] != row["after"]:
                    row["arm"] = arm_name
                    row["outcome_class"] = outcome_class(row["before"], row["after"], row["truth"])
                    df_flips.append(row)

            for L in ("4096", "16384"):
                c = r3_cell(res, L)
                b = aud["blocks"][f"{L}/0-128/BEDF"]
                assert c["quotient_override_rate"] == 0.0, (arm_name, s, L, c["quotient_override_rate"])
                assert b["baseline_mismatch"] == 0, (arm_name, s, L, b["baseline_mismatch"])
                assert b["no_hop_flips"] == 0, (arm_name, s, L, b["no_hop_flips"])
                assert abs(b["normal_correct"] / 3072 - c["accuracy"]) < 1e-12
                assert abs(b["q_off_correct"] / 3072 - c["quotient_off_accuracy"]) < 1e-12

            prov_rows.append(
                f"| `{arm_name}` | `s{s}` | EXACT vs `R3_V_AK_s{s}` | `0.0 / 0.0` | `0 / 0` | `0 / 0` | `{aud['all_off_vs_q_off_diffs']['4096']} / {aud['all_off_vs_q_off_diffs']['16384']}` |"
            )

    lines: list[str] = []
    lines.append("# MEIS v3 Option-B Scoreboard — Clean `V_AK` Init + Pure Physical Portal (`peer_score_off`)")
    lines.append("")
    lines.append("- **Branch / Code SHA**: `exp/quotient-wormhole` (code SHA `730e5c2688eb26ea25334964cd09107e1ea16fec`, **0 edits** to `hegelkv/` or `remapkv/`)")
    lines.append("- **Frozen Mainline**: `meis-v3-hegel-kv @ 6f627e5e5d929f04f8fb7c8fba4fae1c21f7c9ba` (**untouched**, 0 diff on protected paths)")
    lines.append(f"- **External Wrapper (`T8b_entry.py`) SHA256**: `{wrapper_sha}`")
    lines.append("- **Completed Jobs**: **10 / 10** (`s301–s305` × 2 arms; `0` failed, `0` cancelled on `jtl110gpu` + `jtl110gpu2`)")
    lines.append("- **Design**: Eliminates all three leaks identified in Turn 8 simultaneously — (1) bit-identical `V_AK` init (`fork_rng`), (2) vertical peer-score pooling disabled (`quotient_peer_valid = False`, `ovr == 0.0`), and (3) optional Phase-3 warmup (portals OFF for steps `0..799`, pure physical portals ON for steps `800..1599`).")
    lines.append("")

    # Provenance
    lines.append("## 0. Provenance & Invariant Verification")
    lines.append("")
    lines.append("| Arm | Seed | `aligned_initial` vs `R3_V_AK` | `ovr` (4K / 16K) | `mismatch` (4K / 16K) | `no_hop_flips` (4K / 16K) | `A != Q` diffs (4K / 16K) |")
    lines.append("|---|---:|---|---:|---:|---:|---:|")
    lines.extend(prov_rows)
    lines.append("")

    # Table 1: Full 5-Seed Comparison
    lines.append("## 1. Balanced 5-Seed `R3 compact OOD` Comparison (`s301–s305`, `eval_pairs=128`)")
    lines.append("")
    lines.append("| Arm | 4K Acc | 16K Acc | 16K Branch E | `q_drop` 4K / 16K | Full-128 `b-a` 4K / 16K | Full-128 `b-A` 4K / 16K | `A-Q` 4K / 16K | `Q-V_AK` 4K / 16K | `hop` 16K | `t_cyc` 16K | `j_rt` 16K |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm_name in [
        "m4_vak_portal_pure",
        "m4_vak_portal_pure_warmup",
        "m4_vanilla_aligned_AK",
        "m4_quotient_portal",
        "m4_quotient_portal_OFF",
        "m4_quotient_portal_sham",
        "FROZEN m4_vanilla",
        "FROZEN m4_hegel",
        "FROZEN b0_flat",
        "FROZEN b1_symtree",
    ]:
        c4 = [r3_cell(arms[arm_name][s], "4096") for s in SEEDS]
        c16 = [r3_cell(arms[arm_name][s], "16384") for s in SEEDS]
        qd = f"{fmt_pp([x['quotient_drop'] for x in c4])} / {fmt_pp([x['quotient_drop'] for x in c16])}" if "quotient_drop" in c4[0] else "— / —"
        if arm_name in audits:
            b4 = [audits[arm_name][s]["blocks"]["4096/0-128/BEDF"] for s in SEEDS]
            b16 = [audits[arm_name][s]["blocks"]["16384/0-128/BEDF"] for s in SEEDS]
            ba = f"{fmt_pp([(x['before_correct']-x['after_correct'])/3072 for x in b4])} / {fmt_pp([(x['before_correct']-x['after_correct'])/3072 for x in b16])}"
            bA = f"{fmt_pp([(x['before_correct']-x['all_off_correct'])/3072 for x in b4])} / {fmt_pp([(x['before_correct']-x['all_off_correct'])/3072 for x in b16])}"
            AQ = f"{fmt_pp([(x['all_off_correct']-x['q_off_correct'])/3072 for x in b4])} / {fmt_pp([(x['all_off_correct']-x['q_off_correct'])/3072 for x in b16])}"
            v4 = [r3_cell(arms["m4_vanilla_aligned_AK"][s], "4096")["accuracy"] for s in SEEDS]
            v16 = [r3_cell(arms["m4_vanilla_aligned_AK"][s], "16384")["accuracy"] for s in SEEDS]
            QV = f"{fmt_pp([x['q_off_correct']/3072 - v for x, v in zip(b4, v4)])} / {fmt_pp([x['q_off_correct']/3072 - v for x, v in zip(b16, v16)])}"
        else:
            ba = bA = AQ = QV = "— / —"
        lines.append(
            f"| `{arm_name}` | {fmt_pct([x['accuracy'] for x in c4])} | {fmt_pct([x['accuracy'] for x in c16])} | "
            f"{fmt_pct([branch_e(x) for x in c16])} | {qd} | {ba} | {bA} | {AQ} | {QV} | "
            f"{fmt_num([x['hop_rate'] for x in c16], 3)} | {fmt_num([x['trunc_cycle'] for x in c16], 0)} | "
            f"{fmt_num([x['telemetry']['peaks']['joint_route'] for x in c16], 0)} |"
        )
    lines.append("")

    # Table 2: Per-Seed Matrix
    lines.append("## 2. Per-Seed Raw Matrix & Paired Contrasts (`s301–s305`)")
    lines.append("")
    lines.append("### 2A. Per-Seed Accuracies (`3,072` queries per seed)")
    lines.append("")
    lines.append("| Seed | 4K `pure` | 4K `warm` | 4K `V_AK` | 4K `flat` | 16K `pure` | 16K `warm` | 16K `V_AK` | 16K `old_P` | 16K `flat` | 16K `pure-V_AK` | 16K `warm-V_AK` | 16K `pure-flat` | 16K `warm-flat` |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in SEEDS:
        def a(n, L): return r3_cell(arms[n][s], L)["accuracy"]
        lines.append(
            f"| `s{s}` | {a('m4_vak_portal_pure','4096')*100:.2f}% | {a('m4_vak_portal_pure_warmup','4096')*100:.2f}% | "
            f"{a('m4_vanilla_aligned_AK','4096')*100:.2f}% | {a('FROZEN b0_flat','4096')*100:.2f}% | "
            f"{a('m4_vak_portal_pure','16384')*100:.2f}% | {a('m4_vak_portal_pure_warmup','16384')*100:.2f}% | "
            f"{a('m4_vanilla_aligned_AK','16384')*100:.2f}% | {a('m4_quotient_portal','16384')*100:.2f}% | "
            f"{a('FROZEN b0_flat','16384')*100:.2f}% | "
            f"{(a('m4_vak_portal_pure','16384')-a('m4_vanilla_aligned_AK','16384'))*100:+.2f} pp | "
            f"{(a('m4_vak_portal_pure_warmup','16384')-a('m4_vanilla_aligned_AK','16384'))*100:+.2f} pp | "
            f"{(a('m4_vak_portal_pure','16384')-a('FROZEN b0_flat','16384'))*100:+.2f} pp | "
            f"{(a('m4_vak_portal_pure_warmup','16384')-a('FROZEN b0_flat','16384'))*100:+.2f} pp |"
        )
    lines.append("")

    def diffs(a_name, b_name, L, fn=lambda c: c["accuracy"]):
        return [fn(r3_cell(arms[a_name][s], L)) - fn(r3_cell(arms[b_name][s], L)) for s in SEEDS]

    def crow(label, vals, denom=3072):
        counts = [round(v * denom) for v in vals]
        m, sd = mean_sd(vals)
        lofo = [statistics.mean([vals[j] for j in range(5) if j != i]) * 100 for i in range(5)]
        pos = sum(1 for v in vals if v > 0)
        return f"| {label} | `{counts}` / {denom} | {m*100:+.3f} ± {sd*100:.3f} pp | [{min(vals)*100:+.2f}, {max(vals)*100:+.2f}] | [{min(lofo):+.2f}, {max(lofo):+.2f}] | {pos}/5 |"

    lines.append("### 2B. Paired 5-Seed Contrasts")
    lines.append("")
    lines.append("| Contrast | Per-Seed Integer Δ | Mean ± Sample SD | Range (pp) | LOFO Mean Range (pp) | Pos |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for cand, short in [("m4_vak_portal_pure", "pure"), ("m4_vak_portal_pure_warmup", "warm")]:
        lines.append(crow(f"**16K `{short} - V_AK`**", diffs(cand, "m4_vanilla_aligned_AK", "16384")))
        lines.append(crow(f"4K `{short} - V_AK`", diffs(cand, "m4_vanilla_aligned_AK", "4096")))
        lines.append(crow(f"16K Branch E `{short} - V_AK`", diffs(cand, "m4_vanilla_aligned_AK", "16384", branch_e), 1024))
        lines.append(crow(f"**16K `{short} - old_P`**", diffs(cand, "m4_quotient_portal", "16384")))
        lines.append(crow(f"4K `{short} - old_P`", diffs(cand, "m4_quotient_portal", "4096")))
        lines.append(crow(f"16K `{short} - OFF`", diffs(cand, "m4_quotient_portal_OFF", "16384")))
        lines.append(crow(f"**16K `{short} - b0_flat`**", diffs(cand, "FROZEN b0_flat", "16384")))
        lines.append(crow(f"4K `{short} - b0_flat`", diffs(cand, "FROZEN b0_flat", "4096")))
        lines.append(crow(f"16K Branch E `{short} - b0_flat`", diffs(cand, "FROZEN b0_flat", "16384", branch_e), 1024))
    lines.append("")

    # Table 3: Accounting Identity & B/E vs D/F Breakdown
    lines.append("## 3. Exact 16K Ordered Decomposition & `B/E` vs `D/F` Breakdown")
    lines.append("")
    lines.append("| Arm | `P - V_AK` | `P - A` (phys edges) | `A - Q` (peer/diff) | `Q - V_AK` (backbone) | Max Closure Err |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for arm_name in ("m4_vak_portal_pure", "m4_vak_portal_pure_warmup", "m4_quotient_portal"):
        pv = diffs(arm_name, "m4_vanilla_aligned_AK", "16384")
        bs = [audits[arm_name][s]["blocks"]["16384/0-128/BEDF"] for s in SEEDS]
        pa = [(x["before_correct"] - x["all_off_correct"]) / 3072 for x in bs]
        aq = [(x["all_off_correct"] - x["q_off_correct"]) / 3072 for x in bs]
        qv = [x["q_off_correct"] / 3072 - r3_cell(arms["m4_vanilla_aligned_AK"][s], "16384")["accuracy"] for x, s in zip(bs, SEEDS)]
        err = max(abs((pa[i] + aq[i] + qv[i]) - pv[i]) for i in range(5))
        assert err < 1e-9, (arm_name, err)
        lines.append(f"| `{arm_name}` | {fmt_pp(pv)} | {fmt_pp(pa)} | {fmt_pp(aq)} | {fmt_pp(qv)} | `{err:.2e}` |")
    lines.append("")

    lines.append("### Pooled 16K `0–128` Branch Breakdown (5 Seeds)")
    lines.append("")
    lines.append("| Arm | Branch | `n` | `hops` | `before-after` (net / pp) | `after` H/R/W2W | `before-all_off` (net / pp) | `all_off` H/R/W2W | `A-Q` (net / pp) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for arm_name in ("m4_vak_portal_pure", "m4_vak_portal_pure_warmup", "m4_quotient_portal"):
        for br in ("BE", "DF", "E"):
            bs = [audits[arm_name][s]["blocks"][f"16384/0-128/{br}"] for s in SEEDS]
            tot_n = sum(x["n"] for x in bs)
            tot_h = sum(x["hop_queries"] for x in bs)
            d_ba = sum(x["before_correct"] - x["after_correct"] for x in bs)
            d_bA = sum(x["before_correct"] - x["all_off_correct"] for x in bs)
            d_AQ = sum(x["all_off_correct"] - x["q_off_correct"] for x in bs)
            lines.append(
                f"| `{arm_name}` | `{br}` | {tot_n} | {tot_h} | {d_ba:+d} ({d_ba/tot_n*100:+.2f} pp) | "
                f"{sum(x['after_helped_by_enabled'] for x in bs)}/{sum(x['after_hurt_by_enabled'] for x in bs)}/{sum(x['after_wrong_to_wrong'] for x in bs)} | "
                f"{d_bA:+d} ({d_bA/tot_n*100:+.2f} pp) | "
                f"{sum(x['all_off_helped_by_enabled'] for x in bs)}/{sum(x['all_off_hurt_by_enabled'] for x in bs)}/{sum(x['all_off_wrong_to_wrong'] for x in bs)} | "
                f"{d_AQ:+d} ({d_AQ/tot_n*100:+.2f} pp) |"
            )
    lines.append("")

    # D/F Flips summary
    cls_counts = Counter((r["arm"], r["outcome_class"]) for r in df_flips)
    lines.append("## 4. `D/F` Physical-Edge Flip Summary (All 10 Jobs × 2 Lengths)")
    lines.append("")
    lines.append(f"Total `D/F` flips (`before != after`) across both Option-B arms (`20,480` `D/F` query observations): **`{len(df_flips)}`**. Breakdown by `(arm, class)`: **`{dict(cls_counts)}`**.")
    lines.append("")
    if df_flips:
        lines.append("| Arm | Seed | Length | Scene | World | Probe | Branch | Truth | `before` | `after` | `all_off` | `q_off` | `first_edge` | Class |")
        lines.append("|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|")
        for r in sorted(df_flips, key=lambda x: (x["arm"], x["length"], x["seed"], x["scene"], x["world"], x["probe"]))[:40]:
            lines.append(
                f"| `{r['arm']}` | `s{r['seed']}` | {r['length']} | {r['scene']} | {r['world']} | {r['probe']} | `{r['branch']}` | "
                f"{r['truth']} | {r['before']} | {r['after']} | {r['all_off']} | {r['q_off']} | {r['first_edge']} | `{r['outcome_class']}` |"
            )
    lines.append("")

    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_MD} ({len(lines)} lines).")
    for arm_name, short in [("m4_vak_portal_pure", "PURE"), ("m4_vak_portal_pure_warmup", "WARM")]:
        c4 = [r3_cell(arms[arm_name][s], "4096")["accuracy"] for s in SEEDS]
        c16 = [r3_cell(arms[arm_name][s], "16384")["accuracy"] for s in SEEDS]
        e16 = [branch_e(r3_cell(arms[arm_name][s], "16384")) for s in SEEDS]
        dv = diffs(arm_name, "m4_vanilla_aligned_AK", "16384")
        df_ = diffs(arm_name, "FROZEN b0_flat", "16384")
        dp = diffs(arm_name, "m4_quotient_portal", "16384")
        print(f"{short}: 4K={fmt_pct(c4)} 16K={fmt_pct(c16)} E16={fmt_pct(e16)} | 16K vs V_AK={fmt_pp(dv)} ({sum(x>0 for x in dv)}/5) vs old_P={fmt_pp(dp)} ({sum(x>0 for x in dp)}/5) vs flat={fmt_pp(df_)} ({sum(x>0 for x in df_)}/5)")


if __name__ == "__main__":
    main()
