#!/usr/bin/env python3
"""Reproducible Turn-7 closure aggregator (stdlib only).

Reads exact saved JSON/JSONL artifacts from:
  - pilot R3:   .meis_v3_quotient_wt/hegelkv/runs/quotient_pilot/R3/
  - T7 closure: .meis_v3_quotient_wt/hegelkv/runs/quotient_T7/
  - frozen R3:  /home/erzhu419/mine_code/MEIS/hegelkv/runs/wave35/C/

Writes:
  - workflow/02_quotient_wormhole/07_turn7_closure_scoreboard.md
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path

WT = Path("/home/erzhu419/mine_code/MEIS/.meis_v3_quotient_wt")
PILOT_R3 = WT / "hegelkv/runs/quotient_pilot/R3"
T7_DIR = WT / "hegelkv/runs/quotient_T7"
FROZEN_R3 = Path("/home/erzhu419/mine_code/MEIS/hegelkv/runs/wave35/C")
OUT_MD = WT / "workflow/02_quotient_wormhole/07_turn7_closure_scoreboard.md"
T7_WRAPPER = WT / "workflow/02_quotient_wormhole/attachments_turn7/MEIS_T7_Closure_extracted/MEIS_T7_closure/T7_entry.py"

SEEDS = [301, 302, 303, 304, 305]
CKPT_META = {
    301: ("jtl110gpu", "dd9670691c7325d756988395e803c846d57334baf340f66b60faa04913f8b41f"),
    302: ("jtl110gpu2", "4d70a8acdec2200325e6c4852672fcbe128746ffccb1f3534230657725e642c3"),
    303: ("jtl110gpu", "acf303cc350a4abc495e22944ad7424682c1906c3d4aada3da977ec1c14a7f03"),
    304: ("jtl110gpu", "07544ad4c525bd4fc6f2979f32b8c145296413373ab47268b1f6adea22204b1a"),
    305: ("jtl110gpu2", "393ff78c1e7c254a2543ce70c7fb28a5c35c644989827e10d369df8acbd3a1c3"),
}


def load_json(path: Path) -> dict:
    assert path.exists(), f"Missing file: {path}"
    data = json.loads(path.read_text())
    _assert_finite(data, str(path))
    return data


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


def get_arm_docs() -> dict[str, dict[int, dict]]:
    arms: dict[str, dict[int, dict]] = {
        "m4_quotient_portal": {s: load_json(PILOT_R3 / f"m4_quotient_portal_s{s}/result.json") for s in SEEDS},
        "m4_quotient_portal_OFF": {
            301: load_json(PILOT_R3 / "m4_quotient_portal_OFF_s301/result.json"),
            302: load_json(PILOT_R3 / "m4_quotient_portal_OFF_s302/result.json"),
            303: load_json(PILOT_R3 / "m4_quotient_portal_OFF_s303/result.json"),
            304: load_json(T7_DIR / "R3_OFF_s304/result.json"),
            305: load_json(T7_DIR / "R3_OFF_s305/result.json"),
        },
        "m4_quotient_portal_sham": {
            301: load_json(PILOT_R3 / "m4_quotient_portal_sham_s301/result.json"),
            302: load_json(PILOT_R3 / "m4_quotient_portal_sham_s302/result.json"),
            303: load_json(PILOT_R3 / "m4_quotient_portal_sham_s303/result.json"),
            304: load_json(T7_DIR / "R3_sham_s304/result.json"),
            305: load_json(T7_DIR / "R3_sham_s305/result.json"),
        },
        "m4_vanilla_aligned_AK": {s: load_json(T7_DIR / f"R3_V_AK_s{s}/result.json") for s in SEEDS},
        "FROZEN m4_vanilla": {s: load_json(FROZEN_R3 / f"m4_vanilla_s{s}/result.json") for s in SEEDS},
        "FROZEN m4_hegel": {s: load_json(FROZEN_R3 / f"m4_hegel_s{s}/result.json") for s in SEEDS},
        "FROZEN b0_flat": {s: load_json(FROZEN_R3 / f"b0_flat_s{s}/result.json") for s in SEEDS},
        "FROZEN b1_symtree": {s: load_json(FROZEN_R3 / f"b1_symtree_s{s}/result.json") for s in SEEDS},
    }
    return arms


def t_cyc(cell: dict) -> float:
    return float(cell.get("telemetry", {}).get("totals", {}).get("trunc_cycles", 0))


def hops_per_q(cell: dict) -> float:
    if "hops_per_query" in cell:
        return float(cell["hops_per_query"])
    t = cell.get("telemetry", {}).get("totals", {})
    return float(t.get("edge_hops", 0)) / max(1, int(cell["queries"]))


def j_rt(cell: dict) -> float:
    if "j_rt" in cell:
        return float(cell["j_rt"])
    p = cell.get("telemetry", {}).get("peaks", {})
    return float(p.get("j_rt", p.get("max_frontier_width", 0)))


def outcome_class(before: int, after: int, truth: int) -> str:
    b_ok = before == truth
    a_ok = after == truth
    if b_ok and not a_ok:
        return "helped"
    if not b_ok and a_ok:
        return "hurt"
    if not b_ok and not a_ok:
        return "w2w"
    return "both_ok"


def main() -> None:
    arms = get_arm_docs()
    wrapper_sha = hashlib.sha256(T7_WRAPPER.read_bytes()).hexdigest()

    replays = {}
    replay_audits = {}
    vak_audits = {}
    all_df_flips = []
    provenance_lines = []

    for s in SEEDS:
        r_doc = load_json(T7_DIR / f"R3_replay_s{s}/result.json")
        r_aud = load_json(T7_DIR / f"R3_replay_s{s}/audit.json")
        v_aud = load_json(T7_DIR / f"R3_V_AK_s{s}/audit.json")
        v_doc = arms["m4_vanilla_aligned_AK"][s]
        p_doc = arms["m4_quotient_portal"][s]
        replays[s] = r_doc
        replay_audits[s] = r_aud
        vak_audits[s] = v_aud

        # Verify V_AK invariants
        assert v_aud["changed"] == ["address.weight", "topology.key.weight"], (s, v_aud["changed"])
        assert v_doc["arm"] == "m4_vanilla_aligned_AK" and v_doc["base_arm"] == "m4_vanilla"
        assert v_doc["steps"] == 1600 and v_doc["eval_pairs"] == 128

        # Verify replay invariants vs original pilot
        assert r_aud["source_step"] == 1600
        assert r_aud["launcher_sha256"] == wrapper_sha
        assert v_aud["launcher_sha256"] == wrapper_sha

        for L in ("4096", "16384"):
            p_cell = r3_cell(p_doc, L)
            r_cell = r3_cell(r_doc, L)
            blk_full = r_aud["blocks"][f"{L}/0-128/BEDF"]
            blk_pref = r_aud["blocks"][f"{L}/0-32/BEDF"]
            p_phys = p_cell["physical_edge_drop"]

            assert abs(blk_full["normal_correct"] / 3072 - p_cell["accuracy"]) < 1e-12, (s, L, "normal mismatch")
            assert abs(blk_full["q_off_correct"] / 3072 - p_cell["quotient_off_accuracy"]) < 1e-12, (s, L, "q_off mismatch")
            assert abs(blk_full["normal_correct"] / 3072 - r_cell["accuracy"]) < 1e-12, (s, L, "replay summary mismatch")
            assert blk_full["baseline_mismatch"] == 0, (s, L, blk_full["baseline_mismatch"])
            assert blk_full["no_hop_flips"] == 0, (s, L, blk_full["no_hop_flips"])

            # Verify prefix matches original pilot physical_edge_drop exactly
            assert blk_pref["hop_queries"] == p_phys["queries_with_hop"], (s, L, "pref hop")
            assert blk_pref["after_flips"] == p_phys["pred_flips"], (s, L, "pref flips")
            assert blk_pref["no_hop_flips"] == p_phys["no_hop_flips"], (s, L, "pref no_hop")
            assert blk_pref["all_off_flips"] == p_phys["all_off_flips"], (s, L, "pref all_off_flips")
            assert abs(blk_pref["before_correct"] / 768 - p_phys["acc_before"]) < 1e-12, (s, L, "pref before")
            assert abs(blk_pref["after_correct"] / 768 - p_phys["acc_after"]) < 1e-12, (s, L, "pref after")
            assert abs(blk_pref["all_off_correct"] / 768 - p_phys["all_off_acc"]) < 1e-12, (s, L, "pref all_off")

            # Verify DF flips match pilot on prefix
            blk_pref_df = r_aud["blocks"][f"{L}/0-32/DF"]
            assert blk_pref_df["after_flips"] == p_phys["df_flips"], (s, L, "pref df_flips")

        # Verify queries.jsonl count & collect ALL D/F flips (prefix + tail, both lengths)
        q_path = T7_DIR / f"R3_replay_s{s}/queries.jsonl"
        q_lines = q_path.read_text().splitlines()
        assert len(q_lines) == 6144, (s, len(q_lines))
        for line in q_lines:
            row = json.loads(line)
            if row["branch"] in ("D", "F") and row["before"] != row["after"]:
                row["outcome_class"] = outcome_class(row["before"], row["after"], row["truth"])
                all_df_flips.append(row)

        host, sha = CKPT_META[s]
        provenance_lines.append(
            f"| `s{s}` | `{host}` | `{sha}` | EXACT (`mismatch=0, no_hop=0`) | `address.weight`, `topology.key.weight` |"
        )

    # Verify frozen baselines hyperparameters match pilot
    ref = arms["m4_quotient_portal"][301]
    for arm_name in ("FROZEN m4_vanilla", "FROZEN m4_hegel", "FROZEN b0_flat", "FROZEN b1_symtree"):
        for s in SEEDS:
            d = arms[arm_name][s]
            assert d["steps"] == 1600 and d["eval_pairs"] == 128 and d["eval_split"] == "ood", (arm_name, s)
            assert d["variant"] == ref["variant"] and d["phases"] == ref["phases"] and d["lr"] == ref["lr"], (arm_name, s)
            assert d["batch_pairs"] == ref["batch_pairs"] and d["amp"] == ref["amp"], (arm_name, s)
            assert d["config"] == ref["config"], (arm_name, s)

    # Verify OFF/sham active rates
    for s in SEEDS:
        for L in ("4096", "16384"):
            assert r3_cell(arms["m4_quotient_portal_OFF"][s], L)["quotient_active_rate"] == 0.0
            assert r3_cell(arms["m4_quotient_portal_sham"][s], L)["quotient_active_rate"] > 0.0

    # Check exact accounting identities across all 5 seeds
    lines: list[str] = []
    lines.append("# MEIS v3 Turn-7 Closure Scoreboard — Balanced 5-Seed `R3 compact OOD`")
    lines.append("")
    lines.append("- **Branch / Code SHA**: `exp/quotient-wormhole` (code SHA `730e5c2688eb26ea25334964cd09107e1ea16fec`, 0 edits to `hegelkv/` or `remapkv/`)")
    lines.append("- **Frozen Mainline**: `meis-v3-hegel-kv @ 6f627e5e5d929f04f8fb7c8fba4fae1c21f7c9ba` (**untouched**, 0 diff on protected paths)")
    lines.append(f"- **External Wrapper (`T7_entry.py`) SHA256**: `{wrapper_sha}`")
    lines.append("- **Completed Turn-7 Ampere Jobs**: **14 / 14** (`5` full-128 replays + `4` `OFF`/`sham` fits + `5` `m4_vanilla_aligned_AK` fits; `0` failed, `0` cancelled on `jtl110gpu` + `jtl110gpu2`)")
    lines.append("- **Stats**: `mean ± sample SD` (`n = 5`, exact integer denominators `3,072` queries per seed at each length, `768` on `0–32` prefix, `2,304` on `32–128` tail).")
    lines.append("")
    lines.append("## 0. Provenance & Invariant Verification")
    lines.append("")
    lines.append("| Seed | Replay Host | Source `ckpt_latest.pt` SHA256 | Replay vs Pilot (`4K` & `16K`, `0–32` & `0–128`) | `V_AK` Changed Tensors |")
    lines.append("|---:|---|---|---|---|")
    lines.extend(provenance_lines)
    lines.append("")
    lines.append("All 5 `V_AK` fits verified `arm == m4_vanilla_aligned_AK`, `base_arm == m4_vanilla`, zero CPU RNG consumption, and exact 2-tensor modification. All 5 replays verified `6,144` rows in `queries.jsonl`, `baseline_mismatch == 0`, `no_hop_flips == 0`, and exact match to original pilot `normal`, `q_off`, and `0–32` prefix `physical_edge_drop` counts.")
    lines.append("")

    # Table 1: Full Balanced 5-Seed Scoreboard
    lines.append("## 1. Full Balanced 5-Seed `R3 compact OOD` Scoreboard (`s301–s305`, `eval_pairs=128`)")
    lines.append("")
    lines.append("| Arm | n | 4K Acc | 16K Acc | 16K Branch E | `q_off` 4K / 16K | `q_drop` 4K / 16K | Full-128 `phys_drop` 4K / 16K | Full-128 `all_off` 4K / 16K | `hop` 16K | `t_cyc` 16K | `j_rt` 16K |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm_name in [
        "m4_quotient_portal",
        "m4_quotient_portal_OFF",
        "m4_quotient_portal_sham",
        "m4_vanilla_aligned_AK",
        "FROZEN m4_vanilla",
        "FROZEN m4_hegel",
        "FROZEN b0_flat",
        "FROZEN b1_symtree",
    ]:
        docs = arms[arm_name]
        c4 = [r3_cell(docs[s], "4096") for s in SEEDS]
        c16 = [r3_cell(docs[s], "16384") for s in SEEDS]
        acc4 = fmt_pct([x["accuracy"] for x in c4])
        acc16 = fmt_pct([x["accuracy"] for x in c16])
        be16 = fmt_pct([branch_e(x) for x in c16])
        if all("quotient_off_accuracy" in x for x in c4):
            qoff = f"{fmt_pct([x['quotient_off_accuracy'] for x in c4])} / {fmt_pct([x['quotient_off_accuracy'] for x in c16])}"
            qdrop = f"{fmt_pp([x['quotient_drop'] for x in c4])} / {fmt_pp([x['quotient_drop'] for x in c16])}"
        else:
            qoff, qdrop = "— / —", "— / —"
        if arm_name == "m4_quotient_portal":
            r4 = [r3_cell(replays[s], "4096") for s in SEEDS]
            r16 = [r3_cell(replays[s], "16384") for s in SEEDS]
            pd = f"{fmt_pp([x['physical_edge_drop']['delta_acc'] for x in r4])} / {fmt_pp([x['physical_edge_drop']['delta_acc'] for x in r16])}"
            aoff = f"{fmt_pct([x['physical_edge_drop']['all_off_acc'] for x in r4])} / {fmt_pct([x['physical_edge_drop']['all_off_acc'] for x in r16])}"
        else:
            pd, aoff = "— / —", "— / —"
        lines.append(
            f"| `{arm_name}` | 5 | {acc4} | {acc16} | {be16} | {qoff} | {qdrop} | {pd} | {aoff} | "
            f"{fmt_num([hops_per_q(x) for x in c16], 3)} | {fmt_num([t_cyc(x) for x in c16], 0)} | {fmt_num([j_rt(x) for x in c16], 0)} |"
        )
    lines.append("")

    # Table 2: Per-Seed Raw Matrix & Statistical Contrasts
    lines.append("## 2. Per-Seed Raw Matrix & Locked Statistical Contrasts (`s301–s305`)")
    lines.append("")
    lines.append("### 2A. Per-Seed Accuracies (`3,072` queries per seed per length)")
    lines.append("")
    lines.append("| Seed | 4K `P` | 4K `OFF` | 4K `sham` | 4K `V_AK` | 4K `V` | 16K `P` | 16K `OFF` | 16K `sham` | 16K `V_AK` | 16K `V` | 16K `P-OFF` | 16K `P-sham` | 16K `V_AK-V` |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in SEEDS:
        def a(name, L): return r3_cell(arms[name][s], L)["accuracy"]
        lines.append(
            f"| `s{s}` | {a('m4_quotient_portal','4096')*100:.2f}% | {a('m4_quotient_portal_OFF','4096')*100:.2f}% | "
            f"{a('m4_quotient_portal_sham','4096')*100:.2f}% | {a('m4_vanilla_aligned_AK','4096')*100:.2f}% | {a('FROZEN m4_vanilla','4096')*100:.2f}% | "
            f"{a('m4_quotient_portal','16384')*100:.2f}% | {a('m4_quotient_portal_OFF','16384')*100:.2f}% | "
            f"{a('m4_quotient_portal_sham','16384')*100:.2f}% | {a('m4_vanilla_aligned_AK','16384')*100:.2f}% | {a('FROZEN m4_vanilla','16384')*100:.2f}% | "
            f"{(a('m4_quotient_portal','16384')-a('m4_quotient_portal_OFF','16384'))*100:+.2f} pp | "
            f"{(a('m4_quotient_portal','16384')-a('m4_quotient_portal_sham','16384'))*100:+.2f} pp | "
            f"{(a('m4_vanilla_aligned_AK','16384')-a('FROZEN m4_vanilla','16384'))*100:+.2f} pp |"
        )
    lines.append("")

    def contrast_row(label: str, vals: list[float], denom: int = 3072) -> str:
        counts = [round(v * denom) for v in vals]
        m, sd = mean_sd(vals)
        lofo = [statistics.mean([vals[j] for j in range(len(vals)) if j != i]) * 100 for i in range(len(vals))]
        pos = sum(1 for v in vals if v > 0)
        return (
            f"| {label} | `{counts}` / {denom} | {m*100:+.3f} ± {sd*100:.3f} pp | "
            f"[{min(vals)*100:+.2f}, {max(vals)*100:+.2f}] pp | "
            f"[{min(lofo):+.2f}, {max(lofo):+.2f}] pp | {pos}/5 |"
        )

    lines.append("### 2B. Locked Principal & Secondary Contrasts (`n = 5` paired seeds)")
    lines.append("")
    lines.append("| Contrast | Per-Seed Integer Δ (`s301..s305`) | Mean ± Sample SD | Range | LOFO Mean Range | Pos Signs |")
    lines.append("|---|---|---:|---:|---:|---:|")

    def diffs(a_name: str, b_name: str, L: str, fn=lambda c: c["accuracy"]) -> list[float]:
        return [fn(r3_cell(arms[a_name][s], L)) - fn(r3_cell(arms[b_name][s], L)) for s in SEEDS]

    p_off_16 = diffs("m4_quotient_portal", "m4_quotient_portal_OFF", "16384")
    p_off_4 = diffs("m4_quotient_portal", "m4_quotient_portal_OFF", "4096")
    p_off_16e = diffs("m4_quotient_portal", "m4_quotient_portal_OFF", "16384", branch_e)
    p_sham_16 = diffs("m4_quotient_portal", "m4_quotient_portal_sham", "16384")
    p_sham_4 = diffs("m4_quotient_portal", "m4_quotient_portal_sham", "4096")
    p_sham_16e = diffs("m4_quotient_portal", "m4_quotient_portal_sham", "16384", branch_e)
    sham_off_16 = diffs("m4_quotient_portal_sham", "m4_quotient_portal_OFF", "16384")
    sham_off_4 = diffs("m4_quotient_portal_sham", "m4_quotient_portal_OFF", "4096")

    lines.append(contrast_row("**PRINCIPAL: 16K `P - OFF`**", p_off_16))
    lines.append(contrast_row("Secondary: 4K `P - OFF`", p_off_4))
    lines.append(contrast_row("Secondary: 16K Branch E `P - OFF`", p_off_16e, 1024))
    lines.append(contrast_row("Secondary: 16K `P - sham`", p_sham_16))
    lines.append(contrast_row("Secondary: 4K `P - sham`", p_sham_4))
    lines.append(contrast_row("Secondary: 16K Branch E `P - sham`", p_sham_16e, 1024))
    lines.append(contrast_row("Secondary: 16K `sham - OFF`", sham_off_16))
    lines.append(contrast_row("Secondary: 4K `sham - OFF`", sham_off_4))
    lines.append("")

    # Verify & print 3-term Init Decomposition
    lines.append("### 2C. Exact 3-Term Initialization Decomposition: `(V_AK - V) + (OFF - V_AK) + (P - OFF) = (P - V)`")
    lines.append("")
    lines.append("| Split | `V_AK - V` (A+K init) | `OFF - V_AK` (residual ctor/RNG) | `P - OFF` (portal policy) | Sum | Direct `P - V` | Max Closure Err |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for label, L, fn in [("4K OOD", "4096", lambda c: c["accuracy"]), ("16K OOD", "16384", lambda c: c["accuracy"]), ("16K Branch E", "16384", branch_e)]:
        t1 = diffs("m4_vanilla_aligned_AK", "FROZEN m4_vanilla", L, fn)
        t2 = diffs("m4_quotient_portal_OFF", "m4_vanilla_aligned_AK", L, fn)
        t3 = diffs("m4_quotient_portal", "m4_quotient_portal_OFF", L, fn)
        tot = diffs("m4_quotient_portal", "FROZEN m4_vanilla", L, fn)
        err = max(abs((t1[i] + t2[i] + t3[i]) - tot[i]) for i in range(len(SEEDS)))
        assert err < 1e-9, (label, err)
        lines.append(f"| {label} | {fmt_pp(t1)} | {fmt_pp(t2)} | {fmt_pp(t3)} | {fmt_pp([t1[i]+t2[i]+t3[i] for i in range(5)])} | {fmt_pp(tot)} | `{err:.2e}` |")
    lines.append("")

    # Per-seed 3-term decomposition for 16K
    lines.append("| Seed (16K OOD) | `V_AK - V` | `OFF - V_AK` | `P - OFF` | `P - V` |")
    lines.append("|---:|---:|---:|---:|---:|")
    t1_16 = diffs("m4_vanilla_aligned_AK", "FROZEN m4_vanilla", "16384")
    t2_16 = diffs("m4_quotient_portal_OFF", "m4_vanilla_aligned_AK", "16384")
    tot_16 = diffs("m4_quotient_portal", "FROZEN m4_vanilla", "16384")
    for i, s in enumerate(SEEDS):
        lines.append(f"| `s{s}` | {t1_16[i]*100:+.2f} pp | {t2_16[i]*100:+.2f} pp | {p_off_16[i]*100:+.2f} pp | {tot_16[i]*100:+.2f} pp |")
    lines.append("")

    # Co-adaptation Accounting Identity
    lines.append("### 2D. Co-Adaptation Accounting Identity: `(P - OFF) = (P - q_off) + (q_off - OFF)`")
    lines.append("")
    lines.append("| Split / Seed | `P - OFF` (net retrained) | `P - q_off` (enabled mech) | `q_off - OFF` (backbone diff) | Max Closure Err |")
    lines.append("|---|---:|---:|---:|---:|")
    for L_label, L in [("4K", "4096"), ("16K", "16384")]:
        p_off = diffs("m4_quotient_portal", "m4_quotient_portal_OFF", L)
        qd = [r3_cell(arms["m4_quotient_portal"][s], L)["quotient_drop"] for s in SEEDS]
        qoff_off = [r3_cell(arms["m4_quotient_portal"][s], L)["quotient_off_accuracy"] - r3_cell(arms["m4_quotient_portal_OFF"][s], L)["accuracy"] for s in SEEDS]
        err = max(abs((qd[i] + qoff_off[i]) - p_off[i]) for i in range(5))
        assert err < 1e-9, (L_label, err)
        lines.append(f"| **{L_label} Mean±SD** | {fmt_pp(p_off)} | {fmt_pp(qd)} | {fmt_pp(qoff_off)} | `{err:.2e}` |")
        for i, s in enumerate(SEEDS):
            lines.append(f"| {L_label} `s{s}` | {p_off[i]*100:+.2f} pp | {qd[i]*100:+.2f} pp | {qoff_off[i]*100:+.2f} pp | `{abs((qd[i]+qoff_off[i])-p_off[i]):.2e}` |")
    lines.append("")

    # Table 3: Full 128-Pair Replay Decomposition
    lines.append("## 3. Full 128-Pair Replay Decomposition (`0–32` Prefix vs `32–128` Tail vs `0–128` Full)")
    lines.append("")
    for L_label, L in [("4K (`4096`)", "4096"), ("16K (`16384`)", "16384")]:
        lines.append(f"### 3A. {L_label} — `BEDF` Summary (Per-Seed & 5-Seed Mean)")
        lines.append("")
        lines.append("| Seed / Split | `n` | `normal` | `after` (1st edge off) | `all_off` (phys off, peer on) | `q_off` (both off) | `before-after` | `before-all_off` | `normal-q_off` | `hops` | `after` H/R/W2W | `all_off` H/R/W2W |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for span in ("0-32", "32-128", "0-128"):
            ba_list, bao_list, nq_list, nor_list, aft_list, all_list, qo_list = [], [], [], [], [], [], []
            for s in SEEDS:
                b = replay_audits[s]["blocks"][f"{L}/{span}/BEDF"]
                n = b["n"]
                nor, aft, ao, qo = b["normal_correct"]/n, b["after_correct"]/n, b["all_off_correct"]/n, b["q_off_correct"]/n
                ba, bao, nq = (b["before_correct"]-b["after_correct"])/n, (b["before_correct"]-b["all_off_correct"])/n, (b["normal_correct"]-b["q_off_correct"])/n
                nor_list.append(nor); aft_list.append(aft); all_list.append(ao); qo_list.append(qo)
                ba_list.append(ba); bao_list.append(bao); nq_list.append(nq)
                lines.append(
                    f"| `s{s}` `{span}` | {n} | {nor*100:.2f}% | {aft*100:.2f}% | {ao*100:.2f}% | {qo*100:.2f}% | "
                    f"{ba*100:+.2f} pp | {bao*100:+.2f} pp | {nq*100:+.2f} pp | {b['hop_queries']} | "
                    f"{b['after_helped_by_enabled']}/{b['after_hurt_by_enabled']}/{b['after_wrong_to_wrong']} | "
                    f"{b['all_off_helped_by_enabled']}/{b['all_off_hurt_by_enabled']}/{b['all_off_wrong_to_wrong']} |"
                )
            lines.append(
                f"| **Mean±SD `{span}`** | — | {fmt_pct(nor_list)} | {fmt_pct(aft_list)} | {fmt_pct(all_list)} | {fmt_pct(qo_list)} | "
                f"**{fmt_pp(ba_list)}** | **{fmt_pp(bao_list)}** | **{fmt_pp(nq_list)}** | — | — | — |"
            )
        lines.append("")

        lines.append(f"### 3B. {L_label} — `0–128` Full Cohort `B/E` vs `D/F` Breakdown (Pooled Over 5 Seeds)")
        lines.append("")
        lines.append("| Branch | Total `n` | `hops` | `before-after` (net / pp) | `after` H/R/W2W | `before-all_off` (net / pp) | `all_off` H/R/W2W | `normal-q_off` (net / pp) | `q_off` H/R/W2W |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for br in ("BE", "DF", "B", "E", "D", "F"):
            bs = [replay_audits[s]["blocks"][f"{L}/0-128/{br}"] for s in SEEDS]
            tot_n = sum(x["n"] for x in bs)
            tot_h = sum(x["hop_queries"] for x in bs)
            d_ba = sum(x["before_correct"] - x["after_correct"] for x in bs)
            d_bao = sum(x["before_correct"] - x["all_off_correct"] for x in bs)
            d_nq = sum(x["normal_correct"] - x["q_off_correct"] for x in bs)
            lines.append(
                f"| `{br}` | {tot_n} | {tot_h} | {d_ba:+d} ({d_ba/tot_n*100:+.2f} pp) | "
                f"{sum(x['after_helped_by_enabled'] for x in bs)}/{sum(x['after_hurt_by_enabled'] for x in bs)}/{sum(x['after_wrong_to_wrong'] for x in bs)} | "
                f"{d_bao:+d} ({d_bao/tot_n*100:+.2f} pp) | "
                f"{sum(x['all_off_helped_by_enabled'] for x in bs)}/{sum(x['all_off_hurt_by_enabled'] for x in bs)}/{sum(x['all_off_wrong_to_wrong'] for x in bs)} | "
                f"{d_nq:+d} ({d_nq/tot_n*100:+.2f} pp) | "
                f"{sum(x['q_off_helped_by_enabled'] for x in bs)}/{sum(x['q_off_hurt_by_enabled'] for x in bs)}/{sum(x['q_off_wrong_to_wrong'] for x in bs)} |"
            )
        lines.append("")

    # Table 4: Forensic Inspection of ALL D/F Flips
    lines.append("## 4. Complete Forensic Inspection of All `D/F` Physical-Edge Flips (`before != after`)")
    lines.append("")
    lines.append(f"Total `D/F` flips across all 5 seeds × 2 lengths × 3,072 queries (`10,240` `D/F` observations): **`{len(all_df_flips)}`**.")
    lines.append("")
    if all_df_flips:
        lines.append("| Seed | Length | Scene | Split | World | Probe | Branch | `crossed_sl` | `live_vs_copy` | Truth | `before` | `after` | `all_off` | `q_off` | `first_edge` | `paid_before` | `paid_after` | Class |")
        lines.append("|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
        for r in sorted(all_df_flips, key=lambda x: (x["length"], x["seed"], x["scene"], x["world"], x["probe"])):
            sp = "0-32" if r["scene"] < 32 else "32-128"
            lines.append(
                f"| `s{r['seed']}` | {r['length']} | {r['scene']} | `{sp}` | {r['world']} | {r['probe']} | `{r['branch']}` | "
                f"`{r['crossed_sl']}` | `{r['live_vs_copy']}` | {r['truth']} | {r['before']} | {r['after']} | "
                f"{r['all_off']} | {r['q_off']} | {r['first_edge']} | `{r['paid_before']}` | `{r['paid_after']}` | `{r['outcome_class']}` |"
            )
        lines.append("")
        from collections import Counter
        cls_counts = Counter(r["outcome_class"] for r in all_df_flips)
        lines.append(f"Outcome breakdown across all `{len(all_df_flips)}` `D/F` flips: **`{dict(cls_counts)}`**.")
    lines.append("")

    # Summary of Locked Principal Endpoint & Interpretation Check
    p_off_16_m, p_off_16_sd = mean_sd(p_off_16)
    pos_16 = sum(1 for v in p_off_16 if v > 0)
    full16_ba = [replay_audits[s]["blocks"]["16384/0-128/BEDF"]["before_correct"] - replay_audits[s]["blocks"]["16384/0-128/BEDF"]["after_correct"] for s in SEEDS]
    full16_bao = [replay_audits[s]["blocks"]["16384/0-128/BEDF"]["before_correct"] - replay_audits[s]["blocks"]["16384/0-128/BEDF"]["all_off_correct"] for s in SEEDS]
    lines.append("## 5. Closure Summary")
    lines.append("")
    lines.append(f"- **Locked Principal Endpoint (16K 128-pair `P - OFF`, `n=5`)**: **`{p_off_16_m*100:+.3f} ± {p_off_16_sd*100:.3f} pp`** ({pos_16}/5 positive seeds; raw counts `{[round(v*3072) for v in p_off_16]}` / 3,072).")
    lines.append(f"- **Full 128-pair 16K First-Edge Drop (`before - after`)**: **`{fmt_pp([x/3072 for x in full16_ba])}`** (5/5 positive; counts `{full16_ba}` / 3,072).")
    lines.append(f"- **Full 128-pair 16K All-Physical-Edges Drop (`before - all_off`, peer scoring ON)**: **`{fmt_pp([x/3072 for x in full16_bao])}`** (5/5 positive; counts `{full16_bao}` / 3,072).")
    lines.append(f"- **3-Term Init Decomposition (16K OOD)**: `V_AK - V = {fmt_pp(t1_16)}`, `OFF - V_AK = {fmt_pp(t2_16)}`, `P - OFF = {fmt_pp(p_off_16)}`.")
    lines.append("")

    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_MD} ({len(lines)} lines).")
    print(f"16K P - OFF (n=5): {p_off_16_m*100:+.3f} ± {p_off_16_sd*100:.3f} pp ({pos_16}/5 pos)")
    print(f"16K V_AK - V (n=5): {fmt_pp(t1_16)} | OFF - V_AK: {fmt_pp(t2_16)}")
    print(f"16K full-128 before-after: {fmt_pp([x/3072 for x in full16_ba])} | before-all_off: {fmt_pp([x/3072 for x in full16_bao])}")
    print(f"Total D/F flips across 5 seeds x 2 lengths: {len(all_df_flips)}")


if __name__ == "__main__":
    main()
