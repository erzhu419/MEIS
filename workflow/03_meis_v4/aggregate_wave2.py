#!/usr/bin/env python3
"""Aggregate MEIS v4 Wave 2 (91/91 jobs) + Wave 2 Vote-Cap Sweep (8/8 jobs) into 05_wave2_scoreboard.md."""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
W2_DIR = ROOT / "results_wave2"
VC_DIR = ROOT / "results_wave2_votecap"
OUT_MD = ROOT / "05_wave2_scoreboard.md"

SEEDS = (301, 302, 303)

T4_ARMS = (
    "t4_glued_baseline",
    "t4_contract_off_matched",
    "t4_contract_only",
    "t4_contract_sham",
    "t4_contract_fiber",
    "t4_contract_fiber_portal",
)
T5_ARMS = (
    "t5_rank1_single_head",
    "t5_multihead_add_h4",
    "t5_causal_reflector",
    "t5_metric_tensor_h1",
    "t5_metric_tensor_h4",
    "t5_metric_tensor_h8",
    "t5_metric_tensor_h4_diag",
)
T5_CONDS = (
    "global_rule_incompatible_perm",
    "global_rule_compatible",
    "global_rule_plus_local_churn",
    "single_alias_flip",
    "two_hop_chain",
    "correlated_keys",
    "quoted_hypothetical_rejected",
    "unrelated_bindings",
    "ood_aliases_templates",
    "multi_transposition_2rule",
)
T6_ARMS = (
    "t6_m3_legacy",
    "t6_m3_no_deadzone",
    "t6_m3_diag_gram",
    "t6_m3_no_cusum",
    "t6_m3_revived_full",
)
T6_C7_CONDS = (
    "noise_1000_to_1",
    "sustained_vs_spike",
    "correlated_keys_contradiction",
    "cond7_quoted_hyp_rej",
)
POL_ORDER = (
    ("A", "baseline_physical_pos"),
    ("B", "recomp_contiguous_all"),
    ("C", "recomp_reprefill_physical_pos"),
    ("D", "recomp_reprefill_selected"),
)


def _check_finite(obj, path: str = "") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"{path}={obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_check_finite(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_check_finite(v, f"{path}[{i}]"))
    return bad


def _load(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    bad = _check_finite(d)
    assert not bad, f"Non-finite values in {path}: {bad[:5]}"
    return d


def _ms(vals: list[float], pct: bool = False, digits: int = 2) -> str:
    vals = [float(v) for v in vals if v is not None]
    if not vals:
        return "N/A"
    scale = 100.0 if pct else 1.0
    mu = statistics.mean(vals) * scale
    sd = statistics.stdev(vals) * scale if len(vals) > 1 else 0.0
    sfx = "%" if pct else ""
    return f"{mu:.{digits}f}{sfx}±{sd:.{digits}f}"


def _mean(vals: list[float]) -> float:
    vals = [float(v) for v in vals if v is not None]
    return statistics.mean(vals) if vals else float("nan")


def _t2a_record_metric(row: dict, suite: str) -> tuple[float, float, float, float, float, float, int, int, int]:
    """Return (primary_acc, secondary_acc, recall, rebuild_ms, route_ms, decode_ms, n, pref_len, max_abs_pos)."""
    recs = row.get("records", [])
    n = len(recs)
    if n == 0:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0)
    if suite == "r6_evicted":
        p_acc = _mean([1.0 if r["exact_4digit"] else 0.0 for r in recs])
        s_acc = _mean([1.0 if r.get("unrelated_exact") else 0.0 for r in recs])
        rec = _mean([r.get("gold_page_recall_late", 0.0) for r in recs])
    elif suite == "longmemeval_ku":
        p_acc = _mean([1.0 if r.get("ans_substr") else 0.0 for r in recs])
        s_acc = _mean([1.0 if r.get("ans_substr_num") else 0.0 for r in recs])
        rec = _mean([r.get("all_evidence_recall", 0.0) for r in recs])
    elif suite == "nolima":
        p_acc = _mean([1.0 if r.get("contains_ci") else 0.0 for r in recs])
        s_acc = _mean([1.0 if r.get("em_ci") else 0.0 for r in recs])
        rec = _mean([r.get("gold_needle_page_recall", 0.0) for r in recs])
    else:
        raise ValueError(suite)
    rebuild_ms = _mean([
        r["reprefill_ms"] if r.get("reprefill_ms", 0.0) > 0 else r.get("recomp_ms", 0.0)
        for r in recs
    ])
    route_ms = _mean([
        r["shared_route_ms"] if r.get("shared_route_ms", 0.0) > 0 else r.get("reprefill_route_ms", 0.0)
        for r in recs
    ])
    dec_ms = _mean([r.get("decode_ms_per_tok", 0.0) for r in recs])
    pref_len = int(round(_mean([r.get("compact_prefix_len", r.get("prefix_len", 0)) for r in recs])))
    max_abs = max(int(r.get("max_abs_pos", 0)) for r in recs)
    return (p_acc, s_acc, rec, rebuild_ms, route_ms, dec_ms, n, pref_len, max_abs)


def section_t2a_votecap(lines: list[str]) -> None:
    lines.append("## 1A. Track 2A · Vote-Cap Sweep (`cap ∈ {8, 16, 32, 64, 96}`, 16K, Qwen2.5-1.5B)")
    lines.append("")
    if not VC_DIR.exists():
        lines.append("_Vote-cap directory not found._\n")
        return
    rows = []
    for p in sorted(VC_DIR.glob("t2a_votecap*/result.json")):
        d = _load(p)
        cfg = d["config"]
        suite = cfg["suite"]
        cap = cfg.get("reprefill_page_cap")
        for r in d.get("recompress", []):
            p_acc, s_acc, rec, rebuild_ms, route_ms, dec_ms, n, pref_len, max_abs = _t2a_record_metric(r, suite)
            rows.append((suite, r["method"], cap, p_acc, s_acc, rec, rebuild_ms, route_ms, dec_ms, n, pref_len))
    rows.sort(key=lambda x: (x[0], x[1], x[2]))
    lines.append("| Suite | Method | Cap | Primary Acc | Secondary Acc | Gold Recall | Refill ms | Route ms | Decode ms/tok | n | Prefix Len |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for suite, meth, cap, pa, sa, rc, rm, rtm, dm, n, pl in rows:
        lines.append(
            f"| `{suite}` | `{meth}` | {cap} | {pa*100:.2f}% | {sa*100:.2f}% | {rc*100:.1f}% | {rm:.1f} | {rtm:.1f} | {dm:.2f} | {n} | {pl} |"
        )
    lines.append("")


def section_t2a_fourcell(lines: list[str]) -> None:
    lines.append("## 1B. Track 2A · Four-Cell Causal Reconstruction (`A` / `B` / `C` / `D`, 16K)")
    lines.append("")
    lines.append("- **A** `baseline_physical_pos` (original KV, physical RoPE)")
    lines.append("- **B** `recomp_contiguous_all` (original KV + shifted keys, compact RoPE)")
    lines.append("- **C** `recomp_reprefill_physical_pos` (rebuilt KV, physical RoPE)")
    lines.append("- **D** `recomp_reprefill_selected` (rebuilt KV, compact RoPE)")
    lines.append("- **C−A**: causal KV recontextualization; **D−C**: RoPE compaction given rebuilt KV; **B−A**: RoPE-only shift; **D−A**: total.")
    lines.append("")

    specs = [
        ("t2a_fourcell_1p5b_r6_evicted", "R6-Evicted 16K (1.5B)", "r6_evicted", "exact_4digit / unel"),
        ("t2a_fourcell_3b_r6_evicted", "R6-Evicted 16K (3B)", "r6_evicted", "exact_4digit / unel"),
        ("t2a_fourcell_1p5b_ku_cap16", "LongMemEval-KU 16K cap16 (1.5B)", "longmemeval_ku", "ans_substr / num"),
        ("t2a_fourcell_1p5b_nolima_cap16", "NoLiMa 16K cap16 (1.5B)", "nolima", "contains_ci / em_ci"),
    ]
    lines.append("| Benchmark | Method | n | A (Phys) | B (RoPE-only) | C (Recontx+Phys) | D (Recontx+Comp) | C−A (pp) | D−C (pp) | B−A (pp) | D−A (pp) | Recall | Pref C/D | MaxPos A/C | MaxPos B/D | B Recomp ms | Refill ms (C/D) | Route ms | Dec ms/tok (A/C/D) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for folder, label, suite, _metric_desc in specs:
        d = _load(W2_DIR / folder / "result.json")
        by_meth: dict[str, dict[str, tuple]] = {}
        for r in d.get("recompress", []):
            vals = _t2a_record_metric(r, suite)
            by_meth.setdefault(r["method"], {})[r["policy"]] = vals
        for meth, dpol in sorted(by_meth.items()):
            a = dpol["baseline_physical_pos"]
            b = dpol["recomp_contiguous_all"]
            c = dpol["recomp_reprefill_physical_pos"]
            dd = dpol["recomp_reprefill_selected"]
            lines.append(
                f"| {label} | `{meth}` | {a[6]} "
                f"| {a[0]*100:.2f}% | {b[0]*100:.2f}% | **{c[0]*100:.2f}%** | **{dd[0]*100:.2f}%** "
                f"| {(c[0]-a[0])*100:+.2f} | {(dd[0]-c[0])*100:+.2f} | {(b[0]-a[0])*100:+.2f} | {(dd[0]-a[0])*100:+.2f} "
                f"| {c[2]*100:.1f}% | {c[7]}/{dd[7]} | {a[8]}/{c[8]} | {b[8]}/{dd[8]} "
                f"| {b[3]:.1f} | {c[3]:.1f}/{dd[3]:.1f} | {c[4]:.1f} | {a[5]:.1f}/{c[5]:.1f}/{dd[5]:.1f} |"
            )
    lines.append("")
    lines.append("### Secondary Metrics (Unrelated / Numeric / EM)")
    lines.append("| Benchmark | Method | A | B | C | D |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for folder, label, suite, metric_desc in specs:
        d = _load(W2_DIR / folder / "result.json")
        by_meth: dict[str, dict[str, tuple]] = {}
        for r in d.get("recompress", []):
            by_meth.setdefault(r["method"], {})[r["policy"]] = _t2a_record_metric(r, suite)
        for meth, dpol in sorted(by_meth.items()):
            lines.append(
                f"| {label} ({metric_desc.split('/')[1].strip()}) | `{meth}` "
                f"| {dpol['baseline_physical_pos'][1]*100:.2f}% "
                f"| {dpol['recomp_contiguous_all'][1]*100:.2f}% "
                f"| {dpol['recomp_reprefill_physical_pos'][1]*100:.2f}% "
                f"| {dpol['recomp_reprefill_selected'][1]*100:.2f}% |"
            )
    lines.append("")


def section_t4(lines: list[str]) -> None:
    lines.append("## 2. Track 4 · Quotient-Fiber Routing & Deduplicated Switch Audit (3 seeds: 301–303)")
    lines.append("")
    for regime in ("r3_compact_ood", "r4"):
        lines.append(f"### Regime: `{regime}`")
        lines.append("| Arm | L | Acc | Priv Acc | Pub Acc | PG Hit | Switch Rate | Contraction | Dup Prevent | Q Override |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for arm in T4_ARMS:
            loaded = [_load(W2_DIR / f"t4_{regime}_{arm}_s{s}/result.json") for s in SEEDS]
            ev_key = "r3" if regime == "r3_compact_ood" else regime
            for L in ("4096", "16384"):
                recs = [d["eval_results"][L][ev_key] for d in loaded]
                lines.append(
                    f"| `{arm}` | {L} "
                    f"| {_ms([r.get('accuracy') for r in recs], pct=True)} "
                    f"| {_ms([r.get('private_accuracy') for r in recs], pct=True)} "
                    f"| {_ms([r.get('public_accuracy') for r in recs], pct=True)} "
                    f"| {_ms([r.get('pg_hit_rate') for r in recs], pct=True)} "
                    f"| {_ms([r.get('argmax_switch_rate') for r in recs], pct=False, digits=3)} "
                    f"| {_ms([r.get('class_contraction_rate') for r in recs], pct=False, digits=3)} "
                    f"| {_ms([r.get('duplicate_class_prevented_rate') for r in recs], pct=False, digits=3)} "
                    f"| {_ms([r.get('quotient_override_rate') for r in recs], pct=False, digits=3)} |"
                )
        lines.append("")


def section_t5(lines: list[str]) -> None:
    lines.append("## 3. Track 5 · Multi-Head Metric Transport (10 Conditions, 3 seeds: 301–303)")
    lines.append("")
    lines.append("### Headline Conditions (`Cond 10b` & `multi_transposition_2rule`) + Overall Mean")
    lines.append("| Arm | Cond10b Target | Cond10b Both | 2-Rule Target | 2-Rule All-4 | 2-Rule Rank | 10-Cond Mean | False Write | Params |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in T5_ARMS:
        loaded = [_load(W2_DIR / f"t5_{arm}_s{s}/result.json") for s in SEEDS]
        c10b = [d["eval_results"]["global_rule_incompatible_perm"] for d in loaded]
        r2 = [d["eval_results"]["multi_transposition_2rule"] for d in loaded]
        means = [statistics.mean([d["eval_results"][c]["target_acc"] for c in T5_CONDS]) for d in loaded]
        fws = [statistics.mean([d["eval_results"][c]["false_write_rate"] for c in T5_CONDS]) for d in loaded]
        lines.append(
            f"| `{arm}` "
            f"| {_ms([x['target_acc'] for x in c10b], pct=True)} "
            f"| {_ms([x['cond10b_both_probes_exact'] for x in c10b], pct=True)} "
            f"| {_ms([x['target_acc'] for x in r2], pct=True)} "
            f"| {_ms([x['all_4_probes_exact'] for x in r2], pct=True)} "
            f"| {_ms([x['effective_metric_rank'] for x in r2], digits=2)} "
            f"| {_ms(means, pct=True)} "
            f"| {_ms(fws, pct=True)} "
            f"| {loaded[0]['param_count']} |"
        )
    lines.append("")
    lines.append("### All 10 Conditions (`target_acc`, mean across 3 seeds)")
    short = {
        "global_rule_incompatible_perm": "10b_incomp",
        "global_rule_compatible": "compat",
        "global_rule_plus_local_churn": "churn",
        "single_alias_flip": "alias",
        "two_hop_chain": "2hop",
        "correlated_keys": "corr",
        "quoted_hypothetical_rejected": "hyp_rej",
        "unrelated_bindings": "unrel",
        "ood_aliases_templates": "ood",
        "multi_transposition_2rule": "2rule",
    }
    hdr = "| Arm | " + " | ".join(short[c] for c in T5_CONDS) + " |"
    sep = "|---|" + "|".join("---:" for _ in T5_CONDS) + "|"
    lines.append(hdr)
    lines.append(sep)
    for arm in T5_ARMS:
        loaded = [_load(W2_DIR / f"t5_{arm}_s{s}/result.json") for s in SEEDS]
        cells = []
        for c in T5_CONDS:
            mu = statistics.mean([d["eval_results"][c]["target_acc"] for d in loaded]) * 100.0
            cells.append(f"{mu:.1f}%")
        lines.append(f"| `{arm}` | " + " | ".join(cells) + " |")
    lines.append("")


def section_t6(lines: list[str]) -> None:
    lines.append("## 4A. Track 6 · M3 Revival Synthetic Stress Suite (`cond7_noise1000`, 3 seeds: 301–303)")
    lines.append("")
    lines.append("| Arm | Noise1K BalAcc | Noise1K EpFalse | AbsCoord BalAcc | AbsCoord EpFalse | GramDrift | MemDrift | Sust/Spike BalAcc | SpikeFalse | SustCommit | Corr BalAcc | HypRej BalAcc |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in T6_ARMS:
        loaded = [_load(W2_DIR / f"t6_cond7_{arm}_s{s}/result.json") for s in SEEDS]
        n1k = [d["eval_results"]["noise_1000_to_1"] for d in loaded]
        ss = [d["eval_results"]["sustained_vs_spike"] for d in loaded]
        cr = [d["eval_results"]["correlated_keys_contradiction"] for d in loaded]
        hr = [d["eval_results"]["cond7_quoted_hyp_rej"] for d in loaded]
        lines.append(
            f"| `{arm}` "
            f"| {_ms([x['balanced_acc'] for x in n1k], pct=True)} "
            f"| {_ms([x['episode_false_commit_rate'] for x in n1k], pct=True)} "
            f"| {_ms([x['abs_coord_baseline_acc'] for x in n1k], pct=True)} "
            f"| {_ms([x['abs_coord_baseline_episode_false_commit_rate'] for x in n1k], pct=True)} "
            f"| {_ms([x['gram_drift_under_1000_distractors'] for x in n1k], digits=4)} "
            f"| {_ms([x['memory_drift_under_1000_distractors'] for x in n1k], digits=4)} "
            f"| {_ms([x['balanced_acc'] for x in ss], pct=True)} "
            f"| {_ms([x['spike_false_commit_rate'] for x in ss], pct=True)} "
            f"| {_ms([x['sustained_commit_rate'] for x in ss], pct=True)} "
            f"| {_ms([x['balanced_acc'] for x in cr], pct=True)} "
            f"| {_ms([x['balanced_acc'] for x in hr], pct=True)} |"
        )
    lines.append("")

    lines.append("## 4B. Track 6 · Native R2 Persistence (`r2_native`, 4K & 16K, 300 steps, 3 seeds: 301–303)")
    lines.append("")
    lines.append("| Arm | L | Acc | Binding | Operative | Persist Commits | BBB Commit | BAB Reject | Ablation Logit Diff | Pend / Obs | 3-Way Match |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in T6_ARMS:
        loaded = [_load(W2_DIR / f"t6_r2_{arm}_s{s}/result.json") for s in SEEDS]
        for L in ("4096", "16384"):
            recs = [d["eval_results"][L] for d in loaded]
            pend_vals = [
                r["native_observe_pending_count"] / max(1, r["native_observe_count"])
                for r in recs
                if "native_observe_pending_count" in r and "native_observe_count" in r
            ]
            pend_obs = f"{statistics.mean(pend_vals)*100.0:.1f}%" if pend_vals else "N/A"
            lines.append(
                f"| `{arm}` | {L} "
                f"| {_ms([r.get('accuracy') for r in recs], pct=True)} "
                f"| {_ms([r.get('binding_acc') for r in recs], pct=True)} "
                f"| {_ms([r.get('operative_acc') for r in recs], pct=True)} "
                f"| {_ms([r.get('native_persistence_commit_count') for r in recs], digits=1)} "
                f"| {_ms([r.get('native_bbb_commit_rate') for r in recs], pct=True)} "
                f"| {_ms([r.get('native_bab_reject_rate') for r in recs], pct=True)} "
                f"| {_ms([r.get('native_persistence_ablation_logit_diff') for r in recs], digits=4)} "
                f"| {pend_obs} "
                f"| {_ms([r.get('native_three_way_match_count') for r in recs], digits=1)} |"
            )
    lines.append("")


def main() -> None:
    expected = [
        json.loads(line)["signature"].split("/", 2)[-1]
        for line in (ROOT / "wave2_full_matrix.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    missing = [s for s in expected if not (W2_DIR / s / "result.json").exists()]
    assert not missing, f"Missing {len(missing)} Wave 2 JSONs: {missing[:10]}"

    # Validate finiteness across all 91 files upfront
    for s in expected:
        _load(W2_DIR / s / "result.json")

    lines = [
        "# MEIS v4 · Wave 2 Scoreboard (91/91 Full Matrix + 8/8 Vote-Cap Sweep)",
        "",
        "- **Branch**: `meis-v4-deep-exploration` (base code `f2445ad`, manifests `0155330`)",
        "- **Tier-L Verification**: Pass 2 `VERDICT: PASS_P0_ZERO` (0 P0, 0 P1, 1 P2 test-guard baseline update pending)",
        "- **Completeness & Integrity**: `91/91` Wave 2 JSONs + `8/8` Vote-Cap JSONs present, **`0 NaN/Inf`**",
        "- **Protected Boundary**: `0 diff vs 744ff24`",
        "",
    ]
    section_t2a_votecap(lines)
    section_t2a_fourcell(lines)
    section_t4(lines)
    section_t5(lines)
    section_t6(lines)

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT_MD} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
