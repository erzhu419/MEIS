#!/usr/bin/env python3
"""Aggregate all MEIS-v3 external SOTA benchmark results and verify raw predictions."""
from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import fmean, pstdev

RUNS = Path("/home/erzhu419/mine_code/MEIS/hegelkv/runs/sota_bench")


def _fmt_ms(vals: list[float], pct: bool = True) -> str:
    if not vals:
        return "—"
    m = fmean(vals)
    s = pstdev(vals) if len(vals) > 1 else 0.0
    if pct:
        return f"{m*100:.2f}±{s*100:.2f}%" if len(vals) > 1 else f"{m*100:.2f}%"
    return f"{m:.1f}±{s:.1f}" if len(vals) > 1 else f"{m:.1f}"


def _check_finite(obj, path=""):
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"Non-finite float at {path}: {obj}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_finite(v, f"{path}[{i}]")


def check_completeness():
    expected = {
        "r6_evicted": 36,
        "r6_retained": 36,
        "longmemeval_ku": 34,
        "nolima": 36,
        "meis_eval": 48,
        "ckpts": 12,
    }
    ok = True
    for sub, exp in expected.items():
        files = sorted((RUNS / sub).rglob("*.json"))
        for f in files:
            d = json.loads(f.read_text(encoding="utf-8"))
            _check_finite(d.get("summary", d.get("eval_results", {})), str(f))
        status = "OK" if len(files) == exp else "MISSING"
        if status != "OK":
            ok = False
        print(f"[CHECK] {sub:15s}: {len(files):2d} / {exp:2d} ({status})")
    return ok


def print_suite_a(bench: str, L: int):
    print(f"\n=== Suite A: {bench} | L={L} ===")
    print(f"{'Method':24s} {'n':>2s} {'Route':>9s} {'PairedGen':>13s} {'MeanGen':>13s} {'Stale':>12s} {'Unrel':>12s} {'GoldRec':>8s} {'j_rt':>9s} {'ms/tok':>7s} {'VRAM':>6s}")
    # MEIS arms (3 seeds)
    for arm in ("b0_flat", "b1_symtree", "m4_vanilla", "m4_hegel"):
        rows = []
        for seed in (1, 2, 3):
            p = RUNS / "meis_eval" / f"{arm}_s{seed}" / f"{bench}_L{L}.json"
            if p.is_file():
                rows.append(json.loads(p.read_text()))
        if rows:
            slist = [r["summary"] for r in rows]
            print(
                f"{'MEIS ' + arm:24s} {len(rows):2d} "
                f"{_fmt_ms([s['meis_route_paired_acc'] for s in slist]):>9s} "
                f"{_fmt_ms([s['paired_both_worlds_exact'] for s in slist]):>13s} "
                f"{_fmt_ms([s['mean_exact'] for s in slist]):>13s} "
                f"{_fmt_ms([s['stale_copy_rate'] for s in slist]):>12s} "
                f"{_fmt_ms([s['unrelated_exact'] for s in slist]):>12s} "
                f"{_fmt_ms([s['gold_page_recall_late'] for s in slist]):>8s} "
                f"{_fmt_ms([s['mean_j_rt'] for s in slist], False):>9s} "
                f"{fmean(s['mean_decode_ms_per_tok'] for s in slist):7.1f} "
                f"{max(r['peak_vram_mb'] for r in rows):6.0f}"
            )
    # External baselines
    order = [
        ("core/oracle_k1", "oracle_page (K=1)"),
        ("core/full_kv", "full_kv (100%)"),
        ("core/streaming_k0", "streaming_llm (K=0)"),
    ]
    for m in ("quest_flat", "quest_decode", "quest_hiertree", "snapkv", "mean_key"):
        for k in (1, 4, 8):
            order.append((f"{m}/{m}_k{k}", f"{m} (K={k})"))
    for rel, label in order:
        p = RUNS / bench / f"L{L}" / f"{rel}.json"
        if not p.is_file():
            continue
        r = json.loads(p.read_text())
        s = r["summary"]
        print(
            f"{label:24s} {1:2d} {'—':>9s} "
            f"{s['paired_both_worlds_exact']*100:12.2f}% "
            f"{s['mean_exact']*100:12.2f}% "
            f"{s['stale_copy_rate']*100:11.2f}% "
            f"{s['unrelated_exact']*100:11.2f}% "
            f"{s['gold_page_recall_late']*100:7.2f}% "
            f"{s['mean_j_rt']:9.1f} "
            f"{s['mean_decode_ms_per_tok']:7.1f} "
            f"{r['peak_vram_mb']:6.0f}"
        )


def print_suite_b(L: int):
    print(f"\n=== Suite B: LongMemEval-KU | L={L} ===")
    print(f"{'Method':24s} {'n':>3s} {'Substr':>8s} {'SubNum':>8s} {'F1':>7s} {'LatRec':>8s} {'AllRec':>8s} {'StaleOnly':>10s} {'j_rt':>7s} {'ms/tok':>7s} {'VRAM':>6s}")
    order = [("core/full_kv", "full_kv (100%)"), ("core/streaming_k0", "streaming_llm (K=0)")]
    for m in ("quest_flat", "quest_decode", "quest_hiertree", "snapkv", "mean_key"):
        for k in (4, 8, 16):
            order.append((f"{m}/{m}_k{k}", f"{m} (K={k})"))
    for rel, label in order:
        p = RUNS / "longmemeval_ku" / f"L{L}" / f"{rel}.json"
        if not p.is_file():
            continue
        r = json.loads(p.read_text())
        s = r["summary"]
        print(
            f"{label:24s} {r['n_items']:3d} "
            f"{s['ans_substr']*100:7.2f}% {s['ans_substr_num']*100:7.2f}% {s['token_f1']:7.3f} "
            f"{s['latest_evidence_recall']*100:7.2f}% {s['all_evidence_recall']*100:7.2f}% "
            f"{s['stale_only_hit']*100:9.2f}% {s['mean_j_rt']:7.1f} "
            f"{s['mean_decode_ms_per_tok']:7.1f} {r['peak_vram_mb']:6.0f}"
        )


def print_suite_c(L: int):
    print(f"\n=== Suite C: NoLiMa | L={L} ===")
    print(f"{'Method':24s} {'n':>3s} {'ContCI':>8s} {'ContCS':>8s} {'EM_CI':>8s} {'NeedleRec':>10s} {'j_rt':>7s} {'ms/tok':>7s} {'VRAM':>6s}")
    order = [
        ("core/oracle_k1", "oracle_page (K=1)"),
        ("core/full_kv", "full_kv (100%)"),
        ("core/streaming_k0", "streaming_llm (K=0)"),
    ]
    for m in ("quest_flat", "quest_decode", "quest_hiertree", "snapkv", "mean_key"):
        for k in (4, 8, 16):
            order.append((f"{m}/{m}_k{k}", f"{m} (K={k})"))
    for rel, label in order:
        p = RUNS / "nolima" / f"L{L}" / f"{rel}.json"
        if not p.is_file():
            continue
        r = json.loads(p.read_text())
        s = r["summary"]
        print(
            f"{label:24s} {r['n_items']:3d} "
            f"{s['contains_ci']*100:7.2f}% {s['contains_cs']*100:7.2f}% {s['em_ci']*100:7.2f}% "
            f"{s['gold_needle_page_recall']*100:9.2f}% {s['mean_j_rt']:7.1f} "
            f"{s['mean_decode_ms_per_tok']:7.1f} {r['peak_vram_mb']:6.0f}"
        )


def print_raw_samples():
    print("\n=== Raw Prediction Spot-Check (3 items per suite) ===")
    samples = [
        ("R6-Retained 4K MEIS b1_symtree_s3", RUNS / "meis_eval/b1_symtree_s3/r6_retained_L4096_preds.jsonl"),
        ("R6-Retained 4K quest_flat K=4", RUNS / "r6_retained/L4096/quest_flat/quest_flat_k4_preds.jsonl"),
        ("LME-KU 16K full_kv", RUNS / "longmemeval_ku/L16384/core/full_kv_preds.jsonl"),
        ("LME-KU 16K quest_hiertree K=8", RUNS / "longmemeval_ku/L16384/quest_hiertree/quest_hiertree_k8_preds.jsonl"),
        ("NoLiMa 4K oracle_k1", RUNS / "nolima/L4096/core/oracle_k1_preds.jsonl"),
        ("NoLiMa 4K full_kv", RUNS / "nolima/L4096/core/full_kv_preds.jsonl"),
    ]
    for title, pf in samples:
        if not pf.is_file():
            continue
        print(f"--- {title} ---")
        for line in pf.read_text(encoding="utf-8").splitlines()[:3]:
            r = json.loads(line)
            print(f"  gold={r.get('gold_answer', r.get('gold_answers'))!r} | pred={r['text'][:70]!r} | j_rt={r.get('j_rt')}")


def main():
    check_completeness()
    for bench in ("r6_evicted", "r6_retained"):
        for L in (4096, 16384):
            print_suite_a(bench, L)
    for L in (8192, 16384):
        print_suite_b(L)
    for L in (4096, 16384):
        print_suite_c(L)
    print("\n=== R6-v4 Saved Checkpoints (r6_qwen_adapter eval, test split) ===")
    for p in sorted((RUNS / "ckpts").rglob("result.json")):
        d = json.loads(p.read_text())
        r4, r16 = d["eval_results"]["4096"], d["eval_results"]["16384"]
        print(f"  {p.parent.name:16s} 4K={r4['paired_route_acc']*100:6.2f}% (j={r4['joint_route_peak']:3.0f}) | 16K={r16['paired_route_acc']*100:6.2f}% (j={r16['joint_route_peak']:3.0f}) | sw16={r16['paired_switch_rate']*100:5.1f}%")
    print_raw_samples()


if __name__ == "__main__":
    main()
