#!/usr/bin/env python3
"""Aggregate Wave 3 5-seed confirmation (404-408) + Track 7C/7D router upgrade results."""
from __future__ import annotations

import json
import math
import pathlib
import random
import statistics
from collections import defaultdict
from typing import Any, Iterable

ROOT = pathlib.Path(__file__).resolve().parent
DEV_DIR = ROOT / "results_full"
CONFIRM_DIR = ROOT / "results_confirm"
OUT_MD = ROOT / "10_wave3_confirmation_and_router_scoreboard.md"
OUT_JSON = ROOT / "10_wave3_confirm_summary.json"


def _is_bad(v: Any) -> bool:
    return isinstance(v, float) and (math.isnan(v) or math.isinf(v))


def scan_nonfinite(obj: Any, path: str = "$") -> list[str]:
    bad: list[str] = []
    if _is_bad(obj):
        bad.append(f"{path}={obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(scan_nonfinite(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(scan_nonfinite(v, f"{path}[{i}]"))
    return bad


def load_json(base: pathlib.Path, name: str) -> dict[str, Any] | None:
    p = base / name / "result.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def mean(vals: Iterable[float | int | None]) -> float | None:
    xs = [float(v) for v in vals if v is not None and not _is_bad(float(v))]
    return statistics.fmean(xs) if xs else None


def median(vals: Iterable[float | int | None]) -> float | None:
    xs = [float(v) for v in vals if v is not None and not _is_bad(float(v))]
    return statistics.median(xs) if xs else None


def mean_std(vals: Iterable[float | int | None]) -> tuple[float | None, float | None]:
    xs = [float(v) for v in vals if v is not None and not _is_bad(float(v))]
    if not xs:
        return None, None
    return (xs[0], 0.0) if len(xs) == 1 else (statistics.fmean(xs), statistics.stdev(xs))


def paired_ci_and_t(diffs: list[float], reps: int = 2000, seed: int = 2026) -> dict[str, Any]:
    n = len(diffs)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "t": None, "ci95": [None, None], "pos": 0}
    m, sd = mean_std(diffs)
    assert m is not None and sd is not None
    t_stat = (m / (sd / math.sqrt(n))) if (n > 1 and sd > 0) else None
    rng = random.Random(seed)
    boots = sorted(statistics.fmean(rng.choice(diffs) for _ in range(n)) for _ in range(reps))
    lo = boots[int(0.025 * (reps - 1))]
    hi = boots[int(0.975 * (reps - 1))]
    return {
        "n": n,
        "mean": m,
        "sd": sd,
        "t": t_stat,
        "ci95": [lo, hi],
        "pos": sum(d > 0 for d in diffs),
        "neg": sum(d < 0 for d in diffs),
    }


def fmt_pct(v: float | None, d: int = 2) -> str:
    return "—" if v is None else f"{100.0 * v:.{d}f}%"


def fmt_ms(v: float | None, d: int = 1) -> str:
    return "—" if v is None else f"{v:.{d}f}"


def fmt_num(v: float | None, d: int = 4) -> str:
    return "—" if v is None else f"{v:.{d}f}"


def section_7c_router(md: list[str], summary: dict[str, Any]) -> None:
    md.append("## 1. Track 7C — Router Upgrade (`R1_lexical` vs `R1_idf_lexical` vs `R1_hybrid_idf`)")
    md.append("")
    specs = [
        ("LongMemEval-KU 16K (`n=78`)", "t7_32_router_1p5b_ku", "t7_32_router_1p5b_ku_idf", True),
        ("NoLiMa 16K (`n=100`)", "t7_32_router_1p5b_nolima", "t7_32_router_1p5b_nolima_idf", False),
    ]
    out_s: dict[str, Any] = {}
    for label, old_name, new_name, is_ku in specs:
        old_d = load_json(DEV_DIR, old_name)
        new_d = load_json(CONFIRM_DIR, new_name)
        md.append(f"### {label}")
        md.append("")
        rows_old = [r for r in (old_d or {}).get("rows", []) if not r.get("error")]
        rows_new = [r for r in (new_d or {}).get("rows", []) if not r.get("error")]
        combined: list[tuple[str, list[dict[str, Any]]]] = []
        for b in ["legacy_quest_hiertree", "R0_quest_hiertree", "legacy_snapkv", "R0_snapkv", "R1_semantic", "R1_lexical"]:
            rs = [r for r in rows_old if r.get("branch") == b]
            if rs:
                combined.append((f"{b} (W3)", rs))
        for b in ["R1_lexical", "R1_idf_lexical", "R1_hybrid_idf"]:
            rs = [r for r in rows_new if r.get("branch") == b]
            if rs:
                combined.append((f"{b} (Upg)", rs))
        if is_ku:
            md.append("| Branch | n | ans_substr | ans_substr_num | All Evid Rec | Latest Rec | Stale-only | Route ms | Replay ms | Ingest ms | Charged ms | Index KiB |")
            md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        else:
            md.append("| Branch | n | contains_ci | em_ci | Gold Needle Rec | Route ms | Replay ms | Ingest ms | Charged ms | Index KiB |")
            md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        entry: dict[str, Any] = {}
        for lbl, rs in combined:
            rt = median(r.get("timings_ms", {}).get("route_ms") for r in rs)
            rp = median(r.get("timings_ms", {}).get("replay_ms") for r in rs)
            ing = median(r.get("ingest_ms") for r in rs)
            chg = median(r.get("timings_ms", {}).get("charged_ms") for r in rs)
            idx_kb = mean((r.get("byte_counts", {}).get("index_bytes") or 0) / 1024.0 for r in rs)
            if is_ku:
                a1 = mean(float(bool(r.get("ans_substr"))) for r in rs)
                a2 = mean(float(bool(r.get("ans_substr_num"))) for r in rs)
                aer = mean(r.get("all_evidence_recall") for r in rs)
                lr = mean(float(bool(r.get("latest_evidence_recall"))) for r in rs)
                so = mean(float(bool(r.get("stale_only_hit"))) for r in rs)
                entry[lbl] = {"n": len(rs), "ans_substr": a1, "ans_substr_num": a2, "all_evid_rec": aer, "route_ms": rt, "ingest_ms": ing, "index_kib": idx_kb}
                md.append(f"| `{lbl}` | {len(rs)} | {fmt_pct(a1)} | {fmt_pct(a2)} | {fmt_pct(aer)} | {fmt_pct(lr)} | {fmt_pct(so)} | {fmt_ms(rt)} | {fmt_ms(rp)} | {fmt_ms(ing)} | {fmt_ms(chg)} | {fmt_num(idx_kb, 1)} |")
            else:
                ci = mean(float(bool(r.get("contains_ci"))) for r in rs)
                em = mean(float(bool(r.get("em_ci"))) for r in rs)
                gn = mean(r.get("gold_needle_page_recall") for r in rs)
                entry[lbl] = {"n": len(rs), "contains_ci": ci, "em_ci": em, "gold_needle_rec": gn, "route_ms": rt, "ingest_ms": ing, "index_kib": idx_kb}
                md.append(f"| `{lbl}` | {len(rs)} | {fmt_pct(ci)} | {fmt_pct(em)} | {fmt_pct(gn)} | {fmt_ms(rt)} | {fmt_ms(rp)} | {fmt_ms(ing)} | {fmt_ms(chg)} | {fmt_num(idx_kb, 1)} |")
        out_s[label] = entry
        md.append("")
    summary["track_7c_router_upgrade"] = out_s


def section_7d_router(md: list[str], summary: dict[str, Any]) -> None:
    md.append("## 2. Track 7D — Router-Plugged End-to-End Serving (`16K–262K`)")
    md.append("")
    groups = [
        ("Qwen2.5-1.5B R6-Retained (`16K–262K`, `n=32/arm/len`)", "exact_4digit", [
            ("semantic (W3)", DEV_DIR, "t7_34_serving_1p5b_r6_retained"),
            ("lexical", CONFIRM_DIR, "t7_34_serving_1p5b_r6_retained_lex"),
            ("idf_lexical", CONFIRM_DIR, "t7_34_serving_1p5b_r6_retained_idf"),
            ("hybrid_idf", CONFIRM_DIR, "t7_34_serving_1p5b_r6_retained_hyb"),
        ]),
        ("Qwen2.5-3B R6-Retained (`16K–64K`, `n=32/arm/len`)", "exact_4digit", [
            ("semantic (W3)", DEV_DIR, "t7_34_serving_3b_r6_retained"),
            ("idf_lexical", CONFIRM_DIR, "t7_34_serving_3b_r6_retained_idf"),
        ]),
        ("Qwen2.5-1.5B LongMemEval-KU Answer-Blind (`16K–64K`, `n=78/arm/len`)", "ans_substr", [
            ("semantic (W3)", DEV_DIR, "t7_34_serving_1p5b_ku_blind"),
            ("lexical", CONFIRM_DIR, "t7_34_serving_1p5b_ku_blind_lex"),
            ("idf_lexical", CONFIRM_DIR, "t7_34_serving_1p5b_ku_blind_idf"),
        ]),
    ]
    out_s: dict[str, Any] = {}
    for title, acc_key, sources in groups:
        md.append(f"### {title}")
        md.append("")
        md.append("| Length | Router | Branch | ok/tot | Acc | Touch/Full/AnsTok Rec | Ingest ms | Route ms | Warm TTFT | Cold TTFT | 32tok p50 | VRAM MiB | Scout KiB |")
        md.append("|---:|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        loaded = [(rname, load_json(base, fname)) for rname, base, fname in sources]
        lengths = sorted({r["length"] for _, d in loaded if d for r in d.get("rows", []) if r.get("length")})
        rows_out = []
        for L in lengths:
            for rname, d in loaded:
                if not d:
                    continue
                for b in ["raw_archive", "warm_hybrid", "retrieved_text_contiguous_prefill"]:
                    rs = [r for r in d.get("rows", []) if r.get("length") == L and r.get("branch") == b]
                    if not rs:
                        continue
                    ok = [r for r in rs if r.get("status") == "ok" and not r.get("error")]
                    if not ok:
                        continue
                    acc = mean(float(bool(r.get(acc_key))) for r in ok)
                    if acc_key == "ans_substr":
                        acc_n = mean(float(bool(r.get("ans_substr_num"))) for r in ok)
                        acc_s = f"{fmt_pct(acc, 1)}/{fmt_pct(acc_n, 1)}"
                    else:
                        acc_s = fmt_pct(acc)
                    trec = mean(r.get("touched_page_recall") for r in ok)
                    frec = mean(r.get("full_page_recall") for r in ok)
                    arec = mean(r.get("answer_token_recall") for r in ok)
                    ing = median(r.get("p50", {}).get("ingest_ms") for r in ok)
                    rt = median(r.get("timings_ms", {}).get("route_ms") for r in ok)
                    wt = median(r.get("p50", {}).get("warm_ttft_ms") for r in ok)
                    ct = median(r.get("p50", {}).get("cold_ttft_ms") for r in ok)
                    t32 = median(r.get("p50", {}).get("total_32tok_ms") for r in ok)
                    vram = max((r.get("peak_vram_mb") or 0.0) for r in ok)
                    scout_kb = mean((r.get("byte_counts", {}).get("scout_bytes") or 0) / 1024.0 for r in ok)
                    md.append(
                        f"| {L} | `{rname}` | `{b}` | {len(ok)}/{len(rs)} | {acc_s} | "
                        f"{fmt_pct(trec,0)}/{fmt_pct(frec,0)}/{fmt_pct(arec,0)} | "
                        f"{fmt_ms(ing)} | {fmt_ms(rt)} | {fmt_ms(wt)} | {fmt_ms(ct)} | {fmt_ms(t32)} | {fmt_ms(vram,0)} | {fmt_ms(scout_kb,1)} |"
                    )
                    rows_out.append({"length": L, "router": rname, "branch": b, "ok": len(ok), "tot": len(rs), "acc": acc, "full_rec": frec, "ingest_ms": ing, "route_ms": rt, "vram_mb": vram, "scout_kib": scout_kb})
        out_s[title] = rows_out
        md.append("")
    summary["track_7d_router_serving"] = out_s


def section_8b_confirm(md: list[str], summary: dict[str, Any]) -> None:
    md.append("## 3. Track 8B — Joint-Address Residual Bloom Confirmation (R5, FP32)")
    md.append("")
    arms = ["original_soft128", "U", "H256", "J", "Exact1024"]
    dev_seeds = [401, 402, 403]
    conf_seeds = [404, 405, 406, 407, 408]
    all_seeds = dev_seeds + conf_seeds
    data: dict[tuple[str, int], dict[str, Any]] = {}
    for a in arms:
        for s in dev_seeds:
            d = load_json(DEV_DIR, f"t8b_r5_{a}_s{s}")
            if d:
                data[(a, s)] = d
        for s in conf_seeds:
            d = load_json(CONFIRM_DIR, f"t8b_r5_{a}_s{s}")
            if d:
                data[(a, s)] = d
    out_s: dict[str, Any] = {}
    for cohort_label, seeds in [("Confirmation-Only (`404–408`, n=5)", conf_seeds), ("Pooled (`401–408`, n=8)", all_seeds)]:
        md.append(f"### {cohort_label}")
        md.append("")
        c_entry: dict[str, Any] = {}
        for L in ["4096", "16384"]:
            md.append(f"**Eval Length = `{L}`**")
            md.append("")
            md.append("| Arm | n | HV15 (mean±sd) | Median | Collapses (<0.05) | HV7 | dH15 | floor | Persist KiB | Read MiB |")
            md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            l_entry: dict[str, Any] = {}
            for a in arms:
                rs = [data[(a, s)]["eval_results"][L]["r5"] for s in seeds if (a, s) in data and L in data[(a, s)].get("eval_results", {})]
                if not rs:
                    continue
                hv = [r["HV15"] for r in rs]
                m, sd = mean_std(hv)
                med = median(hv)
                col = sum(x < 0.05 for x in hv)
                pers = mean((r.get("byte_counts", {}).get("persistent") or 0) / 1024.0 for r in rs)
                rd = mean((r.get("byte_counts", {}).get("read") or 0) / (1024.0**2) for r in rs)
                md.append(
                    f"| `{a}` | {len(rs)} | {fmt_num(m)}±{fmt_num(sd)} | {fmt_num(med)} | {col}/{len(rs)} | "
                    f"{fmt_num(mean(r['HV7'] for r in rs))} | {fmt_num(mean(r['dH15'] for r in rs))} | "
                    f"{fmt_num(mean(r['floor'] for r in rs))} | {fmt_ms(pers, 0)} | {fmt_ms(rd, 1)} |"
                )
                l_entry[a] = {"n": len(rs), "hv15_mean": m, "hv15_sd": sd, "hv15_median": med, "collapses": col}
            md.append("")
            md.append("Paired `HV15` contrasts (`b - a`, bootstrap 95% CI, 2000 reps):")
            md.append("")
            md.append("| Contrast | n | mean Δ | sd | t-stat | 95% CI | W/L |")
            md.append("|---|---:|---:|---:|---:|---|---:|")
            contrasts: dict[str, Any] = {}
            for a, b in [("H256", "J"), ("U", "J"), ("original_soft128", "J"), ("J", "Exact1024"), ("H256", "Exact1024")]:
                diffs = [
                    data[(b, s)]["eval_results"][L]["r5"]["HV15"] - data[(a, s)]["eval_results"][L]["r5"]["HV15"]
                    for s in seeds if (a, s) in data and (b, s) in data
                ]
                st = paired_ci_and_t(diffs)
                contrasts[f"{b}-{a}"] = st
                ts = "—" if st["t"] is None else f"{st['t']:+.2f}"
                ci = f"[{st['ci95'][0]:+.4f}, {st['ci95'][1]:+.4f}]" if st["n"] else "—"
                md.append(f"| `{b} - {a}` | {st['n']} | {st['mean']:+.4f} | {st['sd']:.4f} | {ts} | {ci} | {st['pos']}/{st['neg']} |")
            l_entry["contrasts"] = contrasts
            c_entry[L] = l_entry
            md.append("")
        out_s[cohort_label] = c_entry

    md.append("### Full 8-Seed Breakdown (`401–408`, Eval Length = `16384`, `HV15`)")
    md.append("")
    md.append("| Arm | " + " | ".join(f"s{s}" for s in all_seeds) + " |")
    md.append("|---|" + "---:|" * len(all_seeds))
    for a in arms:
        vals = []
        for s in all_seeds:
            if (a, s) in data:
                v = data[(a, s)]["eval_results"]["16384"]["r5"]["HV15"]
                vals.append(f"**{v:.4f}**" if v < 0.05 else f"{v:.4f}")
            else:
                vals.append("—")
        md.append(f"| `{a}` | " + " | ".join(vals) + " |")
    md.append("")
    summary["track_8b_confirm"] = out_s


def section_8a_confirm(md: list[str], summary: dict[str, Any]) -> None:
    md.append("## 4. Track 8A — Shadow Portal Confirmation (R4)")
    md.append("")
    arms = ["mixed_V", "mixed_S", "mixed_H", "mixed_B", "mixed_SB"]
    dev_seeds = [401, 402, 403]
    conf_seeds = [404, 405, 406, 407, 408]
    all_seeds = dev_seeds + conf_seeds
    data: dict[tuple[str, int], dict[str, Any]] = {}
    for a in arms:
        for s in dev_seeds:
            d = load_json(DEV_DIR, f"t8a_r4_{a}_s{s}")
            if d:
                data[(a, s)] = d
        for s in conf_seeds:
            d = load_json(CONFIRM_DIR, f"t8a_r4_{a}_s{s}")
            if d:
                data[(a, s)] = d
    out_s: dict[str, Any] = {}
    for cohort_label, seeds in [("Confirmation-Only (`404–408`, n=5)", conf_seeds), ("Pooled (`401–408`, n=8)", all_seeds)]:
        md.append(f"### {cohort_label}")
        md.append("")
        c_entry: dict[str, Any] = {}
        for L in ["4096", "16384"]:
            md.append(f"**Eval Length = `{L}`**")
            md.append("")
            md.append("| Arm | n | Acc (mean±sd) | Priv Acc | Pub Acc | Slot Acc | MaxChartMass | HardHops | HardShadow |")
            md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            l_entry: dict[str, Any] = {}
            for a in arms:
                rs = [data[(a, s)]["eval_results"][L]["r4"] for s in seeds if (a, s) in data and L in data[(a, s)].get("eval_results", {})]
                if not rs:
                    continue
                accs = [r["accuracy"] for r in rs]
                m, sd = mean_std(accs)
                hh = sum(r["hard_hops"] for r in rs)
                hs = sum(r["hard_shadow_hops"] for r in rs)
                md.append(
                    f"| `{a}` | {len(rs)} | {100*m:.2f}±{100*sd:.2f}% | "
                    f"{fmt_pct(mean(r['private_accuracy'] for r in rs))} | "
                    f"{fmt_pct(mean(r['public_accuracy'] for r in rs))} | "
                    f"{fmt_pct(mean(r['slot_accuracy'] for r in rs))} | "
                    f"{fmt_num(mean(r['max_chart_mass'] for r in rs), 3)} | {hh} | {hs} |"
                )
                l_entry[a] = {"n": len(rs), "acc_mean": m, "acc_sd": sd, "hard_hops": hh, "hard_shadow_hops": hs}
            md.append("")
            md.append("Paired `accuracy` contrasts (`b - a`, pp, bootstrap 95% CI, 2000 reps):")
            md.append("")
            md.append("| Contrast | n | mean Δ (pp) | sd (pp) | t-stat | 95% CI (pp) | W/L |")
            md.append("|---|---:|---:|---:|---:|---|---:|")
            contrasts: dict[str, Any] = {}
            for a, b in [("mixed_V", "mixed_S"), ("mixed_B", "mixed_SB"), ("mixed_V", "mixed_H"), ("mixed_S", "mixed_H")]:
                diffs = [
                    data[(b, s)]["eval_results"][L]["r4"]["accuracy"] - data[(a, s)]["eval_results"][L]["r4"]["accuracy"]
                    for s in seeds if (a, s) in data and (b, s) in data
                ]
                st = paired_ci_and_t(diffs)
                contrasts[f"{b}-{a}"] = st
                ts = "—" if st["t"] is None else f"{st['t']:+.2f}"
                ci = f"[{100*st['ci95'][0]:+.2f}, {100*st['ci95'][1]:+.2f}]" if st["n"] else "—"
                md.append(f"| `{b} - {a}` | {st['n']} | {100*st['mean']:+.2f} | {100*st['sd']:.2f} | {ts} | {ci} | {st['pos']}/{st['neg']} |")
            l_entry["contrasts"] = contrasts
            c_entry[L] = l_entry
            md.append("")
        out_s[cohort_label] = c_entry

    md.append("### Full 8-Seed Breakdown (`401–408`, Eval Length = `16384`, Accuracy)")
    md.append("")
    md.append("| Arm | " + " | ".join(f"s{s}" for s in all_seeds) + " |")
    md.append("|---|" + "---:|" * len(all_seeds))
    for a in arms:
        vals = [fmt_pct(data[(a, s)]["eval_results"]["16384"]["r4"]["accuracy"]) if (a, s) in data else "—" for s in all_seeds]
        md.append(f"| `{a}` | " + " | ".join(vals) + " |")
    md.append("")
    summary["track_8a_confirm"] = out_s


def main() -> None:
    files = sorted(CONFIRM_DIR.glob("*/result.json"))
    bad: list[str] = []
    statuses: dict[str, int] = defaultdict(int)
    for p in files:
        obj = json.loads(p.read_text(encoding="utf-8"))
        statuses[str(obj.get("status", "ok_implicit"))] += 1
        bad.extend(scan_nonfinite(obj, p.parent.name))
    md = [
        "# Wave 3 Confirmation (`404–408`) & Router Upgrade Scoreboard (`58/58`)",
        "",
        f"- **Confirmation/router files scanned**: `{len(files)}` under `workflow/03_meis_v4/w3/results_confirm/`",
        f"- **Statuses**: `{dict(statuses)}`",
        f"- **NaN / Inf scan**: `{len(bad)}` issues" + (f" (`{bad[:5]}`)" if bad else " (CLEAN)"),
        "",
    ]
    summary: dict[str, Any] = {"n_files": len(files), "statuses": dict(statuses), "nonfinite_count": len(bad)}
    section_7c_router(md, summary)
    section_7d_router(md, summary)
    section_8b_confirm(md, summary)
    section_8a_confirm(md, summary)
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_MD} ({len(md)} lines), nonfinite={len(bad)}, statuses={dict(statuses)}")


if __name__ == "__main__":
    main()
