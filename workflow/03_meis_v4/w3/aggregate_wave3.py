#!/usr/bin/env python3
"""Aggregate all Wave 3 discovery results (76/76 jobs) into 09_wave3_scoreboard.md."""
from __future__ import annotations

import json
import math
import pathlib
import statistics
from collections import defaultdict
from typing import Any, Callable, Iterable

ROOT = pathlib.Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results_full"
OUT_MD = ROOT / "09_wave3_scoreboard.md"
OUT_JSON = ROOT / "09_wave3_summary.json"


def _is_bad_num(v: Any) -> bool:
    return isinstance(v, float) and (math.isnan(v) or math.isinf(v))


def scan_nonfinite(obj: Any, path: str = "$") -> list[str]:
    bad: list[str] = []
    if _is_bad_num(obj):
        bad.append(f"{path}={obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(scan_nonfinite(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(scan_nonfinite(v, f"{path}[{i}]"))
    return bad


def load_json(name: str) -> dict[str, Any] | None:
    p = RESULTS_DIR / name / "result.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def mean(vals: Iterable[float | int | None]) -> float | None:
    xs = [float(v) for v in vals if v is not None and not _is_bad_num(float(v))]
    return statistics.fmean(xs) if xs else None


def median(vals: Iterable[float | int | None]) -> float | None:
    xs = [float(v) for v in vals if v is not None and not _is_bad_num(float(v))]
    return statistics.median(xs) if xs else None


def mean_std(vals: Iterable[float | int | None]) -> tuple[float | None, float | None]:
    xs = [float(v) for v in vals if v is not None and not _is_bad_num(float(v))]
    if not xs:
        return None, None
    if len(xs) == 1:
        return xs[0], 0.0
    return statistics.fmean(xs), statistics.stdev(xs)


def fmt_pct(v: float | None, digits: int = 2) -> str:
    return "—" if v is None else f"{100.0 * v:.{digits}f}%"


def fmt_pp(v: float | None, digits: int = 2) -> str:
    return "—" if v is None else f"{100.0 * v:+.{digits}f}pp"


def fmt_ms(v: float | None, digits: int = 1) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def fmt_num(v: float | None, digits: int = 4) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def fmt_ms_sd(m: float | None, s: float | None, digits: int = 4) -> str:
    if m is None:
        return "—"
    return f"{m:.{digits}f}±{(s or 0.0):.{digits}f}"


def fmt_pct_sd(m: float | None, s: float | None, digits: int = 2) -> str:
    if m is None:
        return "—"
    return f"{100.0 * m:.{digits}f}±{100.0 * (s or 0.0):.{digits}f}%"


def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    cdf = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * cdf)


def paired_stats(
    rows: list[dict[str, Any]],
    key_fn: Callable[[dict[str, Any]], Any],
    metric_fn: Callable[[dict[str, Any]], bool | None],
    a: str,
    b: str,
    branch_field: str = "branch",
) -> dict[str, Any]:
    by_b: dict[str, dict[Any, bool]] = {a: {}, b: {}}
    for r in rows:
        br = r.get(branch_field)
        if br not in by_b or r.get("error"):
            continue
        m = metric_fn(r)
        if m is None:
            continue
        by_b[br][key_fn(r)] = bool(m)
    common = sorted(set(by_b[a]) & set(by_b[b]), key=str)
    if not common:
        return {"n": 0, "diff": None, "wins": 0, "losses": 0, "p": None}
    wins = sum(1 for k in common if by_b[b][k] and not by_b[a][k])
    losses = sum(1 for k in common if by_b[a][k] and not by_b[b][k])
    return {
        "n": len(common),
        "a": sum(by_b[a][k] for k in common) / len(common),
        "b": sum(by_b[b][k] for k in common) / len(common),
        "diff": (wins - losses) / len(common),
        "wins": wins,
        "losses": losses,
        "p": mcnemar_exact_p(wins, losses),
    }


def both_world_map(rows: list[dict[str, Any]], branch: str) -> dict[Any, bool]:
    per_pair: dict[Any, list[bool]] = defaultdict(list)
    for r in rows:
        if r.get("branch") != branch or r.get("control") or r.get("error"):
            continue
        per_pair[r.get("pair_id")].append(bool(r.get("exact_4digit")))
    return {pid: (len(vs) == 2 and all(vs)) for pid, vs in per_pair.items()}


def paired_both_world(rows: list[dict[str, Any]], a: str, b: str) -> dict[str, Any]:
    ma = both_world_map(rows, a)
    mb = both_world_map(rows, b)
    common = sorted(set(ma) & set(mb))
    if not common:
        return {"n": 0, "diff": None, "wins": 0, "losses": 0, "p": None}
    wins = sum(1 for k in common if mb[k] and not ma[k])
    losses = sum(1 for k in common if ma[k] and not mb[k])
    return {
        "n": len(common),
        "a": sum(ma[k] for k in common) / len(common),
        "b": sum(mb[k] for k in common) / len(common),
        "diff": (wins - losses) / len(common),
        "wins": wins,
        "losses": losses,
        "p": mcnemar_exact_p(wins, losses),
    }


def section_7a(md: list[str], summary: dict[str, Any]) -> None:
    md.append("## 1. Track 7A — Crossed Write/Read Geometry, Tail Swap & Diag256")
    md.append("")
    # R6 evicted 1.5B & 3B
    for label, name in [
        ("R6-Evicted 16K — Qwen2.5-1.5B", "t7_31_crossed_1p5b_r6_evicted"),
        ("R6-Evicted 16K — Qwen2.5-3B", "t7_31_crossed_3b_r6_evicted"),
    ]:
        d = load_json(name)
        if not d:
            md.append(f"### {label} (`MISSING`)")
            continue
        rows = d["rows"]
        main_rows = [r for r in rows if not r.get("control")]
        ctrl_rows = [r for r in rows if r.get("control")]
        order = ["A", "B_static", "C", "D", "X", "Y", "G64_G64", "P_G64",
                 "swap_orig_orig", "swap_orig_rebuilt", "swap_rebuilt_orig", "swap_rebuilt_rebuilt"]
        present = [b for b in order if any(r.get("branch") == b for r in main_rows)]
        md.append(f"### {label} (`status={d.get('status')}`, `seq_ms={fmt_ms(d.get('sequential_ms'))}`)")
        md.append("")
        md.append("| Branch | n | Item Acc | Both-World | Ctrl Acc | Replay ms | Route ms | Charged ms | Reader ms |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        s_entry: dict[str, Any] = {}
        for b in present:
            rs = [r for r in main_rows if r.get("branch") == b and not r.get("error")]
            cs = [r for r in ctrl_rows if r.get("branch") == b and not r.get("error")]
            bw = both_world_map(rows, b)
            bw_rate = sum(bw.values()) / len(bw) if bw else None
            acc = mean(float(bool(r.get("exact_4digit"))) for r in rs)
            c_acc = mean(float(bool(r.get("exact_4digit"))) for r in cs) if cs else None
            t_rep = median(r.get("timings_ms", {}).get("replay_ms") for r in rs)
            t_rt = median(r.get("timings_ms", {}).get("route_ms") for r in rs)
            t_chg = median(r.get("timings_ms", {}).get("charged_ms") for r in rs)
            t_rdr = median(r.get("timings_ms", {}).get("reader_ms") for r in rs)
            s_entry[b] = {"n": len(rs), "acc": acc, "both_world": bw_rate, "ctrl_acc": c_acc,
                          "replay_ms": t_rep, "route_ms": t_rt, "charged_ms": t_chg}
            md.append(f"| `{b}` | {len(rs)} | {fmt_pct(acc)} | {fmt_pct(bw_rate)} ({sum(bw.values())}/{len(bw)}) | {fmt_pct(c_acc)} | {fmt_ms(t_rep)} | {fmt_ms(t_rt)} | {fmt_ms(t_chg)} | {fmt_ms(t_rdr)} |")
        md.append("")
        # Contrasts
        contrasts = [("C", "X"), ("Y", "D"), ("C", "Y"), ("X", "D"), ("A", "C"), ("A", "D"), ("A", "B_static"),
                     ("swap_orig_orig", "swap_orig_rebuilt"), ("swap_orig_orig", "swap_rebuilt_orig"),
                     ("swap_orig_orig", "swap_rebuilt_rebuilt")]
        md.append("Paired item contrasts (`b - a`, McNemar exact two-sided):")
        md.append("")
        md.append("| Contrast | n | a | b | Δ (b-a) | W/L | p | BW Δ |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        key_fn = lambda r: (r.get("pair_id"), r.get("world"))
        met_fn = lambda r: bool(r.get("exact_4digit"))
        for a, b in contrasts:
            st = paired_stats(main_rows, key_fn, met_fn, a, b)
            if st["n"] == 0:
                continue
            bw_st = paired_both_world(rows, a, b)
            md.append(f"| `{b} - {a}` | {st['n']} | {fmt_pct(st['a'])} | {fmt_pct(st['b'])} | {fmt_pp(st['diff'])} | {st['wins']}/{st['losses']} | {st['p']:.3g} | {fmt_pp(bw_st['diff'])} |")
        md.append("")
        # Tail-swap 2x2 interaction
        oo = s_entry.get("swap_orig_orig", {}).get("acc")
        or_ = s_entry.get("swap_orig_rebuilt", {}).get("acc")
        ro = s_entry.get("swap_rebuilt_orig", {}).get("acc")
        rr = s_entry.get("swap_rebuilt_rebuilt", {}).get("acc")
        if None not in (oo, or_, ro, rr):
            md.append(f"- **Remote vs Tail KV Swap (item acc)**: remote effect `(rebuilt_orig - orig_orig) = {fmt_pp(ro - oo)}`, tail effect `(orig_rebuilt - orig_orig) = {fmt_pp(or_ - oo)}`, interaction `{(rr - ro) - (or_ - oo):+.4f}` ({fmt_pp((rr - ro) - (or_ - oo))}).")
            md.append("")
        summary[name] = s_entry

    # LongMemEval-KU & NoLiMa
    for label, name, metrics in [
        ("LongMemEval-KU 16K — Qwen2.5-1.5B (`n=78`)", "t7_31_crossed_1p5b_ku",
         [("ans_substr", "ans_substr"), ("ans_substr_num", "ans_substr_num"), ("token_f1", "token_f1"), ("token_recall", "token_recall")]),
        ("NoLiMa 16K — Qwen2.5-1.5B (`n=100`)", "t7_31_crossed_1p5b_nolima",
         [("contains_ci", "contains_ci"), ("contains_cs", "contains_cs"), ("em_ci", "em_ci")]),
    ]:
        d = load_json(name)
        if not d:
            continue
        rows = d["rows"]
        sels = sorted({r.get("selector") for r in rows if r.get("selector")})
        order = ["A", "B_static", "C", "D", "X", "Y", "G64_G64", "P_G64"]
        md.append(f"### {label} (`status={d.get('status')}`)")
        md.append("")
        for sel in sels:
            srows = [r for r in rows if r.get("selector") == sel and not r.get("error")]
            md.append(f"**Selector: `{sel}`**")
            md.append("")
            hdr = "| Branch | n | " + " | ".join(m[0] for m in metrics) + " | Replay ms | Charged ms |"
            sep = "|---|---:|" + "---:|" * (len(metrics) + 2)
            md.append(hdr)
            md.append(sep)
            bvals: dict[str, float | None] = {}
            for b in order:
                rs = [r for r in srows if r.get("branch") == b]
                if not rs:
                    continue
                vals = []
                for _, mk in metrics:
                    v = mean(float(r[mk]) for r in rs if r.get(mk) is not None)
                    vals.append(fmt_pct(v) if mk in ("ans_substr", "ans_substr_num", "contains_ci", "contains_cs", "em_ci") else fmt_num(v, 3))
                    if mk in ("ans_substr", "contains_ci"):
                        bvals[b] = v
                t_rep = median(r.get("timings_ms", {}).get("replay_ms") for r in rs)
                t_chg = median(r.get("timings_ms", {}).get("charged_ms") for r in rs)
                md.append(f"| `{b}` | {len(rs)} | " + " | ".join(vals) + f" | {fmt_ms(t_rep)} | {fmt_ms(t_chg)} |")
            # Interaction & X-C / D-Y / Y-C / D-X
            p_metric = metrics[0][1]
            kf = lambda r: r.get("question_id") or r.get("cohort_id")
            mf = lambda r: bool(r.get(p_metric))
            bits = []
            for a, b in [("C", "X"), ("Y", "D"), ("C", "Y"), ("X", "D")]:
                st = paired_stats(srows, kf, mf, a, b)
                if st["n"]:
                    bits.append(f"`{b}-{a}={fmt_pp(st['diff'])}` (n={st['n']}, {st['wins']}/{st['losses']}, p={st['p']:.3g})")
            if all(k in bvals and bvals[k] is not None for k in ("A", "B_static", "C", "D")):
                inter = (bvals["D"] - bvals["C"]) - (bvals["B_static"] - bvals["A"])
                bits.append(f"`I=(D-C)-(B-A)={fmt_pp(inter)}`")
            if bits:
                md.append("")
                md.append("Contrasts: " + " · ".join(bits))
            md.append("")

    # Diag256
    d = load_json("t7_31_diag256_1p5b")
    if d:
        rows = [r for r in d["rows"] if not r.get("error")]
        md.append(f"### Diag256 4-Cell (`status={d.get('status')}`, rows={len(rows)})")
        md.append("")
        md.append("| Branch | Cell (`complete`, `similarity`) | n | Exact | Evid Attn Mass | TF Margin |")
        md.append("|---|---|---:|---:|---:|---:|")
        for b in ["C", "D", "compress_tail", "permute_internal"]:
            for comp in [False, True]:
                for sim in sorted({r.get("similarity") for r in rows if r.get("branch") == b and r.get("complete") == comp}):
                    rs = [r for r in rows if r.get("branch") == b and r.get("complete") == comp and r.get("similarity") == sim]
                    if not rs:
                        continue
                    md.append(
                        f"| `{b}` | ({comp}, {sim}) | {len(rs)} | {fmt_pct(mean(float(bool(r.get('exact'))) for r in rs))} | "
                        f"{fmt_num(mean(r.get('evidence_attention_mass') for r in rs), 4)} | "
                        f"{fmt_num(mean(r.get('teacher_forced_margin') for r in rs), 3)} |"
                    )
        md.append("")


def section_7b(md: list[str], summary: dict[str, Any]) -> None:
    md.append("## 2. Track 7B — Partial-Layer Suffix Replay")
    md.append("")
    for label, name in [
        ("R6-Evicted 16K — Qwen2.5-1.5B", "t7_32_replay_1p5b_r6_evicted"),
        ("R6-Evicted 16K — Qwen2.5-3B", "t7_32_replay_3b_r6_evicted"),
    ]:
        d = load_json(name)
        if not d:
            continue
        rows = [r for r in d["rows"] if not r.get("control") and not r.get("error")]
        branches = [b for b in ["A", "C", "suffix_14", "suffix_21", "suffix_18", "suffix_27"] if any(r.get("branch") == b for r in rows)]
        md.append(f"### {label} (`status={d.get('status')}`)")
        md.append("")
        md.append("| Branch | n | Item Acc | Both-World | Replay ms | Charged ms | Gather ms | Stored h_b (MiB) | Gathered h_b (MiB) |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for b in branches:
            rs = [r for r in rows if r.get("branch") == b]
            bw = both_world_map(d["rows"], b)
            bw_rate = sum(bw.values()) / len(bw) if bw else None
            acc = mean(float(bool(r.get("exact_4digit"))) for r in rs)
            stored_mb = mean((r.get("byte_counts", {}).get("stored_h_b_bytes") or 0) / (1024**2) for r in rs)
            gath_mb = mean((r.get("byte_counts", {}).get("gathered_h_b") or 0) / (1024**2) for r in rs)
            md.append(
                f"| `{b}` | {len(rs)} | {fmt_pct(acc)} | {fmt_pct(bw_rate)} | "
                f"{fmt_ms(median(r.get('timings_ms', {}).get('replay_ms') for r in rs))} | "
                f"{fmt_ms(median(r.get('timings_ms', {}).get('charged_ms') for r in rs))} | "
                f"{fmt_ms(median(r.get('timings_ms', {}).get('gather_ms') for r in rs), 2)} | "
                f"{fmt_num(stored_mb, 1)} | {fmt_num(gath_mb, 2)} |"
            )
        md.append("")

    d = load_json("t7_32_replay_1p5b_ku")
    if d:
        rows = [r for r in d["rows"] if not r.get("error")]
        sels = sorted({r.get("selector") for r in rows if r.get("selector")})
        md.append(f"### LongMemEval-KU 16K — Qwen2.5-1.5B (`status={d.get('status')}`)")
        md.append("")
        md.append("| Selector | Branch | n | ans_substr | ans_substr_num | token_f1 | Replay ms | Charged ms | Stored h_b (MiB) |")
        md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for sel in sels:
            for b in ["A", "C", "suffix_14", "suffix_21"]:
                rs = [r for r in rows if r.get("selector") == sel and r.get("branch") == b]
                if not rs:
                    continue
                stored_mb = mean((r.get("byte_counts", {}).get("stored_h_b_bytes") or 0) / (1024**2) for r in rs)
                md.append(
                    f"| `{sel}` | `{b}` | {len(rs)} | "
                    f"{fmt_pct(mean(float(bool(r.get('ans_substr'))) for r in rs))} | "
                    f"{fmt_pct(mean(float(bool(r.get('ans_substr_num'))) for r in rs))} | "
                    f"{fmt_num(mean(r.get('token_f1') for r in rs), 3)} | "
                    f"{fmt_ms(median(r.get('timings_ms', {}).get('replay_ms') for r in rs))} | "
                    f"{fmt_ms(median(r.get('timings_ms', {}).get('charged_ms') for r in rs))} | "
                    f"{fmt_num(stored_mb, 1)} |"
                )
        md.append("")


def section_7c(md: list[str], summary: dict[str, Any]) -> None:
    md.append("## 3. Track 7C — Router Redesign (`R0 / R1 / R2`)")
    md.append("")
    order = [
        "legacy_quest_hiertree", "R0_quest_hiertree",
        "legacy_snapkv", "R0_snapkv",
        "R1_lexical", "R1_semantic",
        "R2_fixed_8", "R2_fixed_16", "R2_fixed_32", "R2_adaptive", "R2_shuffled",
    ]
    for label, name, is_ku in [
        ("LongMemEval-KU 16K — Qwen2.5-1.5B (`n=78`)", "t7_32_router_1p5b_ku", True),
        ("NoLiMa 16K — Qwen2.5-1.5B (`n=100`)", "t7_32_router_1p5b_nolima", False),
    ]:
        d = load_json(name)
        if not d:
            continue
        rows = [r for r in d["rows"] if not r.get("error")]
        md.append(f"### {label} (`status={d.get('status')}`)")
        if d.get("audit"):
            md.append(f"Audit: `{json.dumps(d['audit'][0])}`")
        md.append("")
        if is_ku:
            md.append("| Branch | n | ans_substr | ans_substr_num | All Evid Rec | Latest Rec | Stale-only | Mean K | Route ms | Replay ms | Ingest ms | Charged ms | Index KiB | Parity |")
            md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        else:
            md.append("| Branch | n | contains_ci | contains_cs | em_ci | Gold Needle Rec | Mean K | Route ms | Replay ms | Ingest ms | Charged ms | Index KiB | Parity |")
            md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for b in order:
            rs = [r for r in rows if r.get("branch") == b]
            if not rs:
                continue
            k_mean = mean(r.get("budget") for r in rs)
            t_rt = median(r.get("timings_ms", {}).get("route_ms") for r in rs)
            t_rp = median(r.get("timings_ms", {}).get("replay_ms") for r in rs)
            t_ing = median(r.get("ingest_ms") for r in rs)
            t_chg = median(r.get("timings_ms", {}).get("charged_ms") for r in rs)
            idx_kb = mean((r.get("byte_counts", {}).get("index_bytes") or 0) / 1024.0 for r in rs)
            par_vals = [r.get("route_parity") for r in rs if r.get("route_parity") is not None]
            par = fmt_pct(mean(float(bool(v)) for v in par_vals)) if par_vals else "—"
            if is_ku:
                md.append(
                    f"| `{b}` | {len(rs)} | "
                    f"{fmt_pct(mean(float(bool(r.get('ans_substr'))) for r in rs))} | "
                    f"{fmt_pct(mean(float(bool(r.get('ans_substr_num'))) for r in rs))} | "
                    f"{fmt_pct(mean(r.get('all_evidence_recall') for r in rs))} | "
                    f"{fmt_pct(mean(float(bool(r.get('latest_evidence_recall'))) for r in rs))} | "
                    f"{fmt_pct(mean(float(bool(r.get('stale_only_hit'))) for r in rs))} | "
                    f"{fmt_num(k_mean, 1)} | {fmt_ms(t_rt)} | {fmt_ms(t_rp)} | {fmt_ms(t_ing)} | {fmt_ms(t_chg)} | {fmt_num(idx_kb, 1)} | {par} |"
                )
            else:
                md.append(
                    f"| `{b}` | {len(rs)} | "
                    f"{fmt_pct(mean(float(bool(r.get('contains_ci'))) for r in rs))} | "
                    f"{fmt_pct(mean(float(bool(r.get('contains_cs'))) for r in rs))} | "
                    f"{fmt_pct(mean(float(bool(r.get('em_ci'))) for r in rs))} | "
                    f"{fmt_pct(mean(r.get('gold_needle_page_recall') for r in rs))} | "
                    f"{fmt_num(k_mean, 1)} | {fmt_ms(t_rt)} | {fmt_ms(t_rp)} | {fmt_ms(t_ing)} | {fmt_ms(t_chg)} | {fmt_num(idx_kb, 1)} | {par} |"
                )
        md.append("")


def section_7d(md: list[str], summary: dict[str, Any]) -> None:
    md.append("## 4. Track 7D — Integrated Serving (`16K–256K`)")
    md.append("")
    specs = [
        ("Qwen2.5-1.5B R6-Retained (`16K–256K`)", "t7_34_serving_1p5b_r6_retained", "exact_4digit"),
        ("Qwen2.5-1.5B R6-Evicted Stateful Control (`16K–64K`)", "t7_34_serving_1p5b_r6_evicted_stateful", "exact_4digit"),
        ("Qwen2.5-1.5B LongMemEval-KU Answer-Blind (`16K–64K`)", "t7_34_serving_1p5b_ku_blind", "ans_substr"),
        ("Qwen2.5-3B R6-Retained (`16K–64K`)", "t7_34_serving_3b_r6_retained", "exact_4digit"),
    ]
    for label, name, acc_key in specs:
        d = load_json(name)
        if not d:
            md.append(f"### {label} (`MISSING`)")
            continue
        rows = d.get("rows", [])
        cfg = d.get("config") or {}
        cfg_note = (
            f"warmup={cfg.get('warmup')}, reps={cfg.get('repetitions')}, "
            f"eviction_chunk_size={cfg.get('eviction_chunk_size', 64)}"
        )
        md.append(f"### {label} (`status={d.get('status')}`, total rows={len(rows)}, `{cfg_note}`)")
        if d.get("audit"):
            md.append(f"Audit: `{json.dumps(d['audit'])}`")
        md.append("")
        md.append("| Length | Branch | ok/tot | Acc | Touch/Full/AnsTok Rec | Ingest ms | Route ms | Warm TTFT p50/p95 | Cold TTFT p50 | ITL ms | 8tok p50 | 32tok p50/p95 | Peak VRAM MiB | Packed KV MiB | H2D MiB |")
        md.append("|---:|---|---:|---:|---|---:|---:|---|---:|---:|---:|---|---:|---:|---:|")
        lengths = sorted({r.get("length") for r in rows if r.get("length") is not None})
        branches = sorted({r.get("branch") for r in rows if r.get("branch")})
        for L in lengths:
            for b in branches:
                all_r = [r for r in rows if r.get("length") == L and r.get("branch") == b]
                if not all_r:
                    continue
                ok_r = [r for r in all_r if r.get("status") == "ok" and not r.get("error")]
                if not ok_r:
                    err0 = str(all_r[0].get("error") or all_r[0].get("status"))[:60]
                    md.append(f"| {L} | `{b}` | 0/{len(all_r)} | ERR | `{err0}` | — | — | — | — | — | — | — | — | — | — |")
                    continue
                acc = mean(float(bool(r.get(acc_key))) for r in ok_r)
                if acc_key == "ans_substr":
                    acc_num = mean(float(bool(r.get("ans_substr_num"))) for r in ok_r)
                    acc_s = f"{fmt_pct(acc, 1)}/{fmt_pct(acc_num, 1)}"
                else:
                    acc_s = fmt_pct(acc)
                trec = mean(r.get("touched_page_recall") for r in ok_r)
                frec = mean(r.get("full_page_recall") for r in ok_r)
                arec = mean(r.get("answer_token_recall") for r in ok_r)
                rec_s = f"{fmt_pct(trec, 0)}/{fmt_pct(frec, 0)}/{fmt_pct(arec, 0)}"
                ing = median(r.get("p50", {}).get("ingest_ms") for r in ok_r)
                rt = median(r.get("timings_ms", {}).get("route_ms") for r in ok_r)
                wttft50 = median(r.get("p50", {}).get("warm_ttft_ms") for r in ok_r)
                wttft95 = median(r.get("p95", {}).get("warm_ttft_ms") for r in ok_r)
                cttft50 = median(r.get("p50", {}).get("cold_ttft_ms") for r in ok_r)
                itl = median(r.get("p50", {}).get("itl_ms") for r in ok_r)
                t8 = median(r.get("p50", {}).get("total_8tok_ms") for r in ok_r)
                t32_50 = median(r.get("p50", {}).get("total_32tok_ms") for r in ok_r)
                t32_95 = median(r.get("p95", {}).get("total_32tok_ms") for r in ok_r)
                vram = max((r.get("peak_vram_mb") or 0.0) for r in ok_r)
                kv_mb = mean((r.get("byte_counts", {}).get("packed_kv_bytes") or 0) / (1024**2) for r in ok_r)
                h2d_mb = mean((r.get("byte_counts", {}).get("h2d_bytes") or 0) / (1024**2) for r in ok_r)
                md.append(
                    f"| {L} | `{b}` | {len(ok_r)}/{len(all_r)} | {acc_s} | {rec_s} | "
                    f"{fmt_ms(ing)} | {fmt_ms(rt)} | {fmt_ms(wttft50)}/{fmt_ms(wttft95)} | {fmt_ms(cttft50)} | "
                    f"{fmt_ms(itl)} | {fmt_ms(t8)} | {fmt_ms(t32_50)}/{fmt_ms(t32_95)} | "
                    f"{fmt_ms(vram, 0)} | {fmt_ms(kv_mb, 1)} | {fmt_ms(h2d_mb, 2)} |"
                )
        if name == "t7_34_serving_1p5b_r6_evicted_stateful":
            ctrl_bits = []
            for L in lengths:
                parts = []
                for cb in ["native_state", "swapped_state", "stateless_control"]:
                    cr = [r for r in rows if r.get("length") == L and r.get("branch") == cb and r.get("status") == "ok" and not r.get("error")]
                    if cr:
                        cacc = mean(float(bool(r.get("exact_4digit"))) for r in cr)
                        cbytes = mean((r.get("byte_counts", {}).get("authorized_state_bytes") or 0) / 1024.0 for r in cr)
                        parts.append(f"`{cb}`={fmt_pct(cacc)} (n={len(cr)}, state={fmt_ms(cbytes, 1)} KiB)")
                if parts:
                    ctrl_bits.append(f"L={L}: " + ", ".join(parts))
            if ctrl_bits:
                md.append("")
                md.append("- **Stateful evicted-R6 positive control**: " + " · ".join(ctrl_bits))
        md.append("")


def section_8a(md: list[str], summary: dict[str, Any]) -> None:
    md.append("## 5. Track 8A — Shadow Portal (R4, 8 Arms × 3 Seeds `401–403`)")
    md.append("")
    arms = ["mixed_V", "mixed_S", "mixed_Z", "mixed_B", "mixed_SB", "mixed_H", "fixed_V", "fixed_S"]
    seeds = [401, 402, 403]
    data: dict[tuple[str, int], dict[str, Any]] = {}
    for a in arms:
        for s in seeds:
            d = load_json(f"t8a_r4_{a}_s{s}")
            if d:
                data[(a, s)] = d
    for L in ["4096", "16384"]:
        md.append(f"### R4 Eval Length = `{L}`")
        md.append("")
        md.append("| Arm | Acc (mean±sd) | Priv Acc | Pub Acc | Type Acc | Slot Acc | MaxChartMass | ChartH | HardHops | HardShadow | ActiveRow% | GateMean |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        arm_accs: dict[str, list[float]] = {}
        for a in arms:
            rs = [data[(a, s)]["eval_results"][L]["r4"] for s in seeds if (a, s) in data and L in data[(a, s)].get("eval_results", {})]
            if not rs:
                continue
            acc_v = [r["accuracy"] for r in rs]
            arm_accs[a] = acc_v
            md.append(
                f"| `{a}` | {fmt_pct_sd(*mean_std(acc_v))} | "
                f"{fmt_pct(mean(r['private_accuracy'] for r in rs))} | "
                f"{fmt_pct(mean(r['public_accuracy'] for r in rs))} | "
                f"{fmt_pct(mean(r['type_acc'] for r in rs))} | "
                f"{fmt_pct(mean(r['slot_accuracy'] for r in rs))} | "
                f"{fmt_num(mean(r['max_chart_mass'] for r in rs), 3)} | "
                f"{fmt_num(mean(r['chart_entropy'] for r in rs), 3)} | "
                f"{sum(r['hard_hops'] for r in rs)} | "
                f"{sum(r['hard_shadow_hops'] for r in rs)} | "
                f"{fmt_pct(mean(r['active_shadow_row_frac'] for r in rs))} | "
                f"{fmt_num(mean(r['gate_mean'] for r in rs), 5)} |"
            )
        # Paired seed contrasts
        md.append("")
        md.append("Paired by seed (`b - a`, 3 seeds):")
        bits = []
        for a, b in [("mixed_V", "mixed_S"), ("mixed_Z", "mixed_S"), ("mixed_B", "mixed_SB"),
                     ("fixed_S", "mixed_S"), ("fixed_V", "mixed_V"), ("mixed_V", "mixed_H")]:
            diffs = [
                data[(b, s)]["eval_results"][L]["r4"]["accuracy"] - data[(a, s)]["eval_results"][L]["r4"]["accuracy"]
                for s in seeds if (a, s) in data and (b, s) in data
            ]
            if diffs:
                m, sd = mean_std(diffs)
                bits.append(f"`{b}-{a}={fmt_pp(m)} (±{100*sd:.2f})`")
        # DiD: (mixed_S - mixed_V) - (fixed_S - fixed_V)
        did = [
            (data[("mixed_S", s)]["eval_results"][L]["r4"]["accuracy"] - data[("mixed_V", s)]["eval_results"][L]["r4"]["accuracy"])
            - (data[("fixed_S", s)]["eval_results"][L]["r4"]["accuracy"] - data[("fixed_V", s)]["eval_results"][L]["r4"]["accuracy"])
            for s in seeds if all((x, s) in data for x in ("mixed_S", "mixed_V", "fixed_S", "fixed_V"))
        ]
        if did:
            m, sd = mean_std(did)
            bits.append(f"`DiD (S-V)_mixed-(S-V)_fixed={fmt_pp(m)} (±{100*sd:.2f})`")
        md.append(" · ".join(bits))
        md.append("")
        md.append("Per-seed breakdown (`acc`, `max_chart_mass`, `hard_hops`):")
        for a in arms:
            pbits = []
            for s in seeds:
                if (a, s) in data and L in data[(a, s)].get("eval_results", {}):
                    r4 = data[(a, s)]["eval_results"][L]["r4"]
                    pbits.append(f"`s{s}`:{100*r4['accuracy']:.2f}%(hm={r4['max_chart_mass']:.2f},hh={r4['hard_hops']})")
            if pbits:
                md.append(f"- `{a}`: " + " · ".join(pbits))
        md.append("")


def section_8b(md: list[str], summary: dict[str, Any]) -> None:
    md.append("## 6. Track 8B — Joint-Address Residual Bloom (R5, 8 Arms × 3 Seeds `401–403`, FP32)")
    md.append("")
    arms = ["original_soft128", "U", "T256", "H256", "H256_A", "J", "J_A", "Exact1024"]
    seeds = [401, 402, 403]
    data: dict[tuple[str, int], dict[str, Any]] = {}
    for a in arms:
        for s in seeds:
            d = load_json(f"t8b_r5_{a}_s{s}")
            if d:
                data[(a, s)] = d
    for L in ["4096", "16384"]:
        md.append(f"### R5 Eval Length = `{L}`")
        md.append("")
        md.append("| Arm | HV15 (mean±sd) | HV7 | dH15 | floor | pairs | DO_no_base | Persist KiB | Read MiB | FPR d0/d1/d2/d3/d4/d5 |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for a in arms:
            rs = [data[(a, s)]["eval_results"][L]["r5"] for s in seeds if (a, s) in data and L in data[(a, s)].get("eval_results", {})]
            if not rs:
                continue
            fprs = []
            for d_idx in ["0", "1", "2", "3", "4", "5"]:
                fv = [r.get("subtree_fpr_by_depth", {}).get(d_idx) for r in rs]
                fm = mean(fv)
                fprs.append("None" if fm is None else f"{fm:.4f}")
            pers_kb = mean((r.get("byte_counts", {}).get("persistent") or 0) / 1024.0 for r in rs)
            read_mb = mean((r.get("byte_counts", {}).get("read") or 0) / (1024.0**2) for r in rs)
            md.append(
                f"| `{a}` | {fmt_ms_sd(*mean_std([r['HV15'] for r in rs]), 4)} | "
                f"{fmt_num(mean(r['HV7'] for r in rs), 4)} | "
                f"{fmt_num(mean(r['dH15'] for r in rs), 4)} | "
                f"{fmt_num(mean(r['floor'] for r in rs), 4)} | "
                f"{int(round(mean(r['pairs_checked'] for r in rs) or 0))} | "
                f"{sum(r.get('do_without_cached_base', 0) for r in rs)} | "
                f"{fmt_ms(pers_kb, 0)} | {fmt_ms(read_mb, 1)} | {'/'.join(fprs)} |"
            )
        md.append("")
        # Paired HV15 contrasts
        bits = []
        for a, b in [("H256", "J"), ("U", "J"), ("H256_A", "J_A"), ("original_soft128", "J"), ("J", "Exact1024"), ("T256", "H256")]:
            diffs = [
                data[(b, s)]["eval_results"][L]["r5"]["HV15"] - data[(a, s)]["eval_results"][L]["r5"]["HV15"]
                for s in seeds if (a, s) in data and (b, s) in data
            ]
            if diffs:
                m, sd = mean_std(diffs)
                bits.append(f"`{b}-{a}={m:+.4f} (±{sd:.4f})`")
        md.append("Paired `HV15` contrasts (`b - a`, 3 seeds): " + " · ".join(bits))
        md.append("")
        md.append("Per-seed breakdown (`HV15`, `floor`, `dH15`):")
        for a in arms:
            pbits = []
            for s in seeds:
                if (a, s) in data and L in data[(a, s)].get("eval_results", {}):
                    r5 = data[(a, s)]["eval_results"][L]["r5"]
                    pbits.append(f"`s{s}`:{r5['HV15']:.4f}(fl={r5['floor']:.3f},dH={r5['dH15']:.4f})")
            if pbits:
                md.append(f"- `{a}`: " + " · ".join(pbits))
        md.append("")


def section_8c(md: list[str], summary: dict[str, Any]) -> None:
    md.append("## 7. Track 8C — Bounded Probes (T5 & T6)")
    md.append("")
    md.append("### 7.1 T5 Probes (`two_reflector` + `h4_*` across 3 seeds)")
    md.append("")
    t5_names = [
        ("two_reflector", [401]),
        ("h4_frozen_analytic", [401, 402, 403]),
        ("h4_random_gains", [401, 402, 403]),
        ("h4_indep_ortho_random_gains", [401, 402, 403]),
    ]
    conds = [
        "global_rule_incompatible_perm",
        "multi_transposition_2rule",
        "global_rule_compatible",
        "global_rule_plus_local_churn",
        "single_alias_flip",
        "two_hop_chain",
        "correlated_keys",
        "quoted_hypothetical_rejected",
        "ood_aliases_templates",
        "unrelated_bindings",
    ]
    md.append("| Probe | Cond10b both-exact | 2-Rule target/both | Min target acc (all 10) | Eff Rank (10b) | Write Sparsity (10b) | RebindAct (10b) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for pname, seeds in t5_names:
        ds = [load_json(f"t8c_t5_{pname}_s{s}") for s in seeds]
        ds = [d for d in ds if d]
        if not ds:
            continue
        c10b = mean(d["eval_results"]["global_rule_incompatible_perm"].get("cond10b_both_probes_exact") for d in ds)
        r2_t = mean(d["eval_results"]["multi_transposition_2rule"]["target_acc"] for d in ds)
        r2_b = mean(d["eval_results"]["multi_transposition_2rule"]["paired_both_world_acc"] for d in ds)
        min_t = min(d["eval_results"][c]["target_acc"] for d in ds for c in conds if c in d["eval_results"])
        rk = mean(d["eval_results"]["global_rule_incompatible_perm"].get("effective_metric_rank") for d in ds)
        sp = mean(d["eval_results"]["global_rule_incompatible_perm"].get("write_sparsity") for d in ds)
        ra = mean(d["eval_results"]["global_rule_incompatible_perm"].get("rebind_activation_count") for d in ds)
        md.append(f"| `{pname}` (n={len(ds)}) | {fmt_pct(c10b)} | {fmt_pct(r2_t)}/{fmt_pct(r2_b)} | {fmt_pct(min_t)} | {fmt_num(rk, 2)} | {fmt_num(sp, 5)} | {fmt_num(ra, 1)} |")
    md.append("")
    # Detailed per-condition table for T5
    md.append("Per-condition `target_acc` (mean across seeds):")
    md.append("")
    md.append("| Condition | `two_reflector` | `h4_frozen_analytic` | `h4_random_gains` | `h4_indep_ortho_random_gains` |")
    md.append("|---|---:|---:|---:|---:|")
    t5_loaded = {pn: [d for d in (load_json(f"t8c_t5_{pn}_s{s}") for s in ss) if d] for pn, ss in t5_names}
    for c in conds:
        vals = [fmt_pct(mean(d["eval_results"][c]["target_acc"] for d in t5_loaded[pn] if c in d["eval_results"])) for pn, _ in t5_names]
        md.append(f"| `{c}` | " + " | ".join(vals) + " |")
    md.append("")

    # T6 native slow gain
    md.append("### 7.2 T6 Probe — `native_slow_gain` (3 seeds `401–403`)")
    md.append("")
    ds = [load_json(f"t8c_t6_native_slow_gain_s{s}") for s in [401, 402, 403]]
    ds = [d for d in ds if d]
    if ds:
        md.append("| Length | Intervention | IdenticalGates | BBB commits/match | BBB early | BBB Δw_norm | BBB growth | BBB acc | BBB q6/q7 margin | BBB fl/fx/rg(6-9) | BAB commits | BAB acc | BAB fl/fx/rg(6-9) |")
        md.append("|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|")
        for L in ["4096", "16384"]:
            for ivk in ["0.15", "1.0", "persistence_off"]:
                ivs = [d["eval_results"][L]["interventions"][ivk] for d in ds if L in d.get("eval_results", {})]
                idg = all(d["eval_results"][L].get("identical_frozen_gates") for d in ds if L in d.get("eval_results", {}))
                b_c = sum(iv["bbb"]["commit_count"] for iv in ivs)
                b_m = sum(iv["bbb"]["match_count"] for iv in ivs)
                b_e = sum(iv["bbb"]["early_commit_count"] for iv in ivs)
                b_dn = mean(iv["bbb"]["write_key_delta_norm"] for iv in ivs)
                b_gr = mean(iv["bbb"]["write_key_norm_growth_on_commits"] for iv in ivs)
                b_acc = mean(iv["bbb"]["shift_accuracy"] for iv in ivs)
                q6m = mean(iv["bbb"]["by_query"].get("6", {}).get("new_minus_old_margin") for iv in ivs)
                q7m = mean(iv["bbb"]["by_query"].get("7", {}).get("new_minus_old_margin") for iv in ivs)
                b_fl = sum(iv["bbb"]["by_query"].get(q, {}).get("answer_flips", 0) for iv in ivs for q in ("6", "7", "8", "9"))
                b_fx = sum(iv["bbb"]["by_query"].get(q, {}).get("fixes", 0) for iv in ivs for q in ("6", "7", "8", "9"))
                b_rg = sum(iv["bbb"]["by_query"].get(q, {}).get("regressions", 0) for iv in ivs for q in ("6", "7", "8", "9"))
                a_c = sum(iv["bab"]["commit_count"] for iv in ivs)
                a_acc = mean(iv["bab"]["shift_accuracy"] for iv in ivs)
                a_fl = sum(iv["bab"]["by_query"].get(q, {}).get("answer_flips", 0) for iv in ivs for q in ("6", "7", "8", "9"))
                a_fx = sum(iv["bab"]["by_query"].get(q, {}).get("fixes", 0) for iv in ivs for q in ("6", "7", "8", "9"))
                a_rg = sum(iv["bab"]["by_query"].get(q, {}).get("regressions", 0) for iv in ivs for q in ("6", "7", "8", "9"))
                md.append(
                    f"| {L} | `{ivk}` | {idg} | {b_c}/{b_m} | {b_e} | {fmt_num(b_dn, 4)} | {fmt_num(b_gr, 4)} | "
                    f"{fmt_pct(b_acc)} | {fmt_num(q6m, 4)}/{fmt_num(q7m, 4)} | {b_fl}/{b_fx}/{b_rg} | "
                    f"{a_c} | {fmt_pct(a_acc)} | {a_fl}/{a_fx}/{a_rg} |"
                )
        md.append("")
        md.append("Train diagnostics (sum over 3 seeds): " + json.dumps({
            k: sum((d.get("train_diagnostics") or {}).get(k, 0) for d in ds)
            for k in ["native_event_count", "native_observe_count", "native_three_way_match_count", "native_positive_persistence_count", "native_persistence_commit_count"]
        }))
        md.append("")

    # T6 three_match_vs_cusum
    d = load_json("t8c_t6_three_match_vs_cusum_s401")
    if d:
        md.append("### 7.3 T6 Probe — `three_match_vs_cusum` (seed 401)")
        md.append("")
        md.append("| Mode | Condition | Match | Early | Commit Rate | Mean Alpha |")
        md.append("|---|---|---:|---:|---:|---:|")
        for mode in ["full_cusum", "three_match_only"]:
            for cond, vals in d["eval_results"][mode].items():
                md.append(f"| `{mode}` | `{cond}` | {vals['match_count']} | {vals['early_commit_count']} | {fmt_pct(vals['commit_rate'])} | {fmt_num(vals['mean_alpha'], 4)} |")
        md.append("")


def main() -> None:
    files = sorted(RESULTS_DIR.glob("*/result.json"))
    bad_nonfinite: list[str] = []
    statuses: dict[str, int] = defaultdict(int)
    for p in files:
        obj = json.loads(p.read_text(encoding="utf-8"))
        statuses[str(obj.get("status", "ok_implicit"))] += 1
        bad_nonfinite.extend(scan_nonfinite(obj, p.parent.name))

    md: list[str] = [
        "# Wave 3 Discovery Scoreboard (`MEIS-v4`, 76/76 Matrix)",
        "",
        f"- **Files scanned**: `{len(files)}` result JSONs under `workflow/03_meis_v4/w3/results_full/`",
        f"- **Statuses**: `{dict(statuses)}`",
        f"- **NaN / Inf scan**: `{len(bad_nonfinite)}` issues" + (f" (`{bad_nonfinite[:5]}`)" if bad_nonfinite else " (CLEAN)"),
        "",
    ]
    summary: dict[str, Any] = {"n_files": len(files), "statuses": dict(statuses), "nonfinite_count": len(bad_nonfinite)}
    section_7a(md, summary)
    section_7b(md, summary)
    section_7c(md, summary)
    section_7d(md, summary)
    section_8a(md, summary)
    section_8b(md, summary)
    section_8c(md, summary)

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_MD} ({len(md)} lines), nonfinite={len(bad_nonfinite)}, statuses={dict(statuses)}")


if __name__ == "__main__":
    main()
