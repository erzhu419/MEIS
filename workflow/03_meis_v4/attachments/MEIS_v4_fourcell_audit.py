#!/usr/bin/env python3
"""MEIS four-cell audit, Python 3.9+, standard library. No network or writes.

  python MEIS_v4_fourcell_audit.py --self-test
  python MEIS_v4_fourcell_audit.py workflow/03_meis_v4/results_wave2 > paired.json

Pass run_track2 result.json files or directories holding them. Only same-file
four-cell blocks are compared. Paired p values are exploratory, unadjusted.
NoLiMa book/template dependence requires a separate cluster analysis. R6 is
tested at pair level. Timings are sums of recorded components for one live
query, excluding initial ingestion and the unrelated control. They are NOT
measured end-to-end latency. A page-ID check cannot certify survivor bytes.
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

CELLS = dict(A="baseline_physical_pos", B="recomp_contiguous_all",
             C="recomp_reprefill_physical_pos", D="recomp_reprefill_selected")
NAMES = {v: k for k, v in CELLS.items()}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def gap_positions(indices, next_position, gap_cap=None):
    """Return (survivor positions, first query position). None=C, 0=D.
    Feed increasing physical token indices, including sink and tail.
    The virtual -1 origin and the final gap to the question both count.
    """
    check(gap_cap is None or (isinstance(gap_cap, int) and gap_cap >= 0), "bad cap")
    prev = out = -1
    result = []
    for x in [*indices, next_position]:
        check(isinstance(x, int) and x > prev, "invalid physical positions")
        gap = x - prev - 1
        out += 1 + (gap if gap_cap is None else min(gap, gap_cap))
        result.append(out)
        prev = x
    return result[:-1], result[-1]


def exact(fix, regress):
    n = fix + regress
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(fix, regress) + 1)) / 2**n)


def summarize(z, test=True):
    n = len(z["A"])
    check(n > 0 and all(len(v) == n and set(v) <= {0, 1} for v in z.values()),
          "missing, nonbinary or unequal outcomes")
    hits = {k: sum(v) for k, v in z.items()}
    out = dict(n=n, hits=hits, percent={k: 100*v/n for k, v in hits.items()})
    for x, y in ("CA", "BA", "DC", "DB", "DA"):
        f = sum(a > b for a, b in zip(z[x], z[y]))
        r = sum(a < b for a, b in zip(z[x], z[y]))
        row = dict(fixes=f, regressions=r, delta_pp=100*(f-r)/n)
        if test:
            row["exact_two_sided_p"] = exact(f, r)
        out[x+"-"+y] = row
    out["interaction_pp"] = 100*(hits["D"]-hits["C"]-hits["B"]+hits["A"])/n
    out["CD_perfect_selector_headroom_pp"] = 100*min(out["D-C"]["fixes"],
                                                    out["D-C"]["regressions"])/n
    return out


def recorded_ms(r):
    # Public C/D already add shared_route_ms into reprefill_route_ms.
    # B's online rephasing is inside the timed decode loop.
    route = r.get("reprefill_route_ms", r.get("shared_route_ms", 0))
    check(len(r["token_ids"]) > 0, "requires greedy-generation records")
    times = (route, r.get("reprefill_ms", 0), len(r["token_ids"])*r["decode_ms_per_tok"])
    check(all(math.isfinite(v) and v >= 0 for v in times), "bad timer")
    return sum(times)


def block(c, suite):
    r6 = suite in ("r6_evicted", "r6_retained")
    if r6:
        keys, labels, metrics = ("pair_id", "world"), ("gold_answer", "gold_page", "excluded_pages"), ("exact_4digit",)
    elif suite == "longmemeval_ku":
        keys, labels, metrics = ("question_id",), ("gold_answer",), ("ans_substr", "ans_substr_num")
    elif suite == "nolima":
        keys = ("exp_id", "test_id", "question_type", "book_idx", "depth")
        labels, metrics = ("gold_answers",), ("contains_ci", "em_ci")
    else:
        raise ValueError("unsupported suite "+suite)
    data = {}
    for arm, report in c.items():
        rows = report["records"]
        check(len(rows) == report["n_items"]*(2 if r6 else 1), "n_items mismatch")
        data[arm] = {tuple(r[k] for k in keys): r for r in rows}
        check(len(data[arm]) == len(rows), "duplicate item ID")
    ids = list(data["A"])
    check(all(set(v) == set(ids) for v in data.values()), "incomplete match")
    for t in ids:
        rows = [data[k][t] for k in "ABCD"]
        for field in (*labels, "prefix_len", "forced_pages"):
            check(all(r[field] == rows[0][field] for r in rows), f"{t}: differing {field}")
        pages = rows[0]["forced_pages"]
        check(isinstance(pages, list) and pages == sorted(set(pages)) and
              all(i >= 0 for i in pages), f"{t}: invalid page set")
        check(all(r["late_layer_union_pages"] == pages for r in rows), f"{t}: late union differs")
        check(rows[2]["compact_prefix_len"] == rows[3]["compact_prefix_len"], f"{t}: C/D length")
        for field in ("survivor_hash", "question_hash", "prefix_hash"):
            if any(field in r for r in rows):
                check(all(r.get(field) and r[field] == rows[0][field] for r in rows),
                      f"{t}: differing {field}")
    out = {"mean_recorded_postprefix_ms": {k: fmean(map(recorded_ms, v.values()))
                                           for k, v in data.items()}}
    for metric in metrics:
        z = {k: [v[t][metric] for t in ids] for k, v in data.items()}
        out[metric] = summarize(z, test=not r6)
    if r6:
        pairs = sorted({t[0] for t in ids})
        check(set(ids) == {(p, w) for p in pairs for w in (0, 1)}, "bad R6 worlds")
        out["both_worlds"] = summarize({k: [int(all(v[p, w]["exact_4digit"] for w in (0, 1)))
                                             for p in pairs] for k, v in data.items()})
    if suite == "longmemeval_ku":
        out["mean_token_f1"] = {k: fmean(v[t]["token_f1"] for t in ids) for k, v in data.items()}
    return out


def audit(paths):
    files = set()
    for p in paths:
        check(p.exists(), f"no such path: {p}")
        files.update(p.rglob("result.json") if p.is_dir() else [p])
    results, skipped = [], []
    for f in sorted(files):
        doc = json.loads(f.read_text(encoding="utf-8"))
        groups = defaultdict(dict)
        for row in doc.get("recompress", []):
            if row["policy"] in NAMES:
                k = row["suite"], row["length"], row["method"], row.get("route_seed")
                arm = NAMES[row["policy"]]
                check(arm not in groups[k], f"{f}: duplicate {k} {arm}")
                groups[k][arm] = row
        for k, c in groups.items():
            if set(c) != set(CELLS):
                skipped.append([str(f), k, sorted(c)])
                continue
            try:
                result = block(c, k[0])
            except (ValueError, TypeError, KeyError) as e:
                raise ValueError(f"{f} {k}: {e}") from e
            results.append(dict(file=str(f), model=doc.get("config", {}).get("model_tag"),
                                suite=k[0], length=k[1], method=k[2], seed=k[3], **result))
    check(results, "no complete four-cell groups found")
    return dict(groups=results, skipped_incomplete=skipped)


def self_test():
    a = [0, 1, 7, 10]
    check(gap_positions(a, 15) == (a, 15), "C")
    check(gap_positions(a, 15, 0) == ([0, 1, 2, 3], 4), "D")
    check(gap_positions(a, 15, 2) == ([0, 1, 4, 7], 10), "gap")
    check(gap_positions([], 9, 1) == ([], 1), "empty")
    check(exact(0, 0) == 1 and exact(5, 0) == .0625, "paired test")
    for h in ([38, 41, 41, 46], [44, 41, 46, 45]):
        z = {k: [1]*m + [0]*(78-m) for k, m in zip("ABCD", h)}
        check(summarize(z)["interaction_pp"] == 200/78, "KU interaction")
    base = dict(prefix_len=100, compact_prefix_len=20, gold_page=1, gold_answer="0012",
                forced_pages=[1], late_layer_union_pages=[1], excluded_pages=[],
                shared_route_ms=10, token_ids=[2, 6], decode_ms_per_tok=3, recomp_ms=4)
    c = {k: dict(n_items=2, records=[dict(base, pair_id=p, world=w, exact_4digit=(k=="C" or p==w))
                                     for p in [0, 1] for w in [1, 0]]) for k in CELLS}
    for k in "CD":
        for r in c[k]["records"]:
            r.update(reprefill_route_ms=11, reprefill_ms=2)
    c["D"]["records"].reverse()
    result = block(c, "r6_evicted")
    check(result["both_worlds"]["C-A"]["fixes"] == 2, "pair aggregation")
    check(result["mean_recorded_postprefix_ms"] == dict(A=16, B=16, C=19, D=19), "timing")
    c["D"]["records"][0]["forced_pages"] = [3]
    try:
        block(c, "r6_evicted")
    except ValueError as err:
        check("forced_pages" in str(err), "mismatch type")
    else:
        raise AssertionError("missed route mismatch")
    print("Self-test passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="*")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    if args.paths:
        print(json.dumps(audit(args.paths), indent=2, allow_nan=False))
    elif not args.self_test:
        parser.error("pass a directory, result.json or --self-test")

