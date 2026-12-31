#!/usr/bin/env python3
"""Read MEIS v4 Wave 1 result.json files. Python 3.10+, standard library only.

python MEIS_v4_wave1_readback.py --self-test
python MEIS_v4_wave1_readback.py workflow/03_meis_v4/results_wave1 > diagnostics.json
A file or additional result trees, such as cap sweeps, can also be passed.
Read-only. The output intentionally contains no question text, answers or IDs.
Seed-level differences are descriptive. No choice of settings is fitted here.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, median


def hv(points):
    """Independent exact volume by a rectangular grid in x and y."""
    pts = list(points)
    if any(len(p) != 3 or any(not (0 <= v <= 1) for v in p) for p in pts):
        raise ValueError("Expected three accuracy fractions")
    xs, ys = [sorted({0., *(p[k] for p in pts)}) for k in (0, 1)]
    return math.fsum((x - x0) * (y - y0) *
                     max((z for a, b, z in pts if a >= x and b >= y), default=0.)
                     for x0, x in zip(xs, xs[1:]) for y0, y in zip(ys, ys[1:]))


def front(m):
    out = {}
    for n in (7, 15):
        rows = m["by_preference_15"][:n]
        prefs = [tuple(r["preference"]) for r in rows]
        pts = [tuple(r["accuracy"]) for r in rows]
        if len(set(prefs)) != n:
            raise ValueError(f"Expected {n} distinct preferences")
        val = hv(pts)
        best, i, j = max((hv((pts[i], pts[j])), i, j)
                         for i, j in combinations(range(n), 2))
        if abs(m[f"HV_{n}"] - val) > 1e-7 or (n == 7 and abs(m["HV_2"] - best) > 1e-7):
            raise ValueError("Saved hypervolume disagrees with re-evaluation")
        out[str(n)] = dict(hv=val, best_pair_hv=best, gain_over_best_pair=max(0., val-best),
                           one_best_pair=[prefs[i], prefs[j]], distinct_points=len(set(pts)),
                           floor=max(min(p) for p in pts))
    return out


def timing(r):
    # Engine online timer already includes question and recompression.
    # Excludes the original shared prefix and unrelated-control generations.
    return (r.get("reprefill_route_ms", 0.) + r.get("reprefill_ms", 0.)
            + len(r["token_ids"]) * r["decode_ms_per_tok"])


def reader_report(rep):
    rows, suite = rep["records"], rep["suite"]
    if not rows or any(not r["token_ids"] for r in rows):
        raise ValueError("Missing emitted tokens")
    times = list(map(timing, rows))
    summary = dict(suite=suite, length=rep["length"], method=rep["method"],
                   policy=rep["policy"], n_rows=len(rows),
                   route_seed=rep.get("route_seed"),
                   mean_after_prefix_ms=mean(times), median_after_prefix_ms=median(times),
                   p95_after_prefix_ms=sorted(times)[math.ceil(.95*len(times))-1],
                   mean_output_tokens=mean(len(r["token_ids"]) for r in rows))
    if suite.startswith("r6_"):
        worlds = defaultdict(dict)
        for r in rows:
            pair = worlds[r["pair_id"]]
            if r["world"] in pair:
                raise ValueError("Duplicate world")
            pair[r["world"]] = bool(r["exact_4digit"])
        if any(set(x) != {0,1} for x in worlds.values()):
            raise ValueError("Incomplete R6 pair")
        summary.update(n_pairs=len(worlds), paired_both=mean(all(x.values()) for x in worlds.values()),
                       mean_exact=mean(r["exact_4digit"] for r in rows))
    else:
        keys = (("ans_substr", "ans_substr_num", "token_f1", "all_evidence_recall")
                if suite == "longmemeval_ku" else ("contains_ci", "em_ci", "gold_needle_page_recall"))
        summary.update({key: mean(r[key] for r in rows) for key in keys})
        if suite == "nolima":
            for b in (False, True):
                subset = [r for r in rows if bool(r["gold_needle_page_recall"]) == b]
                summary["needle_union_hit" if b else "needle_union_miss"] = dict(
                    n=len(subset), correct=sum(r["contains_ci"] for r in subset))
    return summary


def reader_pairs(reports):
    """Public paired data within each job only, without comparing unrelated seeds."""
    fields = {"nolima": ("exp_id", "test_id", "question_type", "book_idx", "depth"),
              "longmemeval_ku": ("question_id",)}
    def key(rep):
        return rep["suite"], rep["method"], rep["length"], rep.get("route_seed")
    base = {key(z): z for z in reports if z["policy"] == "baseline_physical_pos"}
    for z in reports:
        suite = z["suite"]
        if suite not in fields or key(z) not in base or z["policy"] != "recomp_reprefill_selected":
            continue
        a, b = base[key(z)]["records"], z["records"]
        if len(a) != len(b) or any(any(x[k] != y[k] for k in fields[suite]) for x,y in zip(a,b)):
            raise ValueError("Unpaired public items")
        outcome = "contains_ci" if suite == "nolima" else "ans_substr"
        recall = "gold_needle_page_recall" if suite == "nolima" else "all_evidence_recall"
        yield dict(suite=suite, method=z["method"], length=z["length"], n=len(a), outcome=outcome,
                   fixes=sum(not x[outcome] and y[outcome] for x,y in zip(a,b)),
                   regressions=sum(x[outcome] and not y[outcome] for x,y in zip(a,b)),
                   lower_reported_recall_but_fixed=sum(
                       not x[outcome] and y[outcome] and x[recall] > y[recall] for x,y in zip(a,b)),
                   delta_after_prefix_ms=mean(timing(y)-timing(x) for x,y in zip(a,b)))


def run(paths):
    data = {"geometry": [], "paired_geometry": [], "r5": [], "reader": [], "public_pairs": []}
    models = {}
    for path in paths:
        doc = json.loads(path.read_text(encoding="utf-8"))
        for rep in doc.get("recompress", []):
            data["reader"].append(dict(job=path.parent.name, **reader_report(rep)))
        data["public_pairs"].extend(dict(job=path.parent.name, **pair)
                                   for pair in reader_pairs(doc.get("recompress", [])))
        arm = doc.get("arm", "")
        if not arm.startswith(("t1_", "t3b_")):
            continue
        for length, task_metrics in doc.get("eval_results", {}).items():
            for task in ("r3", "r4", "r5"):
                if task not in task_metrics:
                    continue
                m = task_metrics[task]
                common = dict(arm=arm, task=task, seed=doc["seed"], length=int(length),
                              split=doc.get("eval_split"), accuracy=m["accuracy"],
                              commit=doc.get("commit_sha"))
                if task == "r5":
                    data["r5"].append(dict(**common, fronts=front(m), goals=m["goal_accuracy"],
                                           soft_bit_mass=m.get("effective_bits")))
                    continue
                t = m["telemetry"]["totals"]
                off = m.get("quotient_off_accuracy")
                drop = m["accuracy"] - off if off is not None else None
                if drop is not None and abs(drop - m["q_drop"]) > 1e-7:
                    raise ValueError(f"q_drop mismatch in {path}")
                if abs(t["hops"]/t["queries"] - m["hop_rate"]) > 1e-7:
                    raise ValueError(f"hop_rate mismatch in {path}")
                charts = m.get("chart_weights_mean")
                g = dict(**common, queries=t["queries"], hops=t["hops"],
                         hop_rate=m["hop_rate"], q_drop=drop, off_accuracy=off,
                         edge_scores=t["edge_scores"], width=m["j_rt"],
                         chart_mass=charts, curvature=m.get("learned_curvatures"),
                         largest_chart_mass=max(charts) if charts else None,
                         df_flips=m.get("df_flips") if task == "r3" and off is not None else None,
                         branch_E=m.get("branch_E"), slices=m.get("slice_accuracy"),
                         first_edge=m.get("physical_edge_drop"))
                data["geometry"].append(g)
                k = (task, int(length), doc["seed"], doc.get("eval_split"), arm)
                if k in models:
                    raise ValueError(f"Duplicate fit {k}. Use one snapshot per run.")
                models[k] = g
    ref = {"t3b_mixed_curv_portal": ["t3b_mixed_curv"],
           "t1_full_asym_portal": ["t1_rc5_only", "t1_sham", "t1_sham_wkeep"],
           "t1_full_asym_portal_warm": ["t1_rc5_only"]}
    for k, p in models.items():
        for arm in ref.get(p["arm"], []):
            c = models.get((*k[:-1], arm))
            if not c or p["off_accuracy"] is None:
                continue
            if p["queries"] != c["queries"]:
                raise ValueError("Query counts differ")
            diff = p["accuracy"] - c["accuracy"]
            rest = p["off_accuracy"] - c["accuracy"]
            if abs(diff - p["q_drop"] - rest) > 1e-7:
                raise ValueError("Attribution identity failed")
            data["paired_geometry"].append(dict(task=p["task"], seed=p["seed"], length=p["length"],
                arm=p["arm"], reference=arm, net_pp=100*diff,
                within_checkpoint_off_drop_pp=100*p["q_drop"], off_minus_reference_pp=100*rest,
                slice_net_pp={i:100*(v-c["slices"][i]) for i,v in (p["slices"] or {}).items()
                              if i in (c.get("slices") or {})},
                zero_hops_nonzero_drop=p["hops"] == 0 and abs(p["q_drop"]) > 1e-7))
    if not any(data.values()):
        raise ValueError("No supported T1 R3, T3B or T2A records found")
    return data


def self_test():
    points = [(t, 1., 1.-t) for t in (.25,.5,.75)]
    assert hv(points) == .375
    assert max(map(hv, combinations(points, 2))) == .3125
    assert hv([(1, 1, 0), (0, 1, 1)]) == 0
    assert hv([(.5, .5, .5), (.5, .5, .5)]) == .125
    assert timing(dict(token_ids=[8,9], decode_ms_per_tok=10., reprefill_route_ms=3.,
                       reprefill_ms=5., recomp_ms=90.)) == 28.
    # A rank-one residual in the 10b orthonormal rule frame.
    for x, expected in [((1,0,0), (1,0,1)), ((1,-1,1), (1,1,0))]:
        d = (0,-1,1)
        projection_twice = sum(a*b for a,b in zip(d,x))  # ||d||^2=2
        y = tuple(a+b-projection_twice*c for a,b,c in zip(x,(0,0,1),d))
        assert y == expected
    print("PASS: volume, two-policy mixture, timer and 10b reflection")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        paths = sorted({f.resolve() for root in args.inputs for f in
                        ([root] if root.is_file() else root.rglob("result.json"))})
        if not paths:
            parser.error("Supply a results directory or one or more result.json files")
        print(json.dumps(run(paths), indent=2, allow_nan=False))

