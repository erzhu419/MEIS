#!/usr/bin/env python3
"""Reduce Wave 4 result JSONs without loading models or replaying any prompts.

Rates are fractions. Differences in gate rows labelled "pp" are percentage
points. A paired estimate always refers to the matched observations, even when
an incomplete join prevents a promotion decision.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import operator
from pathlib import Path
import re
from statistics import fmean, median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT.parents[2]))

from hegelkv.v4.w3.contracts import assert_finite_json


def paired_bootstrap(candidate, reference, cluster_ids, *, n_boot=10000, seed=401):
    """Percentile CI for the item mean, resampling whole matched clusters.

    The numerator and denominator travel together, including for unequal family
    sizes. Multiple worlds/lengths in one cluster always get the same draw count.
    """
    if n_boot <= 0 or not (len(candidate) == len(reference) == len(cluster_ids)):
        raise ValueError("Expected aligned paired data and a positive n_boot")
    a, b = np.asarray(candidate, dtype=float), np.asarray(reference, dtype=float)
    if a.ndim != 1 or b.ndim != 1 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Non-finite or non-scalar paired observation")
    groups = defaultdict(list)
    for key, delta in zip(cluster_ids, a - b):
        if key is None:
            raise ValueError("Missing cluster ID")
        groups[key].append(delta)
    n = len(groups)
    result = dict(n=len(a), n_clusters=n, net_fixes=int((a > b).sum()),
                  net_regressions=int((a < b).sum()), mean_diff=None, ci_lo=None, ci_hi=None)
    if not n:
        return result
    blocks = [groups[k] for k in sorted(groups, key=str)]
    totals = np.array([sum(block) for block in blocks])
    sizes = np.array([len(block) for block in blocks])
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    # Bound the working set even for a large panel.
    chunk = max(1, 250000 // n)
    for start in range(0, n_boot, chunk):
        batch = draws[start:start + chunk]
        indices = rng.integers(n, size=(len(batch), n))
        batch[:] = totals[indices].sum(axis=1) / sizes[indices].sum(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    result.update(mean_diff=float((a - b).mean()), ci_lo=float(lo), ci_hi=float(hi))
    if np.isin(a, [0, 1]).all() and np.isin(b, [0, 1]).all():
        result.update(candidate_k=int(a.sum()), reference_k=int(b.sum()))
    assert_finite_json(result)
    return result


def first(row, *keys):
    return next((row[k] for k in keys if row.get(k) is not None), None)


def groups(rows, *keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(k) for k in keys)].append(row)
    return grouped


def describe(row, *keys):
    return " ".join(f"{k}={row[k]}" for k in keys if row.get(k) is not None)


def number(value):
    return float(value) if isinstance(value, (float, int)) else None


def rate(rows, key, fn=fmean):
    """A partial metric must never silently change its denominator."""
    values = [number(r.get(key)) for r in rows]
    return fn(values) if values and None not in values else None


def counts(rows, key):
    values = [r.get(key) for r in rows]
    if values and all(x in (0, 1) for x in values):
        return f"{int(sum(values))}/{len(values)}"
    return None


def difference(a, b):
    return None if a is None or b is None else round(100 * (a - b), 12)


def ratio(a, b):
    return a / b if a is not None and b and b > 0 else None


def ok(rows):
    return [r for r in rows if r["status"] == "ok"]


def identity(row, cluster):
    """Match observations before clustering. A family is not an item ID."""
    if row.get(cluster) is None:
        return None
    if cluster == "exp_id":
        item = row.get("item_id")
        if row.get("test_id") is None and item is None:
            item = first(row, "item_index", "cohort_id")
        return (row["exp_id"], row.get("book_idx"), item,
                row.get("question_type"), row.get("test_id"), row.get("depth"))
    return (row[cluster], row.get("world"))


SECTIONS = {
    "path_a": "Path A — Retrieval",
    "path_b": "Path B — Binding under load",
    "geometry": "Path C — Geometry and seam placebos",
    "serving": "Path C — Serving frontier",
    "suffix_18": "Path C — Optional 3B suffix_18",
    "t6": "T6 — Read probe",
}
OPS = {">=": operator.ge, ">": operator.gt, "<=": operator.le, "<": operator.lt, "==": operator.eq}


class Report:
    def __init__(self, n_boot, seed):
        if n_boot <= 0:
            raise ValueError("n_boot must be positive")
        self.bootstrap = dict(n_boot=n_boot, seed=seed)
        self.issues = []
        self.statuses = Counter()
        self.checks = {key: [] for key in SECTIONS}
        self.comparisons = []
        self.cohorts = []
        self.serving = []
        self.retired = False

    def check(self, section, context, metric, observed, op, threshold, unit="",
              *, incomplete=False, hold=False, raw=None):
        if observed is None or incomplete:
            status = "INCOMPLETE"
        elif OPS[op](round(observed, 12), round(threshold, 12)):
            status = "PASS"
        else:
            status = "HOLD" if hold else "FAIL"
        self.checks[section].append(dict(context=context, metric=metric, observed=observed,
                                         op=op, threshold=threshold, unit=unit, status=status,
                                         raw=raw))

    def compare(self, label, candidate, reference, key, cluster, *, geometry=False, density=False):
        """Join one-to-one. Expose unmatched rows, duplicates and invalid hashes."""
        left, right = defaultdict(list), defaultdict(list)
        problems = []
        for rows, index in ((candidate, left), (reference, right)):
            for row in ok(rows):
                item = identity(row, cluster)
                if item is None or number(row.get(key)) is None:
                    problems.append(f"{row['_source']} missing {cluster} or {key}")
                else:
                    index[item].append(row)
        a, b, ids, books = [], [], [], []
        distinct = 0
        invalid = False
        items = left.keys() | right.keys() if candidate and reference else ()
        for item in sorted(items, key=str):
            if len(left[item]) != 1 or len(right[item]) != 1:
                problems.append(f"{item} candidate/reference multiplicity {len(left[item])}/{len(right[item])}")
                continue
            x, y = left[item][0], right[item][0]
            if geometry:
                from hegelkv.v4.w4.contracts import assert_paired_geometry_inputs
                try:
                    assert_paired_geometry_inputs(x, y)
                    if y["arm"] != "D":
                        for field in ("total_slack_write", "total_slack_read"):
                            if x.get(field) != y.get(field):
                                raise ValueError(f"Unequal {field}")
                            if x.get(field) is None:
                                problems.append(f"{item} missing {field}")
                except ValueError as exc:
                    problems.append(f"{item} {exc}")
                    invalid = True
                    continue
                distinct += int(bool(y.get("distinct_from_true_seam")))
            else:
                # Density changes filler pages by design, preserving the query.
                fields = ("question_hash",) if density else ("prefix_hash", "question_hash")
                if any(x.get(field) != y.get(field) for field in fields):
                    problems.append(f"{item} mismatched prompt hashes")
                    continue
                if cluster == "question_id" and x.get("evidence_cohort") != y.get("evidence_cohort"):
                    problems.append(f"{item} mismatched evidence cohorts")
                    continue
            a.append(x[key])
            b.append(y[key])
            # NoLiMa inversions are distinct items in the same bootstrap family.
            ids.append(re.sub(r"Inv$", "", str(x[cluster])) if cluster == "exp_id" else x[cluster])
            books.append(x.get("book_idx"))
        result = paired_bootstrap(a, b, ids, **self.bootstrap)
        if cluster == "exp_id" and a:
            if None in books:
                problems.append("missing book_idx for book sensitivity")
            else:
                result["book_sensitivity"] = paired_bootstrap(a, b, books, **self.bootstrap)
        if geometry:
            result.update(invalid_geometry=invalid, distinct_from_true_seam=distinct)
        if cluster == "pair_id" and any(item[1] is not None for item in items):
            for side, index in (("candidate", left), ("reference", right)):
                worlds = Counter(pair for pair, world in index if world is not None and index[pair, world])
                for pair, count in worlds.items():
                    if count != 2:
                        problems.append(f"{side} pair {pair} has {count} worlds")
        if not candidate or not reference:
            problems.append("missing candidate or reference arm")
        self.issues.extend(f"{label} {key} — {message}" for message in problems)
        result.update(context=label, metric=key, cluster=cluster,
                      complete=bool(a) and not problems and len(a) == len(candidate) == len(reference))
        self.comparisons.append(result)
        return result

    def summary(self, files):
        gates = {}
        for section, checks in self.checks.items():
            statuses = {c["status"] for c in checks}
            if not checks:
                statuses.add("INCOMPLETE")
                self.issues.append(f"{SECTIONS[section]} — missing gate inputs")
            status = next(s for s in ("FAIL", "INCOMPLETE", "HOLD", "PASS") if s in statuses)
            gates[section] = dict(status=status, checks=checks)
        result = dict(**self.bootstrap, files=files, statuses=dict(self.statuses),
                      issues=self.issues, gates=gates, comparisons=self.comparisons,
                      cohorts=self.cohorts, serving=self.serving,
                      seam_explanation_retired=self.retired)
        assert_finite_json(result)
        return result


# Keep selector nulls explicit. Shuffling the shortlist order is not a semantic null.
SHUFFLED = {
    "A4_bge": "A4_bge_shuf",
    "A4_bge_nohalo": "A4_bge_shuf",
    "A5_bm25_bge_rrf": "A5_bge_shuf",
    "A6_8lex_8bge": "A5_bge_shuf",
    "A7_assoc_expand": "A8_assoc_shuf",
    "A9_shortlist_maxsim": "A9_query_shuf",
}
PLACEBOS = ("Gsafe_gap_after_sink", "Gsafe_gap_before_tail")
T6_ARMS = ("native", "write_key_read", "shuffled_write_key", "slow_zero")
COMMON = ("model", "seed", "dtype")
A_PANEL = (*COMMON, "halo", "suite", "length", "reader_layout", "ku_policy", "split_kind", "stage",
           "top_k", "pool_k")
B_PANEL = (*COMMON, "suite", "grammar", "length", "num_records", "k")


def arms_by_name(rows):
    return {a: values for (a,), values in groups(rows, "arm").items()}


def observe(report, label, rows, keys, **details):
    valid = ok(rows)
    metrics = {}
    for key in keys:
        if any(key in r for r in valid):
            sample = both_worlds(valid) if key == "both_world_exact" else valid
            fn = median if key.endswith("_ms") else fmean
            raw = None if fn is median or key.endswith("_changes") else counts(sample, key)
            metrics[key] = dict(value=rate(sample, key, fn), raw=raw)
    report.cohorts.append(dict(context=label, n=len(rows), ok=len(valid), metrics=metrics, **details))


def path_a(report, rows):
    # Never transfer a favorable KU result between readers or selectors.
    fresh, ku = set(), set()
    for panel in groups(rows, *A_PANEL).values():
        config = panel[0]
        arms = arms_by_name(panel)
        is_ku = config["suite"] == "longmemeval_ku"
        metrics = (("ans_substr", "ans_substr_num", "token_f1", "latest_rec", "all_evid_rec")
                   if is_ku else ("hit@16", "hit@64", "full_needle_coverage@16", "contains_ci",
                                  "em_ci", "mrr", "random_null_by_item"))
        for arm, data in arms.items():
            label = describe(data[0], *A_PANEL, "arm")
            valid = ok(data)
            details = dict(split_kind=config.get("split_kind"))
            if not is_ku:
                pool, final = rate(valid, "hit@64"), rate(valid, "hit@16")
                details["rerank_trigger"] = (
                    None if pool is None or final is None or len(valid) != len(data)
                    else pool >= .75 and final < .60)
            observe(report, label, data, (*metrics, "ingest_ms", "route_ms"), **details)
            if is_ku:
                for cohort in ("complete", "partial", "absent"):
                    subset = [r for r in data if r.get("evidence_cohort") == cohort]
                    observe(report, f"{label} evidence_cohort={cohort}", subset, metrics,
                            evidence_cohort=cohort)
                for r in ok(data):
                    if r.get("evidence_cohort") not in ("complete", "partial", "absent"):
                        report.issues.append(f"{r['_source']} missing/unknown evidence_cohort")
            if arm not in SHUFFLED and arm not in ("A6_8lex_8bge", "A4_bge_nohalo", "finalist"):
                continue
            candidate = describe(data[0], *COMMON, "halo", "reader_layout", "arm")
            primary = config.get("length") == 16384 and config.get("reader_layout") != "C"
            if primary and (config.get("top_k", 16) != 16 or config.get("pool_k", 64) != 64):
                report.issues.append(f"{label} requires top_k=16 and pool_k=64 for promotion")
                continue
            if is_ku:
                cmp = report.compare(f"{label} vs A2_idf", data, arms.get("A2_idf", []),
                                     "ans_substr", "question_id")
                if primary:
                    ku.add(candidate)
                    losses = cmp["net_regressions"] - cmp["net_fixes"] if cmp["n"] else None
                    report.check("path_a", label, "KU net loss", losses, "<=", 2, "questions",
                                 incomplete=not cmp["complete"] or cmp["n_clusters"] != 78,
                                 raw=f"{cmp['n_clusters']}/78 matched")
                continue
            confirmed = (primary and config["suite"] == "nolima"
                         and config.get("stage") in (None, "confirm_fresh")
                         and config.get("split_kind") in ("fresh_confirm", "placement_replication",
                                                         "semantic_holdout"))
            if "A2_idf" in arms:
                for metric in ("hit@16", "full_needle_coverage@16", "contains_ci"):
                    if any(r.get(metric) is not None for r in ok(data)):
                        report.compare(f"{label} vs A2_idf", data, arms["A2_idf"], metric, "exp_id")
            null = config.get("shuffled_arm") or SHUFFLED.get(arm, arm + "_shuf")
            if not confirmed and null not in arms:
                continue
            cmp = report.compare(f"{label} vs {null}", data, arms.get(null, []), "hit@16", "exp_id")
            if not confirmed:
                continue
            fresh.add(candidate)
            for key, op, bound in (("hit@64", ">=", .75), ("hit@16", ">=", .60),
                                   ("full_needle_coverage@16", ">=", .50), ("contains_ci", ">=", .10),
                                   ("ingest_ms", "<=", 160), ("route_ms", "<=", 33)):
                timing = key.endswith("_ms")
                value = rate(valid, key, median if timing else fmean)
                gray = key in ("hit@64", "hit@16") and value is not None and value >= (
                    .60 if key == "hit@64" else .40)
                report.check("path_a", label, key, value, op, bound, "ms" if timing else "rate",
                             raw=None if timing else counts(valid, key), hold=gray,
                             incomplete=len(valid) != len(data))
                if key == "hit@64":
                    report.checks["path_a"][-1]["rerank_trigger"] = details["rerank_trigger"]
            report.check("path_a", label, "semantic gain vs " + null, difference(cmp["mean_diff"], 0),
                         ">", 3, "pp", incomplete=not cmp["complete"])
    for label in sorted(fresh ^ ku):
        if label in fresh:
            report.check("path_a", label, "KU net loss", None, "<=", 2, "questions", raw="0/78 matched")
        else:
            report.check("path_a", label, "fresh hit@16", None, ">=", .60, "rate")


def both_worlds(rows):
    """Reduce repeated pair outcomes once, or reconstruct from two exact answers."""
    outcomes = []
    for (pair,), pair_rows in groups(rows, "pair_id").items():
        if pair is None:
            return []
        if any(r.get("world") is not None for r in pair_rows):
            if len(pair_rows) != 2 or len({r.get("world") for r in pair_rows}) != 2:
                return []
        values = {r.get("both_world_exact") for r in pair_rows}
        if len(values) == 1 and None not in values:
            value = values.pop()
        elif len(pair_rows) == 2 and all(r.get("exact") is not None for r in pair_rows):
            value = int(all(r["exact"] for r in pair_rows))
        else:
            return []
        outcomes.append(dict(both_world_exact=value))
    return outcomes


def live(row):
    return (row.get("is_live", True) and not row.get("historical")
            and row.get("query_kind") not in ("initial", "historical"))


def path_b(report, rows):
    density = groups(rows, *B_PANEL, "arm")
    fixed, controls, heldout, high_load = set(), set(), False, False
    for panel in groups(rows, *B_PANEL).values():
        arms = arms_by_name(panel)
        for arm, data in arms.items():
            label = describe(data[0], *B_PANEL, "arm")
            observe(report, label, data, ("linked_payload_hit", "both_world_exact", "stale_copy_rate",
                                           "exact", "payload_perm_route_changes", "live_hit", "initial_hit",
                                           "directive_detected", "heading_detected", "active_and_directive_hit",
                                           "stale_included", "ingest_ms", "route_ms"))
        row = panel[0]
        if row.get("k") != 1:
            continue
        data = arms.get("B3_public_binding", [])
        label = describe(row, *B_PANEL)
        valid = ok(data)
        if data and "B4_shuffled_binding" in arms:
            report.compare(label + " B3 vs B4", data, arms["B4_shuffled_binding"],
                           "linked_payload_hit", "pair_id")
        if not data and not any(a in arms for a in ("B6_erased_state", "B7_swapped_state")):
            continue
        n = row.get("num_records")
        incomplete = len(valid) != len(data)
        transfer = row["suite"] == "heldout_wording" or row.get("grammar") == "heldout_wording"
        if transfer:
            heldout = True
            report.check("path_b", label, "held-out correct link", rate(valid, "linked_payload_hit"),
                         ">=", .80, "rate", incomplete=incomplete, raw=counts(valid, "linked_payload_hit"))
        if row.get("length") == 262144 and n == 512:
            high_load = True
            report.check("path_b", label, "N=512 correct link", rate(valid, "linked_payload_hit"),
                         ">=", .80, "rate", incomplete=incomplete, raw=counts(valid, "linked_payload_hit"))
            key = tuple(row.get(k) for k in B_PANEL[:-2]) + (128, 1, "B3_public_binding")
            cmp = report.compare(label + " vs N=128", data, density[key], "linked_payload_hit",
                                 "pair_id", density=True)
            report.check("path_b", label, "N=128 to 512 drop", difference(0, cmp["mean_diff"]),
                         "<=", 10, "pp", incomplete=not cmp["complete"])
        if transfer or n not in (None, 32):
            if any(r.get("payload_perm_route_changes") is not None for r in valid):
                report.check("path_b", label, "payload_perm_route_changes",
                             rate(valid, "payload_perm_route_changes", sum), "==", 0, "changes",
                             incomplete=incomplete)
            continue
        cell = (row["suite"].removesuffix("_evicted").removesuffix("_retained"), row["length"])
        if data:
            fixed.add(cell)
            for metric, op, bound in (("linked_payload_hit", ">=", .95), ("both_world_exact", ">=", .90),
                                      ("stale_copy_rate", "<=", .01), ("payload_perm_route_changes", "==", 0)):
                paired = both_worlds(valid) if metric == "both_world_exact" else valid
                changes = metric == "payload_perm_route_changes"
                value = rate(paired, metric, sum if changes else fmean)
                report.check("path_b", label, metric, value, op, bound, "changes" if changes else "rate",
                             raw=None if changes else counts(paired, metric), incomplete=incomplete)
        if "evicted" in row["suite"]:
            controls.add(cell)
            expected = Counter(identity(r, "pair_id") for r in valid if live(r))
            for arm, key, bound in (("B6_erased_state", "both_world_exact", 0),
                                    ("B7_swapped_state", "exact", .05)):
                control = [r for r in arms.get(arm, []) if live(r)]
                actual = Counter(identity(r, "pair_id") for r in ok(control))
                matched = expected == actual and None not in actual and all(n == 1 for n in actual.values())
                if not matched:
                    report.issues.append(f"{label} {arm} missing, duplicate or unmatched live controls")
                trials = both_worlds(ok(control)) if bound == 0 else ok(control)
                report.check("path_b", label, f"{arm} live {key}", rate(trials, key),
                             "<=", bound, "rate", raw=counts(trials, key),
                             incomplete=not matched or len(ok(control)) != len(control))
    if not fixed and rows:
        report.check("path_b", describe(rows[0], *COMMON) + " fixed grammar K=1",
                     "linked_payload_hit", None, ">=", .95, "rate")
    for cell in sorted(fixed - controls, key=str):
        for arm, threshold in (("B6_erased_state", 0), ("B7_swapped_state", .05)):
            report.check("path_b", str(cell), arm, None, "<=", threshold, "rate")
    if rows and not heldout:
        report.check("path_b", describe(rows[0], *COMMON) + " heldout_wording",
                     "correct link", None, ">=", .80, "rate")
    if rows and not high_load:
        report.check("path_b", describe(rows[0], *COMMON) + " 262K",
                     "N=512 correct link", None, ">=", .80, "rate")


def geometry(report, rows):
    # Each contrast needs the same reader and seed at both lengths. Keep the
    # per-length estimates separate so a reversal cannot be averaged away.
    for panel in groups(rows, *COMMON, "suite").values():
        by_length = groups(panel, "length")
        for length in (16384, 65536):
            arms = arms_by_name(by_length[length,])
            context = f"{describe(panel[0], *COMMON, 'suite')} length={length}"
            for arm, data in arms.items():
                observe(report, f"{context} {arm}", data, ("exact", "joint_coverage", "n_runs",
                        "fragments_per_session", "distractor_pages", "final_support_distance"))
            for arm in ("D", *PLACEBOS):
                label = f"{context} Gsafe vs {arm}"
                cmp = report.compare(label, arms.get("Gsafe", []), arms.get(arm, []),
                                     "exact", "pair_id", geometry=True)
                if cmp["invalid_geometry"]:
                    report.check("geometry", label, "matching inputs", 0, "==", 1)
                gain = difference(cmp["mean_diff"], 0)
                lower = difference(cmp["ci_lo"], 0)
                incomplete = not cmp["complete"]
                if length == 16384:
                    report.check("geometry", label, "gain", gain, ">=", 3, "pp", incomplete=incomplete)
                    report.check("geometry", label, "95% CI lower bound", lower, ">", 0, "pp",
                                 incomplete=incomplete, hold=gain is not None and gain >= 3)
                else:
                    report.check("geometry", label, "replication gain", gain, ">", 0, "pp",
                                 incomplete=incomplete)
                if arm in PLACEBOS and gain is not None:
                    report.check("geometry", label, "distinct layouts", cmp["distinct_from_true_seam"],
                                 ">", 0, "items", incomplete=incomplete)
                    tied = abs(gain) <= 1
                    report.retired |= tied and not incomplete
                    report.check("geometry", label, "placebo separation", abs(gain), ">", 1, "pp",
                                 incomplete=incomplete)


def read_probe(report, rows):
    for panel in groups(rows, "seed", "length", "checkpoint", "steps").values():
        arms = arms_by_name(panel)
        label = describe(panel[0], "seed", "length", "checkpoint", "steps")
        for arm, data in arms.items():
            observe(report, f"{label} {arm}", data, ("target_acc_mean", "collateral_acc_mean",
                    "q6_margin", "q7_margin", "identical_gates", "identical_writes"))

        def score(arm, field):
            data = arms.get(arm, [])
            return rate(ok(data), field) if len(data) == 1 else None

        write = "write_key_read"
        for control in ("native", "shuffled_write_key"):
            gain = difference(score(write, "target_acc_mean"), score(control, "target_acc_mean"))
            report.check("t6", label, f"{write} gain vs {control}", gain, ">=", 5, "pp")
            for key in ("q6_margin", "q7_margin"):
                if any(key in r for r in panel):
                    value, baseline = score(write, key), score(control, key)
                    delta = value - baseline if value is not None and baseline is not None else None
                    report.check("t6", label, f"{key} vs {control}", delta, ">", 0)
        drop = difference(score("native", "collateral_acc_mean"), score(write, "collateral_acc_mean"))
        report.check("t6", label, "collateral drop vs native", drop, "<=", 1, "pp")
        for key in ("identical_gates", "identical_writes"):
            if any(key in r for r in panel):
                report.check("t6", label, key, rate(ok(panel), key, min), "==", 1,
                             incomplete=len(ok(panel)) != len(panel))
        for arm in T6_ARMS:
            data = arms.get(arm, [])
            if len(data) != 1 or not ok(data):
                report.issues.append(f"{label} expected one ok {arm} result")
                report.check("t6", label, f"{arm} valid rows", len(ok(data)), "==", 1, incomplete=True)


SERVING_PANEL = (*COMMON, "suite", "ku_policy", "length", "mode", "gpu_uuid", "layer_boundary")
NATIVE_LIMIT = 32768
QUALITY = {"longmemeval_ku": ("ans_substr", "question_id"), "nolima": ("contains_ci", "exp_id")}


def serving_arm(report, arm, rows, metric):
    row = rows[0]
    valid = ok(rows)
    label = describe(row, *SERVING_PANEL, "arm")
    # Pooled fixed-token samples come from the arm summary. Never take a
    # percentile of per-item percentiles or time the natural-EOS quality pass.
    perf = row.get("serving_summary", {}).get(arm, row)
    pooled = perf.get("pooled", {}) if valid else {}
    ttft = pooled.get("cold_ttft_ms", {})
    total = first(pooled, "cold_total_32tok_ms", "cold_32tok_ms") or {}
    n = perf.get("n_requests") if valid else None
    if n is None:
        n = ttft.get("n")
    suppressed = bool(perf.get("p95_suppressed") or row.get("p95_suppressed")
                      or ttft.get("p95_suppressed") or (n is not None and n < 16))
    shared = perf.get("shared_archive") or {}
    amortized = perf.get("amortized_ms") or shared.get("amortized_ms") or {}
    if not valid or shared.get("status", "ok") != "ok":
        amortized = {}
    byte_max = {}
    if valid:
        for sample in [*valid, perf, shared]:
            fields = {k: value for k, value in sample.items() if k.endswith("_bytes")}
            fields.update(sample.get("bytes") or {})
            for k, value in fields.items():
                if number(value) is not None:
                    byte_max[k] = max(value, byte_max.get(k, 0))
    pairs = both_worlds(valid) if metric == "exact" else []
    result = dict(context=label, n=len(rows), ok=len(valid), arm=arm, n_requests=n,
                  quality=rate(valid, metric), both_world=rate(pairs, "both_world_exact"),
                  cold_ttft_ms=ttft.get("p50"), cold_32tok_ms=total.get("p50"),
                  p95_cold_ttft_ms=None if suppressed else ttft.get("p95"),
                  p95_suppressed=suppressed, bytes=byte_max,
                  amortized_ms={str(q): amortized.get(str(q)) for q in (1, 8, 32)},
                  complete=(len(valid) == len(rows) and not perf.get("failures")
                            and shared.get("status", "ok") == "ok"),
                  timing_panel_hash=row.get("timing_panel_hash"))
    for problem in perf.get("failures", []):
        status = problem.get("status", "missing_status")
        report.statuses[status] += 1
        report.issues.append(f"{label} {problem.get('phase')} {problem.get('cohort_id')} "
                             f"{status} {problem.get('error', '')}")
    if shared and shared.get("status") != "ok":
        status = shared.get("status", "missing_status")
        report.statuses[status] += 1
        report.issues.append(f"{label} shared archive {status} {shared.get('error', '')}")
    report.serving.append(result)
    observe(report, label, rows, (metric,))
    if metric == "ans_substr":
        for cohort in ("complete", "partial", "absent"):
            subset = [r for r in rows if r.get("evidence_cohort") == cohort]
            observe(report, f"{label} evidence_cohort={cohort}", subset, (metric,), evidence_cohort=cohort)
    return result


def serving(report, rows):
    for panel in groups(rows, *SERVING_PANEL).values():
        config = panel[0]
        metric, cluster = QUALITY.get(config["suite"], ("exact", "pair_id"))
        donor = config["mode"] == "suffix_donor"
        section = "suffix_18" if donor else "serving"
        baseline = "fresh" if donor else "native_full_kv"
        arms = arms_by_name(panel)
        stats = {arm: serving_arm(report, arm, data, metric) for arm, data in arms.items()}
        if not donor and config["length"] > NATIVE_LIMIT:
            for control in ("idf_D", "sink_heavy_hitter_eviction", "local_block_layer2_adapt"):
                if "idf_Gsafe" in arms and control in arms:
                    label = stats["idf_Gsafe"]["context"] + " vs " + control
                    cmp = report.compare(label, arms["idf_Gsafe"], arms[control], metric, cluster)
                    cmp["section"] = "long_context"
            continue
        ref = stats.get(baseline, {})
        if set(arms) == {baseline}:
            report.check(section, ref["context"], "candidate arm count", None, ">=", 1)
        for arm, s in stats.items():
            if arm == baseline:
                continue
            label = s["context"] + " vs " + baseline
            cmp = report.compare(label, arms[arm], arms.get(baseline, []), metric, cluster)
            unmatched = s["timing_panel_hash"] != ref.get("timing_panel_hash")
            if unmatched:
                report.issues.append(f"{label} timing panel mismatch")
            incomplete = not (ref.get("complete") and s["complete"] and cmp["complete"]) or unmatched
            if donor:
                model = str(config.get("model") or "")
                if not re.search(r"(?<![\d.])3[bB](?![A-Za-z0-9])", model):
                    report.issues.append(f"{label} requires a confirmed 3B reader")
                    incomplete = True
                if config.get("layer_boundary") != 18:
                    report.check(section, label, "layer boundary", config.get("layer_boundary"), "==", 18)
                data = ok(arms[arm])
                report.check(section, label, "item accuracy", s["quality"], ">=", .99, "rate",
                             raw=counts(data, metric), incomplete=s["ok"] != s["n"])
                report.check(section, label, "both-world accuracy", s["both_world"], ">=", .98, "rate",
                             raw=counts(both_worlds(data), "both_world_exact"), incomplete=s["ok"] != s["n"])
                relative = ratio(s["amortized_ms"]["8"], ref.get("amortized_ms", {}).get("8"))
                report.check(section, label, "Q=8 latency reduction", difference(1, relative),
                             ">=", 15, "%", incomplete=incomplete)
            else:
                for key, name, threshold in (("cold_ttft_ms", "cold TTFT speedup", 3),
                                             ("cold_32tok_ms", "cold 32-token speedup", 1.5)):
                    report.check(section, label, name, ratio(ref.get(key), s[key]), ">=", threshold,
                                 "×", incomplete=incomplete)
                report.check(section, label, "quality loss", difference(0, cmp["mean_diff"]),
                             "<=", 2, "pp", incomplete=not cmp["complete"])
                diff = None
                if ref.get("p95_cold_ttft_ms") is not None and s["p95_cold_ttft_ms"] is not None:
                    diff = s["p95_cold_ttft_ms"] - ref["p95_cold_ttft_ms"]
                report.check(section, label, "p95 cold TTFT change", diff, "<", 0, "ms",
                             incomplete=incomplete)


def traces(document):
    """Unpack the T6 length/arm table and the row-oriented path runners."""
    if isinstance(document, list):
        yield from document
    elif "eval_results" in document:
        for length, cell in document["eval_results"].items():
            for arm, metrics in cell.get("arms", cell).items():
                if arm in T6_ARMS:
                    yield dict(length=int(length), arm=arm, metrics=metrics,
                               status=metrics.get("status", document.get("status")))
    elif "rows" in document or "traces" in document:
        yield from document.get("rows", document.get("traces"))
    else:
        yield document


def normalize(config, trace, source):
    # Flatten only the trace namespaces. Never fill a missing outcome from a
    # run-level mean, or allow metric metadata to replace an explicit status.
    metadata = (*A_PANEL, *B_PANEL, "arm", "path", "mode", "model_tag", "model_path", "seq_len",
                "eval_len", "eval_lens", "checkpoint", "steps", "gpu_uuid", "layer_boundary",
                "timing_panel_hash", "serving_summary", "pooled", "shared_archive", "amortized_ms",
                "p95_suppressed", "n_requests", "shuffled_arm", "model_bytes", "encoder_weight_bytes")
    row = {k: config[k] for k in metadata if k in config}
    for field in ("metrics", "timings", "meta", "stratification"):
        row.update(trace.get(field) or {})
    row.update(trace)
    arm = first(row, "branch", "arm")
    if arm in ("all_gap_after_sink", "all_gap_before_tail"):
        arm = arm.replace("all_gap", "Gsafe_gap")
    length = first(row, "length", "eval_len", "seq_len", "eval_lens")
    if isinstance(length, list):
        length = length[0] if len(length) == 1 else None
    suite = row.get("suite", "")
    if suite == "ku":
        suite = "longmemeval_ku"
    status = trace.get("status") or "missing_status"
    if status == "ok" and config.get("status") not in (None, "ok"):
        status = config["status"]
    if status == "ok" and trace.get("error"):
        status = "error"
    row.update(_source=source, status=status, suite=suite, arm=arm, length=length,
               model=first(row, "model", "model_path", "model_tag"),
               k=first(row, "k", "K", "effective_k"),
               exact=first(row, "exact_4digit", "exact", "item_exact"),
               both_world_exact=first(row, "both_world_exact", "paired_both_worlds_exact"),
               stale_copy_rate=first(row, "stale_copy_rate", "stale_copy"),
               ku_policy=first(row, "ku_policy", "policy"))
    row["hit@16"] = first(row, "any_page_hit@16", "hit@16")
    if arm in T6_ARMS:
        row["mode"] = "t6"
    elif str(arm).startswith("B") or row.get("path") == "B":
        row["mode"] = "path_b"
    elif str(arm).startswith("A") or row.get("path") == "A":
        row["mode"] = "path_a"
    elif not row.get("mode") and arm in ("D", "Gsafe", *PLACEBOS, "X64", "Y64", "Y", "C"):
        row["mode"] = "geometry"
    return row


def audit_panel(report, name, config, rows):
    """Catch common omissions that an arm-to-arm join alone cannot detect."""
    def expect(section, panel, actual, expected):
        if actual == expected:
            return
        report.issues.append(f"{name} {panel} expected {expected} rows, found {actual}")
        if expected > actual:
            report.statuses["missing"] += expected - actual
        if section is not None:
            report.check(section, f"{name} {panel}", "row count", actual, "==", expected, incomplete=True)

    if config.get("probe") == "t6_read_probe":
        lengths = Counter(r["length"] for r in rows)
        for length in config.get("eval_lens", []):
            expect("t6", f"length={length}", lengths[length], len(T6_ARMS))
        return
    arms = config.get("arms") or list(arms_by_name(rows))
    if config.get("path") == "A" and config.get("loaded_items") is not None:
        expected = config["loaded_items"] + len(config.get("audit", {}).get("skipped_question_ids", []))
        counts = Counter(r["arm"] for r in rows)
        for arm in arms:
            expect("path_a", arm, counts[arm], expected)
    if config.get("cells") and config.get("eval_pairs"):
        counts = Counter((r["length"], r.get("num_records"), r["k"], r["arm"]) for r in rows)
        for length, records in config["cells"]:
            for k in config.get("k_values", []):
                for arm in arms:
                    if config["suite"] == "heldout_wording" and arm in ("B6_erased_state", "B7_swapped_state"):
                        continue  # These arms omit historical trials by design.
                    key = (length, records, k, arm)
                    expect("path_b", f"{arm} length={length} N={records} K={k}", counts[key],
                           2 * config["eval_pairs"])
    mode = config.get("mode")
    if mode in ("serving", "geometry", "suffix_donor"):
        section = "suffix_18" if mode == "suffix_donor" else mode
        counts = Counter((r["length"], r["arm"]) for r in rows)
        for audit in config.get("audit", []):
            for arm in arms:
                length = audit["length"]
                gate = None if mode == "serving" and length > NATIVE_LIMIT else section
                expect(gate, f"{arm} length={length}", counts[length, arm], audit["n_items"])


def load_rows(report, path, name):
    document = json.loads(path.read_text(encoding="utf-8"))
    assert_finite_json(document, name)
    config = {}
    if isinstance(document, dict):
        for key in ("args", "config", "plan"):
            config.update(document.get(key) or {})
        config.update({k: v for k, v in document.items() if k not in
                       ("rows", "traces", "eval_results", "route_manifest", "metrics", "timings")})
    rows = []
    for i, trace in enumerate(traces(document)):
        source = f"{name}[{i}]"
        if not isinstance(trace, dict):
            report.issues.append(f"{source} missing trace")
            report.statuses["missing"] += 1
            continue
        row = normalize(config, trace, source)
        status = row["status"]
        report.statuses[status] += 1
        if status != "ok":
            report.issues.append(f"{source} {describe(row, 'arm', 'length', 'cohort_id')} "
                                 f"{status} {row.get('error') or row.get('reason') or ''}".rstrip())
        if not row.get("arm") or not row.get("length") or row.get("mode") not in (
                "path_a", "path_b", "geometry", "serving", "suffix_donor", "t6"):
            report.issues.append(f"{source} missing arm, length or recognized mode")
            continue
        rows.append(row)
    if not rows:
        report.issues.append(f"{name} no result rows")
        if config.get("status") not in (None, "ok"):
            report.statuses[config["status"]] += 1
    if not config.get("dry_run") and config.get("status") != "dry_run":
        audit_panel(report, name, config, rows)
    return rows


def aggregate(results_dir=ROOT / "results", *, n_boot=10000, seed=401, exclude=()):
    report = Report(n_boot, seed)
    results_dir = Path(results_dir)
    files, rows = [], []
    excluded = {Path(p).resolve() for p in exclude}
    for path in sorted(results_dir.rglob("*.json")):
        if path.resolve() in excluded or path.name == "01_wave4_summary.json":
            continue
        name = str(path.relative_to(results_dir))
        if name.endswith(".routes.json"):
            # Frozen IDF route manifests have no outcomes or statuses.
            assert_finite_json(json.loads(path.read_text(encoding="utf-8")), name)
            if not path.with_name(path.name.removesuffix(".routes.json") + ".json").exists():
                report.issues.append(f"{name} missing corresponding run result")
            continue
        files.append(name)
        rows.extend(load_rows(report, path, name))
    if not files:
        report.issues.append(f"No run JSON found in {results_dir}")
    modes = groups(rows, "mode")
    path_a(report, modes["path_a",])
    for panel in groups(modes["path_b",], *COMMON).values():
        path_b(report, panel)
    geometry(report, modes["geometry",])
    serving(report, modes["serving",] + modes["suffix_donor",])
    read_probe(report, modes["t6",])
    return report.summary(files)


def fmt(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def markdown(summary):
    lines = ["# Wave 4 scoreboard", "",
             f"{len(summary['files'])} runs · {summary['n_boot']:,} paired bootstrap draws · "
             f"seed {summary['seed']} · percentile 95% CIs", "",
             "Row statuses — " + (", ".join(f"{k}={v}" for k, v in summary["statuses"].items())
                                  or "no rows"), "",
             "Rates are fractions. pp denotes percentage points. A dash means unavailable. "
             "Incomplete joins show matched estimates only. Ingest and route times are medians.", ""]

    def table(headers, rows):
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("|" + "---|" * len(headers))
        lines.extend("| " + " | ".join(map(fmt, row)) + " |" for row in rows)
        lines.append("")

    for section, gate in summary["gates"].items():
        lines.extend([f"## {SECTIONS[section]} — {gate['status']}", ""])
        if not gate["checks"]:
            lines.extend(["Missing gate inputs.", ""])
            continue
        if section == "geometry" and summary["seam_explanation_retired"]:
            lines.extend(["**Seam explanation retired** — a placebo is within 1 pp.", ""])
        checks = []
        for c in gate["checks"]:
            metric = c["metric"]
            if "rerank_trigger" in c:
                metric += f" (rerank trigger {fmt(c['rerank_trigger'])})"
            checks.append((c["context"], metric, c["observed"], c["raw"],
                           f"{c['op']} {fmt(c['threshold'])}", c["unit"], c["status"]))
        table(("Panel", "Metric", "Observed", "k/n", "Threshold", "Unit", "Decision"), checks)

    lines.extend(["## Paired contrasts", ""])
    contrasts, long_context = [], []
    for cmp in summary["comparisons"]:
        rows = long_context if cmp.get("section") == "long_context" else contrasts

        def add(stats, unit):
            n = stats["n"]
            raw = f"{stats['candidate_k']}/{n} vs {stats['reference_k']}/{n}" if "candidate_k" in stats else None
            rows.append((cmp["context"], cmp["metric"], unit, stats["n_clusters"], n, raw,
                         stats["mean_diff"], stats["ci_lo"], stats["ci_hi"], stats["net_fixes"],
                         stats["net_regressions"], "matched" if cmp["complete"] else "INCOMPLETE"))
        add(cmp, cmp["cluster"])
        if "book_sensitivity" in cmp:
            add(cmp["book_sensitivity"], "book_idx")
    headers = ("Contrast", "Metric", "Unit", "Clusters", "n", "k/n", "Mean diff", "CI low", "CI high",
               "Fixes", "Regressions", "Join")
    table(headers, contrasts)
    if long_context:
        lines.extend(["## Long-context serving contrasts", ""])
        table(headers, long_context)

    if summary["serving"]:
        lines.extend(["## Latency and amortization (ms)", ""])
        table(("Panel", "ok/total", "Timed n", "Quality", "Cold TTFT p50", "Cold TTFT p95", "Cold 32 p50",
               "Q=1", "Q=8", "Q=32"),
              ((s["context"], f"{s['ok']}/{s['n']}", s["n_requests"], s["quality"], s["cold_ttft_ms"],
                "suppressed" if s["p95_suppressed"] else s["p95_cold_ttft_ms"], s["cold_32tok_ms"],
                *(s["amortized_ms"][str(q)] for q in (1, 8, 32))) for s in summary["serving"]))
        lines.extend(["## Byte accounting (maximum per arm)", ""])
        keys = sorted({k for s in summary["serving"] for k in s["bytes"]})
        table(("Panel", *keys), ((s["context"], *(s["bytes"].get(k) for k in keys))
                                 for s in summary["serving"]))

    lines.extend(["## Cohorts", ""])
    cohorts = []
    for c in summary["cohorts"]:
        values = [f"{k}={fmt(v['value'])}" + (f" ({v['raw']})" if v["raw"] else "")
                  for k, v in c["metrics"].items()]
        if "rerank_trigger" in c:
            values.append(f"rerank trigger={fmt(c['rerank_trigger'])}")
        cohorts.append((c["context"], f"{c['ok']}/{c['n']}", ", ".join(values) or None))
    table(("Panel", "ok/total", "Metrics"), cohorts)
    lines.extend(["## Missing inputs and non-ok rows", ""])
    lines.extend(f"- {fmt(issue)}" for issue in summary["issues"])
    if not summary["issues"]:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--out-md", type=Path, default=ROOT / "01_wave4_scoreboard.md")
    parser.add_argument("--out-json", type=Path, default=ROOT / "01_wave4_summary.json")
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=401)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.n_boot < 1 or args.seed < 0 or args.out_md.resolve() == args.out_json.resolve():
        parser.error("Use positive n-boot, nonnegative seed and distinct output paths")
    summary = aggregate(args.results_dir, seed=args.seed, n_boot=args.n_boot, exclude=[args.out_json])
    data = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    score = markdown(summary)
    if args.dry_run:
        print(score, end="")
        return
    for path, text in ((args.out_json, data), (args.out_md, score)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
