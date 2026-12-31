#!/usr/bin/env python3
"""Reduce Wave 5 result files without loading a tokenizer, model or corpus.

Rates are fractions. Paired intervals use the locked resampling unit for each
panel. Missing observations cannot earn a pass.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from hegelkv.v4.w5.contracts import (
    BOOTSTRAP_RESAMPLES, CONFIRM_SEED, assert_finite_json, cluster_bootstrap_ci,
    exact_clopper_pearson_interval, exact_mcnemar_two_sided, holm_adjust,
    paired_bootstrap_ci,
)


def status(flags):
    values = list(flags)
    if any(v in (False, "FAIL") for v in values):
        return "FAIL"
    if not values or any(v in (None, "PENDING") for v in values):
        return "PENDING"
    return "PASS"


# Track 9A. Match questions before computing contrasts or clustering by family.
def _a_rate(rows, key):
    values = [r.get(key) for r in rows]
    if not values or None in values:
        return None
    if not all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in values):
        raise ValueError(f"Invalid fraction for {key}")
    return statistics.fmean(values)


def _a_index(rows, key="arm"):
    panels = defaultdict(dict)
    for row in rows:
        item = row["_item"]
        if item is None or item in panels[row[key]]:
            raise ValueError(f"Missing or duplicate 9A item in {row[key]}: {item}")
        panels[row[key]][item] = row
    return panels


def _a_matched(left, right, n):
    if len(left) != n or left.keys() != right.keys():
        return False
    for item, row in left.items():
        for key in ("model", "prefix_hash", "question_hash", "prompt_hash", "exp_id",
                    "book_idx", "evidence_cohort", "source_paired_hash"):
            if row.get(key) != right[item].get(key):
                raise ValueError(f"Unpaired 9A inputs for {item}, mismatched {key}")
    return True


def _a_dev(rows):
    if len({(r["split"], r["_item"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate S6 development observations")
    pool, hit = (_a_rate(rows, k) for k in ("hit@64", "hit@16"))
    union, gain = (_a_rate(rows, k) for k in ("_d1_union", "_d1_gain"))
    gates = {
        "pool_at_64": None if pool is None else pool >= .60,
        "hit_at_16": None if hit is None else hit >= .45,
        "d1_union": None if union is None else union >= .75,
        "d1_gain": None if gain is None else gain >= .10,
    }
    panels = Counter(r["split"] for r in rows)
    # The archived W4 development and placement panels contain 100 items each.
    complete = panels == {"dev_w3": 100, "fresh_confirm_w4": 100} or panels == {"combined_dev": 200}
    return dict(status=status(gates.values()) if complete else "PENDING", gates=gates,
                s6_status=status([gates["pool_at_64"], gates["hit_at_16"]]) if complete else "PENDING",
                n=len(rows), panels=dict(panels), s6_pool_at_64=pool, s6_hit_at_16=hit,
                stop_large_generation=None if pool is None else pool < .60,
                ranking_failure=None if None in (pool, hit) else pool >= .60 and hit < .45,
                d1_eligibility=status([gates["d1_union"], gates["d1_gain"]]) if complete else "PENDING",
                e2_plus_nohalo_bge_pool_union_rate=union,
                new_support_over_e2_pp=None if gain is None else 100 * gain)


def _a_family(row):
    return str(row.get("base_family") or row.get("exp_id") or "").removesuffix("Inv")


def _a_snapkv(candidate, snapkv, n):
    if not _a_matched(candidate, snapkv, n):
        return {"status": "PENDING"}
    result = {"n": n, "descriptive": True}
    for key in ("hit@16", "contains_ci"):
        if None in (_a_rate(candidate.values(), key), _a_rate(snapkv.values(), key)):
            continue
        families, books = defaultdict(list), defaultdict(list)
        diffs = []
        for item in sorted(candidate, key=str):
            row = candidate[item]
            diff = row[key] - snapkv[item][key]
            diffs.append(diff)
            families[_a_family(row)].append(diff)
            books[row.get("book_idx")].append(diff)
        stats = {"paired_ci": paired_bootstrap_ci(diffs)}
        if len(families) == 5 and "" not in families:
            stats["family_ci"] = cluster_bootstrap_ci(families)
            stats["leave_one_family_out"] = {
                family: cluster_bootstrap_ci({k: v for k, v in families.items() if k != family})
                for family in families
            }
        if None not in books:
            stats["book_ci"] = cluster_bootstrap_ci(books)
        result[key] = stats
    return result


def _a_placement(rows, *, crossover=None):
    arms = _a_index(rows)
    s6 = arms["S6"]
    n = 200 if crossover is None else 100
    metrics = ("hit@64", "hit@16", "full_needle_coverage@16", "contains_ci")
    table = {
        arm: dict(n=len(panel), **{k: _a_rate(panel.values(), k) for k in metrics})
        for arm, panel in arms.items() if panel
    }
    out = dict(status="PENDING", n=len(s6), arms=table, gates={},
               snapkv=_a_snapkv(s6, arms["legacy_snapkv"], n))
    if len(s6) != n:
        return out
    if crossover is not None:
        # No 200-item graduation claim on the descriptive 3B crossover. Compare
        # selectors within the reader, and verify the common source questions.
        originals = _a_index(crossover)
        reference = originals["S6"]
        same_items = s6.keys() <= reference.keys()
        if same_items:
            for i, row in s6.items():
                other = reference[i]
                if any(row.get(k) != other.get(k) for k in ("prefix_hash", "question_hash", "prompt_hash")):
                    same_items &= bool(row.get("source_span") and
                                       row["source_span"] == other.get("source_span"))
        paired = all(_a_matched(s6, arms[a], n) for a in ("S3", "legacy_snapkv", "D0_halo16"))
        families = {_a_family(row) for row in reference.values()}
        paired &= Counter(_a_family(r) for r in s6.values()) == {f: 20 for f in families}
        out.update(matched_1p5b=same_items, descriptive=True,
                   status=status([same_items]) if paired and len(reference) == 200 else "PENDING")
        if same_items:
            out["matched_1p5b_arms"] = {
                arm: {k: _a_rate([panel[i] for i in s6], k) for k in metrics}
                for arm, panel in originals.items() if arm in table and s6.keys() <= panel.keys()
            }
        if _a_matched(s6, arms["S3"], n) and None not in (
            table["S6"]["hit@16"], table["S3"]["hit@16"]
        ):
            out["s6_minus_s3"] = table["S6"]["hit@16"] - table["S3"]["hit@16"]
        return out

    gates = out["gates"]
    counts = {}
    for key, name, minimum in zip(metrics, ("hit_at_64", "hit_at_16", "full_coverage_at_16",
                                           "contains_ci"), (150, 120, 100, 20)):
        counts[key] = None if table["S6"][key] is None else sum(r[key] for r in s6.values())
        gates[name] = None if counts[key] is None else counts[key] >= minimum
    out["counts"] = counts
    gates.update(vs_s8=None, vs_s3=None, positive_families=None, second_step=None)
    for arm, gate, minimum in (("S8", "vs_s8", 20), ("S3", "vs_s3", 10)):
        if not _a_matched(s6, arms[arm], n) or None in (counts["hit@16"], table[arm]["hit@16"]):
            continue
        diffs = {i: r["hit@16"] - arms[arm][i]["hit@16"] for i, r in s6.items()}
        gates[gate] = sum(diffs.values()) >= minimum
        out["s6_minus_" + arm.lower()] = statistics.fmean(diffs.values())
        if arm == "S3":
            by_family = defaultdict(list)
            for item, diff in diffs.items():
                by_family[_a_family(s6[item])].append(diff)
            out["family_deltas"] = {k: statistics.fmean(v) for k, v in by_family.items()}
            out["positive_families"] = sum(sum(v) > 0 for v in by_family.values())
            out["family_counts"] = {k: len(v) for k, v in by_family.items()}
            if len(by_family) == 5 and "" not in by_family:
                gates["positive_families"] = out["positive_families"] >= 4
                out["s6_minus_s3_family_ci"] = cluster_bootstrap_ci(by_family)
    if _a_matched(s6, arms["S5"], n):
        deltas = {k: counts[k] - sum(r[k] for r in arms["S5"].values())
                  for k in ("hit@64", "hit@16", "contains_ci")
                  if None not in (counts[k], table["S5"][k])}
        out["s6_minus_s5"] = {k: v / n for k, v in deltas.items()}
        if len(deltas) == 3:
            gates["second_step"] = (max(deltas["hit@64"], deltas["hit@16"]) >= 10
                                    and deltas["contains_ci"] >= -2)
    out["graduation"] = status(v for k, v in gates.items() if k != "second_step")
    out["status"] = status(gates.values())
    return out


def _a_quantiles(values):
    if not values or None in values:
        return None
    if min(values) < 0:
        raise ValueError("Negative length or latency in 9A")
    return dict(zip(("p50", "p95"), map(float, np.quantile(values, [.5, .95]))))


def _a_latency(rows):
    report = {}
    for name, sample in (
        ("all", rows),
        ("strong", [r for r in rows if r.get("gate_strong") is True]),
        ("weak", [r for r in rows if r.get("gate_strong") is False]),
    ):
        report[name] = dict(n=len(sample), **{
            k: _a_quantiles([r.get(k) for r in sample]) for k in ("ingest_ms", "route_ms")
        })
    gates = {k: None if not report["all"][k] else report["all"][k]["p50"] <= limit
             for k, limit in (("ingest_ms", 160), ("route_ms", 33))}
    panels = Counter(r.get("split") for r in rows)
    complete = (panels in ({"placement_replication_w5": 200}, {"combined_dev": 200},
                           {"dev_w3": 100, "fresh_confirm_w4": 100})
                and all(r.get("length") == 16384 for r in rows)
                and report["strong"]["n"] > 0 and report["weak"]["n"] > 0
                and report["strong"]["n"] + report["weak"]["n"] == len(rows)
                and None not in gates.values())
    return dict(status=status(gates.values()) if complete else "PENDING", gates=gates, **report)


def _a_ku(panels):
    policies, gates, contrasts = {}, {}, {}
    targets = ("newest_16k", "newest_64k", "full")
    out = dict(policies=policies, gates=gates, default_deployment_blocked=None, paired_ci=None)
    for policy in (*targets, "fixed_pack"):
        arms = _a_index(panels[policy])
        s6 = arms["S6"]
        policies[policy] = summary = dict(n=len(s6), arms={})
        for arm, panel in arms.items():
            metrics = ("ans_substr", "token_f1", "ans_substr_num", "latest_rec", "all_evid_rec")
            summary["arms"][arm] = {k: _a_rate(panel.values(), k) for k in metrics}
        summary["lengths"] = _a_quantiles([r.get("prefix_len") for r in s6.values()])
        summary["hard_cap"] = next((r["_hard_cap"] for r in s6.values()), None)
        summary["evidence"] = dict(Counter(r.get("evidence_cohort", "unknown") for r in s6.values()))
        vs0 = policy + "_vs_s0" if policy != "fixed_pack" else "fixed_pack"
        for arm, gate, minimum in (("S0", vs0, 1), ("S2", policy + "_vs_s2", -2)):
            gates[gate] = None
            if not _a_matched(s6, arms[arm], 78):
                continue
            if any(summary["arms"][a]["ans_substr"] is None for a in ("S6", arm)):
                continue
            diffs = {i: r["ans_substr"] - arms[arm][i]["ans_substr"] for i, r in s6.items()}
            net = sum(diffs.values())
            summary["net_vs_" + arm.lower()] = net
            gates[gate] = net >= minimum
            if arm == "S0":
                contrasts[policy] = diffs
                if policy == "fixed_pack":
                    out["default_deployment_blocked"] = net <= -3
        gates[policy + "_f1"] = None
        if policy in contrasts:
            left, right = (summary["arms"][a]["token_f1"] for a in ("S6", "S0"))
            if None not in (left, right):
                summary["delta_f1"] = round(left - right, 14)
                gates[policy + "_f1"] = summary["delta_f1"] >= -.01
    gates["paired_ci_lo_gt_0"] = None
    if all(k in contrasts for k in targets):
        ids = contrasts["full"].keys()
        if any(contrasts[k].keys() != ids for k in contrasts):
            raise ValueError("Mismatched KU question IDs across policies")
        # Draw each question once per replicate, carrying all three cuts together.
        ci = paired_bootstrap_ci([statistics.fmean(contrasts[p][q] for p in targets)
                                  for q in sorted(ids, key=str)])
        out["paired_ci"] = ci
        gates["paired_ci_lo_gt_0"] = ci["lo"] > 0
        if "fixed_pack" in contrasts and contrasts["fixed_pack"].keys() != ids:
            raise ValueError("Mismatched KU fixed_pack question IDs")
    out["target_status"] = status(v for k, v in gates.items() if not k.startswith("fixed_pack"))
    out["status"] = status(gates.values())
    return out


def _a_halo(rows):
    groups = defaultdict(dict)
    for r in rows:
        key = (r["length"], r.get("alignment", r.get("placement")), r["halo"], r["shuffled"])
        item = r.get("base_index", r.get("case_id"))
        if item is None or item in groups[key]:
            raise ValueError(f"Missing or duplicate halo probe in {key}")
        groups[key][item] = r
    table, effects = [], []
    for (length, alignment, halo, shuffled), probes in sorted(groups.items()):
        sample = probes.values()
        extra = {}
        for key in ("center_score", "center_score_delta", "gold_rank", "best_neighbor_rank",
                    "duplicate_adjacent_hits", "n_gold_pages"):
            if all(r.get(key) is not None for r in sample):
                extra[key] = statistics.fmean(r[key] for r in sample)
        table.append(dict(length=length, alignment=alignment, halo=halo, shuffled=shuffled,
                          n=len(probes), hit=_a_rate(sample, "hit@16"),
                          coverage=_a_rate(sample, "full_coverage@16"),
                          neighbor_only=_a_rate(sample, "neighbor_only_capture"), **extra))
    refs = groups.get((16384, "centered", 0, False), {})
    complete = len(refs) == 100 and len(groups) == 16 and all(
        panel.keys() == refs.keys() for panel in groups.values())
    wrong_page, boundary = [], []
    for length in (16384, 65536):
        gains = {}
        for alignment in ("centered", "split"):
            for shuffled in (False, True):
                a, b = (groups[length, alignment, h, shuffled] for h in (16, 0))
                if not a or a.keys() != b.keys():
                    complete = False
                    continue
                neighbor = statistics.fmean(a[i]["neighbor_only_capture"] -
                                             b[i]["neighbor_only_capture"] for i in a)
                transferred = sum(a[i]["neighbor_only_capture"] and not b[i]["hit@16"]
                                  and not b[i]["neighbor_only_capture"] for i in a)
                gain = statistics.fmean(a[i]["hit@16"] - b[i]["hit@16"] for i in a)
                coverage = statistics.fmean(a[i]["full_coverage@16"] -
                                             b[i]["full_coverage@16"] for i in a)
                transfer = transferred / len(a)
                effects.append(dict(length=length, alignment=alignment, shuffled=shuffled,
                                    delta_neighbor_only=neighbor, delta_hit=gain,
                                    delta_full_coverage=coverage, center_miss_transfer=transfer,
                                    center_miss_to_new_neighbor_only=transferred))
                if not shuffled:
                    gains[alignment] = coverage
                    wrong_page.append(transfer >= .05)
        if len(gains) == 2:
            boundary.append(gains["split"] > 0 >= gains["centered"])
    return dict(status="PASS" if complete else "PENDING", table=table, effects=effects,
                wrong_page_attribution=any(wrong_page) if complete else None,
                cross_boundary_context=any(boundary) if complete else None)


def _a_reader(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["model"], row["arm"]].append(row)
    conditions = ("natural", "replaced_miss", "forced_needle_only", "forced_evidence_plus_neutral")
    models = {model for model, _ in groups}
    complete = len(models) == 2 and len(groups) == 2 * len({arm for _, arm in groups})
    panels, common = {}, None
    reference = None
    manifests = {}
    for group, sample in groups.items():
        panels[group] = data = _a_index(sample, "condition")
        ids = data["natural"].keys()
        full = {i for i, r in data["natural"].items() if r.get("full_needle_coverage@16")}
        common = full if common is None else common & full
        reference = ids if reference is None else reference
        arm = group[1]
        signatures = {i: (r.get("source_paired_hash"), r.get("prompt_hash"))
                      for i, r in data["natural"].items()}
        if arm in manifests and manifests[arm] != signatures:
            raise ValueError(f"Readers did not replay the same {arm} manifest")
        manifests[arm] = signatures
        complete &= (len(ids) == 100 and ids == reference and all(
            _a_matched(data["natural"], data[c], 100) for c in conditions))
    table, flags = [], []
    for (model, arm), data in panels.items():
        natural = data["natural"]
        if any(data[c].keys() != natural.keys() for c in conditions):
            complete = False
            continue
        full = {i for i, r in natural.items() if r.get("full_needle_coverage@16")}
        strata = {"all": natural.keys(), "complete": full,
                  "incomplete": natural.keys() - full, "common_complete": common}
        for name, ids in strata.items():
            for metric in ("contains_ci", "em_ci"):
                rates = {c: _a_rate([data[c][i] for i in ids], metric) for c in conditions}
                table.append(dict(model=model, arm=arm, metric=metric, stratum=name,
                                  n=len(ids), **rates))
        rates = {c: _a_rate(data[c].values(), "contains_ci") for c in conditions}
        if None in rates.values():
            complete = False
            continue
        neutral = round(rates["forced_evidence_plus_neutral"] - rates["replaced_miss"], 14)
        flags.append(dict(model=model, arm=arm, neutral_minus_replaced=neutral,
                          isolated_minus_natural=rates["forced_needle_only"] - rates["natural"],
                          presentation_interference=neutral >= .05,
                          reader_limitation=rates["forced_needle_only"] < .10))
    return dict(status="PASS" if complete else "PENDING", table=table, effects=flags,
                reader_limitation=any(r["reader_limitation"] for r in flags) if complete else None,
                presentation_interference=any(r["presentation_interference"] for r in flags)
                if complete else None)


def _a_rows(result):
    # Unpack the W4 metrics/timings embedded in B1's per-item traces.
    for raw in result.get("rows", []):
        row = {**(raw.get("metrics") or {}), **(raw.get("timings") or {}), **raw}
        for key in ("model", "model_path", "suite", "split", "split_kind", "ku_policy", "mode",
                    "reader_layout", "eval_lens", "eval_len", "skip_reader", "crossover_n"):
            row.setdefault(key, result.get(key))
        if row.get("reader_layout") == "D" or row.get("status", "ok") != "ok":
            continue
        row["model"] = str(row["model"] or row["model_path"] or "unknown")
        row["split"] = row["split"] or row["split_kind"]
        row["length"] = row.get("length") or row.get("seq_len") or row["eval_len"] or row["eval_lens"]
        row["_item"] = next((row[k] for k in ("question_id", "item_id", "item_index", "cohort_id")
                             if row.get(k) is not None), None)
        yield row


def reduce_9a(results):
    placement, crossover, dev, halo, reader = [], [], [], [], []
    ku = defaultdict(list)
    for result in results:
        for row in _a_rows(result):
            if row["mode"] == "halo":
                halo.append(row)
                continue
            if row["mode"] == "reader_bottleneck":
                reader.append(row)
                continue
            if row["suite"] == "longmemeval_ku" and not row["skip_reader"]:
                policy = row["ku_policy"]
                row["_hard_cap"] = (result.get("audit") or {}).get("hard_cap")
                if policy == "newest_complete_chronological":
                    policy = {16384: "newest_16k", 65536: "newest_64k"}.get(row["length"])
                if policy == "full_authorized_history":
                    policy = "full"
                if policy != "fixed_pack" or row["length"] == 16384:
                    ku[policy].append(row)
            if row["suite"] != "nolima" or row["length"] != 16384:
                continue
            if row["split"] == "placement_replication_w5" and not row["skip_reader"]:
                is_cross = "3b" in row["model"].lower() or row["crossover_n"] == 100
                (crossover if is_cross else placement).append(row)
            elif (row["split"] in ("dev_w3", "fresh_confirm_w4", "combined_dev")
                  and row["arm"] == "S6" and row["skip_reader"] is not False):
                e2, dense = row.get("e2_hit_at_64"), row.get("nohalo_bge_hit_at_64")
                if None not in (e2, dense):
                    row.update(_d1_union=e2 or dense, _d1_gain=dense and not e2)
                else:
                    screen = result.get("dev_screen") or {}
                    row["_d1_union"] = screen.get("e2_plus_nohalo_bge_pool_union_rate")
                    gain = screen.get("new_support_over_e2_pp")
                    row["_d1_gain"] = None if gain is None else gain / 100
                dev.append(row)
    timings = [r for r in placement if r["arm"] == "S6"] if placement else dev
    return dict(dev_screen=_a_dev(dev), placement=_a_placement(placement),
                crossover=_a_placement(crossover, crossover=placement), ku=_a_ku(ku),
                halo=_a_halo(halo), reader_bottleneck=_a_reader(reader),
                latency=_a_latency(timings))


# Track 9B. Natural EOS quality and fixed-token timing have different denominators.
_B_LENGTHS = (16384, 65536, 262144)
_B_ARMS = ("M1_K1", "M2_K2", "M3_K16_neutral", "M4_K16_competing", "M5_K16_masked_competing")
_B_ERRORS = ("designated_stale", "other_displayed_code", "unseen_code", "malformed")


def _b_count(values, *, binomial=True):
    if not values or any(v not in (0, 1) for v in values):
        raise ValueError("Expected nonempty binary R6 outcomes")
    k, n = int(sum(values)), len(values)
    result = dict(k=k, n=n, rate=k / n)
    if binomial:
        result["ci95"] = list(exact_clopper_pearson_interval(k, n))
    return result


def _b_rows(run):
    quality = run.get("quality", {})
    if isinstance(quality, list):
        quality = {"rows": quality}
    rows = run.get("rows") or run.get("quality_rows") or quality.get("rows", [])
    return [{**r.get("metrics", {}), **r} for r in rows]


def _b_paired(rows):
    """Index exact answers by pair and world. A missing world is never a success."""
    pairs = defaultdict(dict)
    for row in rows:
        pair, world, exact = row["pair_id"], row["world"], row["exact_4digit"]
        if pair is None or world is None or world in pairs[pair] or exact not in (0, 1):
            raise ValueError("Invalid or duplicate R6 pair/world")
        pairs[pair][world] = int(exact)
    keys = {(pair, world) for pair, worlds in pairs.items() for world in worlds}
    if len({frozenset(worlds) for worlds in pairs.values()}) != 1 or len(keys) != 2 * len(pairs):
        raise ValueError("Incomplete R6 pair")
    return keys, {pair: int(all(worlds.values())) for pair, worlds in pairs.items()}


def _b_match(primary, comparator, keys):
    for key in keys:
        if key in primary and key in comparator and primary[key] != comparator[key]:
            raise ValueError(f"Unmatched R6 comparison on {key}")


def _b_quality(run, arms, expected):
    rows = _b_rows(run)
    if not rows:
        return {"status": "PENDING"}
    keys, pairs = _b_paired(rows)
    results = dict(
        world_exact=_b_count([r["exact_4digit"] for r in rows]),
        both_world_exact=_b_count(list(pairs.values())),
        stale_rate=_b_count([r["stale_copy"] for r in rows]),
        linked_payload_hit=_b_count([r["linked_payload_hit"] for r in rows]),
    )
    changes = run.get("payload_perm_route_changes")
    if changes is None and isinstance(run.get("quality"), dict):
        changes = run["quality"].get("payload_perm_route_changes")
    observed = [r["payload_perm_route_changes"] for r in rows if r.get("payload_perm_route_changes") is not None]
    if observed:
        changes = max(changes or 0, sum(observed))
    gates = dict(
        linked_payload_hit_100pct=results["linked_payload_hit"]["rate"] == 1,
        payload_perm_route_changes_eq_0=None if changes is None or run.get("perm_checks") == 0 else changes == 0,
        world_exact_ge_099=results["world_exact"]["rate"] >= .99,
        both_world_exact_ge_098=results["both_world_exact"]["rate"] >= .98,
        stale_rate_le_001=results["stale_rate"]["rate"] <= .01,
    )
    if run.get("evicted"):
        for arm, metric, gate, limit in (
            ("erased_state_K1_Gsafe", "stateless_both_world", "stateless_both_world_eq_0", 0),
            ("swapped_state_K1_Gsafe", "swapped_live_exact", "swapped_live_exact_le_005", .05),
        ):
            control = arms.get(arm, {})
            other = _b_rows(control)
            gates[gate] = None
            if not other:
                continue
            _b_match(run, control, ("seed", "num_records", "model_path", "dtype", "tokenizer_digest"))
            other_keys, other_pairs = _b_paired(other)
            if keys != other_keys:
                raise ValueError(f"Unmatched live controls for {arm}")
            controls = {(r["pair_id"], r["world"]): r for r in other}
            for row in rows:
                _b_match(row, controls[row["pair_id"], row["world"]], ("question_hash", "prefix_hash"))
            values = list(other_pairs.values()) if limit == 0 else [r["exact_4digit"] for r in other]
            results[metric] = _b_count(values)
            gates[gate] = results[metric]["rate"] <= limit
    return dict(status=status(gates.values()) if len(pairs) == expected else "PENDING",
                expected_pairs=expected, payload_perm_route_changes=changes, gates=gates, **results)


def _b_timing(run):
    """Pool raw requests when present. Never take a percentile of percentiles."""
    samples = run.get("samples", [])
    if not samples:
        return run.get("pooled", run.get("timing", {}))
    ids = {(s["pair_id"], s["world"], s["trial"]) for s in samples}
    if len(ids) != len(samples) or len(samples) != run.get("n_requests", len(samples)):
        raise ValueError("Duplicate or inconsistent R6 timing requests")
    pooled = {}
    for name in ("true_cold_ttft_ms", "true_cold_32tok_ms", "warm_ttft_ms",
                 "tokenize_plus_archive_floor_ms", "pretokenized_cold_ttft_ms"):
        values = [s["timings"][name] for s in samples]
        if min(values) < 0:
            raise ValueError(f"Negative R6 timing for {name}")
        p50, p95 = map(float, np.quantile(values, [.50, .95]))
        pooled[name] = dict(p50=p50, p95=p95 if len(samples) >= 16 else None, n=len(samples))
    return pooled


def _b_speed(run, native, length):
    """Never infer a cold time from warm timers."""
    timing, baseline = _b_timing(run), _b_timing(native)
    ttft = timing.get("true_cold_ttft_ms", {})
    n = ttft.get("n", run.get("n_requests"))
    cold = ttft.get("p50")
    suppress = run.get("p95_suppressed") or ttft.get("p95_suppressed") or (n is not None and n < 16)
    p95 = None if suppress else ttft.get("p95")
    warm = timing.get("warm_ttft_ms", {}).get("p50")
    total = timing.get("true_cold_32tok_ms", {}).get("p50")
    floor = timing.get("tokenize_plus_archive_floor_ms", {}).get("p50")
    exceeded = run.get("cold_speed_floor_exceeded", timing.get("cold_speed_floor_exceeded"))
    if floor is not None:
        exceeded = bool(exceeded) or floor >= 180
    gates = dict(cold_p50_lt_180=None if cold is None else cold < 180,
                 cold_floor_lt_180=None if exceeded is None else not exceeded)
    result = dict(n_requests=n, cold_p50_ms=cold, cold_p95_ms=p95, cold_32tok_p50_ms=total, warm_p50_ms=warm,
                  floor_p50_ms=floor, cold_speed_floor_exceeded=exceeded,
                  pretokenized_p50_ms=timing.get("pretokenized_cold_ttft_ms", {}).get("p50"))
    if any(t is not None and t < 0 for t in (cold, warm, p95, total, floor)):
        raise ValueError("Negative R6 latency")
    if cold is not None and p95 is not None and p95 < cold:
        raise ValueError("R6 cold p95 below median")
    if length == 16384:
        gates["cold_p95_lt_220"] = None if p95 is None else p95 < 220
        # Only a native measurement on the same panel can establish a speedup.
        _b_match(run, native, ("seed", "num_records", "model_path", "dtype", "gpu_uuid",
                               "timing_panel_hash", "timing_prompts", "repetitions", "warmup"))
        for name, key, measured, gate, bound in (
            ("true_cold_ttft_ms", "ttft_speedup", cold, "ttft_speedup_ge_3", 3),
            ("true_cold_32tok_ms", "cold_32tok_speedup", total, "cold_32tok_speedup_ge_1p5", 1.5),
        ):
            base = baseline.get(name, {}).get("p50")
            result["native_" + name] = base
            result[key] = base / measured if base is not None and measured else None
            gates[gate] = None if result[key] is None else result[key] >= bound
    # A capped smoke panel may show timings but cannot certify the locked campaign.
    complete = (n in (None, 96) and run.get("timing_prompts", 32) == 32
                and run.get("repetitions", 3) == 3 and run.get("warmup", 5) == 5
                and not run.get("failures") and native.get("n_requests", 96) == 96)
    result["cold_status"] = status(gates.values()) if complete else "PENDING"
    if length != 16384:
        gates["warm_p50_lt_180"] = None if warm is None else warm < 180
        result["warm_status"] = status([gates["warm_p50_lt_180"]]) if complete else "PENDING"
    return dict(status=status(gates.values()) if complete else "PENDING", gates=gates, **result)


def _b_intervention(run, length):
    by_arm = defaultdict(list)
    for row in _b_rows(run):
        by_arm[row["arm"]].append(row)
    label = "primary_diagnostic" if length == 16384 else "directional_replication"
    if any(not by_arm[a] for a in _B_ARMS):
        return dict(status="PENDING", role=label)
    reference = None
    outcomes, summary, coordinates, prompts = {}, {}, {}, {}
    for arm in _B_ARMS:
        rows = by_arm[arm]
        keys, outcomes[arm] = _b_paired(rows)
        if reference is not None and keys != reference:
            raise ValueError("Unmatched intervention pairs")
        reference = keys
        errors = Counter()
        for row in rows:
            key = row["pair_id"], row["world"]
            if prompts.setdefault(key, row.get("question_hash")) != row.get("question_hash"):
                raise ValueError("Mismatched intervention question")
            if arm in _B_ARMS[2:]:
                layout = tuple(row.get(k) for k in ("page_ids", "write_layout_hash", "read_layout_hash"))
                if coordinates.setdefault(key, layout) != layout:
                    raise ValueError("M3–M5 changed the matched layout")
            if not row["exact_4digit"]:
                category = row["error_class"]
                if category not in _B_ERRORS:
                    raise ValueError(f"Unknown R6 error category: {category}")
                errors[category] += 1
        summary[arm] = dict(world_exact=_b_count([r["exact_4digit"] for r in rows]),
                            both_world_exact=_b_count(list(outcomes[arm].values())),
                            errors={c: errors[c] for c in _B_ERRORS})
    contrasts = {}
    n = len(reference) // 2
    for name, a, b in (("K1>K2", 0, 1), ("K2>neutral", 1, 2), ("neutral>competing", 2, 3),
                       ("masked>competing", 4, 3)):
        left, right = _B_ARMS[a], _B_ARMS[b]
        diffs = [outcomes[left][p] - outcomes[right][p] for p in sorted(outcomes[left])]
        wins, losses = diffs.count(1), diffs.count(-1)
        contrasts[name] = dict(
            delta=statistics.fmean(diffs), ci95=paired_bootstrap_ci(diffs), b=wins, c=losses,
            p_mcnemar=exact_mcnemar_two_sided(wins, losses),
            world_delta=summary[left]["world_exact"]["rate"] - summary[right]["world_exact"]["rate"],
        )
    adjusted = holm_adjust([r["p_mcnemar"] for r in contrasts.values()])
    for row, p in zip(contrasts.values(), adjusted):
        gates = dict(delta_ge_005=row["delta"] >= .05, ci_lo_gt_0=row["ci95"]["lo"] > 0,
                     p_holm_lt_005=p < .05)
        row.update(gates=gates, p_holm=p, status=status(gates.values()) if n == 64 else "PENDING")
    return dict(status=status(c["status"] for c in contrasts.values()), role=label, n_pairs=n,
                by_arm=summary, contrasts=contrasts)


def _b_shared(run):
    clusters, seen, intents = defaultdict(list), set(), defaultdict(Counter)
    for row in _b_rows(run):
        archive = row["archive_id"]
        if row.get("direct_vault_question"):
            raise ValueError("Direct vault questions are outside the project-resolution panel")
        if "intent" in row:
            intents[archive][row["intent"]] += 1
        if "question_id" in row:
            key = archive, row["question_id"]
            if key in seen:
                raise ValueError("Duplicate multi-project question")
            seen.add(key)
        clusters[archive].append(row["exact_4digit"])
    complete = len(clusters) == 8 and all(len(v) == 32 for v in clusters.values())
    if intents:
        complete &= all(intents[a] == {"current": 16, "initial": 16} for a in clusters)

    archives = run.get("archives", [])
    latency_ci, by_projects = {}, {}
    qs = ("1", "8", "32")
    if archives:
        ids = {a["archive_id"] for a in archives}
        if len(ids) != len(archives) or ids != clusters.keys():
            raise ValueError("Duplicate or unmatched shared archives")
        capacity = 128 if run["eval_len"] == 65536 else 512
        if any(a["vault_count"] != capacity for a in archives):
            raise ValueError("Shared vault count changed within length")
        complete &= Counter(a["num_projects"] for a in archives) == {32: 4, capacity: 4}
        for n in (32, capacity):
            groups = {a["archive_id"]: clusters[a["archive_id"]] for a in archives if a["num_projects"] == n}
            if groups:
                by_projects[str(n)] = cluster_bootstrap_ci(groups)
        for q in qs:
            latency_ci[q] = cluster_bootstrap_ci({a["archive_id"]: [a["amortized_ms"][q]] for a in archives})
    latency = run.get("summary", {}).get("amortized_ms", run.get("amortized_ms", {}))
    panel = run.get("abstention_panel", {})
    if isinstance(panel, list):
        counts, abstentions = Counter(), Counter()
        for row in panel:
            counts[row["category"]] += 1
            abstentions[row["category"]] += int(row["abstained"])
        panel = dict(counts=counts, abstentions=abstentions)
    counts, abstentions = panel.get("counts", {}), panel.get("abstentions", {})
    if any(not 0 <= n <= counts.get(key, -1) for key, n in abstentions.items()):
        raise ValueError("Invalid abstention counts")
    unauthorized = max(sum(counts.values()) - sum(abstentions.values()),
                       panel.get("unauthorized_resolves", 0), run.get("unauthorized_resolves", 0)) if panel else None
    negatives = counts == {k: 32 for k in ("role_ambiguity", "duplicate_heading", "missing", "revoked")}
    # These questions share archives. Report cluster uncertainty only.
    exact = _b_count([v for group in clusters.values() for v in group], binomial=False) if clusters else None
    gates = dict(unauthorized_resolves_eq_0=unauthorized == 0 if negatives else None,
                 exact_ge_098=exact["rate"] >= .98 if complete else None)
    return dict(status=status(gates.values()), gates=gates, exact=exact,
                archive_ci=cluster_bootstrap_ci(clusters) if clusters else None,
                unauthorized_resolves=unauthorized, abstentions_by_category=dict(abstentions),
                queries_by_category=dict(counts), status_mismatches=panel.get("status_mismatches"),
                by_num_projects=by_projects, amortized_ms_archive_ci=latency_ci,
                amortized_ms={q: latency_ci[q]["mean"] if latency_ci else latency.get(q) for q in qs})


def reduce_9b(results):
    records = defaultdict(dict)
    other_loads = []
    for run in results:
        mode = run.get("mode")
        if mode not in ("serving", "intervention", "shared_multiproject") or run.get("dry_run"):
            continue
        if str(run.get("status", "")).startswith("unsupported"):
            continue
        length = int(run.get("eval_len", run.get("length")))
        # LOAD_CELLS also permits 128-record stress runs at the longer lengths.
        # Keep these visible without pooling their outcomes into a locked cell.
        target_records = 512 if length == 262144 else 32
        if mode == "serving" and run.get("num_records", target_records) != target_records:
            rows = _b_rows(run)
            other_loads.append(dict(length=length, num_records=run["num_records"], arm=run["arm"],
                                    evicted=bool(run.get("evicted")),
                                    world_exact=_b_count([r["exact_4digit"] for r in rows]) if rows else None))
            continue
        group = records[mode, length, bool(run.get("evicted"))]
        key = run["arm"] if mode == "serving" else mode
        if key in group:
            raise ValueError(f"Duplicate 9B result: {key} at {length}")
        group[key] = run

    def section(cells):
        return dict(status=status(c["status"] for c in cells.values()), cells=cells)

    serving = {}
    for length in _B_LENGTHS:
        for evicted in (False, True):
            runs = records["serving", length, evicted]
            primary = runs.get("B3_K1_Gsafe", {})
            expected = 64 if evicted or length == 262144 else 128
            quality = _b_quality(primary, runs, expected)
            speed = _b_speed(primary, runs.get("native_full_kv", {}), length)
            key = f"{length}_" + ("evicted" if evicted else "retained")
            comparators = {}
            for arm, run in runs.items():
                if arm == "B3_K1_Gsafe":
                    continue
                rows = _b_rows(run)
                if rows:
                    _, pairs = _b_paired(rows)
                    comparators[arm] = dict(world_exact=_b_count([r["exact_4digit"] for r in rows]),
                                            both_world_exact=_b_count(list(pairs.values())))
            serving[key] = dict(status=status([quality["status"], speed["status"]]),
                                quality=quality, speed=speed, comparators=comparators)
    output = dict(serving=section(serving))
    output["serving"]["other_loads"] = other_loads
    output["serving"]["interval_note"] = (
        "Exact Clopper–Pearson 95% intervals. Even 64/64 does not prove population 99% accuracy."
    )
    output["intervention"] = section({
        str(n): _b_intervention(records["intervention", n, False].get("intervention", {}), n)
        for n in (16384, 262144)
    })
    output["shared_multiproject"] = section({
        str(n): _b_shared(records["shared_multiproject", n, False].get("shared_multiproject", {}))
        for n in (65536, 262144)
    })
    return output


def _track(run):
    if run.get("suite") == "bright" or run.get("track") in ("9C", "T9C"):
        return "9C"
    if run.get("mode") in ("serving", "intervention", "shared_multiproject"):
        return "9B"
    if (run.get("suite") in ("nolima", "longmemeval_ku") or
            run.get("mode") in ("halo", "reader_bottleneck")):
        return "9A"
    return None


def _check_result(value, source, statuses):
    """Check failures at the file, row and nested timing/quality levels."""
    if isinstance(value, list):
        for i, child in enumerate(value):
            if isinstance(child, (list, dict)):
                _check_result(child, f"{source}[{i}]", statuses)
    elif isinstance(value, dict):
        state = value.get("status")
        if isinstance(state, str):
            statuses[state] += 1
        if (value.get("error") or value.get("exception") or value.get("unexpected_errors")
                or isinstance(value.get("errors"), (list, int, str)) and value["errors"]
                or str(state).lower() in ("error", "failed", "exception", "oom", "timeout", "crashed")):
            raise ValueError(f"Unexpected run error at {source}: {value.get('error') or state}")
        for key, child in value.items():
            if isinstance(child, (list, dict)):
                _check_result(child, f"{source}.{key}", statuses)


def _diagnostic(run):
    return bool(run.get("smoke") or run.get("model_path") == "tiny"
                or run.get("max_docs") is not None or run.get("max_queries") is not None
                or run.get("dtype") in ("fp16", "fp32")
                or (_track(run) == "9B" and run.get("seed", CONFIRM_SEED) != CONFIRM_SEED))


def _panel(run):
    if run.get("mode") in ("halo", "reader_bottleneck", "serving", "intervention",
                           "shared_multiproject"):
        return run["mode"]
    if run.get("suite") == "longmemeval_ku":
        return "ku"
    if run.get("split") == "placement_replication_w5":
        model = str(run.get("model") or run.get("model_path")).lower()
        return "crossover" if "3b" in model or run.get("crossover_n") == 100 else "placement"
    return "dev_screen" if _track(run) == "9A" else "bright"


def reduce_9c(results):
    from hegelkv.v4.w5.run_t9c_bright import ARMS, BRIGHT_PINNED_REV, summarize_bright

    if not results:
        return dict(status="PENDING", domains={}, gates={})
    domains, settings = {}, {}
    for run in results:
        if run.get("revision", BRIGHT_PINNED_REV) != BRIGHT_PINNED_REV:
            raise ValueError("Mismatched BRIGHT revision")
        for key in ("model_path", "tokenizer_digest", "seed", "dtype", "page_size", "top_k", "arms"):
            if key in run and settings.setdefault(key, run[key]) != run[key]:
                raise ValueError(f"Mismatched BRIGHT {key} across files")
        for name, data in run["domains"].items():
            if name in domains:
                raise ValueError(f"Duplicate BRIGHT result for {name}")
            domains[name] = data
    smoke = (any(map(_diagnostic, results)) or settings.get("seed", CONFIRM_SEED) != CONFIRM_SEED
             or settings.get("page_size", 64) != 64 or settings.get("top_k", 100) < 16)
    report = summarize_bright(domains, settings.get("arms", ARMS), smoke=smoke)
    for name, data in domains.items():
        for key in ("n_docs", "n_pages", "index_build_ms", "page_posting_bytes", "doc_posting_bytes"):
            if key in data:
                report["domains"][name][key] = data[key]
    return dict(report, revision=BRIGHT_PINNED_REV, settings=settings)


def aggregate(results_dir, *, exclude=()):
    root = Path(results_dir)
    excluded = {Path(p).resolve() for p in exclude}
    files, skipped, panels = [], [], defaultdict(list)
    statuses = Counter()
    for path in sorted(root.rglob("*.json")):
        if path.resolve() in excluded:
            continue
        name = str(path.relative_to(root))
        data = json.loads(path.read_text(encoding="utf-8"))
        assert_finite_json(data, name)
        if not isinstance(data, dict) or data.get("schema") == "wave5_scoreboard":
            skipped.append(name)
            continue
        run = {**(data.get("args") or {}), **(data.get("config") or {}), **data, "_source": name}
        _check_result(run, name, statuses)
        track = _track(run)
        if not track or run.get("dry_run") or run.get("status") == "dry_run":
            skipped.append(name)
            continue
        panels[track, _panel(run)].append(run)
        files.append(name)

    # Never pool smoke tests with decision runs. If only preliminary data
    # exist for a panel, retain its descriptive tables and withhold promotion.
    diagnostic_files, preliminary, runs = [], set(), defaultdict(list)
    for (track, name), panel in panels.items():
        diagnostic_files.extend(r["_source"] for r in panel if _diagnostic(r))
        locked = [r for r in panel if not _diagnostic(r)]
        if not locked:
            preliminary.add(name)
        runs[track].extend(locked or panel)
    report = dict(schema="wave5_scoreboard", seed=CONFIRM_SEED, n_boot=BOOTSTRAP_RESAMPLES,
                  files=files, skipped_files=skipped, diagnostic_files=diagnostic_files,
                  statuses=dict(statuses), unexpected_errors=0,
                  track_9a=reduce_9a(runs["9A"]), track_9b=reduce_9b(runs["9B"]),
                  track_9c=reduce_9c(runs["9C"]))
    latency_source = "placement" if report["track_9a"]["placement"]["n"] else "dev_screen"
    if latency_source in preliminary:
        preliminary.add("latency")
    for track in ("track_9a", "track_9b"):
        for name, section in report[track].items():
            if name in preliminary:
                section.update(diagnostic_only=True, status="PENDING")
    assert_finite_json(report)
    return report


def _fmt(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.5g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _ci(interval):
    if not interval:
        return None
    return f"{_fmt(interval['mean'])} [{_fmt(interval['lo'])}, {_fmt(interval['hi'])}]"


def _table(headers, rows):
    def line(row):
        return "| " + " | ".join(map(_fmt, row)) + " |"
    body = [line(row) for row in rows]
    if not body:
        return []
    return [line(headers), "|" + "---|" * len(headers), *body, ""]


def _records(rows):
    columns = list(dict.fromkeys(k for r in rows for k in r))
    labels = [k.replace("_", " ") if k != "cold_speed_floor_exceeded" else k for k in columns]
    return _table(labels, ([r.get(k) for k in columns] for r in rows))


def _gates(panel):
    labels = {
        "pool_at_64": "S6 pool@64 ≥ 0.60", "hit_at_16": "S6 hit@16 ≥ 0.45",
        "d1_union": "E2 and no-halo BGE union ≥ 0.75", "d1_gain": "New support over E2 ≥ 10 pp",
        "hit_at_64": "S6 hit@64 ≥ 150/200", "full_coverage_at_16": "Full coverage ≥ 100/200",
        "contains_ci": "Answer containment ≥ 20/200", "vs_s8": "Hit advantage over S8 ≥ 10 pp",
        "vs_s3": "Hit advantage over S3 ≥ 5 pp", "positive_families": "Positive lift in ≥ 4/5 families",
        "second_step": "S6 over S5 gains ≥ 5 pp in pool or hit and loses ≤ 1 pp in answers",
        "paired_ci_lo_gt_0": "Target-policy average CI lower bound > 0",
        "fixed_pack": "Fixed pack gains ≥ 1 question against S0",
        "ingest_ms": "Median ingest ≤ 160 ms", "route_ms": "Median route ≤ 33 ms",
        "s6_vs_s2_macro_ge_002": "S6 − S2 macro nDCG@10 ≥ 0.02",
        "s6_vs_s2_ci_lo_gt_0": "S6 − S2 CI lower bound > 0",
        "positive_domains_ge_5": "Positive S6 − S2 in ≥ 5/7 domains",
        "s6_vs_s3_loss_le_001": "S6 − S3 ≥ −0.01",
        "s6_vs_doc_bm25_loss_le_001": "S6 − doc_bm25 ≥ −0.01",
    }
    if "counts" in panel:
        labels["hit_at_16"] = "S6 hit@16 ≥ 120/200"
    for policy in panel.get("policies", {}):
        labels[policy + "_vs_s0"] = f"{policy} net gain over S0 ≥ 1"
        labels[policy + "_vs_s2"] = f"{policy} net change against S2 ≥ −2"
        labels[policy + "_f1"] = f"{policy} F1 change against S0 ≥ −0.01"
    return _table(("Criterion", "Decision"),
                  ((labels.get(key, key), status([v])) for key, v in panel.get("gates", {}).items()))


def _markdown_a(track):
    dev = track["dev_screen"]
    lines = ["## 9A · Sparse retrieval", "", f"### Development stop rules · {dev['status']}", ""]
    if dev["n"]:
        lines += _table(("Questions", "S6", "S6 pool@64", "S6 hit@16", "Stop sweep", "Ranking failure",
                         "D1 union", "New support (pp)", "D1 eligibility"), [
            (dev["n"], dev["s6_status"], dev["s6_pool_at_64"], dev["s6_hit_at_16"], dev["stop_large_generation"],
             dev["ranking_failure"], dev["e2_plus_nohalo_bge_pool_union_rate"],
             dev["new_support_over_e2_pp"], dev["d1_eligibility"])])
        lines += _gates(dev)
    for key, label in (("placement", "1.5B placement replication"), ("crossover", "3B crossover")):
        panel = track[key]
        lines += [f"### {label} · {panel['status']}", ""]
        lines += _records([dict(arm=a, **data) for a, data in panel["arms"].items()])
        if not panel["n"]:
            continue
        if key == "placement":
            if panel.get("counts"):
                lines += _records([panel["counts"]])
            lines += _records([{k: panel.get(k) for k in
                                ("graduation", "s6_minus_s8", "s6_minus_s3", "positive_families")}])
            if "s6_minus_s5" in panel:
                lines += _records([dict(contrast="S6 − S5", **panel["s6_minus_s5"])])
            lines += _table(("Base family", "n", "S6 − S3 hit@16"),
                            ((family, panel["family_counts"][family], delta)
                             for family, delta in panel.get("family_deltas", {}).items()))
            lines += _gates(panel)
        else:
            lines += _records([dict(matched_1p5b=panel.get("matched_1p5b"),
                                    s6_minus_s3=panel.get("s6_minus_s3"))])
            lines += _records([dict(matched_1p5b_arm=a, **r)
                               for a, r in panel.get("matched_1p5b_arms", {}).items()])
        paired = []
        for metric, result in panel["snapkv"].items():
            if not isinstance(result, dict):
                continue
            for unit in ("paired_ci", "family_ci", "book_ci"):
                if unit in result:
                    paired.append((metric, unit, result[unit]["n"], _ci(result[unit])))
            for family, ci in result.get("leave_one_family_out", {}).items():
                paired.append((metric, f"Omit {family}", ci["n"], _ci(ci)))
        if paired:
            lines += ["S6 − SnapKV is descriptive. The family bootstrap has only five groups.", ""]
            lines += _table(("Metric", "Resampling", "Units", "Delta [95% CI]"), paired)

    ku = track["ku"]
    lines += [f"### KU · {ku['status']}", ""]
    if any(p["n"] for p in ku["policies"].values()):
        lines += _records([dict(policy=p, arm=arm, **row) for p, data in ku["policies"].items()
                           for arm, row in data["arms"].items()])
        lines += _records([dict(policy=p, n=data["n"], net_vs_s0=data.get("net_vs_s0"),
                                net_vs_s2=data.get("net_vs_s2"), delta_f1=data.get("delta_f1"),
                                hard_cap=data["hard_cap"], **(data["lengths"] or {}),
                                **data["evidence"]) for p, data in ku["policies"].items()])
        lines += _table(("Target policies", "Within-question delta [95% CI]", "Default deployment blocked"),
                        [(ku["target_status"], _ci(ku["paired_ci"]), ku["default_deployment_blocked"])])
        lines += _gates(ku)
    for name, title, fields in (
        ("halo", "Halo falsifier", ("wrong_page_attribution", "cross_boundary_context")),
        ("reader_bottleneck", "Reader bottleneck", ("presentation_interference", "reader_limitation")),
    ):
        panel = track[name]
        lines += [f"### {title} · {panel['status']}", ""]
        if panel["table"]:
            if name == "reader_bottleneck":
                lines += ["A neutral-filler advantage ≥ 5 pp supports presentation interference. "
                          "Needle-only containment below 0.10 flags reader limitation.", ""]
            lines += _records([{key: panel.get(key) for key in fields}])
            lines += _records(panel["table"]) + _records(panel["effects"])
    panel = track["latency"]
    lines += [f"### Sparse 16K batch-one latency · {panel['status']}", ""]
    if panel["all"]["n"]:
        lines += _table(("Branch", "n", "Ingest p50", "Ingest p95", "Route p50", "Route p95"),
                        ((k, panel[k]["n"], *((panel[k][m] or {}).get(q)
                          for m in ("ingest_ms", "route_ms") for q in ("p50", "p95")))
                         for k in ("all", "weak", "strong")))
        lines += _gates(panel)
    return lines


def _markdown_b(track):
    serving = track["serving"]
    lines = ["## 9B · B3_K1_Gsafe", "", serving["interval_note"], ""]
    quality, speeds, decisions = [], [], []
    if not any(cell.get("comparators") or cell["quality"].get("gates")
               or cell["speed"].get("cold_p50_ms") is not None for cell in serving["cells"].values()):
        lines += ["Serving quality and latency are PENDING.", ""]
    else:
        lines += ["Quality requires 100% links, zero route changes, ≥ 99% world exact, "
                  "≥ 98% both-world exact and ≤ 1% stale copies. Evicted controls require "
                  "zero stateless both-world successes and ≤ 5% swapped exact.", "",
                  "Cold p50 must be below 180 ms. At 16K, p95 must be below 220 ms and "
                  "speedups must reach 3× TTFT and 1.5× for 32 tokens. Longer lengths "
                  "also require warm p50 below 180 ms.", ""]
    for name, cell in serving["cells"].items():
        score, speed = cell["quality"], cell["speed"]
        if not score.get("gates") and all(v is None for v in speed["gates"].values()):
            continue
        for metric, entry in score.items():
            if isinstance(entry, dict) and "ci95" in entry:
                quality.append((name, metric, f"{entry['k']}/{entry['n']}", entry["rate"], *entry["ci95"]))
        if speed.get("cold_p50_ms") is not None or speed.get("warm_p50_ms") is not None:
            speeds.append(dict(cell=name, **{k: speed.get(k) for k in (
                "n_requests", "cold_p50_ms", "cold_p95_ms", "warm_p50_ms", "pretokenized_p50_ms",
                "floor_p50_ms", "cold_32tok_p50_ms",
                "cold_speed_floor_exceeded", "ttft_speedup", "cold_32tok_speedup",
                "cold_status", "warm_status")}))
        for endpoint, result in (("Quality", score), ("Speed", speed)):
            tests = result.get("gates", {})
            failures = [gate for gate, value in tests.items() if value is False]
            missing = [gate for gate, value in tests.items() if value is None]
            decisions.append((name, endpoint, result["status"], ", ".join(failures) or None,
                              ", ".join(missing) or None))
    lines += _table(("Cell", "Endpoint", "Status", "Failed gates", "Missing gates"), decisions)
    lines += _table(("Cell", "Metric", "k/n", "Rate", "CI low", "CI high"), quality)
    lines += _records(speeds)
    lines += ["### Minimal reconstruction", "",
              "Credit requires a paired both-world gain ≥ 5 pp, a positive CI lower bound "
              "and Holm-adjusted two-sided exact McNemar p < 0.05.", ""]
    for length, panel in track["intervention"]["cells"].items():
        lines += [f"**{length} · {panel['role']} · {panel['status']}**", ""]
        lines += _table(("Contrast", "Pairs", "Delta [95% CI]", "World delta", "b", "c",
                         "McNemar p", "Holm p", "Decision"),
                        ((name, panel["n_pairs"], _ci(row["ci95"]), row["world_delta"], row["b"],
                          row["c"], row["p_mcnemar"], row["p_holm"], row["status"])
                         for name, row in panel.get("contrasts", {}).items()))
        lines += _records([dict(arm=arm, world=data["world_exact"]["rate"],
                                both=data["both_world_exact"]["rate"], **data["errors"])
                           for arm, data in panel.get("by_arm", {}).items()])
    lines += ["### Shared archives and abstention", "",
              "The supported panel requires ≥ 98% exact and the negative panel permits "
              "zero unauthorized resolutions. Q columns show amortized latency.", ""]
    shared = track["shared_multiproject"]["cells"]
    lines += _table(("Length", "Supported exact", "Archive mean [95% CI]", "Unauthorized resolves",
                     "Q=1", "Q=8", "Q=32", "Decision"),
                    ((length, (cell.get("exact") or {}).get("rate"), _ci(cell.get("archive_ci")),
                      cell.get("unauthorized_resolves"), *(cell.get("amortized_ms", {}).get(q)
                      for q in ("1", "8", "32")), cell["status"]) for length, cell in shared.items()))
    lines += _table(("Length", "Category", "Abstentions", "Queries"),
                    ((length, k, cell["abstentions_by_category"].get(k, 0), n)
                     for length, cell in shared.items() for k, n in cell.get("queries_by_category", {}).items()))
    return lines


def _markdown_c(track):
    lines = [f"## 9C · BRIGHT retrieval transfer · {track['status']}", ""]
    if not track["domains"]:
        return lines
    lines += ["Only doc_bm25 scores whole documents. S2, S3, S6 and S8 use the best page per document.",
              "Intervals resample questions within each fixed domain. Domains have equal macro weight.", ""]
    if track["missing_domains"]:
        lines += ["Pending domains include " + ", ".join(track["missing_domains"]) + ".", ""]
    lines += _table(("Arm", "Macro nDCG@10", "Macro Hit@16"),
                    ((a, row["nDCG@10"], row["Hit@16"]) for a, row in track["macro"].items()))
    lines += _table(("Contrast", "Macro delta [95% CI]", "Positive domains"),
                    ((k, _ci(v), f"{v['positive_domains']}/{v['n']}") for k, v in track["contrasts"].items()))
    if track["status"] != "PENDING":
        lines += _gates(track)
    rows = []
    for domain, data in track["domains"].items():
        low = data["low_literal_overlap_quartile"]
        for a, metrics in data["summary"].items():
            subset = low["summary"][a]
            rows.append((domain, a, data["n_queries"], metrics["nDCG@10"], metrics["Hit@16"],
                         low["n"], subset["nDCG@10"], subset["Hit@16"]))
    lines += _table(("Domain", "Arm", "n", "nDCG@10", "Hit@16", "Low overlap n",
                     "Low overlap nDCG@10", "Low overlap Hit@16"), rows)
    return lines


def markdown(report):
    a, b, c = (report[k] for k in ("track_9a", "track_9b", "track_9c"))
    lines = ["# Wave 5 scoreboard", "",
             f"{len(report['files'])} result files · {report['n_boot']:,} bootstrap draws · "
             f"seed {report['seed']} · 95% intervals", "",
             "Rates are fractions. Differences use the same scale unless labelled pp. Timings are in milliseconds. "
             "PENDING marks incomplete or preliminary evidence.", ""]
    if report["diagnostic_files"]:
        lines += [f"{len(report['diagnostic_files'])} diagnostic files cannot qualify a decision.", ""]
    lines += _table(("Track", "Panel", "Status"),
                    [(name, panel.replace("_", " "), data["status"])
                     for name, track in (("9A", a), ("9B", b)) for panel, data in track.items()]
                    + [("9C", "BRIGHT", c["status"])])
    return "\n".join(lines + _markdown_a(a) + _markdown_b(b) + _markdown_c(c))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out_json.resolve() == args.out_md.resolve():
        parser.error("Use distinct output paths")
    report = aggregate(args.results_dir, exclude=[args.out_json])
    outputs = ((args.out_json, json.dumps(report, allow_nan=False, indent=2) + "\n"),
               (args.out_md, markdown(report)))
    for path, content in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
