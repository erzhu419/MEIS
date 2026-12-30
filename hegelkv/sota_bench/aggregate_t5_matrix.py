"""Validate the complete Turn 5 wave and reduce paired outcomes by question.

Run with --runs-dir DIR. Optional --roles-json must map all 78 KU question
IDs to independently assigned, answer-blind roles. It never enters inference.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import re
from statistics import fmean


KU, NL = "longmemeval_ku", "nolima"
COUNTS = {(KU, 8192): 75, (KU, 16384): 78, (NL, 4096): 100, (NL, 16384): 100}
ARMS = {KU: "S A D R0 RC RD RX Q QD Oold Onear Orand".split(), NL: "S A D R0 RD".split()}
ROLES = ("current", "previous", "initial", "compare", "ambiguous")
TIMES = ("t0", "t1", "t1_aligned")
SLATE = tuple(f"slate_{stat}_{version}" for version in ("latest", "earlier")
              for stat in ("hit", "recall", "precision", "cap_recall"))
SLATE += ("same_head_dual_coverage", "harmonic_mean_recalls", "changed_slate_vs_S_frac",
          "head_diversity", "selected_token_union", "slate_recall_role", "slate_cap_recall_role")
MASS = ("attn_mass_latest", "attn_mass_earlier", "attn_mass_remote",
        "attn_margin_current", "attn_margin_role", "attn_mass_role",
        "attn_mass_span_latest", "attn_mass_span_earlier")
BOOTSTRAP_SEED, REPS = 41028, 10_000


def role_metrics(event, role, n_evidence_sessions):
    """Apply the same measurement rule to provisional and independent labels.

    Earlier pages identify one historical version only in a two-session pack.
    The binary latest-minus-earlier-union margin remains available in every pack.
    """
    version = {"current": "latest", "compare": "compare"}.get(role)
    if role in ("initial", "previous") and n_evidence_sessions == 2:
        version = "earlier"
    fields = ("attn_mass", "slate_recall", "slate_cap_recall")
    result = {f"{f}_role": event[f"{f}_{version}"] if version else None for f in fields}
    margin = event["attn_margin_current"]
    if version == "earlier" and margin is not None:
        margin = -margin
    elif version == "compare":
        margin = event["attn_mass_compare"]
    result["attn_margin_role"] = margin if version else None
    return result


def mcnemar(w: int, l: int) -> float:
    """Exact two-sided conditional binomial test, including no discordances."""
    n = w + l
    return min(1., 2 * sum(math.comb(n, i) for i in range(min(w, l) + 1)) / 2**n)


def _interval(deltas, clusters=None):
    # Reproduce the Relay recheck's percentile convention and paired draws.
    rng = random.Random(BOOTSTRAP_SEED)
    n = len(deltas)
    if clusters is None:
        estimates = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(REPS))
    else:
        grouped = defaultdict(list)
        for key, delta in zip(clusters, deltas):
            grouped[key].append(delta)
        blocks = [(sum(vals), len(vals)) for vals in grouped.values()]
        estimates = []
        for _ in range(REPS):
            sums, sizes = zip(*rng.choices(blocks, k=len(blocks)))
            estimates.append(sum(sums) / sum(sizes))
        estimates.sort()
    tail = REPS // 40
    return [estimates[tail], estimates[-tail - 1]]


def _number(raw):
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number {raw}")
    return value


def _parse(raw):
    return json.loads(raw, parse_float=_number, parse_constant=_number)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _check_hashes(row):
    for field in ("prefix_sha256", "question_sha256", "hash_before"):
        _require(re.fullmatch("[a-f0-9]{64}", row[field]), f"invalid {field}")
    _require(row["hash_before"] == row["hash_after"], "prefix mutation")


def _check_row(row):
    _check_hashes(row)
    _require(row["token_ids"] and row["valid_slates"], "missing response or invalid slates")
    locked = dict(mode="matrix", amp="bf16", canary=False, prompt_mode="chat", seed=1,
                  page_size=64, local_window=512,
                  sink_pages=1, top_k=16, obs_window=32, oracle_seed=41028, quest_beam=32,
                  snap_dense_early_layers=0, quest_dense_early_layers=2,
                  max_new_tokens=32 if row["benchmark"] == KU else 24)
    _require(all(row[k] == v for k, v in locked.items()), "unlocked settings or canary")
    _require(len(row["token_ids"]) <= row["max_new_tokens"], "excess answer tokens")
    _require(row["peak_vram_mb"] <= 12 * 1024, "VRAM cap exceeded")
    _require(row["role"] in ROLES, "unknown temporal role")
    sessions = row["n_evidence_sessions"]
    _require(type(sessions) is int and sessions >= 0, "invalid evidence session count")
    eligible = set(range(1, (row["prefix_len"] - 512) // 64))
    _require(row["eligible_page_ids"] == sorted(eligible), "unexpected exclusion, sink or tail")
    quest = row["arm"] in ("Q", "QD")
    _require(row["early_layers"] == (2 if quest else 0), "dense layer count changed")
    k = min(16, len(eligible))
    if row["arm"] == "Oold":
        eligible -= set(row["earlier_pages"])
        _require(row["oold_short_pool"] is (len(eligible) < k), "incorrect Oold short-pool flag")
        k = min(k, len(eligible))
    _require(row["k_eff"] == k and (len(row["token_ids"]) == 1) == row["eos_at_t0"],
             "inconsistent K or EOS")
    for name in ("slates", "slates_t1", "slates_t1_aligned"):
        pages = row.get(name)
        if pages is None and name != "slates":
            _require(not quest or (name == "slates_t1" and len(row["token_ids"]) == 1),
                     f"missing Quest pages at {name}")
            continue
        _require(set(pages) == {str(i) for i in range(row["early_layers"], 28)},
                 f"incorrect active layers in {name}")
        for heads in pages.values():
            _require(len(heads) == 12 and all(len(p) == len(set(p)) == k and set(p) <= eligible
                                               for p in heads), f"invalid budget in {name}")
    for time in TIMES:
        event = row["telemetry"][time]
        if event is None and time == "t1" and len(row["token_ids"]) == 1:
            continue
        _require(event and event["n_heads"] == 96, f"missing 96-head read at {time}")
        _require(all(key in event for key in SLATE + MASS), f"incomplete telemetry at {time}")
        expected = role_metrics(event, row["role"], sessions)
        _require(all(event[k] == v for k, v in expected.items()), f"wrong role metrics at {time}")


def _check_item(item, bench, key):
    _require(set(item) == set(ARMS[bench]), f"missing or unexpected arms for {key}")
    stock = item["S"]
    shared = ("prefix_sha256", "question_sha256", "hash_before", "loader_index", "lane",
              "backend_path", "device_name", "device_id", "detection", "role", "prefix_len",
              "latest_pages", "earlier_pages", "n_evidence_sessions",
              "n_local_latest_pages", "n_local_earlier_pages")
    if bench == NL:
        shared += ("experiment", "test", "question_type", "depth", "book", "needle_scope")
        _require(stock["needle_scope"] in ("local", "mixed", "remote"), "unknown needle scope")
    active = stock["detection"]["activated"]
    _require(stock["detection"]["role"] == stock["role"], "role changed in inference")
    for arm, row in item.items():
        for field in shared:
            _require(row[field] == stock[field], f"{key} {arm} mismatched {field}")
        base = item["Q"] if arm == "QD" else stock
        replay = arm in ("Onear", "Orand") or (active and arm in ("R0", "RD", "RC", "RX"))
        _require(row["replayed"] == replay, f"trigger mismatch at {key} {arm}")
        if not replay and arm != "Q":
            _require(row["token_ids"][0] == base["token_ids"][0], f"{key} {arm} first token")
        if not active and arm in ("A", "D", "R0", "RC", "RD", "RX", "QD"):
            identical = all(row.get(f) == base.get(f) for f in
                            ("token_ids", "slates", "slates_t1", "slates_t1_aligned"))
            _require(identical and row["noop"], f"failed zero-gate identity at {key} {arm}")
        if arm == "A" and (stock["detection"]["g"] <= 0 or stock["role"] != "current"):
            _require(row["slates"] == stock["slates"], f"inapplicable A suppression at {key}")
    _require(item["R0"]["slates"] == stock["slates"], f"non-native R0 replay at {key}")
    _require(item["D"]["slates"] == item["RD"]["slates"], f"unmatched D/RD at {key}")
    if bench == KU:
        _require(item["Q"]["slates"] == item["QD"]["slates"], f"QD modified prompt at {key}")
        _require(item["Onear"]["oracle"]["anchors"] == item["Orand"]["oracle"]["anchors"],
                 f"unmatched oracle anchors at {key}")
        earlier = set(stock["earlier_pages"])
        _require(all(earlier.isdisjoint(head) for layer in item["Oold"]["slates"].values()
                     for head in layer), f"Oold retained excluded pages at {key}")


def _load_matrix(root):
    data = {cell: {} for cell in COUNTS}
    commits = set()
    for path in sorted(root.rglob("*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for lineno, line in enumerate(stream, 1):
                try:
                    row = _parse(line)
                    bench, length, arm = row["benchmark"], row["length"], row["arm"]
                    key = row["question_id"] if bench == KU else row["loader_index"]
                    item = data[bench, length].setdefault(key, {})
                    _require(arm not in item, f"duplicate {bench} {length} {key} {arm}")
                    _check_row(row)
                    item[arm] = row
                    commits.add((row["commit_sha"], row["source_sha256"], row["model_revision"]))
                except (KeyError, ValueError, TypeError) as exc:
                    raise ValueError(f"{path} line {lineno} — {exc}") from exc
    _require(len(commits) == 1 and all(next(iter(commits))), "missing or mixed code or model revisions")
    for (bench, length), items in data.items():
        n = COUNTS[bench, length]
        _require(len(items) == n, f"{bench} {length} expected {n}, found {len(items)}")
        for key, item in items.items():
            _check_item(item, bench, key)
            index = item["S"]["loader_index"]
            _require(item["S"]["lane"] == index % 4 + (4 if bench == NL else 0),
                     f"wrong shard for {key}")
        _require({item["S"]["loader_index"] for item in items.values()} == set(range(n)),
                 f"missing or repeated loader indices at {bench} {length}")
    small, large = data[KU, 8192], data[KU, 16384]
    _require(small.keys() <= large.keys(), "expected 75 common KU IDs")
    for key in small:
        _require(small[key]["S"]["question_sha256"] == large[key]["S"]["question_sha256"],
                 f"question changed across lengths for {key}")
    return data, commits.pop()


def _assign_roles(data, path):
    roles = _parse(path.read_text(encoding="utf-8"))
    _require(roles.keys() == data[KU, 16384].keys(), "need exactly the 78 KU role labels")
    for length in (8192, 16384):
        for key, item in data[KU, length].items():
            role = roles[key]
            _require(role in ROLES, f"invalid role for {key}")
            for row in item.values():
                row["role"] = role
                for event in row["telemetry"].values():
                    if event:
                        event.update(role_metrics(event, role, row["n_evidence_sessions"]))


def _mean(values):
    defined = [v for v in values if v is not None]
    return fmean(defined) if defined else None


def _reads(rows, time):
    # Each event is already the mean over 8 layers x 12 heads for one item.
    events = [row["telemetry"][time] for row in rows if row["telemetry"][time]]
    values = {k: [event[k] for event in events] for k in SLATE + MASS}
    return dict(n=len(events), missing=len(rows) - len(events),
                n_undefined_role_margin=values["attn_margin_role"].count(None),
                undefined={k: vs.count(None) for k, vs in values.items()},
                **{k: _mean(vs) for k, vs in values.items()})


def _arm(rows, metric):
    checks = sum((r.get("qd_stats") or {}).get("n_anchor_checks", 0) for r in rows)
    pruned = sum((r.get("qd_stats") or {}).get("n_anchors_pruned", 0) for r in rows)
    active = sum(r["detection"]["activated"] for r in rows)
    return dict(
        n=len(rows), hits=sum(r["scores"][metric] for r in rows),
        scores={k: fmean(r["scores"][k] for r in rows) for k in rows[0]["scores"]},
        mean_answer_tokens=fmean(len(r["token_ids"]) for r in rows),
        abstention_rate=fmean(r["abstention"] for r in rows),
        active=active, activation_rate=active / len(rows),
        noops=sum(r["noop"] for r in rows), replays=sum(r["replayed"] for r in rows),
        oold_short_pool_count=sum(r.get("oold_short_pool", False) for r in rows),
        changed_slates=sum(any(e and e["changed_slate_vs_S_frac"] > 0 for e in r["telemetry"].values())
                           for r in rows),
        n_anchor_checks=checks, n_anchors_pruned=pruned, pruned_frac=pruned / checks if checks else None,
        mean_scan_count=fmean(r["detection"]["scan_count"] for r in rows),
        means={k: fmean(r[k] for r in rows) for k in
               ("selected_token_union", "n_local_latest_pages", "n_local_earlier_pages",
                "n_units", "n_unit_vectors", "parse_ms", "prefill_ms", "question_ms",
                "detector_ms", "arm_wall_sec", "j_rt")},
        telemetry={time: _reads(rows, time) for time in TIMES},
    )


def _contrast(items, a, b, metric, infer):
    ids = sorted(items)
    pairs = [(items[k][a], items[k][b]) for k in ids]
    delta = [int(x["scores"][metric]) - int(y["scores"][metric]) for x, y in pairs]
    first = [x["token_ids"][0] != y["token_ids"][0] for x, y in pairs]
    w, l = delta.count(1), delta.count(-1)
    out = dict(
        n=len(ids), fixes=w, losses=l, net=w - l, exact_two_sided=mcnemar(w, l),
        fix_ids=[k for k, d in zip(ids, delta) if d > 0],
        loss_ids=[k for k, d in zip(ids, delta) if d < 0],
        token_changes=sum(x["token_ids"] != y["token_ids"] for x, y in pairs),
        first_token_changes=sum(first),
        fixes_with_first_token_change=sum(ch and d > 0 for ch, d in zip(first, delta)),
        losses_with_first_token_change=sum(ch and d < 0 for ch, d in zip(first, delta)),
    )
    if metric == "ans_substr_num":
        f1 = [x["scores"]["token_f1"] - y["scores"]["token_f1"] for x, y in pairs]
        out.update(delta_subnum=fmean(delta), delta_f1=fmean(f1))
        if infer:
            out.update(bootstrap95_subnum=_interval(delta), bootstrap95_f1=_interval(f1))
    elif infer:
        clusters = [x["experiment"] for x, _ in pairs]
        out.update(n_experiments=len(set(clusters)), bootstrap95_cluster=_interval(delta, clusters))
    return out


def _panel(items, bench, infer=False):
    if not items:
        return dict(n=0, arms={}, contrasts={})
    metric = "ans_substr_num" if bench == KU else "contains_ci"
    arms = {a: _arm([items[k][a] for k in sorted(items)], metric) for a in ARMS[bench]}
    pairs = [(a, "S") for a in arms if a != "S"]
    if bench == KU:
        pairs += [("RD", b) for b in ("R0", "RC", "RX", "Q")]
        pairs += [("D", "A"), ("QD", "Q"), ("Onear", "Orand")]
    contrasts = {f"{a}-{b}": _contrast(items, a, b, metric, infer) for a, b in pairs}
    return dict(n=len(items), arms=arms, contrasts=contrasts)


def _cohort(items, bench):
    out = _panel(items, bench, infer=True)
    if bench == NL:
        out["needle"] = {scope: _panel({k: x for k, x in items.items()
                                       if x["S"]["needle_scope"] == scope}, NL)
                         for scope in ("remote", "mixed", "local")}
        for a in ARMS[NL][1:]:
            diff = out["contrasts"][a + "-S"]
            diff["lost_correct"] = diff["losses"]
            diff["originally_correct"] = out["arms"]["S"]["hits"]
            diff["zero_observed_collateral"] = diff["losses"] == 0 and diff["net"] >= 0
        out["identity_only"] = out["arms"]["RD"]["active"] == 0
    else:
        groups = {r: {r} for r in ROLES}
        groups.update(historical={"previous", "initial"},
                      historical_compare={"previous", "initial", "compare"})
        out["roles"] = {name: _panel({k: x for k, x in items.items() if x["S"]["role"] in roles}, KU)
                        for name, roles in groups.items()}
    return out


def _paired_deltas(items, a, b, time, field):
    """Use exactly the same finite pairs for the mean and its sample count."""
    values = []
    for x in items:
        left, right = (x[arm]["telemetry"][time] for arm in (a, b))
        if left and right:
            u, v = left.get(field), right.get(field)
            if u is not None and v is not None and math.isfinite(u) and math.isfinite(v):
                values.append(u - v)
    return values


def _read_gain(items, a, b, time, field):
    return _mean(_paired_deltas(items, a, b, time, field))


def _at_least(value, threshold):
    return value is not None and value >= threshold


def _decision(small, large, negatives, items, *, independent_roles=False):
    c8, c16 = small["contrasts"], large["contrasts"]
    d8, d16 = c8["RD-S"], c16["RD-S"]
    primary = d16["net"] >= 4 and d16["delta_f1"] >= -.010
    replicate = d8["net"] >= 4 and d8["delta_f1"] >= -.010 and c8["RD-Q"]["net"] >= 1
    safe = all(panel["contrasts"]["RD-S"]["zero_observed_collateral"] for panel in negatives)
    quality = (d16["net"] < 4 and d16["delta_f1"] >= .030 and d16["bootstrap95_f1"][0] > 0
               and min(d8["net"], d16["net"]) >= 0 and safe)
    current = [x for x in items if x["S"]["role"] == "current"]
    active = [x for x in current if x["RD"]["replayed"]]
    margins = _paired_deltas(active, "RD", "R0", "t0", "attn_margin_current")
    gain = _mean(margins)
    underpowered = len(margins) < 10
    hist = large["roles"]["historical_compare"]
    net = hist["contrasts"]["RD-S"]["net"] if hist["n"] else None
    controls = {b: c16[f"RD-{b}"]["net"] for b in ("R0", "RC", "RX")}
    temporal = min(controls.values()) >= 2 and _at_least(gain, .020) and _at_least(net, 0)
    reason = None
    if not independent_roles:
        reason = "missing_independent_roles_json"
    elif underpowered:
        reason = "insufficient_defined_current_margins"
    elif not temporal:
        reason = "temporal_thresholds_not_met"
    gates = dict(
        primary_16k=primary, replication_8k=replicate,
        ordered_replication=primary and replicate, alternative_quality_16k=quality,
        zero_observed_collateral=safe, temporal_thresholds=temporal,
        mechanism_underpowered=underpowered,
        temporal_attribution=reason is None, temporal_attribution_reason=reason,
    )
    evidence = dict(
        net_vs_controls=controls, current_n=len(current), current_activated=len(active),
        n_defined_current_margins=len(margins),
        activation_rate=large["arms"]["RD"]["activation_rate"],
        current_activated_margin_gain_t0=gain, historical_compare_net=net,
        current_all_margin_gain_t0=_read_gain(current, "RD", "R0", "t0", "attn_margin_current"),
    )
    # D first reads its static slate at t1. Compare aligned inputs to avoid
    # conditioning on EOS or a different first token. Replay first acts at t0.
    recall = _read_gain(items, "D", "S", "t1_aligned", "slate_recall_role")
    dual = _read_gain(items, "D", "S", "t1_aligned", "same_head_dual_coverage")
    evidence.update(d_recall_gain=recall, d_dual_gain=dual)
    for a in ("Onear", "RD"):
        cap = _read_gain(items, a, "S", "t0", "slate_cap_recall_role")
        mass = _read_gain(items, a, "S", "t0", "attn_mass_role")
        diff = c16[a + "-S"]
        evidence[a] = dict(cap_gain=cap, mass_gain=mass,
                           readout_limited=(_at_least(cap, .05) or _at_least(mass, .02))
                           and diff["net"] <= 1 and diff["delta_f1"] < .015)
    compare = large["roles"]["compare"]
    stop = dict(
        stop_label_optimization=not (primary or quality),
        stop_global_suppression=c8["Oold-S"]["net"] > 0 >= c16["Oold-S"]["net"],
        address_detection_and_routing=(c16["Onear-Orand"]["net"] >= 4
                                       and not (_at_least(recall, .05) or _at_least(dual, .05))),
        plausible_readout_bottleneck=all(evidence[a]["readout_limited"] for a in ("Onear", "RD")),
        readout_timing_only=(c16["R0-S"]["net"] > 0
                             and all(c16[a + "-S"]["net"] <= 0 for a in ("RC", "RD", "RX"))),
        favor_grounding=c16["RD-RC"]["net"] == 0,
        protect_history=bool(compare["n"] and compare["contrasts"]["RD-S"]["net"] < 0),
    )
    return dict(gates=gates, evidence=evidence, stop_loss=stop,
                provisional_detector_roles=not independent_roles)


def _require_r6_success(report):
    """A runner writes diagnostics even on failure. Reject those reports."""
    mode = report["mode"]
    _require(report.get("passed") is True, f"{mode} did not pass")
    for row in report["rows"]:
        arm = row["arm"]
        if arm == "b1_symtree":
            _require(row.get("code_score_mismatch_worlds") == [], "matched R6 code disagreement")
            _require(row.get("parity_bound_ok") is True, "R6 parity bound failed")
        elif arm == "oracle_page":
            _require(row["paired_route"] == 1, "R6 oracle route failed")
        else:
            _require(row["follows_notice_rate"] == 1 and
                     row["paired_route"] == int(arm == "operative_notice"),
                     f"R6 {arm} route failed")
            if arm == "neutral_notice":
                _require(row["paired_generation"] == 0, "neutral R6 paired generation was nonzero")


def _r6(root, mode):
    paths = list(root.rglob(mode + ".json"))
    _require(len(paths) == 1, f"expected one {mode}.json")
    report = _parse(paths[0].read_text(encoding="utf-8"))
    parity = mode == "r6_parity"
    locked = dict(mode=mode, lane=8 if parity else 9, split="test", seed=1, canary=False,
                  prompt_mode="raw", top_k=1, dense_early_layers=0, max_new_tokens=12, amp="bf16")
    _require(all(report[k] == v for k, v in locked.items()), f"invalid {mode} settings")
    _require(report["peak_vram_mb"] <= 12 * 1024 and report["device_id"],
             f"missing device or excessive memory for {mode}")
    cells = {("r6_retained", 16384), ("r6_evicted", 4096)}
    arms = [("oracle_page", None), *(("b1_symtree", s) for s in (1, 2, 3))]
    if not parity:
        cells.update({("r6_retained", 4096), ("r6_evicted", 16384)})
        arms = [(a, None) for a in ("operative_notice", "neutral_notice", "swapped_notice")]
    expected = {cell + arm for cell in cells for arm in arms}

    def key(row):
        return row["benchmark"], row["length"], row["arm"], row["seed"]

    summaries = {key(r): r for r in report["rows"]}
    _require(len(summaries) == len(report["rows"]) and set(summaries) == expected,
             f"incomplete {mode} panel")
    _require_r6_success(report)
    details = defaultdict(dict)
    worlds = {(i, w) for i in range(64) for w in (0, 1)}
    for r in report.pop("details"):
        _check_hashes(r)
        _require(r["backend_path"] == report["backend_path"], "mixed R6 backends")
        k, world = key(r), (r["pair_id"], r["world"])
        _require(k in expected and world not in details[k], f"unexpected or repeated {mode} world")
        details[k][world] = r
    for k, summary in summaries.items():
        rows = details[k]
        _require(summary["n_pairs"] == 64 and set(rows) == worlds, f"incomplete worlds in {k}")
        for name, field in (("paired_route", "route_correct"), ("paired_generation", "exact_4digit")):
            value = fmean(rows[i, 0][field] and rows[i, 1][field] for i in range(64))
            _require(value == summary[name], f"incorrect {name} in {k}")
        if k[2] == "b1_symtree":
            base = (*k[:2], "oracle_page", None)
            oracle = details[base]
            for w in worlds:
                _require(all(rows[w][f] == oracle[w][f] for f in
                             ("hash_before", "prefix_sha256", "question_sha256", "gold_page",
                              "gold_answer", "excluded_pages")),
                         f"unmatched R6 input in {k} world {w}")
            matched = [w for w in worlds if rows[w]["forced_pages"] == oracle[w]["forced_pages"]]
            _require(len(matched) == summary["n_matched_worlds"], f"wrong matched count in {k}")
            for fields, dest in ((("token_ids",), "token_id_mismatch_worlds"),
                                 (("code", "exact_4digit"), "code_score_mismatch_worlds"),
                                 (("first_logits_sha256",), "logit_mismatch_worlds")):
                actual = {w for w in matched if any(rows[w][f] != oracle[w][f] for f in fields)}
                saved = {(r["pair_id"], r["world"]) for r in summary[dest]}
                _require(actual == saved and len(saved) == len(summary[dest]), f"incorrect {dest} in {k}")
            diff = abs(summary["paired_generation"] - summaries[base]["paired_generation"])
            _require(diff <= 1 - summary["paired_route"], f"incorrect parity bound in {k}")
        elif not parity:
            for field in ("dictionary_bytes", "parse_ops"):
                _require(summary["mean_" + field] == fmean(r[field] for r in rows.values()),
                         f"incorrect {field} charge in {k}")
            live = details[(*k[:2], "operative_notice", None)]
            for i, w in worlds:
                row = rows[i, w]
                src = dict(operative_notice=w, neutral_notice=0, swapped_notice=1 - w)[k[2]]
                ref = live[i, src]
                follows = row["vault"] == ref["vault"] and row["forced_pages"] == [ref["gold_page"]]
                _require(follows and row["follows_notice"] is True, f"failed notice result in {k}")
                paired = rows[i, 1 - w] if k[2] == "neutral_notice" else ref
                _require(row["hash_before"] == paired["hash_before"], f"unmatched prefix in {k}")
    return report


def aggregate(runs_dir: Path, roles_json: Path | None = None):
    data, (commit, source, revision) = _load_matrix(runs_dir)
    if roles_json is not None:
        _assign_roles(data, roles_json)
    parity = _r6(runs_dir, "r6_parity")
    state = _r6(runs_dir, "r6_state_control")
    for report in (parity, state):
        _require((report["commit_sha"], report["source_sha256"], report["model_revision"])
                 == (commit, source, revision), "R6 and matrix code or reader mismatch")
    small, large = data[KU, 8192], data[KU, 16384]
    ku8, ku16 = _cohort(small, KU), _cohort(large, KU)
    nl4, nl16 = (_cohort(data[NL, length], NL) for length in (4096, 16384))
    decision = _decision(ku8, ku16, (nl4, nl16), list(large.values()),
                         independent_roles=roles_json is not None)
    rows = [r for items in data.values() for x in items.values() for r in x.values()]
    mutations = sum(r["hash_before"] != r["hash_after"] for r in rows)
    # Both R6 reports must also pass the summary and world-level checks above.
    decision["gates"]["validity"] = (not mutations and len(rows) == 2836
                                     and parity["passed"] is True and state["passed"] is True
                                     and all(r["valid_slates"] for r in rows))
    return dict(
        commit_sha=commit, source_sha256=source, model_revision=revision,
        bootstrap_seed=BOOTSTRAP_SEED, bootstrap_reps=REPS,
        role_source=("the independent role file" if roles_json is not None else
                     "the detector’s public question parser"),
        n_rows=len(rows), prefix_hash_mismatches=mutations,
        peak_vram_mb=max(r["peak_vram_mb"] for r in rows),
        devices=sorted({(r["device_id"], r["device_name"], r["backend_path"]) for r in rows}),
        cohorts={"KU 8K": ku8, "KU 16K": ku16, "NoLiMa 4K": nl4, "NoLiMa 16K": nl16},
        common_75=dict(ids=sorted(small), ku8={k: ku8[k] for k in ("n", "arms", "contrasts")},
                       ku16=_panel({k: large[k] for k in small}, KU, infer=True)),
        r6_parity=parity, r6_state_control=state, **decision,
    )


def _fmt(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.5g}"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)


def _table(header, rows):
    def line(cells):
        return "| " + " | ".join(map(_fmt, cells)) + " |"

    return "\n".join([line(header), line(["---"] * len(header)), *(line(row) for row in rows)])


def _ci(values):
    return f"[{_fmt(values[0])}, {_fmt(values[1])}]"


def _ku_tables(ku, common):
    shared, roles = [], []
    for arm, left in common["ku8"]["arms"].items():
        right = common["ku16"]["arms"][arm]
        shared.append((arm, left["hits"], right["hits"], left["scores"]["token_f1"],
                       right["scores"]["token_f1"]))
    for name, cohort in ku.items():
        for role, p in cohort["roles"].items():
            if not p["n"]:
                roles.append((name, role, 0, *([None] * 8)))
                continue
            s, rd, d = p["arms"]["S"], p["arms"]["RD"], p["contrasts"]["RD-S"]
            roles.append((name, role, p["n"], rd["active"], s["hits"], rd["hits"], d["fixes"],
                          d["losses"], d["delta_f1"], s["telemetry"]["t0"]["attn_margin_role"],
                          rd["telemetry"]["t0"]["attn_margin_role"]))
    return [
        "## KU outcomes",
        "Oold, Onear and Orand use evaluator annotations for diagnosis. Rates are fractions.",
        _table(["Cohort", "Arm", "n", "Hits", "SubNum", "Substr", "F1", "Token recall",
                "Tokens", "Abstain", "Active", "No-op", "Replays", "Pruned fraction", "Short Oold pools"],
               ((name, arm, s["n"], s["hits"], s["scores"]["ans_substr_num"],
                 s["scores"]["ans_substr"], s["scores"]["token_f1"], s["scores"]["token_recall"],
                 s["mean_answer_tokens"], s["abstention_rate"], s["active"], s["noops"],
                 s["replays"], s["pruned_frac"], s["oold_short_pool_count"])
                for name, p in ku.items() for arm, s in p["arms"].items())),
        "## Paired KU contrasts",
        _table(["Cohort", "Difference", "Fix", "Loss", "Net", "p", "ΔSubNum", "95% CI",
                "ΔF1", "95% CI", "First token changed", "Any token changed"],
               ((name, contrast, d["fixes"], d["losses"], d["net"], d["exact_two_sided"],
                 d["delta_subnum"], _ci(d["bootstrap95_subnum"]), d["delta_f1"],
                 _ci(d["bootstrap95_f1"]), d["first_token_changes"], d["token_changes"])
                for name, p in ku.items() for contrast, d in p["contrasts"].items())),
        "## Shared 75 questions",
        _table(["Arm", "8K hits", "16K hits", "8K F1", "16K F1"], shared),
        "## RD versus S by request",
        _table(["Cohort", "Role", "n", "Active", "S hits", "RD hits", "Fix", "Loss",
                "ΔF1", "S t0 role margin", "RD t0 role margin"], roles),
    ]


def _needle_table(panel):
    rows = []
    for scope, p in {"all": panel, **panel["needle"]}.items():
        if not p["n"]:
            rows.append((scope, None, 0, *([None] * 8)))
        for arm in sorted(p["arms"].keys() - {"S"}):
            s, d = p["arms"][arm], p["contrasts"][arm + "-S"]
            rows.append((scope, arm, p["n"], p["arms"]["S"]["hits"], s["hits"], d["fixes"],
                         d["losses"], s["active"], s["changed_slates"], d["token_changes"],
                         _ci(d["bootstrap95_cluster"]) if scope == "all" else None))
    return _table(["Needle", "Arm", "n", "S hits", "Hits", "Fix", "Loss", "Active",
                   "Changed slates vs S", "Token changes", "95% cluster CI"], rows)


def _r6_table(report):
    parity = report["mode"] == "r6_parity"
    if parity:
        columns = ["Matched worlds", "Logit Δ", "Token Δ", "Code Δ", "Bound met"]
    else:
        columns = ["Follows notice", "Mean dictionary bytes", "Mean parse ops"]
    rows = []
    for r in report["rows"]:
        if parity:
            counts = [len(r[k + "_mismatch_worlds"]) if r["seed"] else None
                      for k in ("logit", "token_id", "code_score")]
            extra = [r.get("n_matched_worlds"), *counts, r.get("parity_bound_ok")]
        else:
            extra = [r["follows_notice_rate"], r["mean_dictionary_bytes"], r["mean_parse_ops"]]
        rows.append((r["benchmark"], r["length"], r["arm"], r["seed"], r["paired_route"],
                     r["paired_generation"], r["mean_generation"], r["stale_copy_rate"], *extra))
    return _table(["Condition", "Length", "Arm", "Seed", "Paired route", "Paired generation",
                   "Mean generation", "Stale copy", *columns], rows)


def scoreboard(summary):
    panels = summary["cohorts"]
    ku = {name: p for name, p in panels.items() if "roles" in p}
    e = summary["evidence"]
    gates = summary["gates"]
    parts = [
        "# Turn 5 • Open-domain routing and reader parity",
        f"Commit {summary['commit_sha']} · {summary['n_rows']} joined rows · "
        f"{summary['peak_vram_mb']:.1f} MiB peak allocated on the public matrix.",
        "KU uses evidence-preserving packs. These data were inspected previously. "
        "Treat all findings as exploratory. RD versus S at 16K is primary, followed by ordered "
        "replication at 8K. All other comparisons are descriptive. Intervals use 10,000 paired "
        "question bootstraps with seed 41028. P values use exact two-sided McNemar tests.",
        "## Frozen decisions",
        _table(["Decision", "Criterion", "Met"], [
            ("Runtime validity", "All paired checks and both R6 controls passed", gates["validity"]),
            ("16K primary", "RD − S ≥4 hits and ΔF1 ≥−.010", gates["primary_16k"]),
            ("8K replication", "Primary repeated at 8K and RD − Q ≥1 hit",
             gates["ordered_replication"]),
            ("NoLiMa safety", "RD lost zero correct S items at both lengths",
             gates["zero_observed_collateral"]),
            ("Temporal attribution", "RD gains ≥2 hits over each replay control, margin gain ≥.020, "
             "no net historical or comparison loss combined, independent roles and "
             "≥10 defined paired margins on active current items",
             gates["temporal_attribution"]),
            ("Alternative quality", "Below the primary hit threshold, 16K ΔF1 ≥.030, "
             "CI lower bound >0, both lengths retain hit counts or better, NoLiMa safe",
             gates["alternative_quality_16k"]),
        ]),
        f"Role labels come from {summary['role_source']}. At 16K the detector activated on "
        f"{e['activation_rate']:.1%} of items, including {e['current_activated']} of "
        f"{e['current_n']} current requests. The RD − R0 current attention margin change at "
        f"replayed t0 was {_fmt(e['current_activated_margin_gain_t0'])} over "
        f"{e['n_defined_current_margins']} defined pairs. "
        f"The historical and comparison requests combined yielded "
        f"{_fmt(e['historical_compare_net'])} net fixes over S. "
        + ("The mechanism test is underpowered. " if gates["mechanism_underpowered"] else "")
        + ("Detector roles are provisional. Temporal attribution requires an independent role file."
           if summary["provisional_detector_roles"] else ""),
        "Validity covers observable runtime invariants, including complete joins, inputs, devices, "
        "budgets, immutable prefix hashes and inactive identity. The evaluator constructs "
        "evidence masks before generation and reduces attention in the reader process. "
        "The routing policy receives no masks. Isolation and independent cache lifetimes "
        "additionally require source and invariance checks.",
        _table(["Stop-loss condition", "Triggered"],
               ((k.replace("_", " ").capitalize(), v) for k, v in summary["stop_loss"].items())),
        *_ku_tables(ku, summary["common_75"]),
        "## NoLiMa collateral",
        "Hits use case-insensitive containment. Losses count originally correct S items. "
        "Zero activations establish identity only. Cluster intervals resample whole experiments.",
    ]
    for name, panel in panels.items():
        if "needle" in panel:
            parts.extend([f"### {name}", _needle_table(panel)])
    parts += [
        "## Evidence reads",
        "Each item contributes one mean over 96 late heads per read. Snap t0 stock and "
        "decode-only rows show planned static pages alongside actual dense attention. "
        "Replayed t0 uses sparse attention on activated items and in Onear and Orand. "
        "Natural t1 excludes early EOS. Aligned t1 uses S’s first token. "
        "Changed slates always use S as the reference, including for QD. N is the latest "
        "evidence and O is the union of earlier evidence. The binary margin is N minus O. "
        "Initial and previous role metrics require exactly one earlier evidence session. "
        "Undefined role margins are counted separately from missing reads. "
        "Span columns clip pages to KU sessions or the exact NoLiMa needle. The KU loader "
        "omits shared pages from O and does not expose turn offsets. Local support is counted "
        "in pages. Lost attention mass is unmeasured. Dashes denote undefined means.",
    ]
    for title, columns, keys in (
        ("Slate coverage", ["N hit", "N recall", "N precision", "N cap", "O hit", "O recall",
                            "O precision", "O cap", "Dual", "Harmonic", "Changed vs S", "Diversity",
                            "Tokens", "Role recall", "Role cap"], SLATE),
        ("FP32 attention", ["N", "O", "Remote", "Binary N − O", "Role margin", "Role mass",
                            "N span", "O span", "Undefined role margins"], MASS + ("n_undefined_role_margin",)),
    ):
        parts.extend([f"### {title}", _table(
            ["Cohort", "Arm", "Time", "n", *columns],
            ((name, arm, t, v["n"], *(v[k] for k in keys)) for name, p in panels.items()
             for arm, s in p["arms"].items() for t, v in s["telemetry"].items()))])
    for mode, title in (("r6_parity", "Lane 8 · R6 reader parity"),
                        ("r6_state_control", "Lane 9 · R6 state control")):
        report = summary[mode]
        parts += [f"## {title}", f"{report['device_name']} · {report['backend_path']} · "
                  f"64 pairs per condition · {report['wall_sec']:.1f} s · "
                  f"passed {_fmt(report['passed'])}", _r6_table(report)]
    return "\n\n".join(parts) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", required=True, type=Path)
    parser.add_argument("--roles-json", type=Path)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parents[2] / "workflow/01_v3_hegel_kv")
    args = parser.parse_args(argv)
    summary = aggregate(args.runs_dir, args.roles_json)
    encoded = json.dumps(summary, allow_nan=False, indent=2)
    markdown = scoreboard(summary)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "30_t5_open_domain_summary.json").write_text(encoded + "\n", encoding="utf-8")
    (args.output_dir / "30_t5_open_domain_and_parity_scoreboard.md").write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()
