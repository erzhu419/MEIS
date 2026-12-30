#!/usr/bin/env python3
"""Part A — Turn-6 zero-GPU readback: 3B R6 item-level paired agreement, flip matrix, and 10K bootstrap CI."""
from __future__ import annotations

import json
import random
from pathlib import Path

BASE = Path("/home/erzhu419/mine_code/MEIS/hegelkv/runs/routeB")
OUT = Path("/home/erzhu419/mine_code/MEIS/.meis_v3_quotient_wt/workflow/02_quotient_wormhole/turn6_partA_r6.json")
SEEDS = [1, 2, 3]
ARMS = ["full_kv", "oracle_page", "b1_symtree_s1", "b1_symtree_s2", "b1_symtree_s3"]


def percentile(xs: list[float], q: float) -> float:
    ys = sorted(xs)
    pos = (len(ys) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ys) - 1)
    frac = pos - lo
    return ys[lo] * (1.0 - frac) + ys[hi] * frac


def analyze_condition(name: str, folder: Path, is_evicted: bool) -> dict:
    rows = [json.loads(line) for line in (folder / "items.jsonl").read_text().splitlines() if line.strip()]
    assert len(rows) == 640, (name, len(rows))
    by_key = {}
    for r in rows:
        key = (r["arm"], r["seed"], r["pair_id"], r["world"])
        assert key not in by_key, f"Duplicate key {key} in {name}"
        by_key[key] = r
        assert r["length"] == 16384

    # Check question_sha256 equality across all arms for each (pair_id, world)
    for pid in range(64):
        for w in (0, 1):
            q_hashes = {by_key[(arm, None if arm in ("full_kv", "oracle_page") else int(arm[-1]), pid, w)]["question_sha256"] for arm in ARMS}
            assert len(q_hashes) == 1, (name, pid, w, q_hashes)
        if is_evicted:
            p0 = by_key[("full_kv", None, pid, 0)]["prefix_sha256"]
            p1 = by_key[("full_kv", None, pid, 1)]["prefix_sha256"]
            assert p0 == p1, (name, pid, "evicted full_kv prefix mismatch!")

    # Verify forced_pages == [selected_page] on routed rows
    routed_arms = ["b1_symtree_s1", "b1_symtree_s2", "b1_symtree_s3"]
    for arm in routed_arms:
        s = int(arm[-1])
        for pid in range(64):
            for w in (0, 1):
                r = by_key[(arm, s, pid, w)]
                assert r["forced_pages"] == [r["selected_page"]], (name, arm, pid, w, r["forced_pages"], r["selected_page"])

    oracle_pair_ok = [
        bool(by_key[("oracle_page", None, pid, 0)]["exact_4digit"]) and bool(by_key[("oracle_page", None, pid, 1)]["exact_4digit"])
        for pid in range(64)
    ]
    full_pair_ok = [
        bool(by_key[("full_kv", None, pid, 0)]["exact_4digit"]) and bool(by_key[("full_kv", None, pid, 1)]["exact_4digit"])
        for pid in range(64)
    ]

    fit_reports = {}
    diff_vs_oracle = []  # [fit][pid]
    diff_vs_full = []    # [fit][pid]
    total_route_mismatch_pairs = 0

    for arm in routed_arms:
        s = int(arm[-1])
        eq_worlds = 0
        tok_mismatch = 0
        code_mismatch = 0
        mismatch_pairs = 0
        b1_pair_ok = []
        gains_or, losses_or = 0, 0
        gains_fk, losses_fk = 0, 0
        d_or, d_fk = [], []
        for pid in range(64):
            pair_match = True
            for w in (0, 1):
                rb = by_key[(arm, s, pid, w)]
                ro = by_key[("oracle_page", None, pid, w)]
                if rb["selected_page"] == ro["gold_page"]:
                    eq_worlds += 1
                    if rb["token_ids"] != ro["token_ids"]:
                        tok_mismatch += 1
                    if rb["code"] != ro["code"]:
                        code_mismatch += 1
                else:
                    pair_match = False
            if not pair_match:
                mismatch_pairs += 1
            ok = bool(by_key[(arm, s, pid, 0)]["exact_4digit"]) and bool(by_key[(arm, s, pid, 1)]["exact_4digit"])
            b1_pair_ok.append(ok)
            oo, fo = oracle_pair_ok[pid], full_pair_ok[pid]
            if ok and not oo: gains_or += 1
            if oo and not ok: losses_or += 1
            if ok and not fo: gains_fk += 1
            if fo and not ok: losses_fk += 1
            d_or.append(int(ok) - int(oo))
            d_fk.append(int(ok) - int(fo))
        total_route_mismatch_pairs += mismatch_pairs
        diff_vs_oracle.append(d_or)
        diff_vs_full.append(d_fk)
        fit_reports[arm] = dict(
            pairs_routed=64 - mismatch_pairs,
            mismatch_pairs=mismatch_pairs,
            pairs_correct=sum(b1_pair_ok),
            eq_page_worlds=eq_worlds,
            token_id_mismatches_on_eq_page=tok_mismatch,
            code_mismatches_on_eq_page=code_mismatch,
            vs_oracle_gains=gains_or,
            vs_oracle_losses=losses_or,
            vs_full_gains=gains_fk,
            vs_full_losses=losses_fk,
        )

    # 10,000 pair-level bootstrap (keeping both worlds & all 3 fits together)
    rng = random.Random(20261231)
    boot_or, boot_fk = [], []
    per_pair_or = [sum(diff_vs_oracle[f][pid] for f in range(3)) / 3.0 for pid in range(64)]
    per_pair_fk = [sum(diff_vs_full[f][pid] for f in range(3)) / 3.0 for pid in range(64)]
    for _ in range(10000):
        idx = [rng.randrange(64) for _ in range(64)]
        boot_or.append(sum(per_pair_or[i] for i in idx) / 64.0)
        boot_fk.append(sum(per_pair_fk[i] for i in idx) / 64.0)

    mean_or = sum(per_pair_or) / 64.0
    mean_fk = sum(per_pair_fk) / 64.0
    return dict(
        condition=name,
        n_rows=len(rows),
        oracle_pairs_correct=sum(oracle_pair_ok),
        full_kv_pairs_correct=sum(full_pair_ok),
        total_route_mismatch_pairs=total_route_mismatch_pairs,
        empirical_max_abs_gap_pp=100.0 * total_route_mismatch_pairs / (3 * 64),
        evicted_full_kv_prefix_equal=is_evicted,
        fits=fit_reports,
        b1_minus_oracle_mean_pp=100.0 * mean_or,
        b1_minus_oracle_ci95_pp=[100.0 * percentile(boot_or, 0.025), 100.0 * percentile(boot_or, 0.975)],
        b1_minus_full_mean_pp=100.0 * mean_fk,
        b1_minus_full_ci95_pp=[100.0 * percentile(boot_fk, 0.025), 100.0 * percentile(boot_fk, 0.975)],
    )


def main() -> None:
    report = {
        "r6_retained": analyze_condition("r6_retained", BASE / "qwen3b_r6_retained", False),
        "r6_evicted": analyze_condition("r6_evicted", BASE / "qwen3b_r6_evicted", True),
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
