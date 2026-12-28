"""Deterministic offline verification of Stage B Canary #1 & #2 forensic tables.

Reads each Stage B summary JSON and its paired per-example ledger (.jsonl or
.jsonl.gz), verifies the exact SHA-256 digest of the uncompressed JSONL bytes
against ``examples_sha256``, and emits the reproducible forensic tables:
  1. Query-blind CE (>= ln 2) and balanced directional routing (<= 50%) bounds.
  2. Initial-binding order cross-tabulation A_second / A_first at cut M_I.
  3. Target-vs-unrelated page coincidence (p_nat == p_unrel) & conditional
     unrelated accuracy given target paired success.
  4. Crossed-update (R2) chronological LAST-vs-FIRST paired target accuracy
     and p0 == p1 == p2 page-coincidence counts.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from remapkv.regime2 import stage0a_benchmark as bench

LN2 = math.log(2.0)

DEFAULT_RUNS = (
    ("canary1_b1", "remapkv/runs/regime2_stage0a/turn11_stageB_s81/b1_remapkv/stageB_s81_b1_remapkv.json"),
    ("canary1_b2", "remapkv/runs/regime2_stage0a/turn11_stageB_s81/b2_baselines/stageB_s81_b2_baselines.json"),
    ("canary2_b1", "remapkv/runs/regime2_stage0a/turn11_stageB_s81_repair2_latch/b1_remapkv_latch/stageB2_s81_b1_remapkv_latch.json"),
    ("canary2_b2", "remapkv/runs/regime2_stage0a/turn11_stageB_s81_repair2_latch/b2_baselines_latch/stageB2_s81_b2_baselines_latch.json"),
)


def _load_examples_bytes(summary_path: Path, examples_field: str) -> tuple[bytes, str]:
    base = summary_path.parent / Path(examples_field).name
    gz = summary_path.parent / (Path(examples_field).name + ".gz")
    if base.exists():
        return base.read_bytes(), base.name
    if gz.exists():
        return gzip.decompress(gz.read_bytes()), gz.name
    raise FileNotFoundError(f"Missing per-example archive: neither {base} nor {gz} exists")


def analyze_run(repo_root: Path, rel_json: str) -> dict:
    jp = repo_root / rel_json
    d = json.loads(jp.read_text(encoding="utf-8"))
    raw, source_name = _load_examples_bytes(jp, d["examples"])
    sha = hashlib.sha256(raw).hexdigest()
    if sha != d["examples_sha256"]:
        raise AssertionError(f"SHA-256 mismatch for {source_name}: {sha} != {d['examples_sha256']}")

    by_pair: dict[str, list[dict]] = {}
    by_crossed: dict[str, list[dict]] = {}
    for line in raw.decode("utf-8").splitlines():
        row = json.loads(line)
        if row["seq_len"] == 4096 and row["checkpoint"] == "final":
            if row["kind"] == "pair" and row["protocol"] == "exchangeable":
                by_pair.setdefault(row["arm"], []).append(row)
            elif row["kind"] == "crossed":
                by_crossed.setdefault(row["arm"], []).append(row)

    arms_out = {}
    for arm, r in d["arms"].items():
        tr = r["train"]
        below = [x for x in tr if x["ce"] < LN2]
        below_last100 = [x for x in tr[-100:] if x["ce"] < LN2]
        min_x = min(tr, key=lambda x: x["ce"])

        ev4, ev16 = r["eval"], r["eval_16k"]
        t4 = round(ev4["route_ctrl"] * ev4["n_pairs"]) + round(ev4["route_rev"] * ev4["n_pairs"])
        u4 = round(ev4["route_unrelated_ctrl"] * ev4["n_pairs"]) + round(ev4["route_unrelated_rev"] * ev4["n_pairs"])
        d4 = 4 * ev4["n_pairs"]
        t16 = round(ev16["route_ctrl"] * ev16["n_pairs"]) + round(ev16["route_rev"] * ev16["n_pairs"])
        u16 = round(ev16["route_unrelated_ctrl"] * ev16["n_pairs"]) + round(ev16["route_unrelated_rev"] * ev16["n_pairs"])
        d16 = 4 * ev16["n_pairs"]

        # Exact initial-order cross-tabulation & coincidence at 4K exchangeable final
        rows = by_pair[arm]
        n = len(rows)
        sec_hits = first_hits = other_hits = 0
        u_hit_u2 = n_u2 = u_hit_u1 = n_u1 = 0
        for row in rows:
            cell = bench._design_cell(row["split"], row["seed"], row["seq_len"], row["index"])
            pred_mi = row["p_U_cuts"]["M_I"][0]
            if cell.init_first:
                # initial_order = (target, unrelated) -> second-listed is unrelated_gold_page
                n_u2 += 1
                second_p, first_p = row["unrelated_gold_page"], row["gold_pages"][0]
                if pred_mi == row["unrelated_gold_page"]:
                    u_hit_u2 += 1
            else:
                # initial_order = (unrelated, target) -> second-listed is target initial (gold_pages[0])
                n_u1 += 1
                second_p, first_p = row["gold_pages"][0], row["unrelated_gold_page"]
                if pred_mi == row["unrelated_gold_page"]:
                    u_hit_u1 += 1
            if pred_mi == second_p:
                sec_hits += 1
            elif pred_mi == first_p:
                first_hits += 1
            else:
                other_hits += 1

        same_w0 = sum(row["p_nat"][0] == row["p_unrel"][0] for row in rows)
        same_w1 = sum(row["p_nat"][1] == row["p_unrel"][1] for row in rows)
        t_right = [row for row in rows if row["metrics"]["route_paired"] == 1.0]
        t_wrong = [row for row in rows if row["metrics"]["route_paired"] == 0.0]

        # Crossed-update (R2) LAST-vs-FIRST & p0 == p1 == p2 at 4K final
        xrows = by_crossed[arm]
        tot_w = 4 * len(xrows)
        same01 = sum(w[0] == w[1] for row in xrows for w in row["p_nat"])
        same012 = sum(w[0] == w[1] == w[2] for row in xrows for w in row["p_nat"])
        p0_last = [row["metrics"]["crossed_p0_paired"] for row in xrows if row["excluded_pages"][0] > row["excluded_pages"][1]]
        p0_first = [row["metrics"]["crossed_p0_paired"] for row in xrows if row["excluded_pages"][0] < row["excluded_pages"][1]]
        p1_last = [row["metrics"]["crossed_p1_paired"] for row in xrows if row["excluded_pages"][1] > row["excluded_pages"][0]]
        p1_first = [row["metrics"]["crossed_p1_paired"] for row in xrows if row["excluded_pages"][1] < row["excluded_pages"][0]]

        arms_out[arm] = {
            "ce_bound": {
                "ma100_ce": r["ma100_ce"],
                "steps_below_ln2": len(below),
                "total_steps": len(tr),
                "last100_below_ln2": len(below_last100),
                "min_ce": min_x["ce"],
                "min_ce_step": min_x["step"],
            },
            "balanced_routing_4k": {
                "target_hits": t4,
                "unrelated_hits": u4,
                "total_hits": t4 + u4,
                "denominator": d4,
                "accuracy": (t4 + u4) / d4,
            },
            "balanced_routing_16k": {
                "target_hits": t16,
                "unrelated_hits": u16,
                "total_hits": t16 + u16,
                "denominator": d16,
                "accuracy": (t16 + u16) / d16,
            },
            "pair_4k_forensics": {
                "n_pairs": n,
                "M_I_A_second": sec_hits / n,
                "M_I_A_second_count": sec_hits,
                "M_I_A_first": first_hits / n,
                "M_I_A_first_count": first_hits,
                "M_I_other_count": other_hits,
                "M_I_unrel_given_unrel_second": u_hit_u2 / n_u2,
                "M_I_unrel_given_unrel_second_counts": [u_hit_u2, n_u2],
                "M_I_unrel_given_unrel_first": u_hit_u1 / n_u1,
                "M_I_unrel_given_unrel_first_counts": [u_hit_u1, n_u1],
                "p_nat_eq_p_unrel_w0": same_w0 / n,
                "p_nat_eq_p_unrel_w0_count": same_w0,
                "p_nat_eq_p_unrel_w1": same_w1 / n,
                "p_nat_eq_p_unrel_w1_count": same_w1,
                "unrel_given_target_paired_right": (
                    sum(row["metrics"]["route_unrelated"] for row in t_right) / len(t_right)
                    if t_right else None
                ),
                "target_paired_right_n": len(t_right),
                "unrel_given_target_paired_wrong": (
                    sum(row["metrics"]["route_unrelated"] for row in t_wrong) / len(t_wrong)
                    if t_wrong else None
                ),
                "target_paired_wrong_n": len(t_wrong),
            },
            "crossed_4k_forensics": {
                "n_quartets": len(xrows),
                "n_world_queries": tot_w,
                "p0_eq_p1_count": same01,
                "p0_eq_p1_rate": same01 / tot_w,
                "p0_eq_p1_eq_p2_count": same012,
                "p0_eq_p1_eq_p2_rate": same012 / tot_w,
                "p0_paired_when_last": sum(p0_last) / len(p0_last),
                "p0_last_n_quartets": len(p0_last),
                "p0_paired_when_first": sum(p0_first) / len(p0_first),
                "p0_first_n_quartets": len(p0_first),
                "p1_paired_when_last": sum(p1_last) / len(p1_last),
                "p1_last_n_quartets": len(p1_last),
                "p1_paired_when_first": sum(p1_first) / len(p1_first),
                "p1_first_n_quartets": len(p1_first),
                "combined_paired_when_last": (sum(p0_last) + sum(p1_last)) / (len(p0_last) + len(p1_last)),
                "combined_paired_when_first": (sum(p0_first) + sum(p1_first)) / (len(p0_first) + len(p1_first)),
            },
        }

    return {
        "summary_json": rel_json,
        "examples_archive": source_name,
        "examples_sha256_verified": sha,
        "cache_sha256": d["cache_sha256"],
        "validation_sha256": d["validation_sha256"],
        "shared_init_sha256": d["shared_init_sha256"],
        "presentation_order_sha256": d["presentation_order_sha256"],
        "copy_reader_sha256": d["copy_reader_sha256"],
        "prefix_kv_immutable": d["prefix_kv_immutable"],
        "arms": arms_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Stage B forensic tables from archived JSONLs.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("remapkv/runs/regime2_stage0a/turn11_stageB_s81_repair2_latch/stageB_forensic_tables.json"),
    )
    args = parser.parse_args()
    root = args.repo_root.resolve()
    result = {
        "query_blind_ce_lower_bound": LN2,
        "query_blind_balanced_acc_upper_bound": 0.5,
        "runs": {tag: analyze_run(root, rel) for tag, rel in DEFAULT_RUNS},
    }
    out_path = args.out_json if args.out_json.is_absolute() else root / args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Verified all {len(DEFAULT_RUNS)} runs -> wrote {out_path}")


if __name__ == "__main__":
    main()
