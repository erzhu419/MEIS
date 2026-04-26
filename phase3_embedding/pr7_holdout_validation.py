"""PR-7 held-out validation: pick c on LLM-gen hypotheses, evaluate
on 3 constructed benchmarks.

Held-out set: the 4 LLM-gen Alice-Charlie hypotheses from
``runs/llm_delta_multiencoder/edits.json``. The intuitive kind
ordering is known a priori:
  H2_denser_alice (in-vocab) <
  H3_zodiac (orphan) <
  H1_taller_alice (mild contradict) <
  H4_contradiction (heavy contradict)

We sweep c, score each hypothesis under each c using PR-7's
σ-flooring rule, and pick the smallest c at which the held-out
ordering is preserved (Kendall τ = 1.0 vs the intuitive order)
across all 3 encoders.

Then we evaluate that c on the 3 constructed benchmarks
(re-using the multi-encoder benchmark cached edits) and report
whether orphan-last is recovered.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

from scipy.stats import kendalltau

from phase3_embedding.llm_delta_extraction import LLMEdit, build_extended_model
from phase3_embedding.canonical_form import canonicalize
from phase3_embedding.multi_encoder_benchmarks import (
    BENCHMARKS, ENCODERS, import_builder,
)
from phase3_embedding.multi_encoder_canonical import (
    canonical_to_llm_edit, score_via_pymc, existing_latent_names,
)
from phase3_embedding.multi_encoder_fixed_sigma import (
    overlay_sigma, PRIOR_STDS,
)


# Alice-Charlie LLM-gen held-out set (from
# runs/llm_delta_multiencoder/edits.json). The intuitive kind ordering:
HOLDOUT_HYPS = [
    ("H2_denser_alice",   0),  # in-vocab — rank 0 (most coherent)
    ("H3_zodiac",         1),  # orphan
    ("H1_taller_alice",   2),  # mild contradict
    ("H4_contradiction",  3),  # heavy contradict — rank 3 (least coherent)
]

C_VALUES = [0.05, 0.10, 0.25, 0.50, 1.00]

ALICE_SCHEMA_NAME = "alice_charlie"  # for prior_std lookup


def load_holdout_edits():
    path = (Path(__file__).parent / "runs"
              / "llm_delta_multiencoder" / "edits.json")
    raw = json.loads(path.read_text())
    out = {}
    for hid, _ in HOLDOUT_HYPS:
        out[hid] = {}
        for enc in ENCODERS:
            key = f"{hid}__{enc['name']}"
            if key in raw:
                out[hid][enc["name"]] = LLMEdit(
                    new_latents=raw[key]["new_latents"],
                    new_evidence=raw[key]["new_evidence"],
                    explanation=raw[key].get("explanation", ""),
                    raw=raw[key].get("raw", ""),
                )
    return out


def score_holdout(holdout_edits, c: float, base_builder):
    """Score each (hypothesis × encoder) under PR-7 with given c.

    Returns: dict[hid][encoder] -> D
    """
    existing = list(PRIOR_STDS["alice_charlie"].keys())
    out = {}
    for hid, _ in HOLDOUT_HYPS:
        out[hid] = {}
        for enc in ENCODERS:
            ename = enc["name"]
            if ename not in holdout_edits[hid]:
                out[hid][ename] = float("nan")
                continue
            edit = holdout_edits[hid][ename]
            edit_c = overlay_sigma(edit, bench_name="alice_charlie", c=c)
            canon = canonicalize(edit_c, existing_latents=existing)
            try:
                s = score_via_pymc(
                    canonical_to_llm_edit(canon),
                    f"holdout_{hid}_{ename}_c{c}",
                    base_builder, "weight_A",
                )
                out[hid][ename] = s["composite"]
            except Exception:
                out[hid][ename] = float("nan")
    return out


def kind_ordering_preserved(scores: dict, encoder: str) -> bool:
    """Check if the held-out kind ordering is preserved under encoder."""
    expected = [(hid, rank) for hid, rank in HOLDOUT_HYPS]
    actual = [(hid, scores[hid][encoder]) for hid, _ in HOLDOUT_HYPS]
    actual_sorted = sorted(actual, key=lambda x: x[1])
    actual_order = [hid for hid, _ in actual_sorted]
    expected_order = [hid for hid, _ in expected]
    return actual_order == expected_order


def kendall_tau(scores: dict, encoder: str) -> float:
    expected_ranks = {hid: rank for hid, rank in HOLDOUT_HYPS}
    actual_ranks = sorted(
        [(hid, scores[hid][encoder]) for hid, _ in HOLDOUT_HYPS],
        key=lambda x: x[1],
    )
    rank_assigned = {hid: i for i, (hid, _) in enumerate(actual_ranks)}
    e_vec = [expected_ranks[hid] for hid, _ in HOLDOUT_HYPS]
    a_vec = [rank_assigned[hid] for hid, _ in HOLDOUT_HYPS]
    if len(set(a_vec)) < len(a_vec):  # ties
        return 0.0
    tau, _ = kendalltau(e_vec, a_vec)
    return float(tau)


def main():
    print("PR-7 held-out validation\n")
    print(f"Held-out hypotheses (Alice-Charlie LLM-gen):")
    for hid, rank in HOLDOUT_HYPS:
        print(f"  rank {rank}: {hid}")
    print()
    print(f"Sweeping c ∈ {C_VALUES}\n")

    from phase3_embedding.demo_claim_ranking import _build_base_alice_charlie
    holdout = load_holdout_edits()

    # Step 1: pick c on held-out
    print("=" * 70)
    print("STEP 1: pick c on held-out set")
    print("=" * 70)
    holdout_results = {}
    for c in C_VALUES:
        scores = score_holdout(holdout, c, _build_base_alice_charlie)
        holdout_results[c] = scores

        taus = []
        preserves_all = True
        print(f"\n--- c = {c} ---")
        for enc in ENCODERS:
            ename = enc["name"]
            tau = kendall_tau(scores, ename)
            preserved = kind_ordering_preserved(scores, ename)
            taus.append(tau)
            if not preserved:
                preserves_all = False
            order = sorted(
                [(hid, scores[hid][ename]) for hid, _ in HOLDOUT_HYPS],
                key=lambda x: x[1],
            )
            order_str = " < ".join(f"{hid[:5]}({d:.2f})" for hid, d in order)
            print(f"  {ename:<16} τ={tau:+.2f}  preserved={preserved}  "
                  f"{order_str}")
        mean_tau = sum(taus) / len(taus) if taus else float("nan")
        print(f"  → mean τ across encoders: {mean_tau:+.2f}; "
              f"preserves on all encoders: {preserves_all}")

    # Pick smallest c with τ=1.0 on all encoders
    chosen_c = None
    for c in C_VALUES:
        scores = holdout_results[c]
        if all(kind_ordering_preserved(scores, enc["name"]) for enc in ENCODERS):
            chosen_c = c
            break
    print(f"\n=> Chosen c (smallest with τ=1.0 on all encoders): {chosen_c}")

    if chosen_c is None:
        print("No c achieves τ=1.0 on all encoders. Falling back to c=0.5")
        chosen_c = 0.5

    # Step 2: evaluate on 3 constructed benchmarks
    print(f"\n{'=' * 70}")
    print(f"STEP 2: evaluate chosen c = {chosen_c} on 3 constructed benchmarks")
    print("=" * 70)

    in_dir = Path(__file__).parent / "runs" / "multi_encoder_benchmarks"
    bench_edits = json.loads((in_dir / "edits.json").read_text())

    n_orphan_last = 0
    for bench in BENCHMARKS:
        bname = bench["name"]
        existing = existing_latent_names(bench["schema"])
        base_builder = import_builder(bench["build_base_module"],
                                        bench["build_base_attr"])
        print(f"\n  {bname}")
        rows = []
        for cid, _ in bench["claims"]:
            per_enc_D = []
            for enc in ENCODERS:
                key = f"{bname}__{cid}__{enc['name']}"
                if key not in bench_edits:
                    continue
                edit = LLMEdit(
                    new_latents=bench_edits[key]["new_latents"],
                    new_evidence=bench_edits[key]["new_evidence"],
                    explanation="",
                    raw="",
                )
                edit_c = overlay_sigma(edit, bench_name=bname, c=chosen_c)
                canon = canonicalize(edit_c, existing_latents=existing)
                try:
                    s = score_via_pymc(
                        canonical_to_llm_edit(canon),
                        f"holdout_eval_{bname}_{cid}_{enc['name']}",
                        base_builder, bench["target_latent"],
                    )
                    per_enc_D.append(s["composite"])
                except Exception:
                    per_enc_D.append(float("nan"))
            valid = [v for v in per_enc_D if v == v]
            min_D = min(valid) if valid else float("nan")
            rows.append((cid, min_D))
        rows.sort(key=lambda x: x[1])
        ranking_str = " < ".join(f"{cid}({d:.3f})" for cid, d in rows)
        orphan_cid = bench["claims"][-1][0]
        last_cid = rows[-1][0]
        is_orphan_last = (last_cid == orphan_cid)
        n_orphan_last += int(is_orphan_last)
        print(f"    {ranking_str}")
        print(f"    [orphan-last: {is_orphan_last}]")

    print(f"\n=> Held-out-validated c = {chosen_c}")
    print(f"=> Orphan-last on {n_orphan_last}/3 benchmarks under held-out c")


if __name__ == "__main__":
    main()
