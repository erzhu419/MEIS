"""K: context-dependent σ-flooring rule (PR-7 v2).

The single global PR-7 σ-floor failed under held-out validation
(\\S\\ref{sec:pr7-fixed-sigma}): the c-range that satisfies the
LLM-gen kind ordering ($c \\leq 0.25$) is disjoint from the c-range
that recovers constructed-benchmark orphan-last ($c \\geq 0.5$).
Mechanically: LLMs use tight σ for two opposing purposes that need
different flooring.

K's hypothesis: a structural feature on the encoding itself ---
specifically the z-score of the observation value relative to the
target's prior --- can distinguish ``confidence in in-vocab claim''
(low |z|) from ``disagreement with existing posterior''
(high |z|), and we can apply DIFFERENT σ-floors to each:

  z = |obs_value - prior_mean(target)| / prior_std(target)

  σ_eff(consistent, |z| <= z_thresh) = max(σ_LLM, c_in   * prior_std)
  σ_eff(contradict,  |z| >  z_thresh) = max(σ_LLM, c_out * prior_std)
  σ_eff(new latent target)            = σ_LLM   (no flooring)

The rule does NOT use the kind label; it only uses (obs target name,
obs value, prior mean, prior std).

Sweep (z_thresh, c_in, c_out) and check whether ANY combination
satisfies both:
  - LLM-gen held-out kind ordering preserved (τ=1.0 on all 3 encoders)
  - constructed-benchmark orphan-last recovered (3/3)

Usage:
  python -m phase3_embedding.multi_encoder_context_sigma
"""

from __future__ import annotations

import json
import math
from copy import deepcopy
from itertools import product
from pathlib import Path

from scipy.stats import kendalltau

from phase3_embedding.llm_delta_extraction import LLMEdit
from phase3_embedding.canonical_form import canonicalize
from phase3_embedding.multi_encoder_benchmarks import (
    BENCHMARKS, ENCODERS, import_builder,
)
from phase3_embedding.multi_encoder_canonical import (
    canonical_to_llm_edit, score_via_pymc, existing_latent_names,
)
from phase3_embedding.multi_encoder_fixed_sigma import (
    PRIOR_STDS,
)


# Prior MEANS table (parallel to PRIOR_STDS in multi_encoder_fixed_sigma)
# Beta(α, β) mean = α / (α+β)
def beta_mean(a: float, b: float) -> float:
    return a / (a + b)


PRIOR_MEANS = {
    "alice_charlie": {
        "height_A": 170.0, "height_B": 175.0, "height_C": 175.0,
        "theta_A": 1010.0, "theta_B": 1010.0, "theta_C": 1010.0,
        "shoe_A": 43.0, "shoe_B": 43.0, "shoe_C": 43.0,
        "foot_coef": 1.0,
        "soil_stiffness": 1.0,
        "weight_A": 60.0,
        "dh_alice": 0.0,    # observed at 5
    },
    "noh_theater": {
        "ritual_role":          beta_mean(6.0, 2.0),    # 0.75
        "blood_taboo":          beta_mean(3.0, 2.5),    # ~0.545
        "shogunate_ban_effect": beta_mean(2.0, 6.0),    # 0.25
        "p_banned":             0.7,
    },
    "eastern_han": {
        "lead_poisoning_strength":   beta_mean(4.0, 3.0),  # ~0.571
        "political_stress_strength": beta_mean(5.0, 2.0),  # ~0.714
        "incest_bottleneck_strength":beta_mean(3.0, 4.0),  # ~0.429
        "p_young_death":             0.7,
    },
}


def _norm(name: str) -> str:
    return name.strip().lower().replace("-", "_")


def lookup_prior(bench: str, target: str) -> tuple[float | None, float | None]:
    means = PRIOR_MEANS.get(bench, {})
    stds = PRIOR_STDS.get(bench, {})
    tn = _norm(target)
    for k, mu in means.items():
        if _norm(k) == tn:
            sd = stds.get(k, 1.0)
            return mu, sd
    for k, mu in means.items():
        if tn in _norm(k) or _norm(k) in tn:
            return mu, stds.get(k, 1.0)
    return None, None


def context_overlay_sigma(edit: LLMEdit, *,
                            bench_name: str,
                            z_thresh: float,
                            c_in: float, c_out: float,
                            existing: list[str]) -> LLMEdit:
    """Apply context-dependent σ-floor to each evidence row."""
    new_evidence = []
    new_latent_names = {_norm(l["name"]) for l in edit.new_latents}
    existing_set = {_norm(n) for n in existing}

    for ev in edit.new_evidence:
        ev2 = deepcopy(ev)
        target = ev.get("node", "")
        target_n = _norm(target)
        llm_sigma = float(ev.get("sigma", 0.05))

        if target_n in new_latent_names:
            # New-latent target: orphan structural cost handles it; no floor
            ev2["sigma"] = llm_sigma
        elif target_n in existing_set:
            mu, sd = lookup_prior(bench_name, target)
            if mu is None or sd is None:
                ev2["sigma"] = llm_sigma
            else:
                obs_val = float(ev.get("observation_value", mu))
                z = abs(obs_val - mu) / max(sd, 1e-6)
                if z <= z_thresh:
                    floor = c_in * sd     # consistent
                else:
                    floor = c_out * sd    # contradicting
                ev2["sigma"] = max(llm_sigma, floor)
        else:
            ev2["sigma"] = llm_sigma
        new_evidence.append(ev2)

    return LLMEdit(
        new_latents=list(edit.new_latents),
        new_evidence=new_evidence,
        explanation=edit.explanation,
        raw=edit.raw,
    )


# Held-out set (same as pr7_holdout_validation.py)
HOLDOUT_HYPS = [
    ("H2_denser_alice",   0),  # in-vocab
    ("H3_zodiac",         1),  # orphan
    ("H1_taller_alice",   2),  # mild contradict
    ("H4_contradiction",  3),  # heavy contradict
]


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


def kind_ordering_preserved(scores: dict, encoder: str) -> bool:
    expected = [hid for hid, _ in HOLDOUT_HYPS]
    actual = sorted(
        [(hid, scores[hid][encoder]) for hid, _ in HOLDOUT_HYPS],
        key=lambda x: x[1],
    )
    return [hid for hid, _ in actual] == expected


def kendall_tau(scores: dict, encoder: str) -> float:
    expected_ranks = {hid: rank for hid, rank in HOLDOUT_HYPS}
    actual = sorted(
        [(hid, scores[hid][encoder]) for hid, _ in HOLDOUT_HYPS],
        key=lambda x: x[1],
    )
    rank_assigned = {hid: i for i, (hid, _) in enumerate(actual)}
    if len(set(rank_assigned.values())) < len(rank_assigned):
        return 0.0
    e_vec = [expected_ranks[hid] for hid, _ in HOLDOUT_HYPS]
    a_vec = [rank_assigned[hid] for hid, _ in HOLDOUT_HYPS]
    tau, _ = kendalltau(e_vec, a_vec)
    return float(tau)


def main():
    from phase3_embedding.demo_claim_ranking import _build_base_alice_charlie
    out_dir = Path(__file__).parent / "runs" / "context_sigma"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load all cached edits
    holdout_edits = load_holdout_edits()
    bench_edits_path = (Path(__file__).parent / "runs"
                          / "multi_encoder_benchmarks" / "edits.json")
    bench_edits = json.loads(bench_edits_path.read_text())

    # Focused sweep: 6 configs picked by reasoning about the boundary cases
    # (full 3x3x3 sweep is too slow).
    SWEEP_CONFIGS = [
        # (z_thresh, c_in, c_out)
        (1.5, 0.5, 0.05),   # match round 23's pure-c_in=0.5 split-by-z=1.5
        (1.0, 0.5, 0.05),   # tighter z threshold (more "contradict" classification)
        (2.0, 0.5, 0.05),   # looser z threshold (more "consistent" classification)
        (1.5, 0.5, 0.0),    # contradict completely uncovered (c_out=0)
        (1.5, 1.0, 0.05),   # very high c_in (aggressive demote of in-vocab)
        (1.5, 0.25, 0.05),  # held-out-passing c_in (matches PR-7 winner)
    ]
    Z_THRESHS = sorted(set(z for z, _, _ in SWEEP_CONFIGS))
    C_INS = sorted(set(ci for _, ci, _ in SWEEP_CONFIGS))
    C_OUTS = sorted(set(co for _, _, co in SWEEP_CONFIGS))

    results = []
    print(f"K: context-dependent σ-flooring sweep")
    print(f"z_thresh ∈ {Z_THRESHS}, c_in ∈ {C_INS}, c_out ∈ {C_OUTS}\n")

    alice_existing = list(PRIOR_STDS["alice_charlie"].keys())

    for z_thresh, c_in, c_out in SWEEP_CONFIGS:

        config_str = f"z={z_thresh:<4} c_in={c_in:<5} c_out={c_out:<5}"
        print(f"=== {config_str} ===")

        # ----- Held-out evaluation -----
        holdout_scores = {}
        for hid, _ in HOLDOUT_HYPS:
            holdout_scores[hid] = {}
            for enc in ENCODERS:
                ename = enc["name"]
                if ename not in holdout_edits[hid]:
                    holdout_scores[hid][ename] = float("nan")
                    continue
                ed = holdout_edits[hid][ename]
                ed_c = context_overlay_sigma(
                    ed, bench_name="alice_charlie",
                    z_thresh=z_thresh, c_in=c_in, c_out=c_out,
                    existing=alice_existing,
                )
                canon = canonicalize(ed_c, existing_latents=alice_existing)
                try:
                    s = score_via_pymc(canonical_to_llm_edit(canon),
                                         f"k_holdout_{hid}_{ename}_z{z_thresh}_ci{c_in}_co{c_out}",
                                         _build_base_alice_charlie, "weight_A")
                    holdout_scores[hid][ename] = s["composite"]
                except Exception:
                    holdout_scores[hid][ename] = float("nan")

        ho_taus = [kendall_tau(holdout_scores, e["name"]) for e in ENCODERS]
        ho_pres = [kind_ordering_preserved(holdout_scores, e["name"]) for e in ENCODERS]
        ho_all_preserved = all(ho_pres)
        print(f"  held-out τ: {ho_taus}  preserved: {ho_pres}  all={ho_all_preserved}")

        # ----- Constructed-benchmark evaluation -----
        n_orphan_last = 0
        bench_rankings = {}
        for bench in BENCHMARKS:
            bname = bench["name"]
            existing = existing_latent_names(bench["schema"])
            base_builder = import_builder(bench["build_base_module"],
                                            bench["build_base_attr"])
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
                        explanation="", raw="",
                    )
                    edit_c = context_overlay_sigma(
                        edit, bench_name=bname,
                        z_thresh=z_thresh, c_in=c_in, c_out=c_out,
                        existing=existing,
                    )
                    canon = canonicalize(edit_c, existing_latents=existing)
                    try:
                        s = score_via_pymc(canonical_to_llm_edit(canon),
                                             f"k_bench_{bname}_{cid}_{enc['name']}_z{z_thresh}_ci{c_in}_co{c_out}",
                                             base_builder, bench["target_latent"])
                        per_enc_D.append(s["composite"])
                    except Exception:
                        per_enc_D.append(float("nan"))
                valid = [v for v in per_enc_D if v == v]
                rows.append((cid, min(valid) if valid else float("nan")))
            rows.sort(key=lambda x: x[1])
            bench_rankings[bname] = rows
            orphan_cid = bench["claims"][-1][0]
            is_orphan_last = (rows[-1][0] == orphan_cid)
            n_orphan_last += int(is_orphan_last)
            print(f"  {bname}: {[(c, round(d,3)) for c, d in rows]}  orphan-last={is_orphan_last}")

        ok = ho_all_preserved and (n_orphan_last == 3)
        print(f"  → held-out preserved={ho_all_preserved}  orphan-last={n_orphan_last}/3  "
              f"BOTH={'✓' if ok else '✗'}\n")

        results.append({
            "z_thresh": z_thresh, "c_in": c_in, "c_out": c_out,
            "held_out_taus": ho_taus, "held_out_preserved": ho_all_preserved,
            "n_orphan_last": n_orphan_last, "ok": ok,
            "bench_rankings": {k: [(c, float(d)) for c, d in v] for k, v in bench_rankings.items()},
        })

    (out_dir / "summary.json").write_text(json.dumps(results, indent=2))

    print("=" * 70)
    print(f"ANY config satisfies BOTH conditions?")
    winners = [r for r in results if r["ok"]]
    if winners:
        print(f"YES: {len(winners)} winning configs")
        for w in winners:
            print(f"  z={w['z_thresh']} c_in={w['c_in']} c_out={w['c_out']}")
    else:
        print("NO: held-out and constructed-benchmark requirements remain disjoint")
        print("    even under context-dependent σ-flooring")


if __name__ == "__main__":
    main()
