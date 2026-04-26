"""PR-7: fixed-σ-by-rule overlay on multi-encoder benchmark.

Reuses cached LLM-emitted edits from
``runs/multi_encoder_benchmarks/edits.json`` and replaces each
auxiliary-observation σ with

    σ_eff = max(LLM_σ, c · prior_std(target))

where prior_std is read from the benchmark's base belief network
(Beta/Normal priors). Sweeps c ∈ {0.05, 0.10, 0.25, 0.50} and
reports orphan-last status under min-over-three-encoders for each.

Pre-registered hypothesis (paper §6.7): for some c, orphan-last
recovers from 1/3 (LLM-σ) to ≥ 2/3 (fixed-σ-by-rule).

Usage:
  python -m phase3_embedding.multi_encoder_fixed_sigma
"""

from __future__ import annotations

import json
import math
import time
from copy import deepcopy
from pathlib import Path

from phase3_embedding.llm_delta_extraction import (
    LLMEdit, build_extended_model,
)
from phase3_embedding.canonical_form import canonicalize, signature
from phase3_embedding.multi_encoder_benchmarks import (
    BENCHMARKS, ENCODERS, import_builder,
)
from phase3_embedding.multi_encoder_canonical import (
    canonical_to_llm_edit, score_via_pymc,
    existing_latent_names,
)


# ----------------------------------------------------------------------
# Prior std table per benchmark (read off the schema descriptions).
# Beta(α, β) std = sqrt(αβ / [(α+β)^2 (α+β+1)]).
# ----------------------------------------------------------------------

def beta_std(a: float, b: float) -> float:
    return math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))


PRIOR_STDS = {
    "alice_charlie": {
        "height_A": 10.0, "height_B": 5.0, "height_C": 5.0,
        "theta_A": 30.0, "theta_B": 30.0, "theta_C": 30.0,
        "shoe_A": 1.0, "shoe_B": 1.0, "shoe_C": 1.0,
        "foot_coef": 1.0,        # LogNormal — rough effective std
        "soil_stiffness": 1.0,   # HalfNormal — rough effective std
        "weight_A": 60.0,        # deterministic, ~theta * (h/100)^3 spread
        "dh_alice": 1.0,
    },
    "noh_theater": {
        "ritual_role":         beta_std(6.0, 2.0),
        "blood_taboo":         beta_std(3.0, 2.5),
        "shogunate_ban_effect": beta_std(2.0, 6.0),
        "p_banned":            0.20,   # rough effective std
    },
    "eastern_han": {
        "lead_poisoning_strength":    beta_std(4.0, 3.0),
        "political_stress_strength":  beta_std(5.0, 2.0),
        "incest_bottleneck_strength": beta_std(3.0, 4.0),
        "p_young_death":              0.20,
    },
}


def _norm(name: str) -> str:
    return name.strip().lower().replace("-", "_")


def lookup_prior_std(bench_name: str, target: str,
                       fallback: float = 1.0) -> float:
    table = PRIOR_STDS.get(bench_name, {})
    target_n = _norm(target)
    for k, v in table.items():
        if _norm(k) == target_n:
            return v
    # try substring fallback for slight name variations
    for k, v in table.items():
        if target_n in _norm(k) or _norm(k) in target_n:
            return v
    return fallback


def overlay_sigma(edit: LLMEdit, *, bench_name: str, c: float) -> LLMEdit:
    """Return a deep copy of `edit` with each evidence row's σ replaced
    by max(LLM_σ, c · prior_std(target))."""
    new_evidence = []
    for ev in edit.new_evidence:
        ev2 = deepcopy(ev)
        target = ev.get("node", "")
        prior_std = lookup_prior_std(bench_name, target, fallback=1.0)
        floor = c * prior_std
        llm_sigma = float(ev.get("sigma", 0.05))
        ev2["sigma"] = max(llm_sigma, floor)
        new_evidence.append(ev2)
    return LLMEdit(
        new_latents=list(edit.new_latents),
        new_evidence=new_evidence,
        explanation=edit.explanation,
        raw=edit.raw,
    )


def main():
    in_dir = Path(__file__).parent / "runs" / "multi_encoder_benchmarks"
    cache_path = in_dir / "edits.json"
    if not cache_path.exists():
        raise SystemExit(f"missing {cache_path}")
    raw_edits = json.loads(cache_path.read_text())

    out_dir = Path(__file__).parent / "runs" / "multi_encoder_fixed_sigma"
    out_dir.mkdir(parents=True, exist_ok=True)

    C_VALUES = [0.05, 0.10, 0.25, 0.50]
    print(f"PR-7 fixed-σ-by-rule sweep: c ∈ {C_VALUES}")
    print(f"σ_eff = max(LLM_σ, c · prior_std(target))\n")

    summary = {c: {} for c in C_VALUES}

    for bench in BENCHMARKS:
        bname = bench["name"]
        existing = existing_latent_names(bench["schema"])
        base_builder = import_builder(bench["build_base_module"],
                                        bench["build_base_attr"])
        for c in C_VALUES:
            summary[c][bname] = {}

        print(f"\n{'='*70}\n{bname}")

        for cid, nl in bench["claims"]:
            for c in C_VALUES:
                summary[c][bname][cid] = {"per_encoder_D": [], "min_D": None}

            print(f"\n  hypothesis: {cid}")
            for enc in ENCODERS:
                key = f"{bname}__{cid}__{enc['name']}"
                if key not in raw_edits:
                    continue
                base_edit = LLMEdit(
                    new_latents=raw_edits[key]["new_latents"],
                    new_evidence=raw_edits[key]["new_evidence"],
                    explanation=raw_edits[key].get("explanation", ""),
                    raw=raw_edits[key].get("raw", ""),
                )

                for c in C_VALUES:
                    edit_c = overlay_sigma(base_edit, bench_name=bname, c=c)
                    canon = canonicalize(edit_c, existing_latents=existing)
                    canonical_edit = canonical_to_llm_edit(canon)
                    try:
                        s = score_via_pymc(canonical_edit,
                                            f"{bname}_{cid}_{enc['name']}_c{c}",
                                            base_builder, bench["target_latent"])
                        D = s["composite"]
                    except Exception as e:
                        D = float("nan")
                    summary[c][bname][cid]["per_encoder_D"].append(D)
                    print(f"    enc {enc['name']:<16} c={c:<5} "
                          f"|Δ|={canon.delta_size}  D={D:9.3f}")

            for c in C_VALUES:
                vals = [v for v in summary[c][bname][cid]["per_encoder_D"]
                        if v == v]
                summary[c][bname][cid]["min_D"] = min(vals) if vals else float("nan")

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n{'='*70}\nOrphan-last status by c:\n")
    for c in C_VALUES:
        n_orphan_last = 0
        print(f"--- c = {c} ---")
        for bench in BENCHMARKS:
            bname = bench["name"]
            rows = []
            for cid, _ in bench["claims"]:
                d = summary[c][bname][cid]["min_D"]
                rows.append((cid, d))
            rows.sort(key=lambda x: x[1])
            ranking = " < ".join(f"{cid}({d:.3f})" for cid, d in rows)
            # Identify orphan claim — last in our convention is h_zodiac/h_voice/h_orphan
            orphan_cid = bench["claims"][-1][0]  # last in list is orphan by convention
            last_cid = rows[-1][0]
            is_orphan_last = (last_cid == orphan_cid)
            n_orphan_last += int(is_orphan_last)
            mark = "✓ orphan-last" if is_orphan_last else "✗"
            print(f"  {bname}: {ranking}  [{mark}]")
        print(f"  → orphan-last on {n_orphan_last}/3 benchmarks under c = {c}\n")


if __name__ == "__main__":
    main()
