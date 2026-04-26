"""Canonical-form min-over-encoders benchmark experiment.

Reads cached LLMEdits from
``runs/multi_encoder_benchmarks/edits.json`` (produced by
``multi_encoder_benchmarks.py``), applies the canonical-form
normalization, and recomputes D under the canonical PyMC ClaimSpec.
Reports per-benchmark min-D-over-canonical-encoders ranking.

The headline question: does canonical form recover orphan-last on the
benchmarks where naive min-over-encoders failed (Alice-Charlie, Noh)?

Usage:
  python -m phase3_embedding.multi_encoder_canonical
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from phase3_embedding.llm_delta_extraction import (
    LLMEdit, build_extended_model,
)
from phase3_embedding.canonical_form import (
    canonicalize, signature, min_over_admissible,
)
from phase3_embedding.multi_encoder_benchmarks import (
    BENCHMARKS, ENCODERS, import_builder,
)


def existing_latent_names(schema_text: str) -> list[str]:
    """Extract existing-latent names from a benchmark schema description.

    Heuristic: any leading-token of a 'NAME : Distribution(...)' line
    in the schema. Good enough for the three benchmarks; more robust
    parsing isn't needed.
    """
    names = []
    for line in schema_text.splitlines():
        line = line.strip()
        if " : " in line and "(" in line:
            head = line.split(" : ", 1)[0].strip()
            for name in head.replace(",", " ").split():
                if name.replace("_", "").isalnum():
                    names.append(name)
    return names


def to_llm_edit(d: dict) -> LLMEdit:
    return LLMEdit(
        new_latents=d["new_latents"],
        new_evidence=d["new_evidence"],
        explanation=d.get("explanation", ""),
        raw=d.get("raw", ""),
    )


def canonical_to_llm_edit(canon) -> LLMEdit:
    return LLMEdit(
        new_latents=list(canon.new_latents),
        new_evidence=list(canon.new_evidence),
        explanation="",
        raw="",
    )


def score_via_pymc(edit: LLMEdit, hypothesis_id: str, base_builder,
                     latent_var: str, *, seed: int = 0) -> dict:
    from phase3_embedding.claim_ranking_engine import ClaimSpec, ClaimRankingEngine
    builder = build_extended_model(base_builder, edit, hypothesis_id)
    spec = ClaimSpec(
        name=hypothesis_id, summary="",
        build_model=builder,
        structural_additions=len(edit.new_latents),
    )
    engine = ClaimRankingEngine(
        build_base_model=base_builder,
        latent_var=latent_var,
        bic_n=30,
        draws=500, tune=400, random_seed=seed,
    )
    scored = engine.rank([spec])[0]
    return dict(
        composite=float(scored.composite),
        kl_drift=float(scored.kl_drift),
        structural_term=float(scored.structural_term),
        structural_additions=len(edit.new_latents),
    )


def main():
    in_dir = Path(__file__).parent / "runs" / "multi_encoder_benchmarks"
    cache_path = in_dir / "edits.json"
    if not cache_path.exists():
        raise SystemExit(f"missing {cache_path}; run multi_encoder_benchmarks first")
    raw_edits = json.loads(cache_path.read_text())

    out_dir = Path(__file__).parent / "runs" / "multi_encoder_canonical"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Canonical-form min-over-encoders benchmark experiment")
    print(f"Reading cached LLMEdits from {cache_path}\n")

    summary = {}

    for bench in BENCHMARKS:
        bname = bench["name"]
        print(f"\n{'='*70}\n{bname}")
        existing = existing_latent_names(bench["schema"])
        print(f"  existing_latents: {existing}")
        base_builder = import_builder(bench["build_base_module"],
                                        bench["build_base_attr"])

        summary[bname] = {}

        for cid, nl in bench["claims"]:
            print(f"\n  hypothesis: {cid}  ({nl[:60]})")
            # collect the 3 encoder edits from cache
            edits: list[LLMEdit] = []
            for enc in ENCODERS:
                key = f"{bname}__{cid}__{enc['name']}"
                if key not in raw_edits:
                    print(f"    [missing cache] {enc['name']}")
                    continue
                edits.append(to_llm_edit(raw_edits[key]))

            if not edits:
                continue

            # canonicalise each
            canons = [canonicalize(e, existing_latents=existing) for e in edits]
            sigs = [signature(c, existing_latents=existing) for c in canons]
            print(f"    encoders: {[e['name'] for e in ENCODERS]}")
            print(f"    canonical |Δ|: {[c.delta_size for c in canons]}")
            print(f"    signatures: {sigs}")

            # min-over-admissible: pick the canonical with smallest |Δ|
            best_canon = min(canons,
                              key=lambda c: (c.delta_size, len(c.new_evidence)))
            print(f"    BEST canonical |Δ|={best_canon.delta_size}, "
                  f"evidence_n={len(best_canon.new_evidence)}")

            # Also score each canonical via PyMC for empirical D
            per_canon_D = []
            for i, c in enumerate(canons):
                t0 = time.time()
                try:
                    s = score_via_pymc(canonical_to_llm_edit(c),
                                         f"{bname}_{cid}_canon{i}",
                                         base_builder, bench["target_latent"])
                    per_canon_D.append(s["composite"])
                    print(f"      enc {ENCODERS[i]['name']:<16} D={s['composite']:>9.3f}  "
                          f"(|Δ|={s['structural_additions']}, KL={s['kl_drift']:.4f}) [{time.time()-t0:.1f}s]")
                except Exception as e:
                    per_canon_D.append(float("nan"))
                    print(f"      enc {ENCODERS[i]['name']:<16} FAILED: {e}")

            # score the best (smallest-Δ) canonical with extra rigor
            t0 = time.time()
            best_score = score_via_pymc(canonical_to_llm_edit(best_canon),
                                          f"{bname}_{cid}_best",
                                          base_builder, bench["target_latent"])
            print(f"    BEST D = {best_score['composite']:.3f}  [{time.time()-t0:.1f}s]")

            summary[bname][cid] = dict(
                nl=nl,
                canonical_deltas=[c.delta_size for c in canons],
                canonical_signatures=sigs,
                per_encoder_D=per_canon_D,
                best_delta=best_canon.delta_size,
                best_D=best_score["composite"],
                best_KL=best_score["kl_drift"],
            )

    (out_dir / "results.json").write_text(json.dumps(summary, indent=2))

    print(f"\n{'='*70}\nFinal canonical-form rankings (low D = coherent):")
    for bench in BENCHMARKS:
        bname = bench["name"]
        rows = []
        for cid, _ in bench["claims"]:
            if cid in summary[bname]:
                rows.append((cid, summary[bname][cid]["best_D"]))
        rows.sort(key=lambda x: x[1])
        line = " < ".join(f"{cid}({d:.3f})" for cid, d in rows)
        print(f"  {bname}: {line}")

    # Compare with the non-canonical (raw min-over-encoders) baseline
    print(f"\n{'='*70}\nComparison with raw min-over-encoders:")
    raw_results_path = in_dir / "all_results.json"
    if raw_results_path.exists():
        raw = json.loads(raw_results_path.read_text())
        for bench in BENCHMARKS:
            bname = bench["name"]
            print(f"\n  {bname}")
            print(f"    {'claim':<14}  {'raw min D':>10}  {'canon D':>10}  {'Δ raw→canon':>12}")
            for cid, _ in bench["claims"]:
                rawvals = [raw[bname][cid]["encoders"][e["name"]]["composite"]
                           for e in ENCODERS
                           if raw[bname][cid]["encoders"][e["name"]]["composite"] ==
                              raw[bname][cid]["encoders"][e["name"]]["composite"]]
                rmin = min(rawvals) if rawvals else float("nan")
                cmin = summary[bname][cid]["best_D"]
                print(f"    {cid:<14}  {rmin:>10.3f}  {cmin:>10.3f}  "
                      f"{cmin - rmin:>+12.3f}")


if __name__ == "__main__":
    main()
