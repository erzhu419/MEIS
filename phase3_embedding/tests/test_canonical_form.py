"""Tests for canonical-form ClaimSpec normalization (canonical_form.py).

The point of canonical form is that equivalent NL claims encoded
differently by the LLM should hash to the same canonical signature
and yield the same |Δ_h|.
"""

from __future__ import annotations

from phase3_embedding.llm_delta_extraction import LLMEdit
from phase3_embedding.canonical_form import (
    canonicalize, signature, is_equivalent, min_over_admissible,
)


# -----------------------------------------------------------------------------
# Fixture: existing Alice-Charlie latents
# -----------------------------------------------------------------------------
ALICE_BASE_LATENTS = [
    "height_A", "height_B", "height_C",
    "theta_A", "theta_B", "theta_C",
    "shoe_A", "shoe_B", "shoe_C",
    "foot_coef", "soil_stiffness",
    "weight_A", "weight_B", "weight_C",
    "dh_alice",
]


def _edit(new_latents=None, new_evidence=None) -> LLMEdit:
    return LLMEdit(
        new_latents=list(new_latents or []),
        new_evidence=list(new_evidence or []),
        explanation="",
        raw="",
    )


def test_R1_keeps_disconnected_orphan_latent():
    """LLM emits a new latent X and a tight observation pinning X.
    X has NO outgoing edge to existing graph → it's a true orphan,
    KEEP it (structural cost is meaningful)."""
    edit = _edit(
        new_latents=[
            {"name": "zodiac_A", "family": "Categorical",
             "params": {"p": [0.083] * 12}, "parents": []},
        ],
        new_evidence=[
            {"node": "zodiac_A", "observation_value": 2, "sigma": 0.05},
        ],
    )
    canon = canonicalize(edit, existing_latents=ALICE_BASE_LATENTS)
    # Corrected R1: orphan-style isolated new latent is RETAINED
    assert canon.delta_size == 1, \
        f"expected zodiac_A retained as orphan, got |Δ|={canon.delta_size}"
    print(f"[PASS] R1 (corrected): retained disconnected orphan latent "
          f"zodiac_A; |Δ_h|=1")


def test_R1_drops_mediating_shim_latent():
    """LLM emits a new latent X that is tightly pinned AND used to
    parameterize an observation on an existing latent → shim, drop X."""
    edit = _edit(
        new_latents=[
            {"name": "height_diff_shim", "family": "Normal",
             "params": {"mu": 5.0, "sigma": 1.0}, "parents": []},
        ],
        new_evidence=[
            # Tight pin on the new latent
            {"node": "height_diff_shim", "observation_value": 5, "sigma": 0.05},
            # Observation on existing latent that references the shim
            # (in raw JSON form so _references_latent picks it up)
            {"node": "height_A", "observation_value": 175.0, "sigma": 0.5,
             "rationale": "height_A = 170 + height_diff_shim"},
        ],
    )
    canon = canonicalize(edit, existing_latents=ALICE_BASE_LATENTS)
    assert canon.delta_size == 0, \
        f"expected shim dropped, got |Δ|={canon.delta_size}"
    assert any("R1" in entry for entry in canon.rewrite_log)
    print(f"[PASS] R1: dropped mediating-shim latent height_diff_shim; "
          f"|Δ_h| 1→0")


def test_R3_dedupes_duplicate_evidence():
    """Two observations on the same existing latent at the same value
    should collapse to one."""
    edit = _edit(
        new_latents=[],
        new_evidence=[
            {"node": "theta_A", "observation_value": 1060.5, "sigma": 0.10},
            {"node": "theta_A", "observation_value": 1060.5, "sigma": 0.05},
        ],
    )
    canon = canonicalize(edit, existing_latents=ALICE_BASE_LATENTS)
    assert len(canon.new_evidence) == 1
    # Should keep the tighter sigma
    assert float(canon.new_evidence[0]["sigma"]) == 0.05
    assert any("R3" in e for e in canon.rewrite_log)
    print(f"[PASS] R3: deduped two obs on theta_A; kept sigma=0.05")


def test_R4_drops_unreferenced_latent():
    """A new latent with no observation referencing it should be dropped."""
    edit = _edit(
        new_latents=[
            {"name": "ghost", "family": "Normal",
             "params": {"mu": 0.0, "sigma": 1.0}, "parents": []},
        ],
        new_evidence=[],
    )
    canon = canonicalize(edit, existing_latents=ALICE_BASE_LATENTS)
    assert canon.delta_size == 0
    assert any("R4" in e for e in canon.rewrite_log)
    print(f"[PASS] R4: dropped unreferenced latent 'ghost'")


def test_signature_invariant_under_renaming():
    """Two encodings differing only in latent name should have the
    same signature (signature uses families, not names)."""
    edit_a = _edit(
        new_latents=[
            {"name": "zodiac_A", "family": "Categorical",
             "params": {"p": [0.083] * 12}, "parents": []},
            {"name": "zodiac_C", "family": "Categorical",
             "params": {"p": [0.083] * 12}, "parents": []},
        ],
        new_evidence=[
            {"node": "zodiac_A", "observation_value": 2, "sigma": 0.5},
            {"node": "zodiac_C", "observation_value": 0, "sigma": 0.5},
        ],
    )
    # Same structure, different names; sigma=0.5 means R1 does NOT fire
    edit_b = _edit(
        new_latents=[
            {"name": "year_A", "family": "Categorical",
             "params": {"p": [0.083] * 12}, "parents": []},
            {"name": "year_C", "family": "Categorical",
             "params": {"p": [0.083] * 12}, "parents": []},
        ],
        new_evidence=[
            {"node": "year_A", "observation_value": 2, "sigma": 0.5},
            {"node": "year_C", "observation_value": 0, "sigma": 0.5},
        ],
    )
    sig_a = signature(canonicalize(edit_a, existing_latents=ALICE_BASE_LATENTS),
                       existing_latents=ALICE_BASE_LATENTS)
    sig_b = signature(canonicalize(edit_b, existing_latents=ALICE_BASE_LATENTS),
                       existing_latents=ALICE_BASE_LATENTS)
    assert sig_a == sig_b, f"sigs differ: {sig_a} vs {sig_b}"
    print(f"[PASS] signature invariant under latent renaming: {sig_a}")


def test_signature_distinguishes_orphan_from_invocab():
    """An orphan-style edit (new latents) and an in-vocab edit (no new latents)
    should hash differently."""
    orphan = _edit(
        new_latents=[
            {"name": "X", "family": "Categorical", "params": {"p": [0.5, 0.5]}, "parents": []},
        ],
        new_evidence=[{"node": "X", "observation_value": 1, "sigma": 0.5}],
    )
    invocab = _edit(
        new_latents=[],
        new_evidence=[{"node": "theta_A", "observation_value": 1060.5, "sigma": 0.05}],
    )
    s_orphan = signature(canonicalize(orphan, existing_latents=ALICE_BASE_LATENTS),
                          existing_latents=ALICE_BASE_LATENTS)
    s_invocab = signature(canonicalize(invocab, existing_latents=ALICE_BASE_LATENTS),
                           existing_latents=ALICE_BASE_LATENTS)
    assert s_orphan != s_invocab
    print(f"[PASS] orphan signature {s_orphan} differs from in-vocab {s_invocab}")


def test_min_over_admissible_picks_smallest_delta():
    """Three encodings of the same NL claim, all with the same |Δ|
    (since none of them creates a mediating shim)."""
    # Encoding A: direct obs on existing latent
    a = _edit(
        new_latents=[],
        new_evidence=[{"node": "height_A", "observation_value": 175, "sigma": 0.5}],
    )
    # Encoding B: shim — tight obs on new latent + obs on existing referencing shim
    b = _edit(
        new_latents=[
            {"name": "height_diff", "family": "Normal",
             "params": {"mu": 5.0, "sigma": 1.0}, "parents": []},
        ],
        new_evidence=[
            {"node": "height_diff", "observation_value": 5, "sigma": 0.05},
            {"node": "height_A", "observation_value": 175.0, "sigma": 0.5,
             "rationale": "height_A = 170 + height_diff"},
        ],
    )
    # Encoding C: orphan-style isolated latent (NOT a shim) — should be retained
    c = _edit(
        new_latents=[
            {"name": "extra", "family": "Normal",
             "params": {"mu": 5.0, "sigma": 1.0}, "parents": []},
        ],
        new_evidence=[
            {"node": "extra", "observation_value": 5, "sigma": 0.05},
        ],
    )

    best, all_canon = min_over_admissible(
        [a, b, c], existing_latents=ALICE_BASE_LATENTS,
    )
    deltas = [c.delta_size for c in all_canon]
    print(f"  canonical |Δ| per encoder: {deltas}")
    print(f"  best |Δ| = {best.delta_size}")
    # A: |Δ|=0 (already direct)
    # B: |Δ|=0 (shim collapsed by R1)
    # C: |Δ|=1 (orphan retained)
    assert best.delta_size == 0
    assert sorted(deltas) == [0, 0, 1]
    print(f"[PASS] min-over-admissible: A,B canonical to |Δ|=0; "
          f"C (orphan) retained at |Δ|=1; min picks 0")


if __name__ == "__main__":
    print("=== Canonical-form normalization tests ===\n")
    test_R1_keeps_disconnected_orphan_latent()
    test_R1_drops_mediating_shim_latent()
    test_R3_dedupes_duplicate_evidence()
    test_R4_drops_unreferenced_latent()
    test_signature_invariant_under_renaming()
    test_signature_distinguishes_orphan_from_invocab()
    test_min_over_admissible_picks_smallest_delta()
    print("\nAll canonical-form tests passed.")
