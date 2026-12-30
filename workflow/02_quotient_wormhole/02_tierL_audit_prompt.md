# Tier-L Forensic Audit: `d=0` Quotient-Space Poincaré Wormhole (`exp/quotient-wormhole`)

Please respond strictly in **English**.

## Scope & Files to Audit (Read-Only)
Inspect ONLY these files inside `/home/erzhu419/mine_code/MEIS/.meis_v3_quotient_wt` (relative to `6f627e5`):
- `hegelkv/quotient/__init__.py`
- `hegelkv/quotient/equivalence.py`
- `hegelkv/quotient/m4_quotient.py`
- `hegelkv/tests/test_quotient_wormhole.py`
- `git diff 6f627e5 -- hegelkv/train_eval.py hegelkv/r6_qwen_adapter.py`
- Verify `git diff 6f627e5 -- remapkv/ hegelkv/interface.py hegelkv/__init__.py hegelkv/modules/ hegelkv/executor.py` is **empty (0 diff)**.

## Mandatory Forensic Checks
1. **Strict Causality & Zero Leakage**:
   - Does `EquivalencePartitioner` operate strictly per-row (`(sequence, cut)`) on visible/complete same-level nodes only? Can any future/incomplete/masked page (`ids < 0`), private payload byte, or target label leak into `level_mean`, `centered`, `e_u`, LSH buckets, `peer_ids`, `peer_weight`, or `glued_slot_weight`?
   - Does `quotient_off` / `sham_quotient` ever leak targets or touch private tensors?
2. **Mathematical Fidelity to `d_~ = 0` Quotient Pseudometric**:
   - Does `PoincareQuotientGeometry` keep ALL `PoincareHierarchy` parameters (`query_radius`, `feature_radius`, `_tangent`, `expmap0`, `poincare_distance`, `content_scale`, `_mix`, `raw_c`, `raw_temp`, `aux`) intact with zero Möbius warp on `tq`?
   - When `w=1.0`, does `torch.maximum(s_base, best_peer)` produce zero `+log 2` inflation bias and exact symmetry between mutual equivalents?
   - Is `guard = 12.0` on `Kind.EDGE` properly giving near-zero toll (`F.logsigmoid(12.0) ≈ -6e-6`)?
   - Is `log(w)` cleanly guarded against `inf * 0 = NaN` in BOTH forward AND backward passes for invalid/padded/non-peer slots?
   - On `glued` slots, is `log(w)` applied cleanly without unintended double-penalizing or NaN gradients?
3. **Exact Reduction & Partition Axioms**:
   - Does `quotient_off=True` reduce identically to `m4_vanilla` (`< 1e-5` max diff) for both `m4_quotient_glued` and `m4_quotient_portal`?
   - Are equivalence classes genuinely reflexive, symmetric, transitive within each class, disjoint, same-level-only, and bounded to size `<= D + 1 <= 3`?
   - Does level-mean centering exclude identical boilerplate/filler pages (`centered_norm <= 1e-3`)?
   - Is candidate probing strictly `O(U * K)` (`K=8`) with ZERO `[N, U, U]` dense matrix allocation?
4. **Executor Compatibility (`top_pages=4` `prepend`, `top_pages=1` Frontier Dedup, `prepare_direct_frozen_space`)**:
   - On `R3` (`top_pages=4`), check `executor.py:1265` `prepend(v, value=0)` and `pack(v, fill=0)` — are ALL added `slate.edge_params` keys (`quotient_peer_valid`, `quotient_peer_weight`, `glued_slot_valid`, `glued_slot_weight`, `quotient_peer_features`, etc.) 100% safe when zero-padded?
   - On `R4` (`top_pages=1`) and `R6` (`top_pages=1`), does frontier deduplication prevent any partner already in the same query's active frontier from creating redundant/cyclic expansions?
   - Does `QuotientDirectory` subclass `_Directory` cleanly so `_candidate_spans` and `prepare_direct_frozen_space()` work unmodified?
   - Check leaf IDs vs physical page ordinals for glued leaves (Case B in `glued` mode).
5. **Existing Arm Non-Regression & `quotient_off` Restoration**:
   - In `train_eval.py` and `r6_qwen_adapter.py`, are ALL existing arms untouched?
   - Is `set_quotient_off(False)` guaranteed to restore in a `finally:` block, and are `quotient_active_rate`, `quotient_override_rate`, `quotient_off_*`, and `quotient_drop` recorded accurately per eval length?
   - Does `sham_quotient=True` preserve active peer count per row & level while permuting partners with zero self-loops?

## Output Format
End with a single line:
- `VERDICT: PASS_P0_ZERO` (if zero P0 bugs / leaks / NaN traps / contract mismatches remain), OR
- `VERDICT: FAIL_P0_<count>` (listing each exact `file:line`, concrete failure mode, and minimal surgical fix).
Separate true P0 bugs from minor P1/P2 observations; avoid off-roadmap pedantry.
