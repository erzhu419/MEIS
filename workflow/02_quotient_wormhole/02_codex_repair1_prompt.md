# Codex Cycle-1 Surgical Repair: Fix 3 P0s + 2 P1s from Tier-L Audit (`exp/quotient-wormhole`)

Please respond strictly in **English**.

## Scope & Frozen Boundaries
Work ONLY inside `/home/erzhu419/mine_code/MEIS/.meis_v3_quotient_wt` on the same 6 whitelisted files:
1. `hegelkv/quotient/__init__.py`
2. `hegelkv/quotient/equivalence.py`
3. `hegelkv/quotient/m4_quotient.py`
4. `hegelkv/tests/test_quotient_wormhole.py`
5. `hegelkv/train_eval.py`
6. `hegelkv/r6_qwen_adapter.py`

DO NOT touch `remapkv/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/`, or `hegelkv/executor.py` (must stay 0 diff vs `6f627e5`).

## Exact Issues to Fix (from `workflow/02_quotient_wormhole/02_tierL_audit.md`)

### P0-1: Masked suffix width changes visible equivalence classes (`equivalence.py:93-104, 140-144`)
- Current bug: `src = posting[:, i::self.K + 1]` schedules greedy matching using **global** posting rank, which shifts when masked suffix pages change preceding level widths.
- **Required fix**: Schedule greedy matching using **level-local** posting rank `(rank - start) % (self.K + 1)`, so appending any number of fully masked suffix pages yields identical visible equivalence classes, peers, and weights!
- Keep the exact `O(U * K)` bounded probing, zero `[N, U, U]` matrix, symmetry, disjointness, and class size `<= D + 1`.
- Add a clean regression test in `test_quotient_wormhole.py` comparing 24 identical visible leaves with 25 vs 26 allocated leaves (1 vs 2 masked suffix leaves) and asserting identical level-local peers and weights across ALL levels!

### P0-2: Reciprocal links can pay `log(w)` twice (`m4_quotient.py:68-72, 79-82, 163-166, 181-189, 224-234`)
- Current bug: For glued Case B (leaf `u` offers equivalent leaf `v`) and reciprocal `portal` edges (node `u` offers portal to `v`), the destination retains `u` in `quotient_peer_ids` with weight `w_uv`. Scoring produces `max(s_v, s_u + log w_uv) + log w_uv` — charging `log w_uv` twice!
- **Required fix**:
  1. Carry `glued_source_id` (`[A, C]`, int64, default `-1` on vertical/STOP/padded slots; note `executor.py:1265` `prepend(v, value=0)` sets slot 0's `glued_slot_valid` to `False`, so always gate on `glued_slot_valid`!) recording the exact originating node ID (`node` for portal edges and glued Case A; the originating own child leaf `l_i` for glued Case B fallback!).
  2. In `PoincareQuotientGeometry.score`: when computing `peer` scores, waive the inner `log(pw)` (i.e. add `0.0` instead of `log(pw)`) for any valid peer where `gv & (quotient_peer_ids == glued_source_id.unsqueeze(-1))` (the exact reverse of the already-charged link!). Keep inner `log(pw)` for distinct third-party peers (e.g., triangles) and parent-vs-child links.
  3. Add a focused regression test in `test_quotient_wormhole.py` matching the audit repro (`s_u = 0, s_v = -1, w_uv = 0.8`) verifying the final score equals `-0.223144` (single toll, NOT `-0.446287`) for BOTH glued Case B and portal edges, and that gradient w.r.t. `w_uv` reflects a single `log(w)` term!

### P0-3: Per-length quotient rates are averaged without denominators (`equivalence.py`, `m4_quotient.py`, `train_eval.py`, `r6_qwen_adapter.py`)
- Current bug: `_Rates` averages ratios across `index()` calls and batches (`rates.active / calls`, `rates.overrides / candidates`). E.g. `(6/8, 0/2)` gives `0.375` instead of `0.600`.
- **Required fix**:
  1. In `EquivalencePartitioner`: track detached integer counts `self.last_active_count: int = 0` and `self.last_eligible_count: int = 0` (keeping `self.last_active_rate: float` as `active_count / max(eligible_count, 1)` for convenience).
  2. In `_Rates` (`m4_quotient.py`): store integer counts `active_nodes: int = 0`, `eligible_nodes: int = 0`, `overrides: int = 0`, `candidates: int = 0`.
  3. In `QuotientDirectory.index()` / `PoincareQuotientGeometry.score()`: add those integer counts into `self.rates`.
  4. In `QuotientDirectory.quotient_override_stats()`: compute `active_nodes / max(eligible_nodes, 1)` and `overrides / max(candidates, 1)`.
  5. Verify `train_eval.py` and `r6_qwen_adapter.py` reset counts cleanly per `(length, regime)` / per `length` eval cell (no cross-batch or diagnostic-prefix contamination!).
  6. Add a regression test in `test_quotient_wormhole.py` verifying `(6/8, 0/2)` pools to `0.600` (and override `(4/8, 0/2)` pools to `0.400`).

### P1-1: Valid sham weights can be clipped at `1e-6` (`m4_quotient.py:68, 82`)
- **Minimal fix**: Change `.clamp_min(1e-6)` to `.clamp_min(1e-12)` (still fully safe in FP32 since `log(1e-12) ≈ -27.63` and `torch.autocast(..., enabled=False)` runs scoring in FP32!). Check backward finiteness for `w = 2.5e-7`.

### P1-2: Deduplicate duplicate inactive portal destinations across the same query (`m4_quotient.py:181-189`)
- **Minimal fix**: In `QuotientDirectory._portals`, deduplicate duplicate live portal targets within the same query row (`row` index) using `_duplicate_purchases` (keeping the earliest/highest-weight offer per `(row, donor)` and masking later duplicates to `-1`). Do not cross distinct query rows!

## Verification Before Finishing
- Run `python3 -m py_compile` on all 6 files.
- Verify `git diff 6f627e5 -- remapkv/ hegelkv/interface.py hegelkv/__init__.py hegelkv/modules/ hegelkv/executor.py` is EMPTY.
- Verify `git diff --check 6f627e5` passes.
- Verify `git status --short` shows only the 6 whitelisted code files + workflow files.
- Summarize exact fixes and diff stats concisely.
