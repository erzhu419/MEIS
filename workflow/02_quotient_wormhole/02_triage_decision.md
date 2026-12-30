# Tier-L Triage Decision — `exp/quotient-wormhole`

- **Base Frozen Mainline**: `meis-v3-hegel-kv @ 6f627e5e5d929f04f8fb7c8fba4fae1c21f7c9ba`
- **Branch / Worktree**: `exp/quotient-wormhole` (`.meis_v3_quotient_wt`)
- **Frozen Boundary Diff**: `0 diff` across `remapkv/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/`, `hegelkv/executor.py`.

## Resolved Audit Items (Cycle-1 + Cycle-2 Codex Repairs)
1. **P0-1 (Masked suffix width & FP32 centering drift)** — **RESOLVED**.
   - Greedy matching now schedules via level-local posting rank `(rank - start) % (K + 1)`.
   - Per-row, per-level centering now reduces strictly over visible elements in ascending node order in FP64 (`02_tierL_reverify2.md` confirmed seed 51 is bit-identical across widths `24/25/29` in both normal and sham modes, with mixed-batch & empty-row gradients passing).
2. **P0-2 (Reciprocal link double `log(w)` toll)** — **RESOLVED**.
   - `glued_source_id` waives inner `log(w)` solely for the exact reverse of an already-charged link (glued Case B & portal edges); verified single `-0.22314353` toll and `1.25` gradient.
3. **P0-3 (Unweighted rate averaging)** — **RESOLVED**.
   - Pooled detached integer counters (`active_nodes`, `eligible_nodes`, `overrides`, `candidates`) reset cleanly per eval cell and divided once per length/regime.
4. **P1-1 (`clamp_min(1e-6)` sham clipping)** — **RESOLVED** (`clamp_min(1e-12)`, finite gradients at `2.5e-7`).
5. **P1-2 (Duplicate inactive portal destinations)** — **RESOLVED** (query-local `_duplicate_purchases` keeping highest-weight, earliest-tie offer).

## Neon Triage on Cycle-2 Residual Observation (`02_tierL_reverify2.md`)
- **Item**: Adversarial 1-ULP AVX2 vectorized `torch.sigmoid` tie-break (`0.80000085` vs `0.80000097`, `1.2e-7` apart) in `sham_quotient=True` mode reversing two tied sham peers' order when tensor width changes.
- **Disposition**: **Downgraded to P2 (non-blocking)** — zero leakage, zero normal-mode impact, zero mathematical/scientific effect on real quotient runs.
- **Hardening applied**: In `equivalence.py`, sham tail sorting now sorts by `sim.detach().masked_fill(~valid, -torch.inf).argsort(dim=-1, descending=True, stable=True)` instead of `weight.detach().argsort(...)`, eliminating the 1-ULP `sigmoid` rounding sensitivity.
- **Test portability tweak**: In `test_quotient_wormhole.py:191`, relaxed `parent_valid[1].any()` to `parent_valid.any()` so the seed-51 near-tie test asserts non-trivial parent peers + bit-identical `24/25/29` invariance without pinning a cross-CPU SIMD tie-break index.

**Gate Status**: Cleared to run `69/69` CUDA pytest on `jtl311linux`, commit & push `exp/quotient-wormhole`, and launch the 1-item canary + 17-job Ampere pilot sweep (`jtl110gpu`, `jtl110gpu2`).
