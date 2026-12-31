# Tier-L Forensic Re-Verification — MEIS v4 Wave 1 Cycle 1

You are performing an independent **read-only** re-verification of Cycle-1 fixes in `/home/erzhu419/mine_code/MEIS/.meis_v4_wt` (branch `meis-v4-deep-exploration`) against the prior audit (`workflow/03_meis_v4/reports/01_tierL_wave1_audit.md`).
Respond strictly in **English**. Do NOT edit any files.

## Verify Each Prior Finding
1. **Track 3A `P0-1` (Symmetric `query_scope` Access)**:
   - Confirm ALL 6 arms (`a4_single_shell`, `cms_periodic_clock`, `pde_4shell_no_aufhebung`, `pde_4shell_aufhebung`, `pde_8shell_aufhebung`, `pde_4shell_nosalience`) receive the final `query_scope` cue through an identical shared pathway, and produce strictly nonzero logit diffs on paired Return-A vs Stay-B probes.
   - Confirm `self.mix.bias` is no longer hardcoded to a majority vote for the deepest shell.
2. **Track 3A `P1-1` & Directives 3A-1/2/3 (Hardened Gate-3 & Continuous Evidence)**:
   - Confirm discrete integer-equality `binding_evidence` is replaced by continuous neural evidence/conflict inside `_event_scan()` (zero peeking at integer token equality!).
   - Confirm `AufhebungRing.archive()` uses continuous core conflict (not an oracle discrete conflict mask).
   - Confirm churn entities exceed `d_state=32` at 4K/16K/32K and local repeats break the trivial 2-adjacent-equal-tokens cheat.
   - Confirm `matched_write` filler-only drift (`4K` vs `32K`) is computed fairly and zero-gate bitwise freeze still holds.
3. **Track 3A `P1-2` (Archive Frobenius Projection)**:
   - Confirm departing archive snapshots pass through `frobenius_project(..., self.cfg.b_max)` before entering `AufhebungRing`, including small `b_max in (0.0, 0.1, 0.5)`.
4. **Track 1 `P1-3, P1-4, P1-5` + `P2`**:
   - Honest R6 `effective_use_o_inner=False`, `effective_outer_dropout_p=0.0`, `train_diagnostics` separation, rejected `r6_v4 --eval-split ood`, `None` unavailable flips, effective `portal_warmup_steps < steps` counted on optimizer steps, and `sham_wkeep` preserving `peer_weight`.
5. **Track 2 `P1-6, P1-7, P1-8, P1-9` + `P2`**:
   - `Q == 1` guard, `int64` validation before narrowing, no silent `nan_to_num`, per-generation CUDA peak VRAM reset + `prefill_alloc_mb`, strict saved-route provenance + `top_k` cap, realistic Qwen2 `theta=1e6, D=128` RoPE test.
6. **Frozen Boundary**: `git diff --stat 744ff24..HEAD` shows ZERO changes to protected v1/v2/v3 paths.

## Output Format
Start with: `VERDICT: PASS_P0_ZERO` or `VERDICT: FAIL_P0_OPEN`.
Then give a crisp checklist table (`Finding | Status (FIXED/OPEN) | File:Line Evidence`) plus any new P0/P1 findings (if any).
