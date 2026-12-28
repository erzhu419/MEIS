# Neon Triage Decision — Stage 0A v5.1 Read-Only Audit (`18_codex_regime2_v5_1_audit.md`)

- **Audited Code Commit**: `852b7a866200538247f5a2d4ff53a6be1d3c7b3d` (pushed `HEAD = 7c12472d1b058119752900f1a9001638b7d91a3c`)
- **64-Pair 4K Pretrained Verify (`seed 77`, `t242824`)**: **PASS** (`passed=true`, `copy_oracle=92.19%`, `composition_oracle=67.19%`, `unrelated_comp=75.00%`, `sparse_frozen=12.50%`, `dense_frozen=10.94%`, `sparse_frozen_unrelated=35.16%`, `stripped=0.00%`, Step-0 max diff `0.0` across all 6 trainable arms, KV immutable `true`, peak VRAM `3.34 GB`).
- **Audit Report**: `workflow/03_diagnosis/batch_006_r03_code/18_codex_regime2_v5_1_audit.md`

## Triage Disposition

All core architectural, numerical, routing, preservation, oracle, and state-diagnostic mechanics **PASSED** line-by-line independent read-only audit (`P0 = 0` on code/math/metrics).

1. **`P0-1` (`"and"` lexical connective in `F3a` rejection-first wording) — Explicitly Exempted for the 4K 250-Step Engineering Screen ONLY; Mandatory Fix in v5.2**:
   - *Rationale*: `P0-1` is part of the same single-sentence `F3a` rejection-first template phrasing (`"...permanently rejected proposed Vault {r}, and now officially uses Vault {o}."`) whose comma-position cue was already accepted for the Turn-8 §6.1 engineering screen. Because the directive page sits `>= 1,024` tokens before the query (`outside local_window=512`) and `sa` is balanced `32/32` across both worlds, this phrasing does not invalidate testing the primary Turn-8 Option A mechanism question: whether `C1/C2/C3` wake up genuine dynamic recurrent state `M` (`D_dyn >= 3 pp`, `D_cf >= 3 pp`, `paired_swap_pred_flip_rate >= 10%`, `mean_state_delta`, `delta_M_retention_ratio`) and preserve unrelated accuracy (`>= 80%`) under remote out-of-window updates.
   - *Hard Gate*: Any 2-seed 256-pair follow-up (Turn-8 §6.3) or 24-shard pilot remains strictly **BLOCKED** until `P0-1` is eliminated with matched-connective templates + punctuation-stripped lexical shortcut regression tests + refreshed pretrained oracle verification.

2. **`P1-1` (Archive-half placement heuristic `59.4%–65.2%`), `P1-2` (Evaluation-panel `mean_state` vs fixed 32-pair training-set `mean_state`), `P1-3` (Dedicated screening gate + `C0` `evidence_removed_exact`), `P1-4` (Fail-closed `C3` request-parity enforcement when verification metadata omits `request_parity_by_arm`)**:
   - *Disposition*: Accepted as **mandatory v5.2 repairs** before any 2-seed 256-pair follow-up or 24-shard pilot. For the 4K 250-step screen, Neon will score all Turn-8 §6.3 screening thresholds directly from the 4 per-arm JSON reports (and verify `frozen` `stripped_exact = 0.0` from `verify_4k_s77_64p.json` plus trained `evidence_removed_exact` on `C1..C3`).

3. **`P2-1` (Single-block 18-token `F3a` directive makes confirmed/rejected/directive block sets identical under `BLOCK=32`), `P2-2` (Packed tiny-fixture page overlap), `P2-3` (Tiny stateful-only trace overhead inside timed decode)**:
   - *Disposition*: Logged transparently. Note `P2-1` when interpreting `writer_admission_mean_{confirmed,rejected,directive}` (compare `directive` vs `archive` vs `filler` admission instead, and if `C3` wins, inspect intra-block attention pooling weights in v5.2).

## Authorized Launch (Turn-8 §6.1)
Proceed immediately with the 4-arm 4K Option A screening canary (`C0=attuner_qlora`, `C1=remapkv`, `C2=remapkv_hybrid`, `C3=remapkv_hybrid_attn`, `seed=77`, `seq_len=4096`, `steps=250`, `batch_size=4`, `eval_pairs=64` balanced dev pairs, `lr=1e-3`, `lambda_kl=0.0`, `lambda_route=0.5`, `route_margin=0.25`, `preserve_weight=0.25`, `dtype=bf16`) on `jtl110gpu` + `jtl110gpu2`.
