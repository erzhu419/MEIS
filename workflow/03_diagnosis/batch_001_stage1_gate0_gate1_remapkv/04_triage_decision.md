# Batch 001 — Neon Triage Decision (Tier-L Forensic Audit)

**Date**: 2026-12-27  
**Audit Source**: `workflow/03_diagnosis/batch_001_stage1_gate0_gate1_remapkv/02_codex_audit.md` (independent `read-only` Codex `gpt-6.3-astra @ ultra`, fresh session).

## Triage Summary

| Issue ID | Audit Finding | Neon Disposition | Action |
|---|---|---|---|
| **P0-01** | `W_a`, `W_b`, `P_Q`, `gamma` initialized to exact analytic identity solution; 3/3 seeds pass Gate 1 at step 0 before training (randomized `P_Q` drops untrained accuracy to `0.83%`). | **ADOPT (P0 — Real Shortcut)** | Randomize `W_a`, `W_b`, `P_Q` (independent random orthogonal/Xavier init) and neutral `gamma = 1.0` for the primary learned `ReMapKV` arm; retain identity init strictly as an explicitly labeled `analytic_init_control`. Require `step0_untrained` Gate 1 to FAIL (`~1%`) and `trained` Gate 1 to PASS! |
| **P0-02** | `AdmissionHead.features` hand-codes `statement` & `qualified` with `event_label == statement & ~qualified` (exact label spoiler). | **ADOPT (P0 — Real Shortcut)** | Replace hand-coded `statement`/`qualified` decomposition and single-token `ASSERTION` enum with learned MLP over noisy multi-dimensional surface-utterance / token-cue embeddings (with distinct OOD template realizations, randomized init, zero label reconstruction at step 0). |
| **P0-03** | Mixed-batch bitwise no-op violation in `core.py` (batch-wide `torch.all(alpha == 0)` flips `-0.0` to `+0.0` on inactive elements batched with active ones). | **ADOPT (P0 — Literal Gate 0 Contract)** | Preserve inactive `(M, G)` bytes **per batch element** via `torch.where(inactive_mask, M_prev, M_next)` in Mode S, Mode W, and sequential ref; add mixed-active/inactive signed-zero regression tests. |
| **P1-01** | `_mode_s_spans` diverges from dense Mode S near innovation `eps` and clamp boundary. | **ADOPT (P1 — Real Numerical Edge Case)** | Add dense fallback margin near innovation guard & deadzone threshold + regression tests. |
| **P1-02** | `inputs.two_hop` supplies oracle hop depth in Phase I `two_hop_chain`. | **KEEP AS DECLARED PHASE I DIAGNOSTIC** | Explicitly label `two_hop_chain` as Phase I oracle-depth diagnostic; full end-to-end hop inference belongs to Phase II Transformer. |
| **P1-03** | Global-rule rank-1 test used identical probe vectors across targets and cross-world SVD. | **ADOPT (P1 — Tighter Theory Check)** | Use distinct positively-aligned probes (`normalize(k_rule + c * locator_j)`), measure actual within-world pre/post elementary write SVD, and verify nonzero incompatible control effect. |
| **P1-04** | Zero-decay projection inconsistent on all-zero Mode W path; missing feedback-gradient norm telemetry. | **ADOPT (P1)** | Apply `frobenius_project` consistently across all paths (when `max_frob_norm` is set) and log state-feedback gradient norms & norm-growth trajectory separately. |
| **P1-05** | `gate1_confirmed=true` set after 3 seeds instead of 5 confirmation seeds. | **ADOPT (P1)** | Separate `gate1_initial_3seed_passed` (`>= 3` seeds) from `gate1_confirmed` (`>= 5` seeds). |
| **P2-01** | Limited independent causal evidence from interchange in isolated Phase I. | **HOLD FOR PHASE II** | Genuine causal disambiguation (post-fork contextual KV vs. recurrent state) executes in Phase II (`Batch 002`). |
| **P2-02** | Report deployed page-logit margin alongside latent binding cosine margin. | **ADOPT (P2 — Quick Win)** | Add `routing_logit_margin` to `primary_metrics`. |
| **P2-03** | Explicitly qualify Mode W (`C=16` chunk-delayed) & correlated-key (`74.87%`) findings. | **ADOPT (P2)** | Document clearly in report and ROADMAP. |

## Next Action (Cycle 1 of 2 P0 Repair Cap)
Dispatch surgical `workspace-write` repair to Codex `gpt-6.3-astra @ ultra` (`05_p0_fix_harness_prompt.md`), verify Gate 0 + genuine Step-0-FAIL → Trained-PASS Gate 1 on CUDA, confirm `P0 = 0` via fresh `read-only` audit, commit & push, then advance immediately to **Batch 002 (Phase II Competitive Evaluation vs. `laNSA` A2 / A3 / A7)**.
