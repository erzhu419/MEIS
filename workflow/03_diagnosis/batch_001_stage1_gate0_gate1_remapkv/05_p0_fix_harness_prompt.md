# Neon Surgical Harness Prompt — Batch 001 P0/P1 Remediation (Cycle 1)

Please respond entirely in **English**.

## Mission
Fix ALL three P0 findings (`P0-01`, `P0-02`, `P0-03`) and accepted P1/P2 findings (`P1-01`, `P1-03`, `P1-04`, `P1-05`, `P2-02`) identified by the independent Tier-L audit (`workflow/03_diagnosis/batch_001_stage1_gate0_gate1_remapkv/02_codex_audit.md`), and verify genuine **Step-0 Untrained FAIL -> Trained PASS** on CUDA!

### Strict File Whitelist
- Allowed edits: ONLY files inside `/home/erzhu419/mine_code/MEIS/remapkv/` (`core.py`, `benchmark.py`, `phase1_experiment.py`, `tests/test_gate0_math.py`, `tests/test_benchmark_phase1.py`, and updated JSON artifacts in `remapkv/runs/phase1_gate1/`).
- STRICTLY FORBIDDEN: Do NOT modify ANY frozen MEIS v1 file or any `md/`/`workflow/`/`reviews/` file.
- Do NOT introduce any HOLD components (no 2nd shell, no Quest, no 4-branch fusion, no fetch-skipping, no Option B).

---

## Required Surgical Fixes

### 1. Fix `P0-03` & `P1-04` in `remapkv/core.py` (Per-Element Bitwise No-Op + Consistent Projection)
- In `mode_s_step`, `mode_w_chunk_wy`, and `mode_w_chunk_sequential_ref`:
  - A batch element is inactive when all its gates are `0` (and `rho == 1.0`, `max_frob_norm is None`):
    - Compute per-batch-element mask `noop = (alpha == 0)` (in Mode S) or `noop = (alpha_c == 0).all(dim=-1)` (in Mode W).
    - When `rho == 1.0` and `max_frob_norm is None`, use `torch.where(noop[..., None, None], M_prev, M_next)` and `torch.where(noop[..., None, None], G_prev, G_next)` so **every inactive batch element retains its exact original IEEE-754 bytes (including `-0.0`!) even when batched alongside active elements!**
  - When `max_frob_norm is not None`: apply `frobenius_project(M, max_frob_norm)` **consistently across ALL paths**, including zero-gate chunks/elements (so evaluating `M=2, radius=1` alone vs. batched with an active item gives identical `1.0`!).
  - Add mixed-active/inactive signed-zero (`-0.0`) regression tests in `remapkv/tests/test_gate0_math.py` for Mode S, Mode W, and sequential ref, PLUS consistent `frobenius_project` on zero-write chunks!

### 2. Fix `P0-01` & `P0-02` in `remapkv/benchmark.py` & `remapkv/phase1_experiment.py` (Genuine Learning From Random Init — NO Analytic Init or 2-Bit Label Spoiler!)
- **Remove the 2-bit admission label spoiler (`P0-02`)**:
  - Do NOT pass `Context` integer enum directly into a hand-coded `statement` / `qualified` binary decomposition!
  - Instead, in `benchmark.py`, generate a **multi-dimensional noisy surface cue representation** `utterance_features: (2, B, L, d_ctx)` (e.g., `d_ctx = 16`) for every stream position from a **fixed episode-independent surface vocabulary/template bank** (with distinct surface templates for train vs. OOD `ood_aliases_templates` — e.g., 4 train templates and 4 held-out OOD templates per syntactic class, constructed from shared semantic-role + modality subspace components PLUS Gaussian/surface nuisance noise, so no single coordinate equals `event_label` and a randomly initialized classifier cannot guess `event_label`!).
  - In `AdmissionHead`, replace hand-coded `syntax = [0.35, -0.15]` with a **randomly initialized 2-layer MLP** `Linear(d_ctx + 3, 32) -> GELU -> Linear(32, 1)` taking `(utterance_features, f_sup, s_resp, delta)` (with standard random init — zero bias toward `ASSERTION`!).
- **Remove pre-aligned identity initialization from the primary learned arm (`P0-01`)**:
  - For the primary learned `ReMapKV` model (`init_mode="random"`):
    - Initialize `W_a: (d, 2*d)` with random orthogonal/Xavier weights (NOT `[I, I]/sqrt(2)`!).
    - Initialize `W_b: (d, d)` with a random orthogonal matrix (NOT `I`!).
    - Initialize `P_Q: (d, d)` with a random orthogonal matrix (NOT `I`!).
    - Initialize `gamma` to neutral `1.0` (NOT `12 * sqrt(d)`!).
    - Make sure `entity`, `relation`, `objects`, and `addresses` live in genuinely learnable subspaces (note: `W_a`, `W_b`, `P_Q` are shared across episodes, while per-episode entity/relation/address directions are sampled from random orthonormal frames — wait: CHECK THIS MATHEMATICALLY!).
    - **CRITICAL MATHEMATICAL CHECK (READ CAREFULLY!)**:
      - If per-episode `entity`, `relation`, and `addresses` are drawn from an *arbitrary independent random $SO(d)$ rotation per episode*, then `P_Q @ W_b` MUST equal $c \cdot I$ (or a scalar multiple of the fixed shared frame) to map arbitrary episode `objects` back into `addresses`! Can gradient descent **genuinely learn** `W_a -> [Q_k, Q_k]/sqrt(2)`, `W_b -> Q_v`, `P_Q -> c * Q_v^T` (so `P_Q @ W_b -> c * I`, aligning arbitrary random orthogonal `W_b` and `P_Q` from scratch!) AND learn `gamma` AND learn the 2-layer MLP `AdmissionHead` from random initialization?!
      - **YES!!** Because for any orthogonal $Q_v$, $M \approx \sum (Q_v a_i) (W_a [e_i; r_i])^\top$, so $P_Q (M \hat{q}) \approx (P_Q Q_v) a_i \propto a_i$ as soon as gradient descent learns $P_Q \approx c W_b^\top$ and $W_a$ aligns entity+relation probes to the same key subspace — **starting from completely independent random matrices `W_a`, `W_b`, `P_Q` and `gamma=1.0`, Step-0 accuracy is ~1% (random chance!), and gradient descent MUST genuinely align `W_a`, `W_b`, `P_Q`, `gamma`, AND the MLP `AdmissionHead`!**
      - Even stronger: let `entity` and `relation` have distinct learned transformation matrices inside the benchmark (e.g., fixed dataset-level orthogonal mixing matrices `U_ent`, `U_rel`, `U_obj` applied to episode embeddings so even `I` is NOT the solution — the model MUST learn `W_a`, `W_b`, `P_Q` from scratch!). Verify that `step0_untrained` accuracy is `~1%` (`gate1_pass.all == False`) AND `trained` accuracy crosses ALL Gate 1 thresholds (`>= 95%` target, `>= 90%` paired & interchange, `gate1_pass.all == True`)!
  - Retain an explicitly labeled `analytic_init_control` (only when `init_mode="analytic"`, evaluated separately in the report for comparison — NEVER the main learned model!).
  - In `phase1_experiment.py`, on EVERY seed evaluate and log on the **EXACT SAME held-out episodes**:
    1. `step0_untrained` (before any optimizer step — verify `gate1_pass.all == False`!)
    2. `trained` (after AdamW training — verify `gate1_pass.all == True`!)
  - Tune training steps/LR cleanly (e.g., 150–400 steps on CUDA takes only ~10–30 seconds on RTX 4060!) so convergence from completely random initialization is rock-solid across all 3 seeds (`0, 1, 2`) AND generalizes cleanly to `ood_aliases_templates`!

### 3. Fix `P1-01` (`_mode_s_spans` Numerical Boundary Safety)
- In `_mode_s_spans`: if any background token has prediction norm within `[0.5 * eps, 2.0 * eps]` (near the discontinuous innovation guard) OR has admission probability within `[tau - 1e-3, tau + 1e-3]` (near the deadzone kink), fall back cleanly to the dense `_scan` Mode S loop! Add regression tests in `test_benchmark_phase1.py` covering both boundary cases and proving exact agreement between `_mode_s_spans` and dense `_scan`!

### 4. Fix `P1-03` (Stronger Rank-1 Global-Rule Control)
- In `benchmark.py` and `phase1_experiment.py`:
  - Give each dependent global-rule target query a **distinct, positively aligned probe** (e.g., `q_hat_j = normalize(alpha_rule * k_rule + beta_loc * k_entity_j)` with `k_rule^T q_hat_j > 0.7`, NOT identical probe vectors across all targets!).
  - Measure the SVD rank of the **actual within-world pre/post elementary write** (`Delta_S = (q_tilde_post - q_tilde_pre) @ addresses^T / sqrt(d)`) rather than cross-world rank-2 differences!
  - Tighten `rank_one_control` pass criteria: require `compatible.max_score_shift_rank == 1`, `compatible.all_targets_both_worlds >= 0.90`, `incompatible.max_score_shift_rank == 1`, `incompatible.target_accuracy > 0.0` (nonzero effect, ruling out degenerate rank-0 collapse!), AND `incompatible.all_targets_both_worlds == 0.0`!

### 5. Fix `P1-04`, `P1-05`, & `P2-02` (Telemetry & Confirmation Labeling)
- Log `routing_logit_margin` (deployed page-logit gap `s(target) - s(stale)`) alongside latent `overwrite_margin` (`P2-02`).
- Log `feedback_grad_norm` (separate gradient norm on state-dependent admission parameters) and `max_state_frob_norm` across the stream (`P1-04`).
- Separate `gate1_initial_3seed_passed` (`len(runs) >= 3`, full 4K/128-page/2048-pair protocol, `step0_untrained` FAILED, `trained` PASSED on all seeds) from `gate1_confirmed` (strictly requires `len(runs) >= 5`) (`P1-05`).
- Explicitly label `two_hop_chain` as `two_hop_chain_oracle_depth_diagnostic` in the stress report (`P1-02`).

---

## Mandatory Verification Before Returning
1. Run `/usr/bin/python3 -m pytest remapkv/tests/ -v` — ALL tests must pass (including new mixed-batch signed-zero, projection, span-boundary, and random-init step-0-fail tests!).
2. Run `/usr/bin/python3 -m remapkv.phase1_experiment --smoke --device cuda` AND full 3-seed 4K `/usr/bin/python3 -m remapkv.phase1_experiment --gate1 --seeds 0,1,2 --eval-pairs 2048 --seq-len 4096 --num-pages 128 --device cuda`.
3. Verify in the saved JSON report (`remapkv/runs/phase1_gate1/gate1_S_full.json`) that:
   - `step0_untrained` FAILS Gate 1 (near ~1% target accuracy on all 3 seeds);
   - `trained` PASSES every Gate 1 check on all 3 seeds (`gate1_initial_3seed_passed == True`);
   - `git status -s` shows ZERO modifications outside `remapkv/`.
4. Return concise English summary of exact fixes, test results, and Step-0 vs. Trained metrics.
