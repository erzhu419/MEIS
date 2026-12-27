# Neon Surgical Harness Prompt — Batch 001 Cycle-2 Final Remediation (`P0-02` & `P1-01`)

Please respond entirely in **English**.

## Mission
Close the **ONLY two remaining open findings** from `workflow/03_diagnosis/batch_001_stage1_gate0_gate1_remapkv/08_codex_recheck.md` (`P0-02` and `P1-01`; all other 6 findings already PASSED!). Do NOT regress any passing test or metric!

### Strict File Whitelist
- Allowed edits: ONLY inside `/home/erzhu419/mine_code/MEIS/remapkv/` (`core.py`, `benchmark.py`, `phase1_experiment.py`, `tests/test_gate0_math.py`, `tests/test_benchmark_phase1.py`, and regenerated JSONs in `remapkv/runs/phase1_gate1/`).
- STRICTLY FORBIDDEN: Zero edits to frozen MEIS v1 files or `md/`/`workflow/`/`reviews/`.

---

## Exact Surgical Fixes

### 1. Close `P0-02` Permanently (Eliminate ANY Single-Feature or Linear-Stump Admission Shortcut)
- Root cause found by auditor: in `benchmark.py:39–53,360–377`, a single threshold `utterance_features[..., 10] > 1.3` recovered 100% of admission labels across all 6,144 primary pairs and passed Gate 1!
- **Required Fix in `remapkv/benchmark.py`**:
  1. Construct `utterance_features: (2, B, L, d_ctx)` (`d_ctx = 16`) using a **compositional XOR / nonlinear multi-axis encoding rotated by a fixed dense random orthogonal matrix $Q_{\text{ctx}} \in O(16)$**:
     - Specifically, encode syntactic class via **two orthogonal latent axes $(s_1, s_2)$ in a 2D XOR geometry** (e.g., `ASSERTION` uses BOTH $(+1, +1)$ and $(-1, -1)$ across its templates, while `BACKGROUND`/`MENTION` and `QUOTED`/`HYPOTHETICAL`/`REJECTED` occupy $(+1, -1)$ and $(-1, +1)$, plus distinct template nuisance directions in the remaining 14 dimensions and Gaussian noise), then apply a fixed dense orthogonal rotation $Q_{\text{ctx}} \in O(16)$ (seeded deterministically) so **every single coordinate AND every linear hyperplane in $\mathbb{R}^{16}$ has near-chance / strictly imperfect separability**!
     - Ensure held-out OOD templates (`ood_aliases_templates`) sit in the same nonlinear compositional XOR quadrants with unseen nuisance-subspace template vectors, so a genuine 2-layer nonlinear MLP `AdmissionHead` learns the compositional rule and generalizes 100% to OOD, whereas **NO 1D single-coordinate threshold AND NO linear classifier** can solve primary admission or pass Gate 1!
  2. **Add a strict automated anti-shortcut regression test** in `remapkv/tests/test_benchmark_phase1.py`:
     - Fit the **best possible single-coordinate threshold stump** across ALL 16 coordinates (`d=0..15`, both `>` and `<` directions) on training examples AND fit a **linear logistic regression / least-squares classifier** on `utterance_features` alone;
     - Assert that **no single coordinate achieves `>= 0.85` balanced accuracy / F1** on primary admission labels AND that replacing `AdmissionHead` with the best fitted single-coordinate stump **STRICTLY FAILS Gate 1**!

### 2. Close `P1-01` Permanently (100% Bitwise-Causal Mode S — Eliminate Retroactive Whole-Stream Fallback!)
- Root cause found by auditor: `_mode_s_spans` used a different batched GEMM kernel than dense `_scan` and triggered **whole-stream retroactive fallback** when a future token (token 15) hit the boundary guard, causing token 1 and token 14 to change when token 15 was perturbed (violating Gate 0 future-token invariance!).
- **Required Fix in `remapkv/core.py` & `remapkv/phase1_experiment.py`**:
  - **REMOVE `_mode_s_spans` completely** (zero lookahead, zero retroactive whole-stream fallback, zero switched GEMM kernel!).
  - Instead, accelerate dense causal Mode S **strictly causally** by caching the Cholesky factor `L_chol` of `(G + lambda_g * I)` inside the forward chronological loop `t = 0 .. L-1` (only recomputing `L_chol` for batch elements / steps where `alpha_{t-1} != 0` — strictly causal, depends ONLY on past tokens `< t`!) and calling the EXACT same per-step matvec/innovation/gate math at every token `t`!
  - *(Verify wall-clock speed on CUDA RTX 4060: full 3-seed 4K `--gate1` must stay fast, e.g., `< 3–5 min` total! If Python loop over 2,048 steps is slow on GPU, verify actual timing first; note that when `L_chol` is cached and `M @ k` + MLP run on batch size 256, 2,048 steps on RTX 4060 is super fast, or you may skip ONLY the Cholesky recompute when `alpha == 0` while executing the exact same `M @ k` matvec — zero lookahead, 100% bitwise causal!)*
  - **Add an explicit strict causal invariance regression test** in `remapkv/tests/test_benchmark_phase1.py` replicating the auditor's exact adversarial test: perturb future tokens `t > t0` (including near the innovation guard `2.02e-6` and deadzone boundary) and assert **bitwise exact equality (`torch.equal`)** of every admission gate, state `(M, G)`, and routed page at all `t <= t0`!

---

## Mandatory Verification Before Returning
1. Run `/usr/bin/python3 -m pytest remapkv/tests/ -v` — ALL tests pass (including the new single-coordinate & linear-stump anti-shortcut tests AND bitwise Mode S future-token invariance test!).
2. Run `/usr/bin/python3 -m remapkv.phase1_experiment --smoke --device cuda` AND full 3-seed 4K `/usr/bin/python3 -m remapkv.phase1_experiment --gate1 --seeds 0,1,2 --eval-pairs 2048 --seq-len 4096 --num-pages 128 --device cuda`.
3. Verify in `remapkv/runs/phase1_gate1/gate1_S_full.json`:
   - `step0_untrained`: `gate1_pass.all == False` (~0.8–1.2% target acc);
   - `trained`: `gate1_initial_3seed_passed == True` (`3/3` seeds pass EVERY Gate 1 criterion, OOD `>= 98%`, `gate1_confirmed == False`);
   - Best single-coordinate stump fails Gate 1 (`verified in test` + logged!).
4. Verify `git status -s` shows zero modifications outside `remapkv/` and report exact runtime, test count, and metrics.
