# Neon Surgical Harness Prompt — MEIS v4 Wave 2 Track 6: M3 Revival (Separated Gram + Guarded Innovation + Hard-Zero Deadzone + 4-Stage CUSUM)

Respond strictly in **English**.

## Mission
Implement **Track 6** in `hegelkv/v4/`: revive `M3` (`FourStageCUSUMTrigger`) by integrating the proven `remapkv.core` primitives — **separated full Cholesky Gram `f_sup`**, **guarded directional innovation `delta`**, **hard-zero deadzone gate** (exact bitwise `0.0` write + frozen Gram/CUSUM on rejected events), and **4-stage CUSUM persistence + counterfactual decision relevance** — and evaluate on both a hardened **`M3_Condition7_Noise1000`** stream suite AND native `hegelkv` **`R2`** (`4K` & `16K`).

## Strict File Whitelist (ZERO Edits Outside This List!)
You may ONLY create/edit:
- `hegelkv/v4/track6_m3_revival.py`
- `hegelkv/v4/run_track6.py`
- `hegelkv/tests/test_v4_track6.py`
- `workflow/03_meis_v4/reports/track6_build_report.md`

**FORBIDDEN**: Do NOT modify `remapkv/`, `paper*/`, `phase*/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/`, `hegelkv/quotient/`, `hegelkv/sota_bench/`, `hegelkv/executor.py`, `hegelkv/train_eval.py`, `hegelkv/r6_qwen_adapter.py`, or any Track 1/2/3/4/5 file under `hegelkv/v4/`.

## Technical Specification
Inspect `hegelkv/modules/m3_hegel.py`, `hegelkv/modules/m3_vanilla.py`, `remapkv/core.py`, `remapkv/benchmark.py` (`_surface_bank` antipode symmetry!), `hegelkv/bench_suite.py` (`_r2`), and `hegelkv/v4/track3a_pde_multishell.py` (for clean vectorized style) before coding.

1. **`hegelkv/v4/track6_m3_revival.py`**:
   - **`RevivedM3CUSUMTrigger(nn.Module)`** implementing:
     1. **Separated full Cholesky Gram support `f_sup`**: maintain full `[B, d, d]` PSD matrix `trigger.gram_full` (in FP32 minimum!) separated from the memory state `memory.slow`. Compute `f_sup = gram_support_cholesky(gram_full, k.unsqueeze(-1), lambda_g)` (reusing `remapkv.core`), with a clean `use_diag_gram=True` ablation calling `diagonal_support`. **Crucial**: `gram_full` updates ONLY when the write gate fires (`alpha > 0`), NEVER on rejected events!
     2. **Guarded directional innovation `delta`**: reuse `remapkv.core.guarded_directional_innovation(core, v, eps)` so empty memory (`||core|| < eps`) or invalid targets supply exact `0.0` directional innovation instead of noisy normalized directions.
     3. **Hard-zero deadzone gate**: reuse `remapkv.core.deadzone_gate(logits, tau=tau_dz, valid_k=..., valid_v=...)` (with closed-gate subgradient 0 at threshold). On `alpha == 0` during inference, ensure **exact bitwise no-op** (`torch.where(noop, prev, next)`) for `memory.slow`, `trigger.gram_full`, `trigger.cusum_s`, `trigger.noise_ema`, and `trigger.local_pred`!
     4. **4-stage CUSUM persistence + counterfactual decision relevance**: keep `FourStageCUSUMTrigger`'s bounded Page statistic `z`, `s = relu(cusum + z - kappa)`, spike vs 3-step sustained logic, and counterfactual probe impact, with `disable_cusum` / `disable_deadzone` / `use_diag_gram` clean switches.
     5. **Nonlinearly separable eligibility MLP**: because antipodal surface cues in Condition 7 cap any linear halfspace at `<= 75%` population balanced accuracy (see `remapkv/benchmark.py::_surface_bank`), `RevivedM3CUSUMTrigger` uses a small 2-layer GELU MLP (`nn.Sequential(Linear(d_in, 32), GELU(), Linear(32, 1))`) on `(ctx, f_sup, s_resp, delta)` — while `t6_m3_legacy` faithfully runs frozen `hegelkv.modules.m3_hegel.FourStageCUSUMTrigger`!
   - **Hardened Stream Suite (`M3_Condition7_Noise1000`)**:
     - Raw/synthetic chronological stream with **4 distinct slices** (using antipodally symmetric, zero-centered latent quadrant cues with disjoint train/OOD nuisance templates so linear classifiers cap at `<= 75%`!):
       - `cond7_quoted_hyp_rej`: operative assertion vs quoted / hypothetical / rejected / mention distractors carrying the SAME key and new value (must commit operative, reject ALL non-operative!).
       - `noise_1000_to_1`: 1,000 distractor/chatter tokens per 1 operative flip (verify exact bitwise `0` drift / near-zero false-write rate!).
       - `sustained_vs_spike`: single isolated value spike (must reject!) vs 3 consecutive corroborating observations (must commit!). Both histories end with the same spike to break last-event shortcuts!
       - `correlated_keys_contradiction`: correlated non-orthogonal keys where full Cholesky `f_sup` separates genuinely novel vs already-supported directions better than diagonal `G_diag`.
     - Zero label leakage at inference (`context` / `is_operative` used strictly in training loss & eval scoring, NEVER passed into the trigger!).
   - **Native `hegelkv` `R2` Adapter**:
     - Wire `RevivedM3CUSUMTrigger` (and all 5 arms) cleanly as the `trigger` role inside `hegelkv.executor.HegelKVExecutor` / native `R2` eval (matching how `m3_hegel` plugs into `hegelkv/train_eval.py`) so we measure real end-to-end `R2` (`4K` & `16K`) accuracy, `binding` (quoted/hypothetical/rejected), `sustained` (3-step vs spike), `is_aba`, and `collateral`!
   - **5 Arms**:
     - `t6_m3_legacy` (frozen `hegelkv.modules.m3_hegel.FourStageCUSUMTrigger` — zero edits to `m3_hegel.py`!)
     - `t6_m3_no_deadzone` (revived MLP + full Gram + guarded innovation + CUSUM, replacing hard deadzone with soft sigmoid)
     - `t6_m3_diag_gram` (revived MLP + **diagonal** Gram + guarded innovation + hard deadzone + CUSUM)
     - `t6_m3_no_cusum` (revived MLP + full Gram + guarded innovation + hard deadzone, `disable_cusum=True`)
     - `t6_m3_revived_full` (revived MLP + full Cholesky Gram + guarded innovation + hard deadzone + 4-stage CUSUM)

2. **`hegelkv/v4/run_track6.py`**:
   - CLI supporting `--suite {cond7_noise1000, r2_native}`, `--arm`, `--steps`, `--batch-size`, `--eval-episodes`, `--eval-lens`, `--seed`, `--device`, `--amp {none,fp16,bf16}`, `--lr`, `--grad-clip`, `--output-json`.
   - `cond7_noise1000` reports per-slice: `false_write_rate`, `revision_recall`, `precision`, `balanced_acc`, `gram_drift_under_1000_distractors`, `memory_drift_under_1000_distractors`, `spike_false_commit_rate`, `sustained_commit_rate`, `correlated_separation_acc`, `write_sparsity`, `param_count`, `peak_vram_bytes`, `train_sec`, `eval_sec`.
   - `r2_native` reports `accuracy`, `binding_acc`, `sustained_acc`, `aba_acc`, `collateral_acc`, `trigger_write_rate`, `j_rt`, `param_count`, `peak_vram_bytes`, `train_sec`, `eval_sec`.

3. **`hegelkv/tests/test_v4_track6.py`**:
   - Deterministic CPU tests verifying:
     1. **Exact bitwise zero write & zero Gram drift**: across 1,000 distractor steps with closed deadzone, `memory.slow`, `trigger.gram_full`, `trigger.cusum_s`, and `trigger.noise_ema` are **bitwise identical** (`torch.equal`, including sign bits!).
     2. **Guarded directional innovation on empty memory**: `delta == 0.0` exactly when `memory.slow == 0` (even for arbitrary random `(k, v)`).
     3. **Cholesky vs diagonal separation**: construct correlated keys where `gram_support_cholesky` vs `diagonal_support` produce demonstrably distinct support values matching analytical projection math.
     4. **Antipode linear-ceiling verification**: verify cues in `cond7_noise1000` are genuinely antipodally symmetric (zero mean, no trivial coordinate leak) and a zero-label-leak test confirms mutating `labels`/`context` produces bitwise identical inference outputs.
     5. **Spike rejection vs 3-step sustained commit** logic under `RevivedM3CUSUMTrigger` vs `disable_cusum=True`.
     6. **End-to-end 2-step smoke train + eval** for ALL 5 arms on both `cond7_noise1000` and `r2_native` (`seq_len=512` or minimum valid length) with zero NaNs.
     7. Verify zero modifications to protected paths vs `744ff24`.

## Verification & Delivery
1. Run `python3 -m pytest -q hegelkv/tests/test_v4_track6.py` (CPU; must pass 100%).
2. Run quick 2-step smoke CLIs for BOTH `--suite cond7_noise1000` and `--suite r2_native` (`--arm t6_m3_revived_full --steps 2 --device cpu`) and verify valid JSON with zero NaNs.
3. Write `workflow/03_meis_v4/reports/track6_build_report.md` summarizing design, files, exact test results, and parameter counts of all 5 arms.
4. Commit your changes cleanly on branch `v4/track6-m3-revival` (single English commit message, NO checkpoints/logs). Do NOT push or merge.
