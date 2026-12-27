# Neon Surgical Harness Prompt — Path A Mechanism Pack (`M1`, `M2`, `M3`) for ReMapKV (MEIS v2.1.1)

Please respond strictly in **English**.

## 1. Context & Goal
Following Turn-7 ratification of our Conditional-Scope `GATE2_CONFIRMED_PASS` (`07_web_turn7_diagnosis.md`), we are executing the time-boxed **Path A Post-Confirmation Mechanism Pack** without reopening or altering ANY sealed Phase-II confirmation behavior or frozen benchmark logic.

Implement three strictly opt-in, diagnostic-only capabilities in `/home/erzhu419/mine_code/MEIS` (branch `meis-v2-concentric-kv`):
- **`M1` (`--gdn-deadzone`, `A2-DZ`)**: Matched deadzone write gate for `A2` (`laNSA`/GDN).
- **`M2` (`remapkv/scripts/eval_margin_decomposition.py`)**: Read-only margin decomposition evaluator ($m_{\text{stale}}$ vs $m_{\text{other}}$ + correction-removal & state-interchange shifts) operating on saved Phase-II checkpoints (`ckpt_*.pt`).
- **`M3` (`--clean-context-va-loss`, `CVA-clean`)**: Per-example clean-context lexical displacement diagnostic for residual arms (`A2, A3, A7`) capturing pre-residual query context $x_i$.

## 2. File Whitelist & Frozen-Asset Hard Guard
- **ALLOWED to edit/create ONLY**:
  - `remapkv/core.py`
  - `remapkv/triton_scans.py`
  - `remapkv/phase2_models.py`
  - `remapkv/phase2_experiment.py`
  - `remapkv/scripts/build_pilot_manifest.py`
  - `remapkv/scripts/eval_margin_decomposition.py` (NEW)
  - `remapkv/tests/test_path_a_mechanism_pack.py` (NEW)
- **STRICTLY FORBIDDEN to modify**:
  - `remapkv/phase2_benchmark.py` (SHA-256 MUST remain `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`)
  - All frozen MEIS v1 directories (`phase1_mvp/`..`phase5_evaluation/`, `paper*`, `reference/`, `boxing-gym/`)
  - Any existing archived ledger under `remapkv/runs/`
  - Any existing default behavior when `--gdn-deadzone` and `--clean-context-va-loss` are `False` (default): `gate2()`, `load_prior()`, `_validate_shard()`, existing `--centered-va-loss`, existing `--isolate-local-qkv`, and all 398 existing unit tests MUST remain 100% bit-compatible and pass!

## 3. Exact Specifications

### M1: Matched Deadzone Write Gate (`--gdn-deadzone`, `A2-DZ`)
1. **Mathematical Definition (Turn-7 §2.1 M1)**:
   - Keep `A2`'s GDN recurrent state, decay $a_t$, projections, event-logit supervision (raw-logit BCE on $\ell_t$), initialization, and optimizer completely unchanged.
   - Replace ONLY the write gate $\beta_t = \sigma(\ell_t)$ with:
     $$\beta_t^{\text{DZ}} = \operatorname{clip}\!\left(\frac{\sigma(\ell_t) - 0.4}{0.6},\, 0,\, 1\right)$$
   - Note explicitly in docstrings/comments that when $\beta_t^{\text{DZ}} = 0$, GDN state decay $S_t = a_t S_{t-1}$ still persists (unlike ReMapKV's exact bitwise no-op on zero-write tokens).
2. **Full-Path Consistency**:
   - Implement consistently in BOTH eager (`phase2_models.py` / `core.py`) AND Triton (`triton_scans.py`, including forward AND backward, chunked `C=16` and `decode_step` / single-step eager) so `A2-DZ` achieves FP32 eager-vs-Triton parity (`max_abs_diff <= 1e-5`) and `0` Triton fallbacks!
   - Update `_final_evaluation` nuisance write-gate mass accounting in `phase2_experiment.py` so when `gdn_deadzone=True`, `A2`'s gate mass accumulates $\beta_t^{\text{DZ}}$ (using the exact same formula) instead of raw $\sigma(\ell_t)$!
3. **CLI & Protocol Guards**:
   - Add `--gdn-deadzone` (`action="store_true"`, default `False`) to `phase2_experiment.py` and `build_pilot_manifest.py`.
   - Enforce: `--gdn-deadzone` requires `--smoke` or `--pilot` (rejected with `--confirm`), requires `--arms` to be a subset of `{"A2"}` (or cleanly applies only to `A2` while rejecting non-`A2` if `--gdn-deadzone` is passed — follow the same pattern as `--isolate-local-qkv` requiring `--arms A2` so there's zero ambiguity!), is flagged as diagnostic-only in `_gate_protocol_error()`, is included in `_protocol()` / `load_prior()` defaults (`"gdn_deadzone": False`) so existing ledgers without the key still validate identically, and is recorded in `run` metadata + manifest condition slug (`_gdn_deadzone`) + auto `pool` placement in `build_pilot_manifest.py`.

### M2: Read-Only Margin Decomposition Evaluator (`remapkv/scripts/eval_margin_decomposition.py`)
1. **Purpose (Turn-7 §2.1 M2)**:
   - Load saved Phase-II checkpoints (`ckpt_*.pt`) for any subset of arms (`A2, A3, A4, A7`), seeds, regimes, and sequence lengths, and evaluate on the **exact frozen primary panel** (`_data_seeds(seed, seq_len, confirm=..., dev_checkpoints=...)["primary"]`, `eval_pairs` e.g. `2048`) over the **full remote-page set** (`num_pages = seq_len // 32`) without mutating any checkpoint or benchmark code.
   - Inspect how checkpoints are saved in `remapkv/phase2_experiment.py` (`_save_checkpoint` / `ckpt_*.pt` structure) so the script loads weights, `arm`, `regime`, `seq_len`, `args` cleanly (and optionally verifies exact primary `paired_both_correct` matches the archived ledger within `1e-9` or `<= 1/2048` sanity check!).
2. **Exact Metrics per Run (Revision World Moved-Target Pairs + Control World)**:
   - On every moved-target example in the revision world (where gold target page $g \neq \text{stale}$), extract the final remote-page routing scores $s \in \mathbb{R}^{\text{num\_pages}}$ over all remote pages (gold labels enter metric computation ONLY, never model forward!), and compute:
     $$m_{\text{stale}} = s_g - s_{\text{stale}}, \qquad m_{\text{other}} = s_g - \max_{j \notin \{g, \text{stale}\}} s_j$$
   - Compute across three forward conditions on the exact same primary pairs:
     1. **`full`**: normal trained forward pass;
     2. **`no_correction`**: forward pass with the recurrent state / address correction zeroed out (`M=0` / `S=0` / `slots=0` / zero $\Delta q$, using the same clean state-zeroing hook as existing intervention code);
     3. **`state_interchange`**: `swap_recurrent_state` donor-host counterfactual intervention (measuring how host→donor state swap shifts $m_{\text{stale}}$ and $m_{\text{other}}$ relative to the **donor's** gold/stale pages AND host's original gold/stale pages!).
   - Also compute **control-world** $m_{\text{other}}^{\text{ctrl}} = s_{g_{\text{ctrl}}} - \max_{j \neq g_{\text{ctrl}}} s_j$ (since control world has no stale page and accounted for 52.2% of net `A4 − A3` improvement at 16K!).
   - For every margin distribution, report: `n`, `mean`, `std`, `neg_rate` (`P(m <= 0)`), quantiles `q01, q05, q10, q25, q50, q75, q90`, plus paired shift deltas `delta_full_minus_no_corr` and `delta_swap_minus_full`, AND optionally save per-example margins (compact float32 `.npz` or per-seed JSON summary) so we can compute exact paired seed-level CIs (`A4 − A3`, `A4 − A2`, `A4 − A7`).
   - Support CLI flags: `--ckpt` (repeatable or glob) or `--ckpt-root` + `--confirm/--pilot` + `--seq-len` + `--regime` + `--seeds` + `--arms` + `--eval-pairs` + `--eval-batch-size` + `--device` + `--out-json`.

### M3: Clean-Context Auxiliary Control (`--clean-context-va-loss`, `CVA-clean`)
1. **Mathematical Definition (Turn-7 §2.1 M3)**:
   - In `phase2_models.py`, capture the **pre-residual** query context $x_i$ (BEFORE adding recurrent residual $\delta$) on residual arms (`A2, A3, A7`) whenever clean-context alignment is requested.
   - In `phase2_experiment.py`, replace the broken averaged shifted-context expression used by legacy `--centered-va-loss` with the **actual per-example displacement**:
     $$d_{i,b} = F_Q(x_i + v_b) - F_Q(x_i)$$
     evaluated **per example** $i$ (NOT averaged across contexts before applying nonlinear $F_Q$!), evaluating the exact same lexical alignment objective and candidate set $v_b$, and **preserving gradients through $F_Q$** (make sure neither $x_i + v_b$ nor $x_i$ detaches $F_Q$ parameters, and document cleanly whether $x_i$ itself is detached or kept consistent with standard `lexical_align` — follow standard `lexical_align` conventions while strictly preserving gradients through $F_Q$!).
2. **CLI & Protocol Guards**:
   - Add `--clean-context-va-loss` (`action="store_true"`, default `False`) to `phase2_experiment.py` and `build_pilot_manifest.py` (mutually exclusive with `--centered-va-loss`; leave legacy `--centered-va-loss` 100% untouched!).
   - Enforce: requires `--smoke` or `--pilot` (rejected with `--confirm`), requires `--arms` subset of `{"A2", "A3", "A7"}`, implies `lexical_align=True`, flagged diagnostic-only in `_gate_protocol_error()`, included in `_protocol()` / `load_prior()` defaults (`"clean_context_va_loss": False`), and emitted with condition suffix `_clean_context_va_loss` + auto `pool` placement in `build_pilot_manifest.py`.

## 4. Verification Requirements (Run All Before Finishing)
1. Write comprehensive unit tests in `remapkv/tests/test_path_a_mechanism_pack.py` covering:
   - `M1`: deadzone formula boundary values ($\sigma(\ell) \le 0.4 \implies \beta^{\text{DZ}}=0$, $\sigma(\ell)=1 \implies 1$, decay persists when $\beta^{\text{DZ}}=0$), FP32 eager-vs-Triton forward + backward parity (`max_abs_diff <= 1e-5`) on CUDA if available (plus CPU eager test), nuisance write-gate mass uses $\beta^{\text{DZ}}$, `--confirm` rejects `--gdn-deadzone`, `_gate_protocol_error` marks it diagnostic-only, `load_prior` backward compatibility with legacy ledgers lacking the key.
   - `M2`: end-to-end smoke test saving tiny `--smoke` checkpoints for `A2, A3, A4, A7`, running `eval_margin_decomposition.py`, verifying exact schema, finite margins, `m_stale` and `m_other` match direct manual logit extraction (`atol=1e-6`), and zero mutation of checkpoint SHA-256.
   - `M3`: pre-residual $x_i$ differs from post-residual $x_i + \delta$ when residual $\delta \neq 0$, per-example $F_Q(x_i + v_b) - F_Q(x_i)$ matches direct manual evaluation (and differs from averaged-context legacy CVA), gradients flow cleanly through $F_Q$ parameters (nonzero grad norm), `--confirm` rejects `--clean-context-va-loss`, mutual exclusion with `--centered-va-loss`, and `build_pilot_manifest.py` dry-run for both `--gdn-deadzone` and `--clean-context-va-loss`.
2. Run full test suite: `/usr/bin/python3 -m pytest -q remapkv/tests/` — ALL existing 398 tests + all new tests MUST pass `100%`!
3. Verify `sha256sum remapkv/phase2_benchmark.py` equals `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98` and `git diff --stat` touches ONLY files in the whitelist.
4. Do NOT commit or push; return a concise summary of changes, exact test counts, and parity numbers.
