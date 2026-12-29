# Turn-14 Milestone Dossier — Stage C Complete (`PASS`, 169/169 Checks, 16,704 Verified Rows) & Pre-Freeze Stage D `Seed 91` Optimization-Saddle Governance Fork (ZERO `test` Access)

- **Date**: 2026-12-29
- **Repository**: `https://github.com/erzhu419/MEIS` (branch `meis-v2-concentric-kv`)
- **Code Commit**: `d64ed1c754f202eb298051613cd2d4e444d024dc` (5/5 frozen files bit-for-bit untouched; `32/32` `test_kvbind.py` + `151/151` regression tests = `183/183` green; real Qwen2.5-1.5B GPU canary passed).
- **Sealed `test` Split Integrity**: **100% SEALED AND UNTOUCHED.** Zero `test` documents have been generated or evaluated (`example_count = 0` on all 5 `stageD_train` runs).

---

## 1. Stage C Primary Confirmation (`seeds 82–84`, Fresh `dev`, Fixed Step-1,200 Final Checkpoint) — `PASS` (`169/169` Checks, `0` Failed)

Independent readback (`python3 -m remapkv.regime2.kvbind_eval_gates --stage stageC --reference-s81-dir ...`) verified:
- **13,824 rows** across **192 panels** and **864 distinct `dev` documents**, with **0 document overlap** across seeds `82, 83, 84` AND **0 document overlap** against the 288 archived Stage B+ v4 `s81` documents.
- **5/5 frozen file SHA-256 exact matches**, `prefix_kv_immutable = True` everywhere, `copy_reader_sha256` unchanged before/after eval, `0` NaN/Inf gradients, `c0_static pair = 0.0%`, `query_blind J4 = 0.0% / X3 = 0.0%`, `zero_state = 0.0%`, `pred_exchange_rate = 100.0%`.
- Archived summary: `remapkv/runs/regime2_stageC/stageC_gates_summary.json` (plus all 3 `.json` + `.jsonl.gz` files under `remapkv/runs/regime2_stageC/primary/s{82,83,84}/`).

### Table 1A — All 7 Primary Arms + 2 GDN Inference Decay-Clamps (Fixed Step 1,200, 3-Seed Mean `s82–84`)

| Arm | 4K Pair | 4K Unrel | **4K J4** | **4K X-Both** | **4K X-All3** | 16K-ZS Pair | 16K-ZS Unrel | **16K-ZS J4** | **16K-ZS X-Both** | **16K-ZS X-All3** | 16K Copy J4 | 16K Rebind |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`a4_wy` (Primary)** | 98.96% | 99.09% | **97.92%** | **95.83%** | **94.79%** | 99.48% | 98.70% | **97.92%** | **97.92%** | **95.83%** | 79.17% | 91.45% |
| **`a4_innov`** | 98.70% | 99.61% | 98.18% | 95.31% | 94.27% | 99.48% | 98.44% | 97.40% | 96.88% | 95.83% | 78.65% | 92.05% |
| **`a2_gdn` (trainable `b0=9.5`)** | 99.74% | 98.96% | 98.70% | 95.83% | 93.75% | 100.00% | 96.35% | 95.83% | 96.88% | 95.83% | 77.08% | 92.10% |
| `a2_gdn_clamp_one` ($\gamma\equiv 1$) | 99.74% | 98.96% | 98.70% | 95.83% | 93.75% | 100.00% | 96.35% | **95.83%** | 96.88% | **95.83%** | 77.08% | 92.10% |
| `a2_gdn_clamp_init` ($\gamma\equiv\sigma(9.5)$) | 99.48% | 98.96% | 98.44% | 95.83% | 93.75% | 99.48% | 94.53% | **93.75%** | 95.83% | **92.71%** | 76.04% | 92.05% |
| **`a3_residual` (aligned $U_0=W_{\mathrm{addr}}^\top, \beta$)** | 82.55% | 83.46% | **73.70%** | 76.04% | **66.15%** | 82.29% | 83.85% | **74.48%** | 72.92% | **64.58%** | 60.42% | 92.10% |
| **`slot_memory` ($K=8$, learnable $s_w, s_r$)** | 63.02% | 45.83% | **39.84%** | 36.98% | **7.81%** | 63.02% | 39.84% | **35.94%** | 41.67% | **5.21%** | 29.17% | — |
| `query_blind` | 13.28% | 10.94% | **0.00%** | 0.00% | **0.00%** | 10.42% | 9.90% | **0.00%** | 0.00% | **0.00%** | 0.00% | — |
| `c0_static` | 0.00% | 7.81% | **0.00%** | 0.00% | **0.00%** | 0.00% | 3.65% | **0.00%** | 0.00% | **0.00%** | 0.00% | — |

### Table 1B — Per-Seed Breakdown (`s82 / s83 / s84`) & Key Telemetry
- **`a4_wy` (Primary)**:
  - 4K J4: `98.44% / 98.44% / 96.88%` | 4K X-All3: `96.88% / 90.62% / 96.88%` | 4K Donor: `98.44% / 99.61% / 99.61%` | 4K Rebind: `100.0% / 100.0% / 99.21%`
  - 16K-ZS J4: `96.88% / 96.88% / 100.00%` | 16K-ZS X-All3: `96.88% / 93.75% / 96.88%` | 16K-ZS Donor: `100.0% / 99.22% / 100.0%` | 16K Rebind: `94.55% / 90.91% / 88.89%`
- **Aligned `a3_residual` ($U_0 = W_{\mathrm{addr}}^\top$, learnable $\beta$) — Exact Turn-13 §3.2 Prediction Confirmed**:
  - `s82`: `4K J4=96.88%, X3=95.31% | 16K J4=98.44%, X3=93.75%` (`beta=1.7785`, `pre_norm_ratio=0.0584`, `cosine_to_r=0.9665`)
  - `s83`: `4K J4=25.78%, X3=7.81% | 16K J4=26.56%, X3=3.12%` (`beta=1.2753`, `pre_norm_ratio=0.0404`, `cosine_to_r=0.9112`)
  - `s84`: `4K J4=98.44%, X3=95.31% | 16K J4=98.44%, X3=96.88%` (`beta=1.7918`, `pre_norm_ratio=0.0555`, `cosine_to_r=0.9753`)
  - Document-level discordances (`a4_wy` vs `a3_residual`): 4K J4 `a4_only=97, a3_only=4`; 4K X3 `58 vs 3`; 16K J4 `47 vs 2`; 16K X3 `31 vs 1`. Even with aligned orthonormal initialization, A3 succeeds only when $\beta$ grows to ~1.8 to approximate the dedicated readout (`cos >= 0.966`), and still collapses under residual interference on `s83` (`+23.4 to +31.3 pp` mean gap).
- **Temperature-Corrected `slot_memory` ($K=8$, learnable $s_w, s_r$ init `8.0`)**:
  - Learned `(s_w, s_r)`: `s82=(8.96, 8.68)`, `s83=(11.49, 10.93)`, `s84=(8.25, 8.39)`.
  - Per-seed 16K-ZS J4 / X-All3: `s82: 45.31% / 3.12%`, `s83: 62.50% / 12.50%`, `s84: 0.00% / 0.00%`. Document discordances vs `a4_wy`: 4K J4 `223 vs 0`, 4K X3 `167 vs 0`, 16K J4 `119 vs 0`, 16K X3 `87 vs 0`.
- **GDN Decay Telemetry & Inference Clamp Proof (Turn-13 §4.2)**:
  - Training decay trajectory (3-seed mean): `step 50: q50=1.000000, sat_one_frac=84.64%` -> `step 250: 98.60%` -> `step 1200: 98.93%` (`min=0.999852`).
  - 16K evaluation telemetry across all 3 seeds: `gamma q50 = 1.000000`, `sat_one_frac = 99.71–99.76%`, `R_init2q median = 1.0000`, `R_dir2q median = 1.0000`, `R_upd1to2 median = 1.0000`.
  - Inference-time clamps on trained `a2_gdn` checkpoints: `clamp_one` ($\gamma\equiv 1$) produces **0.00 pp change** on every single seed & metric (`95.83%` 16K J4, `95.83%` 16K X3); `clamp_init` ($\gamma\equiv\sigma(9.5)$) degrades 16K-ZS J4 (`95.83% -> 93.75%`, `-2.08 pp`), 16K-ZS X-All3 (`95.83% -> 92.71%`, `-3.12 pp`), and 16K-ZS unrelated (`96.35% -> 94.53%`, `-1.82 pp`). This empirically establishes that trainable GDN succeeds on Regime 2 by saturating $\gamma_t \to 1$ (recovering decay-free delta-rule `a4_wy`).

---

## 2. Stage C Bounded Mechanism Pack (All 7 Runs Complete & Independently Verified — Total 16,704 Stage C Rows)

### 2.1 Paired `a4_wy` vs Matched Additive Associative Memory (`a4_additive`, Turn-13 §2.2)
Run via `--preset stageC_mech` (`s82–84`, identical `shared_init_sha256`, `cache_sha256`, `presentation_order_sha256`, `copy_reader`, and 4K/16K evaluation panels; `remapkv/runs/regime2_stageC/mech_additive/s{82,83,84}/`):

| Length | Arm | Seed 82 (`J4 / X3`) | Seed 83 (`J4 / X3`) | Seed 84 (`J4 / X3`) | **3-Seed Mean J4** | **3-Seed Mean X-All3** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **4K** | **`a4_wy`** | `89.84% / 92.19%` | `96.88% / 95.31%` | `92.19% / 90.62%` | **92.97%** | **92.71%** |
| **4K** | `a4_additive` | `0.00% / 0.00%` | `93.75% / 89.06%` | `93.75% / 87.50%` | 62.50% | 58.85% |
| **16K-ZS** | **`a4_wy`** | `90.62% / 93.75%` | `92.19% / 96.88%` | `95.31% / 90.62%` | **92.71%** | **93.75%** |
| **16K-ZS** | `a4_additive` | `0.00% / 0.00%` | `93.75% / 90.62%` | `92.19% / 53.12%` | 61.98% | 47.92% |

- **`a4_wy` beats `a4_additive` on `crossed_all3` on 3/3 seeds at BOTH lengths** (`+33.86 pp` 4K mean, **`+45.83 pp` 16K-ZS mean**!). Even on `s84` where `a4_additive` converged cleanly on 4K pairs (`93.75%`), additive memory collapsed from `87.50% -> 53.12%` (`-34.4 pp`) on 16K-ZS `crossed_all3`, while `a4_wy` held `90.62%` (`+37.5 pp` same-seed advantage). This directly refutes the "local binding + plain additive storage" objection.

### 2.2 Strict `exchangeable-only` Transfer (`val_crossed = 0`, Fixed Step 1,200, Turn-13 P1-02)
Run via `--preset stageC_exch_only` (`s82–84`, ZERO crossed training docs AND ZERO crossed validation docs; `remapkv/runs/regime2_stageC/mech_exch_only/s{82,83,84}/`):
- **4K (3-seed mean)**: `pair = 99.22%`, `unrel = 98.44%`, **`J4 = 97.92%`**, **strict zero-shot `x_both = 97.40%`** (`96.88 / 98.44 / 96.88%`), `x_all3 = 77.08%` (`79.69 / 62.50 / 89.06%`).
- **16K Double-Zero-Shot (length + composition, 3-seed mean)**: `pair = 98.44%`, `unrel = 96.88%`, **`J4 = 95.31%`** (`100.0 / 90.62 / 95.31%`), **`x_both = 98.96%`** (`100.0 / 96.88 / 100.0%`), **`x_all3 = 81.25%`** (`81.25 / 71.88 / 90.62%`).

### 2.3 16K Reader Digit-4 / Late-Page Forensics & 4K+16K Length-Calibrated Reader Sensitivity (Turn-13 §5)
- **Stage C Primary 4K-only reader diagnostics across all 3 seeds (1,056 unique forced-gold 16K requests)**:
  - **64/64 (100.0%) of copy errors begin at digit 4** (`first_wrong_digit = {1: 0, 2: 0, 3: 0, 4: 64}`).
  - **60/64 (93.75%) concentrate on pages `>= 108`**: `<108` accuracy = **`99.50%`** (`4/801` errors; `100.00%` on `s83` and `s84`), `>=108` accuracy = **`76.47%`** (`60/255` errors), with digit-4 margins dropping by ~9–10 logits (`eos: 25.4 -> 15.8`, `punct: 20.9 -> 11.4`, `other_digit: 16.6 -> 7.2`).
- **Separately labeled 4K+16K length-calibrated reader sensitivity (`s82`, `30` steps 4K + `30` steps 16K on `train` only; `remapkv/runs/regime2_stageC/mech_length_reader/s82/stageC_lenreader_s82.json`)**:
  - 4K-only reader 16K forced-gold: `94.60%` (`19/352` errors, 19/19 at digit 4, `>=108: 80.25%`), `16K copy_gen J4 = 78.12% / X3 = 59.38%` (routing `93.75% / 84.38%`).
  - **4K+16K length-calibrated reader 16K forced-gold**: **`100.00%` (`0/352` errors; `<108: 100.00% (0/271)`, `>=108: 100.00% (0/81)`)**, digit-4 margins on `>=108` restored (`eos: 16.64 -> 27.74`, `punct: 13.19 -> 20.14`, `other_digit: 8.59 -> 17.28`), **`16K length_calibrated_copy_gen J4 = 93.75% / X3 = 84.38%`** (**0 generation losses** relative to routing!).

---

## 3. Pre-Freeze Stage D Phase-1 Training Observation (`seeds 91–95`, `dev` ONLY — ZERO `test` Access)

After Stage C passed `169/169` checks, we ran Stage D Phase-1 Training (`--preset stageD_train --mode train --seed 91..95`, strictly `train` + `dev` only, `example_count = 0`, ZERO `test` documents generated or touched). Before freezing the 35 checkpoints and unlocking `test`, we inspected the `dev` training/validation logs (`remapkv/runs/regime2_stageD/s{91..95}/stageD_train_s{91..95}.json`):

| Seed | `a4_wy` (`val_J4 / X3 / val_ce`) | `a4_innov` (`val_J4 / X3`) | `a2_gdn` (`val_J4 / X3`) | `a3_residual` (`val_J4 / X3`) | `slot_memory` (`val_J4 / X3`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`s91`** | **`0.00% / 0.00%` (`2.583`, SADDLE)** | **`0.00% / 0.00%` (`2.583`, SADDLE)** | `93.75% / 100.00%` | `100.00% / 50.00%` | `0.00% / 0.00%` |
| **`s92`** | **`100.00% / 100.00%` (`0.046`)** | `100.00% / 100.00%` | `93.75% / 87.50%` | `50.00% / 25.00%` | `0.00% / 0.00%` |
| **`s93`** | **`100.00% / 100.00%` (`0.054`)** | `100.00% / 100.00%` | `93.75% / 100.00%` | `0.00% / 0.00%` | `93.75% / 50.00%` |
| **`s94`** | **`100.00% / 87.50%` (`0.108`)** | `100.00% / 87.50%` | `100.00% / 75.00%` | `93.75% / 87.50%` | `100.00% / 62.50%` |
| **`s95`** | **`100.00% / 87.50%` (`0.066`)** | `100.00% / 75.00%` | `100.00% / 100.00%` | `100.00% / 87.50%` | `18.75% / 0.00%` |

### Exact Optimization Root Cause Observed on `s91` (`dev` logs only)
- Across all **15** independent production `a4_wy` training runs so far (`10` Stage C + `5` Stage D-train), **14/15 (`93.3%`)** broke symmetry (`ma100_ce < 2.0`) between steps `100` and `319` and converged to `val_ce = 0.024–0.377` (`val_J4 = 87.5–100.0%`).
- On `s91` (`1/15 = 6.7%`), at step `150` (when `lambda_sparse` began ramping from `0 -> 0.12`), `a4_wy`, `a4_innov`, and `a2_gdn` were all still at `ma100_ce ≈ 2.52, alpha ≈ 0.030`. Between steps `160–200`, `a2_gdn` broke symmetry (`ce: 2.36 -> 0.49`), whereas `a4_wy` and `a4_innov` had their write gates pushed down by `lambda_sparse` (`alpha: 0.030 -> 0.0047 -> 0.0025`) before breaking symmetry and remained stuck at `val_ce = 2.583` through step `1,200`.
- **Hard Ethical Line**: We will **NEVER** silently replace or cherry-pick `s91`. Because **ZERO `test` documents have been generated or evaluated**, we paused immediately before freezing/unlocking `test` to request an authoritative SAC governance ruling.

---

## 4. Questions for Turn-14 SAC Ruling (Before Touching Sealed `test`)

1. **Stage C & Mechanism Pack Assessment**: Do the completed Stage C results (`169/169 PASS`, aligned `a3_residual`, temperature-corrected `slot_memory`, GDN `gamma -> 1.0` clamp proof, `a4_wy` vs `a4_additive` `+45.8 pp` 16K X3, strict `val_crossed=0` `exchangeable-only` `98.96%` 16K `x_both`, and 4K+16K length-calibrated reader `100.00%` forced-gold) satisfy all Stage C scientific & mechanistic requirements?
2. **Governance Ruling on Pre-Freeze `s91` Saddle (ZERO `test` Touched So Far)**: Choose explicitly between:
   - **Option A — Strict Unmodified Freeze on `s91–95` As-Is**: Freeze all 35 `s91–95` checkpoints verbatim (including `s91` `a4_wy/a4_innov` `0%` saddle), pass Codex read-only freeze audit, unlock `test` once, and report honestly (`4/5` seeds ~98%, `1/5` saddle -> Gate D1 formally FAILS on mean/LCB/min-seed while `a2_gdn` passes `5/5`, framed transparently as an empirical optimization-stability boundary in the Two-Regime manuscript).
   - **Option B — Prospective Pre-Test Optimization Amendment (With Full Public Disclosure of Pre-Freeze `s91`)**: Since ZERO `test` data has been opened, hold `test` locked, amend the **arm-symmetric** sparsity schedule so `lambda_sparse` activates only after symmetry breaking (e.g., loss-gated `ma100_ce < 2.0` OR delayed `sparse_warmup_steps=400` + `steps=1600`, identical for all 7 arms), verify `100%` convergence on `dev` (`s91` + stress cohort), and then run Stage D confirmation on a **fresh prespecified 5-seed cohort (`seeds 101–105`)** while disclosing the earlier pre-freeze `s91` (`4/5` under fixed step-150 ramp) transparently in the paper.
   - **Option C — Hybrid**: Unlock `s91–95` as-is (preserving 100% pure preregistration on the original `v1.0` recipe, reporting `4/5` + `s91` saddle honestly) AND optionally document the loss-gated sparsity fix ONLY as a `dev`-side optimization-stability ablation (zero extra `test` evaluations), OR another protocol you recommend.
3. **Transition to `paper-writing-relay`**: Confirm exact remaining steps required after your chosen Option (A / B / C) before entering `paper-writing-relay`.
