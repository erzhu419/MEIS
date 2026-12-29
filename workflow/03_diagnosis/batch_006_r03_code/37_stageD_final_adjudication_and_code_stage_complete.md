# Stage D Final Sealed `test` Adjudication & `code_stage_complete` Archive (`seeds 91–95`)

- **Date**: 2026-12-29
- **Repository**: `https://github.com/erzhu419/MEIS` (branch `meis-v2-concentric-kv`)
- **Pre-Test Locked Commit**: `a16b4eaff26c890cbc15c8a8a55b874a6cba1e50` (`stageD_confirmation_manifest.json` SHA-256 `0f2e6a74d162dcdec322bb479ded8a92c1c9ce00fa1a1948b6a52b197b7bdffa`, `inventory_sha256 = 994c74f7512b587a85ee4520b87d12ae2a5b5c07126212cbeb56202545cad95b`, Pre-Stage-D Codex Read-Only Audit `36_codex_pre_stageD_freeze_audit.md = PASS_P0_ZERO`, Turn-14 `Turn14_PreFreeze_Readback.py` 42,000 steps & 45 files exact match).
- **Independent Gate Readback**: `python3 -m remapkv.regime2.kvbind_eval_gates --stage stageD --confirmation-manifest ... --reference-s81-dir ... --out-json remapkv/runs/regime2_stageD/stageD_gates_summary.json`
  - **25,920 prediction rows** reconciled across **180 panels** and **2,880 distinct `test` documents** (0 overlap across seeds `91–95`, 0 overlap vs `s81`, 5/5 frozen files untouched, 0 integrity failures, `prefix_kv_immutable = True` everywhere).
  - **Zero post-test edits, zero retries on `test`, zero seed substitutions.**

---

## 1. Official Preregistered Gate Verdicts (Prespecified Primary Arm `a4_wy`, Seeds `91–95`, Fixed Step 1,200)

| Gate | Official Verdict | Root Cause |
| :--- | :---: | :--- |
| **Integrity Checks (209 checks)** | **PASS (0 failed)** | 5/5 frozen files, confirmation manifest, 25,920 rows, KV immutability, zero/swap/blind/static bounds, GDN & reader diagnostics all verified. |
| **Gate D1 (Routing Quality — `a4_wy`)** | **FAIL** | Pre-disclosed `s91` associative-binding optimization plateau (`0.00%` J4/X3) reduces 5-seed mean J4 to `79.22%` (95% LCB `24.22% < 80%`). Converged seeds `s92–95` (4/5) hit **`99.02%` 4K & 16K-ZS J4** and **`98.24% / 99.22%` X-All3**. |
| **Gate D2 (End-to-End 4K-Only Copy Generation — `a4_wy`)** | **FAIL** | Same `s91` `0%` plateau + undefined `s91` conditional rebind denominator (`s92–95` 4K `99.02%` J4 / `100.0%` rebind; 16K-ZS `72.66%` J4 / `78.91%` X3 / `85.24%` rebind). |
| **Gate D3 (Comparative Superiority & Noninferiority — `a4_wy` vs `a2_gdn`)** | **FAIL** | Both `superiority` and `noninferiority` fail due to `s91` (`a2_gdn` converged `5/5`, clearing every D1 & D2 threshold at both lengths). |

---

## 2. Complete Locked Sealed `test` Results (`seeds 91–95`, `256p/128q` @ 4K & `128p/64q` @ 16K-ZS)

### Table 2A — 4K Sealed `test` (Fixed Step 1,200)

| Arm | `s91` J4 / X3 | `s92` J4 / X3 | `s93` J4 / X3 | `s94` J4 / X3 | `s95` J4 / X3 | **5-Seed Mean J4 / X3** | *Desc. `s92–95` J4 / X3* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`a4_wy` (Primary)** | `0.00 / 0.00` | `98.83 / 96.09` | `99.22 / 100.0` | `98.83 / 97.66` | `99.22 / 99.22` | **79.22% / 78.59%** | *99.02% / 98.24%* |
| **`a4_innov`** | `0.00 / 0.00` | `99.22 / 96.88` | `100.0 / 100.0` | `99.22 / 98.44` | `99.22 / 100.0` | **79.53% / 79.06%** | *99.41% / 98.83%* |
| **`a2_gdn` (trainable `b0=9.5`)** | `98.44 / 96.09` | `92.97 / 82.03` | `99.61 / 100.0` | `99.61 / 97.66` | `98.44 / 98.44` | **97.81% / 94.84%** | *97.66% / 94.53%* |
| `a2_gdn_clamp_one` ($\gamma\equiv 1$) | `98.44 / 96.09` | `92.97 / 82.03` | `99.61 / 100.0` | `99.61 / 97.66` | `98.44 / 98.44` | **97.81% / 94.84%** | *97.66% / 94.53%* |
| `a2_gdn_clamp_init` ($\gamma\equiv\sigma(9.5)$) | `98.44 / 96.09` | `91.41 / 81.25` | `99.61 / 100.0` | `98.83 / 96.88` | `98.44 / 98.44` | **97.34% / 94.53%** | *97.07% / 94.14%* |
| **`a3_residual` (aligned $U_0, \beta$)** | `89.45 / 52.34` | `51.17 / 41.41` | `0.00 / 0.00` | `99.22 / 98.44` | `91.41 / 82.03` | **66.25% / 54.84%** | *60.45% / 55.47%* |
| **`slot_memory` ($K=8$, learnable $s_w, s_r$)** | `0.00 / 0.00` | `0.00 / 0.00` | `85.94 / 39.84` | `75.00 / 56.25` | `21.09 / 3.91` | **36.41% / 20.00%** | *45.51% / 25.00%* |
| `query_blind` / `c0_static` | `0.00 / 0.00` | `0.00 / 0.00` | `0.00 / 0.00` | `0.00 / 0.00` | `0.00 / 0.00` | **0.00% / 0.00%** | *0.00% / 0.00%* |

### Table 2B — 16K Zero-Shot Sealed `test` (Fixed Step 1,200)

| Arm | `s91` J4 / X3 | `s92` J4 / X3 | `s93` J4 / X3 | `s94` J4 / X3 | `s95` J4 / X3 | **5-Seed Mean J4 / X3** | *Desc. `s92–95` J4 / X3* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`a4_wy` (Primary)** | `0.00 / 0.00` | `99.22 / 96.88` | `99.22 / 100.0` | `97.66 / 100.0` | `100.0 / 100.0` | **79.22% / 79.38%** | *99.02% / 99.22%* |
| **`a4_innov`** | `0.00 / 0.00` | `100.0 / 100.0` | `100.0 / 100.0` | `99.22 / 100.0` | `99.22 / 100.0` | **79.69% / 80.00%** | *99.61% / 100.00%* |
| **`a2_gdn` (trainable `b0=9.5`)** | `99.22 / 98.44` | `93.75 / 75.00` | `100.0 / 98.44` | `99.22 / 100.0` | `100.0 / 98.44` | **98.44% / 94.06%** | *98.24% / 92.97%* |
| `a2_gdn_clamp_one` ($\gamma\equiv 1$) | `99.22 / 98.44` | `93.75 / 75.00` | `100.0 / 98.44` | `99.22 / 100.0` | `100.0 / 98.44` | **98.44% / 94.06%** | *98.24% / 92.97%* |
| `a2_gdn_clamp_init` ($\gamma\equiv\sigma(9.5)$) | `99.22 / 96.88` | `88.28 / 73.44` | `99.22 / 98.44` | `96.88 / 98.44` | `96.88 / 96.88` | **96.09% / 92.81%** | *95.31% / 91.80%* |
| **`a3_residual` (aligned $U_0, \beta$)** | `77.34 / 37.50` | `50.78 / 32.81` | `0.00 / 0.00` | `96.88 / 89.06` | `80.47 / 62.50` | **61.09% / 44.38%** | *57.03% / 46.09%* |
| **`slot_memory` ($K=8$, learnable $s_w, s_r$)** | `0.00 / 0.00` | `0.00 / 0.00` | `87.50 / 43.75` | `75.00 / 34.38` | `14.06 / 1.56` | **35.31% / 15.94%** | *44.14% / 19.92%* |
| `query_blind` / `c0_static` | `0.00 / 0.00` | `0.00 / 0.00` | `0.00 / 0.00` | `0.00 / 0.00` | `0.00 / 0.00` | **0.00% / 0.00%** | *0.00% / 0.00%* |

### Key Sealed `test` Mechanistic Findings
1. **Architecture-level Pretrained Feasibility Confirmed**: `CausalKVBind-W16` (`a2_gdn` arm) clears **every single Gate D1 & Gate D2 threshold across all `5/5` sealed `test` seeds** (`4K J4 = 97.81% [LCB 94.37%]`, `X-All3 = 94.84% [LCB 85.78%]`, `copy J4 = 97.81%`; `16K-ZS J4 = 98.44% [LCB 95.15%]`, `X-All3 = 94.06% [LCB 80.80%]`, `copy J4 = 70.94%`, `copy X3 = 75.62%`, `rebind = 85.10%`).
2. **Decay-Free Inference Fixed Point vs Training-Time Stability**: Across all 5 sealed `test` seeds, `a2_gdn` saturates $\gamma_t = 1.000000$ (`99.68–99.76%` of tokens, `R_init2q_med = 1.0000`), and clamping $\gamma_t \equiv 1$ at inference produces **0.00 pp change** (`98.44% / 94.06%`), while clamping $\gamma_t \equiv \sigma(9.5)$ degrades 16K-ZS J4 by `-2.35 pp`. On the 4 converged seeds (`s92–95`), decay-free `a4_wy` (`99.02% / 99.22%`) and `a4_innov` (`99.61% / 100.00%`) edge out `a2_gdn` (`98.24% / 92.97%`), while `a2_gdn`'s trainable decay enabled `5/5` plateau escape (including `s91`) vs `4/5` for `a4_wy`/`a4_innov`.
3. **16K Reader Digit-4 Concentration Confirmed on Sealed `test`**: Across **3,520 pooled forced-gold 16K `test` requests**, accuracy is `92.41%` (`3,253/3,520`), with **`252/267` (`94.4%`) of all errors occurring at digit 4** and sharp positional concentration (`<108`: **`98.83%`** `[2,613/2,644]` vs `>=108`: **`73.06%`** `[640/876]`).

---

## 3. Final Code Stage Disposition
Per Turn-14 SAC authorization (`POST_STAGE_D_CODE_STAGE_COMPLETE = APPROVE_AFTER_ADJUDICATION`, `SECOND_TEST_EVALUATION = PROHIBITED`, `PAPER_WRITING_RELAY = NEXT`) and user Option A lock:
- **Code Stage Status**: **`CODE_STAGE_COMPLETE`**.
- **Two-Regime Manuscript Ready for `paper-writing-relay`**:
  - **Regime 1 (Native Co-Trained `residual_contention`, 5-seed confirmed)**: `GATE2_CONFIRMED_PASS` (`+5.02 / +7.35 pp` vs `A3`, `+9.01 / +17.36 pp` vs `A2`, `+17.03 / +15.93 pp` vs `A7`, plus `M1–M4` mechanism pack; `standard_revision = STOP`).
  - **Regime 2 (Frozen Pretrained `Qwen2.5-1.5B-Instruct`, Immutable Prefix KV)**: `CausalKVBind-W16` Stage C (`169/169 PASS` + Mechanism Pack: `a4_additive` `+45.8 pp` 16K X3, strict `val_crossed=0` `exchangeable-only` `98.96%` 16K `x_both`, 4K+16K reader `100.0%` forced-gold) + Locked Stage D Sealed `test` (`25,920` rows: `a4_wy` honest `4/5` `99.0% / 99.2%` + `s91` plateau -> formal D1 FAIL; `a2_gdn` `5/5` clearing all D1/D2 thresholds while converging to `99.7%` decay-free inference; aligned `a3_residual` `61.1%/44.4%`; temperature-corrected `slot_memory` `35.3%/15.9%`).
