# MEIS v5 — Week-1a (Regime S) Results & Forensic Diagnosis (Turn-2 Dossier)

- **Pre-send decision**: **REUSE** canonical thread `meis-v5-hegel-attn-gpt` (`https://chatgpt.com/c/6b385c51-6260-83ee-a24e-3acf464d01ac`, `6.3 Astra Pro` max) — continuous experimental follow-up to Turn-1 approval (`CONDITIONAL_GO_REGIME_S_DESIGN — SELECT_C4 — REGIME_M_HOLD — PAPER_OFF`).
- **Repository**: `https://github.com/erzhu419/MEIS` · branch `meis-v5-hegel-attention` (zero diff on frozen `remapkv/`, `hegelkv/`, `paper*/`, `phase*/`, and sibling `Assumption-Agent`).
- **Language requirement**: Please respond strictly in **English**.

---

## 1. Executive Summary

All **12/12 registered Week-1a Regime S slots** (`t246294`–`t246305`, `512` updates × `32,768` tok = `16.78M` tok/run, real `FineWeb-Edu` + `WikiText-103` + `F1/F2/F3`) completed cleanly (`0` failed, `0` cancelled) in **`7.059 GPU-h` training (`11.059 GPU-h` total incl. `4.0` overhead, well under the `24.0 GPU-h` cap)** with peak VRAM **`7.02–8.08 GiB` (`< 10.8 GiB`)** and `16K/32K` eval passing on all 12 slots.

**Clean Split Outcome (Strong Structural/LM Pass vs. Universal Training-Starvation EM Floor):**
1. **Structural, Causality, Replay & LM Continuity Gates ALL PASSED**:
   - **G0 Causality**: **`12/12 PASS`** (`future=0.0`, `cross_doc=0.0`, `c4_rtr rejected_payload_max_abs_diff = 0.0`).
   - **G1 Physical Raw-ID Replay**: **`10/10 applicable PASS`** (`max_abs_diff = 0.0`).
   - **G2 LM Continuity**: **`PASS` — and chunk-local architectures decisively BEAT `full_causal` on FineWeb-Edu & WikiText-103!** `local4_swa12` (`508.94`) / `full_causal` (`570.11`) = **`0.8927`** (95% CI `[0.8838, 0.9025]`, **`16/0` matched batches**, exact `p = 3.052e-5`, Holm `p = 0.000427`). **`c3_loglinear` achieved the best PPL overall (`487.49 / 1092.5`)**, and **`c4_rtr` s501 achieved `503.34 / 1111.7`**.
   - **G6 Systems**: **`PASS`** (`7.89 GiB` max, `10.94 GPU-h` final-32 forecast; `local_kv_mib_4k = 6.5 MiB` vs `128.0 MiB` `full_causal`).
   - **NVML Telemetry Fix (`d62bf2e`)**: `slot_08`/`slot_09` launched pre-patch and logged `null` temp/uuid (`nvidia-smi` exit 6, missing `GPU-` prefix); after patching `d62bf2e` (plus `2.68×` exact batched eval verified on `72/72` tests), all `10/10` remaining slots recorded clean `GPU-...` UUIDs and `66–73°C` peak temps.
2. **Universal Synthetic EM Floor (`0.000`) Across ALL 12 Arms — INCLUDING `full_causal` (`slot_01`)**:
   - `F1` (`std`, `reord`, `depth3_4`, `isolated_access`, `no_binding_isolated`) = **`0.00%`** on all 12/12 slots.
   - `F2` (`M1–M5`, `M7`) = **`0.00%`** on all 12/12 slots (`G4` / `F2` kill-switch = **`UNINFORMATIVE`**, ordinary gap `0.00%`).
   - `F3` (`typed_tier`, `learned_tier`) = **`0.00%`** on all 12/12 slots (`circular_trap = 100.00%` is a **spurious artifact of constant `ABSTAIN_ID=8` mode collapse**, verified by checkpoint forensics!).
   - **Critical proof that this is NOT a `c4_rtr` architectural defect**: `full_causal` (`slot_01`) also hit `0.00%` EM and `answer_nll = 5.58–5.60` (above uniform base-240 entropy `ln(240) = 5.481`). Even when `oracle_route` feeds the **exact ground-truth record (`tHit = 100%`)** directly to cross-attention, every arm still collapses to predicting constant token `480`, `407`, or `8`!

---

## 2. Scoreboard, Boundary NLL & Loss/Gradient Trajectories

Full 12-slot table and Holm-corrected 14 contrasts are attached in `02_regime_s_scoreboard.md`. Key LM boundary NLL (`FineWeb-Edu` val, `0-3`..`32-63` within 64-token chunks):

| Slot | Arm | FineWeb PPL | Wiki PPL | `0-3` | `4-7` | `8-15` | `16-31` | `32-63` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| slot_01 | `full_causal` | 570.11 | 1274.3 | 6.382 | 6.297 | 6.404 | 6.340 | 6.336 |
| slot_02 | `swa_256` | 534.43 | 1302.5 | 6.321 | 6.237 | 6.338 | 6.270 | 6.273 |
| slot_03 | `local4_swa12` | 508.94 | 1173.8 | 6.354 | 6.202 | 6.286 | 6.213 | 6.217 |
| slot_04 | `c3_loglinear` | **487.49** | **1092.5** | **6.273** | **6.153** | **6.239** | **6.173** | **6.179** |
| slot_05 | `c1_sparse` | 529.67 | 1174.4 | 6.384 | 6.239 | 6.326 | 6.254 | 6.258 |
| slot_06 | `c1_diff` | 534.59 | 1168.8 | 6.402 | 6.247 | 6.334 | 6.259 | 6.269 |
| slot_07 | `c2_fixed` | 530.33 | 1169.8 | 6.368 | 6.238 | 6.325 | 6.257 | 6.262 |
| slot_08 | `c4_rtr` (s501) | 503.34 | 1111.7 | 6.314 | 6.190 | 6.269 | 6.204 | 6.210 |
| slot_09 | `direct_ptr` (s501) | 519.53 | 1157.0 | 6.357 | 6.228 | 6.306 | 6.233 | 6.240 |
| slot_10 | `direct_ptr` (s502) | 507.78 | 1150.1 | 6.334 | 6.197 | 6.276 | 6.210 | 6.220 |
| slot_11 | `c2_fixed` (s502) | 546.60 | 1199.7 | 6.426 | 6.279 | 6.353 | 6.286 | 6.288 |
| slot_12 | `c4_rtr` (s502) | 533.63 | 1193.6 | 6.389 | 6.255 | 6.331 | 6.259 | 6.267 |

*(Caveat matching Turn-1 realism warning: with only `8.39M` natural-text tokens, `full_causal` at `570 PPL` is severely undertrained; `local4_swa12`/`c3_loglinear`/`c4_rtr` winning early reflects strong inductive locality bias and extra structured routing parameters, not settled asymptotic LM superiority.)*

### Per-Component Loss & Gradient Norm Snapshots (`slot_01`, `slot_07`, `slot_08`, `slot_09`)

| Slot (Arm) | Step | `text` | `synth_ntp` | `answer` | `route` | `valid` | `||g_answer||` | `||g_route||` | `||g_valid||` | `cos(ans, route)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `slot_01` (`full_causal`) | 1 → 128 → 256 → 512 | 9.80 → 6.85 → 6.62 → 6.28 | 9.85 → 3.43 → 3.20 → 2.88 | 9.83 → 5.63 → 5.68 → **5.25** | — | — | 15.70 → 4.52 → 6.26 → 6.61 | — | — | — |
| `slot_07` (`c2_fixed`) | 1 → 128 → 256 → 512 | 9.81 → 6.59 → 6.56 → 6.21 | 9.82 → 3.36 → 3.26 → 2.93 | 9.85 → 5.62 → 5.66 → **5.33** | 2.10 → 2.89 → 2.46 → **2.86** | 0.70 → 0.06 → 0.01 → 0.13 | — | — | — | — |
| `slot_08` (`c4_rtr`) | 1 → 128 → 256 → 512 | 9.81 → 6.59 → 6.51 → 6.17 | 9.82 → 3.36 → 3.20 → 2.91 | 9.87 → 5.62 → 5.65 → **5.34** | 2.96 → 1.84 → 1.75 → **1.81** | 0.70 → 0.02 → 0.005 → 0.17 | 14.60 → 4.52 → 6.30 → 6.69 | 0.24 → 3.93 → 4.51 → 5.77 | 0.14 → 0.14 → 0.04 → 0.96 | `-0.115 → +0.001 → 0.000 → +0.003` |
| `slot_09` (`direct_ptr`) | 1 → 128 → 256 → 512 | 9.81 → 6.61 → 6.54 → 6.20 | 9.81 → 3.30 → 3.19 → 2.92 | 9.84 → 5.62 → 5.66 → **5.35** | 1.79 → 2.14 → 2.04 → **2.60** | 0.70 → 0.01 → 0.003 → 0.08 | — | — | — | — |

Notice **`cos(answer, route) ≈ 0.00`** at steps `32–512` in `c4_rtr`, and **`c4_rtr` route loss dropped `2.96 → 1.81`** while `c2_fixed` (`2.10 → 2.86`) and `direct_ptr` (`1.79 → 2.60`) *worsened*. Also `valid` loss dipped to `0.003–0.015` at step 256 then spiked to `0.08–0.17` at step 512 (noisy single-sequence `f3` batch at step 512).

---

## 3. Forensic Checkpoint Probe (`04_checkpoint_forensics.json`, `n=64`, `jtl110gpu`)

### A. Exact 512-Update Training Data Exposure & `<pad>` Waste Audit

| Kind | Seqs | Total Tokens | Non-Pad Tokens | `<pad>` Tokens | **`<pad>` %** | Mean Non-Pad/Seq | `synth_ntp` Tok | **`answer` Tok** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `text` (`FineWeb-Edu`) | 2,560 | 8,388,608 | 8,388,608 | 0 | **0.00%** | 3,276.8 | 0 | 0 |
| `f1_binding` (`d=1: 640`, `d=2: 640`) | 1,280 | 4,194,304 | 349,440 | 3,844,864 | **91.67%** | 273.0 | 349,440 | **5,120** |
| `f2_interference` (`91–92` per `M1..M7`) | 640 | 2,097,152 | 73,268 | 2,023,884 | **96.51%** | 114.5 | 73,268 | **2,560** |
| `f3_atms` (**`640 typed / 0 learned`**) | 640 | 2,097,152 | 21,071 | 2,076,081 | **99.00%** | 32.9 | 21,071 | **640** |
| **TOTAL** | **5,120** | **16,777,216** | **8,832,387** | **7,944,829** | **47.35%** | — | **443,779** | **8,320** |

**Three glaring pipeline bottlenecks exposed directly by the data audit:**
1. **Extreme `<pad>` waste & copy-signal starvation**: `94.7%` of all synthetic token compute (`7.94M / 8.39M` tokens) is empty left-padding (`<pad>`). Each 512-update run sees only **`8,320` supervised answer tokens** across the 240-symbol uniform payload alphabet (`256..495`) = **`34.7` occurrences per symbol**!
2. **Drowning `answer` in irreducible random `synth_ntp`**: `synth_ntp` supervises `443,779` tokens (**`53.3×` larger** than `answer_tokens = 8,320`), dominated by unpredictable uniform random base-240 history payload codes.
3. **Zero `learned`-tier `F3` training exposure**: `data_mix.py` calls `make_f3_sample` with default `tier="typed"`, so **`f3_tiers = {"typed": 640}` (`0` `learned` examples)**! (Also `f1_isolated` is eval-only, explaining universal `ABSTAIN_ID=8` collapse on `f1_isolated` across reader/C3 arms.)

### B. Router Hit Rates vs. Copy Failure vs. Validity Calibration (`slot_01, 04–09`)

| Slot (`arm`) | `f1_std` `nll` / `tok` / `bHit` / `tHit` | `f2_M4_e2e` `nll` / `bkt` / `tHit` | `f2_M4_oracle` `nll` / `tok` / `top1` | `f3_typed_circular` `abs` / `em` | `f3_typed_surviving` `abs` / `nll` / `vPos` vs `vNeg` | `f3_learned_surviving` `abs` / `vPos` |
| --- | --- | --- | --- | --- | --- | --- |
| `slot_01` (`full_causal`) | 5.595 / 0.000 / — / — | 5.576 / — / — | 5.576 / 0.000 / `[480, 256]` | 1.00 / 1.00 | 1.00 / 6.012 / — | 1.00 / — |
| `slot_04` (`c3_loglinear`) | 5.595 / 0.000 / — / — | 5.578 / — / — | 5.578 / 0.000 / `[480, 143]` | 1.00 / 1.00 | 1.00 / 6.086 / — | 1.00 / — |
| `slot_05` (`c1_sparse`) | 5.588 / 0.008 / — / 0.109 | 5.590 / — / 1.000* | 5.590 / 0.004 / `[407, 192]` | 1.00 / 1.00 | 1.00 / 5.558 / **0.906 vs 0.052** | 1.00 / 0.735 |
| `slot_06` (`c1_diff`) | 5.599 / 0.000 / — / 0.063 | 5.591 / — / 1.000* | 5.591 / 0.000 / `[480, 190]` | 1.00 / 1.00 | 1.00 / 5.747 / **0.913 vs 0.080** | 1.00 / 0.747 |
| `slot_07` (`c2_fixed`) | 5.612 / 0.004 / 1.000† / 0.063 | 5.604 / — / 0.172 | 5.587 / 0.000 / `[8, 76]` | 1.00 / 1.00 | 1.00 / 5.664 / **0.794 vs 0.080** | 1.00 / 0.651 |
| `slot_08` (`c4_rtr`) | 5.605 / 0.008 / **0.594** / 0.094 | 5.595 / **0.922** / **0.203** | 5.585 / 0.000 / `[480, 176]` | 1.00 / 1.00 | 1.00 / 5.696 / **0.912 vs 0.103** | 1.00 / 0.750 |
| `slot_09` (`direct_ptr`) | 5.595 / 0.004 / — / 0.047 | 5.610 / — / 0.172 | 5.591 / 0.004 / `[480, 125]` | 1.00 / 1.00 | 1.00 / 5.624 / **0.881 vs 0.111** | 1.00 / 0.727 |

`*` `c1_sparse` / `c1_diff` retrieve all 16 competing records (`k=16`), so `tHit=1.000` is by design. `†` In `c2_fixed`, `f1_std` `bHit=1.000` (needs check if `pass1` only sees 1 valid binding or actually learned strong Pass-1 scoring; note `c2_fixed` `f2_M4_e2e` `bHit=0.188`, `tHit=0.172`). Random-chance baselines: `f1_std bHit = 1/8 = 0.125`, `bucket = 1/2 = 0.500`, `tHit = 1/16 = 0.0625`, `ln(240) = 5.481`.

**What *DID* already come alive despite severe starvation:**
1. **`valid` head calibration worked immediately**: On `f3_typed_surviving`, `c4_rtr` separated eligible vs quarantined records **`0.912 vs 0.103`** (`c1_sparse: 0.906 vs 0.052`, `c1_diff: 0.913 vs 0.080`).
2. **`c4_rtr` adaptive routing learned genuine above-chance signal**: `f1_std` Pass-1 binding hit = **`59.4%`** (4.75× chance), `f2_M4_e2e` bucket hit = **`92.2%`** (vs `50%` chance), `f2_M4_e2e` terminal hit = **`20.3%`** (highest among `k=1` arms, vs `17.2%` `c2_fixed`/`direct_ptr`, 3.25× chance).
3. **Exact payload isolation proven at runtime**: `F2_ctrl M6 = 100.00%` on all 6 `c2_fixed / c4_rtr / direct_ptr` slots (`slot_07`–`slot_12`), and `c4_rtr rejected_payload_max_abs_diff = 0.0`.
4. **Why `f1_std`/`f2`/`f3` EM stayed `0.00%`**: The **value-copy induction head / LM output decoder** never left the unigram marginal (`answer_nll = 5.58–5.61 > ln(240) = 5.481`), collapsing onto constant mode tokens (`480`, `407`, or `8`).

---

## 4. Proposed Week-1b Solution Paths (Before Any Scaling or Full 12-Slot Rerun)

- **Path B1 (Recommended First — Fast 3-Arm Training-Pipeline Repair Pilot, `<= 2.5 GPU-h`)**:
  1. **Unpadded / packed synthetic microbatches** (train synthetic `F1/F2/F3` at their real short lengths `~33–273` tokens, OR pack multiple independent worlds with proper `doc_ids` isolation inside a 4096-token budget — boosting synthetic examples per update by **`12×–30×`** at *lower* FLOPs!).
  2. **Stop supervising irreducible random history digits in `synth_ntp`** (mask out random base-240 payload tokens in history from `synth_ntp`, keeping NTP only on structural tokens/headers/queries, or shift weight cleanly to `w_answer` + `w_route` + `w_valid` so copy gradients aren't drowned `53×`).
  3. **Fix `F3` tier mix** (`50% typed / 50% learned` during training instead of `100% typed / 0% learned`).
  4. Test strictly on a **3-arm pilot** (`full_causal`, `direct_ptr`, `c4_rtr`, seed `501`, `~20–30 min` each on `jtl110gpu` -> **`<= 2.0 GPU-h`**) with **explicit hard gate**: `full_causal` AND `c4_rtr` MUST clear `F2_M1 >= 80%` and `F1_std >= 50%` (proving the copy-induction circuit actually trains!) before launching a full 12-slot Week-1b matrix.
- **Path B2 (Staged Alphabet / Copy Curriculum)**:
  - Complement Path B1 by starting with a smaller answer alphabet (`A=16` or 2-digit codes) or higher `w_answer` during updates `1..256`, then widening to full 4-digit `base-240` codes once `oracle_route` `M1` copy hits `>90%`. *(Question: does changing the code alphabet weaken Turn-1's anti-memorization guarantee if final eval stays 4-digit base-240?)*
- **Path B3 (Copy-Interface & Layer-Placement Check — Only If Path B1 Still Fails Under `oracle_route`)**:
  - In `arms.py`, cross-attention reads `4`-token raw-ID payload spans encoded by layers `0..3` and injects them *once* after layer `12` (`4` upper layers left to route a 4-token code position-by-position to `<ans>+0..3`). Note that `full_causal` *also* failed `M1` copy (`5.575`), so data starvation (Path B1) must be fixed **first**; however, if `c4_rtr` lags `full_causal` specifically under `oracle_route` after Path B1, we should inspect (a) positional copy alignment between `encode_values` and `read_at+0..3`, (b) adding a second cross-attention layer or residual copy gate, and (c) `c4_rtr` `route_loss` bucket-centroid training signal (`f1_std tHit = 0.094`).

---

## 5. Four Concrete Questions for Turn-2 Decision

1. **Verdict on Week-1a**: Do you confirm that Week-1a is an **inconclusive synthetic-floor screen (`G0/G1/G2/G6 PASS`, `G3/G5/G7/F1/F3 FAIL`, `G4/F2 UNINFORMATIVE`) caused by training-pipeline starvation (`91.7–99.0%` `<pad>`, `8,320` answer tok, `53×` random `synth_ntp`, `0%` `F3 learned`), NOT a falsification of `C4`**? Or do you see any flaw in our forensic diagnosis (e.g., notice `c2_fixed f1_std bHit = 1.000` vs `c4_rtr 0.594`, and `c4_rtr` `route_loss` plateau at `1.81`)?
2. **Copy-Circuit Bottleneck & Loss Design**: Is **4-digit base-240 copy** (`240^4` distinct payloads) genuinely learnable from scratch at `60M` / `512–1024` updates once `<pad>` waste and random `synth_ntp` noise are removed (**Path B1**), or should we also change **target alphabet/length** (**Path B2**) and/or **`c4_rtr`'s cross-attention/bucket-routing interface** (**Path B3**) right away?
3. **Locked Week-1b 3-Arm Pilot Contract (`<= 3 GPU-h`)**: Please specify the exact revised `data_mix`, packing strategy, `synth_ntp` masking, loss weights, `F3` tier mix, update count / LR, and **go/no-go gate** for the 3-arm pilot (`full_causal`, `direct_ptr`, `c4_rtr`, plus optionally `c2_fixed` if you want Pass-1/Pass-2 checked immediately) before we re-run any 12-slot matrix.
4. **Governance Confirmation**: Confirm **`Regime M = HOLD`** and **`PAPER_OFF`** until Week-1b clears `G3–G5` and `F1–F3`.

*(Also note: our 12 final checkpoints remain intact on `jtl110gpu`, `0` frozen repo files were touched, and `node007` remains strictly excluded.)*
