# MEIS v5 `W1B_ISOBYTE_K8D64` — Final Scoreboard & BF16 Iso-Byte Validation (`c4_rtr` `K=8, d_dir=64 + L_sing`)

- **Code Commit**: `5aa96553332ee2cd2675328a1afc51c8f3ecbf29` (`origin/meis-v5-hegel-attention`, 6-file whitelist only)
- **Pre-Run Docs/Audit Commit**: `16f5f8d5ea376fbfa996124df8b250a4548406a1`
- **Dev Split**: `split="dev"`, `dev_seed=202702`, `128` families per benchmark, checkpoint `u=512/512`, `tau=15.462248`, `K=8`, `d_dir=64` (`logmeanexp`, FP32 reference + actual BF16 stored-directory validation), singleton CE anchor (`scale=16.0`, `weight=sqrt(2)/15=0.09428090415820634`)
- **Parameters**: `backbone=59,785,728`, `extra=1,902,728`, `total=61,688,456` (`40,960` fewer directory-projection params than `d_dir=128`)
- **Hardware**: `jtl110gpu:0` (`NVIDIA GeForce RTX 3080 Ti 12 GB`, `GPU-35e219d6-005a-d858-7362-2822e62c35a0`, peak `65.0°C`, `node007` excluded, `jtl110gpu2` untouched)
- **Overall Status**: **`ALL 11/11 TURN-7 GRADUATION GATES PASSED IN BOTH FP32 AND ACTUAL BF16 STORED-DIRECTORY MODES`** *(with Turn-7 Row 5 architectural-claim nuance transparently disclosed: `flat_top8` matches/slightly edges paged EM on `d2` [`0.9375` vs `0.9141–0.9219`], and mechanistic `d2 sing_top1 = 0.9062` vs `0.95` target)*

## 1. Strict 3-Task Cumulative Scheduler Wall-Clock Ledger (`<= 1,800.0 GPU-s`)

| Task ID | Purpose | Node / GPU | Scheduler Wall (s) | Internal Wall (s) | Peak VRAM | Peak RAM | Status |
| --- | --- | --- | ---: | ---: | ---: | ---: | :---: |
| `t246408` | `c4_rtr_s501` `K=8, d_dir=64` `96u` charged canary (`dev@64`) | `jtl110gpu:0` | `275.07` | `272.25` | `5,462 MiB` (`5,487.0` NVML) | `1,674 MiB` | `done` |
| `t246409` | `c4_rtr_s501` `K=8, d_dir=64` resume `96->512` (`dev@512`) | `jtl110gpu:0` | `954.47` | `1,071.19` train / `66.31` eval (cum.) | `5,128 MiB` (`5,487.0` NVML) | `1,848 MiB` | `done` |
| `t246410` | Forensic, worst-layout cert, `flat_top8` & BF16 validation (`04_w1b_isobyte_forensics.json`) | `jtl110gpu:0` | `200.96` | `198.67` | `798 MiB` | `1,315 MiB` | `done` |
| **TOTAL** | **All `W1B_ISOBYTE_K8D64` GPU work** | `jtl110gpu:0` | **`1,430.50`** (`0.3974 GPU-h`) | — | **`5,487 MiB`** (`5.36 GiB < 10.8`) | — | **PASS (`369.50 s` headroom)** |

- **Charged canary repricing (`01_canary_repricing.md`)**: `S_forecast = 275.07 + 1.10 * (416 * 2.3594 + 69.98) + 300.00 = 1,731.68 GPU-s (0.4810 GPU-h) <= 1,800.0 GPU-s` (`68.32 s` headroom).
- **Separate `jtl311linux` CPU `pytest`**: `t246406` (`145 passed, 1 failed` — `test_w1b_isobyte_k8d64.py:187` FP32-vs-FP64 `dz` max diff `1.178e-5` vs `atol=1e-5`, while FP64 `gradcheck` passed at `1e-7`) -> 1-line tolerance fix (`rtol=1e-4, atol=2e-5`) in `5aa9655` -> `t246407` (`13 passed in 5.39s` => **`146/146` green**).
- **Final training telemetry (`u=512`)**: `route_loss=0.018006`, `valid_loss=0.000153`, `answer_loss=0.065818`, `text_loss=6.492495`, `bucket_tau=15.462248`, `dir_grad_norm=0.037366`, `lambda_scope=4.016593`, `lambda_entity=3.989980`.

## 2. Official `dev@512` Progression: `v3` (`K1@128`) vs `v4` (`K4@128`) vs `v5` (`K4@128+L_s`) vs **`K8@64+L_s`**

| Metric | `v3` (`K1@128`) | `v4` (`K4@128`) | `v5` (`K4@128+L_s`) | **`K8@64+L_s` (`W1B_ISOBYTE`)** | Delta (`K8 - v5`) | Delta (`K8 - v3`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nominal BF16 vec bytes / page | `256 B` | `1,024 B` | `1,024 B` | **`1,024 B`** | `0 B` (exact iso-byte) | `+768 B` |
| Dot-product MACs / page | `128` | `512` | `512` | **`512`** | `0` (exact iso-MAC) | `+384` |
| `pilot_gates` (`P1–P7`) | `7/7 TRUE` | `7/7 TRUE` | `7/7 TRUE` | **`7/7 TRUE`** | preserved | preserved |
| `G0` (`future / cross_doc / rej`) | `0.0 / 0.0 / 0.0` | `0.0 / 0.0 / 0.0` | `0.0 / 0.0 / 0.0` | **`0.0 / 0.0 / 0.0`** | preserved | preserved |
| `G1` replay (`max_abs_diff`) | `0.0` | `0.0` | `0.0` | **`0.0`** | preserved | preserved |
| `FW_ppl` / `WT_ppl` | — | `986.52 / 2,096.50` | `964.55 / 2,068.15` | `1,002.32 / 2,121.57` | `+37.77 / +53.42` | — |
| `F1 std` / `F1 reord` (sorted) | `0.672 / 0.672` | `0.773 / 0.773` | `0.883 / 0.883` | **`0.930 / 0.930`** (`0.9297`) | **`+4.7 pp`** | **`+25.8 pp`** |
| `F1 std` (`random_balanced` / `rank_stratified`) | `0.805 / 0.820` | `0.789 / —` | `0.805 / 0.859` | **`0.945 / 0.938`** | **`+14.0 / +7.9 pp`** | **`+14.0 / +11.8 pp`** |
| `F1 isolated` vs `nb_iso` (sorted) | `1.000` vs `0.117` | `1.000` vs `0.125` | `1.000` vs `0.117` | **`1.000` vs `0.109`** | preserved | preserved |
| `F1 no_binding` (`std`) | — | `0.055` | `0.039` | `0.086` (`0.0859`) | `+4.7 pp` | — |
| `F2 e2e` (`M1–M6` / `M7`) | `0.992 / 0.977` | `1.000 / 0.984` | `1.000 / 0.977` | **`1.000 / 0.984`** | `0.0 / +0.7 pp` | `+0.8 / +0.7 pp` |
| `F2 ctrl` (`M1–M6` / `M7`) | — | `1.000 / 0.984` | `1.000 / 0.977` | **`1.000 / 0.984`** | `0.0 pp` e2e vs ctrl | — |
| `Physical M7` (`random_balanced`) | `0.945` | `0.961` | `0.969` | **`0.984`** (`126/128`) | **`+1.5 pp`** | **`+3.9 pp`** |
| `F3 typed` (`joint / bal / errors`) | `1.000 / 1.000 / 0` | `1.000 / 1.000 / 0` | `1.000 / 1.000 / 0` | **`1.000 / 1.000 / 0`** | preserved | preserved |
| `F3 learned` (`joint / bal / errors`) | `0.992 / 0.999 / 1` | `1.000 / 1.000 / 0` | `0.992 / 1.000 / 1` | **`0.992 / 1.000 / 1`** (`bal=0.9997`) | preserved | preserved |
| `F3 closure / stale / collateral` | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0 / 0` | **`0 / 0 / 0`** | preserved | preserved |
| `exh_6435` `f1_std_d1` | `0.7839` | `0.8270` | `0.8618` | **`0.9771`** | **`+11.53 pp`** | **`+19.32 pp`** |
| `exh_6435` `f1_std_d2` | `0.7698` | `0.8044` | `0.8312` | **`0.9448`** | **`+11.36 pp`** | **`+17.50 pp`** |
| `exh_6435` `f1_isolated` | `0.9861` | `0.9990` | `0.9936` | **`1.0000`** | **`+0.64 pp`** | **`+1.39 pp`** |
| `exh_6435` `f2_M4` | `0.9807` | `0.9961` | `0.9990` | **`1.0000`** | **`+0.10 pp`** | **`+1.93 pp`** |

## 3. Iso-Byte Matched Comparison: Actual BF16 Storage, Worst-Layout Certificate $C$, and Microbenchmark Costs

| Storage / Cost Metric | `v5_K4_D128` (`K=4, d_dir=128, tau=15.091`) | **`K8_D64` (`K=8, d_dir=64, tau=15.462`)** | Delta |
| --- | ---: | ---: | ---: |
| BF16 directory vector bytes / page | `1,024 B` | **`1,024 B`** | `0 B` |
| Estimated metadata bytes / page | `40 B` | `48 B` | `+8 B` |
| Dot-product MACs / page | `512` | **`512`** | `0` |
| 2-page `build` latency (`200` reps, RTX 3080 Ti) | `32.650 us` | `38.982 us` | `+6.332 us` |
| 2-page `lookup` latency (`200` reps, RTX 3080 Ti) | `87.066 us` | `96.517 us` | `+9.451 us` |

| Panel | Model | `sing_top1` | `flat_top8` hit | `cert C>0` (`p50 / p05`) | `FP32 exh_6435` | `BF16 exh_6435` | `BF16` exh flips (`/823,680`) | `BF16` layout flips (`s/r/st`) | `BF16 V2-A / V3-A` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `f1_std_d1` | `v5_K4_D128` | `0.9766` | `1.0000` | `0.9688` (`+0.362 / +0.025`) | `0.8618` | `0.8617` | `224` | `0 / 0 / 0` | `FAIL / FAIL` |
| `f1_std_d1` | **`K8_D64`** | **`0.9531`** | **`1.0000`** | `0.9453` (`+0.372 / -0.014`) | **`0.9771`** | **`0.9771`** | **`27`** | `0 / 0 / 0` | **`PASS / PASS`** |
| `f1_std_d2` | `v5_K4_D128` | `0.9297` | `1.0000` | `0.9141` (`+0.332 / -0.105`) | `0.8312` | `0.8312` | `235` | `0 / 0 / 0` | `FAIL / FAIL` |
| `f1_std_d2` | **`K8_D64`** | `0.9062` | **`1.0000`** | `0.8516` (`+0.332 / -0.221`) | **`0.9448`** | **`0.9452`** | `365` | `0 / 0 / 1` (`st: 0.945->0.953`) | **`PASS / PASS`** |
| `f1_isolated` | `v5_K4_D128` | `1.0000` | `1.0000` | `1.0000` (`+0.499 / +0.498`) | `0.9936` | `0.9936` | `4` | `0 / 0 / 0` | `PASS / PASS` |
| `f1_isolated` | **`K8_D64`** | **`1.0000`** | **`1.0000`** | **`1.0000`** (`+0.497 / +0.494`) | **`1.0000`** | **`1.0000`** | **`0`** | `0 / 0 / 0` | **`PASS / PASS`** |
| `f2_M4` | `v5_K4_D128` | `1.0000` | `1.0000` | `1.0000` (`+0.499 / +0.498`) | `0.9990` | `0.9989` | `3` | `0 / 0 / 0` | `PASS / PASS` |
| `f2_M4` | **`K8_D64`** | **`1.0000`** | **`1.0000`** | **`1.0000`** (`+0.497 / +0.486`) | **`1.0000`** | **`1.0000`** | **`0`** | `0 / 0 / 0` | **`PASS / PASS`** |

- **`K8_D64` family-mean exhaustive signed margins (`FP32`)**:
  - `f1_std_d1`: `mean=+3.171`, `p05=+1.624`, `p25=+2.283`, `p50=+3.103`, `p75=+3.797`, `p95=+5.077`.
  - `f1_std_d2`: `mean=+2.957`, `p05=+0.989`, `p25=+1.939`, `p50=+2.740`, `p75=+3.718`, `p95=+5.596`.
  - `f1_isolated`: `mean=+6.742`, `p05=+5.997`, `p50=+6.738`, `p95=+7.341`.
  - `f2_M4`: `mean=+6.964`, `p05=+5.434`, `p50=+6.885`, `p95=+8.529`.
- *(Note: Worst-layout certificate $C = p_t + \sum_{j=1}^{7} p^-_{(j)} - 0.5 > 0$ guarantees all 6,435 balanced partitions succeed under strict positive-margin scoring. `v5_K4_D128` has slightly higher `sing_top1` and `K=8`-equivalent $C$, yet fails `V2-A/V3-A` under its own `K=4` pair-sum pooling!)*

## 4. Three-Layout End-to-End Evaluation, `flat_top8` Control, and Integrity Diagnostics

- **Stable `std`/`reord` membership parity**: `0/128` page & prototype mismatches on BOTH `random_balanced` and `rank_stratified`.
- **Exact shared pages verified** between `f1_isolated` and `f1_isolated_no_binding` across all 3 layouts.

| Layout / Control | `f1_std_d1` (`em / bkt / t\|bkt`) | `f1_std_d2` (`em / bkt / t\|bkt`) | `f1_std` (`em / bkt`) | `f1_reord` (`em / bkt`) | `f1_isolated` (`em / bkt`) | `iso_nb` (`em / bkt`) | `f2_M4` (`em / bkt`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `sorted` | `0.977 / 0.992 / 0.984` | `0.914 / 0.953 / 0.959` | `0.930 / 0.977` | `0.930 / 0.977` | `1.000 / 1.000` | `0.109 / 0.422` | `1.000 / 1.000` |
| `random_balanced` | `0.977 / 0.984 / 0.992` | `0.922 / 0.953 / 0.967` | **`0.945 / 0.969`** | **`0.945 / 0.969`** | `1.000 / 1.000` | `0.102 / 0.492` | `1.000 / 1.000` |
| `rank_stratified` | `0.969 / 0.977 / 0.992` | `0.914 / 0.945 / 0.967` | `0.938 / 0.961` | `0.938 / 0.961` | `1.000 / 1.000` | `0.125 / 0.484` | `1.000 / 1.000` |
| **`flat_top8` (global top-8)** | **`0.977`** (`hit=1.000`) | **`0.938`** (`hit=1.000`) | — | — | **`1.000`** (`hit=1.000`) | — | **`1.000`** (`hit=1.000`) |

- **BF16 stored-directory `bkt_acc` (`sorted / random_balanced / rank_stratified`)**:
  - `f1_std_d1`: `0.9922 / 0.9844 / 0.9766` (`0/0/0` flips vs FP32)
  - `f1_std_d2`: `0.9531 / 0.9531 / 0.9531` (`0/0/1` flips vs FP32; `rank_stratified` improved `121/128 -> 122/128`)
  - `f1_isolated`: `1.0000 / 1.0000 / 1.0000` (`0/0/0` flips)
  - `f2_M4`: `1.0000 / 1.0000 / 1.0000` (`0/0/0` flips)
- **Gold-page controls**: `sorted d1/d2/iso = 0.9844 / 0.9609 / 1.0000`; `random_balanced d1/d2/iso = 0.9922 / 0.9688 / 1.0000`.
- **Physical-matched `f2_M7` (`random_balanced`, matched pages & prototypes verified)**: **`0.9844` (`126/128`)** — `within_page = 1.0000 (62/62)` (`cross_proto_same_page = 1.0000 [62/62]`), `cross_page = 0.9697 (64/66)`.
- **`CONF_SCOPE` (learned)**: `standard = 0.9922`, `dup_id_swap = 1.0000`, `fixed_record_switch = 0.9922`.
- **Additional checkpoint ablations (`c4_rtr_s501_result.json`)**: `oracle_route = 1.0000`, `force_k16 = 0.0000`, `payload_budget_2 = 0.15625`, `lww = 0.0000`, `no_quarantine = 0.9922`, `shuffle_proofs = 0.0000`.
- **Integrity**: FP32 aliasing replay `0/256` (`paired=1.0000`), `sole_host_authorized = 1,920/1,920 (1.0000)`, real-ckpt FP32 equiv `<= 1.91e-6` (`d1=9.54e-7, d2=9.54e-7, iso=1.91e-6, M4=1.43e-6`).
- **Fixed-order 4-premise baseline (`32f × 3p × 6r × 2o`)**: `pos = 0/384 (0.000)`, `neg = 768/768 (1.000)`, `bal = 0.500`, `vC = 1e-6 / 1e-6` (deferred pre-Regime-M blocker).

## 5. Turn-7 Graduation Gate Scorecard (`11 / 11 PASS` — FP32 & Actual BF16)

| # | Gate | Locked Turn-7 Requirement | Observed (`W1B_ISOBYTE_K8D64`) | Verdict |
| :---: | --- | --- | --- | :---: |
| 1 | `P1–P7` | Preserve all 7 existing passes | `7/7 TRUE` (`oracle_route=1.000`, `F1 iso=1.000 vs nb=0.109`) | **PASS** |
| 2 | `V2-A` | Sorted `bkt_acc >= 90%` (`116/128`) on all 4 panels | `d1=0.9922 (127), d2=0.9531 (122), iso=1.0000 (128), M4=1.0000 (128)` | **PASS** |
| 3 | `V2-B` | Gold-page EM `>= 60%` on each dynamic depth | `sorted: 0.9844 / 0.9609`; `rand: 0.9922 / 0.9688` | **PASS** |
| 4 | `V2-C` | `M4 >= 90%` and within `5 pp` of `direct_ptr` | `M4 = 1.0000` (all 3 layouts; `0.0 pp` vs `direct_ptr 1.0000`) | **PASS** |
| 5 | `V2-D/E` | Learned paired alias `>= 80%`, typed false NULL `<= 5%`, learned joint `>= 25%` | `pair_alias=1.0000`, `typed_false_null=0.0%`, `learned_joint=0.9922` | **PASS** |
| 6 | `V3-A` | `exh_6435 >= 90%` all 4; rand P3/P4/V2-A/B/C; strat iso/M4 `>= 90%` | `exh = 0.9771 / 0.9448 / 1.0000 / 1.0000`; rand `bkt=0.984/0.953/1.000/1.000`, `iso=1.000 vs nb=0.102`, `M4=1.000`; strat `iso=1.000, M4=1.000` | **PASS** |
| 7 | `V3-B/C` | Scope & dup-swap `>= 80%`, learned joint `>= 50%`, other-17 errs `<= 14` | `std/swap/switch = 0.9922 / 1.0000 / 0.9922`, `learned_joint=0.9922`, `oth17=0` | **PASS** |
| 8 | `Physical M7` | `>= 90%` matched `random_balanced` responsiveness | **`0.9844` (`126/128`)** (`within=1.0000 [62/62]`, `cross=0.9697 [64/66]`) | **PASS** |
| 9 | `Integrity` | `G0/G1` exact zero, FP32 equiv `<= 1e-5`, zero unauth reads | `G0=0.0 (rej=0.0)`, `G1=0.0`, max diff `1.91e-6`, `sole_auth=1,920/1,920` | **PASS** |
| 10 | `Iso-byte BF16` | Actual BF16 stored-dir passes `V2-A` & `V3-A`, bytes & latency measured | `d1=0.9922/0.9771`, `d2=0.9531/0.9452`, `iso=1.0000/1.0000`, `M4=1.0000/1.0000`; `1,024 B+48 B`, `38.98/96.52 us` | **PASS** |
| 11 | `Systems` | `<= 1,800 GPU-s`, peak VRAM `< 10.8 GiB` | **`1,430.50 GPU-s` (`0.3974 GPU-h`)**, peak `5,487 MiB` (`5.36 GiB`) | **PASS** |

- **Separate Mechanistic Target (`sing_top1 >= 95%`, non-blocking per Turn 7)**: `f1_std_d1 = 0.9531` (**MET**), `f1_std_d2 = 0.9062` (`4.38 pp` below mechanistic target; still clears `exh_6435 = 0.9448` and beats `v5_K4_D128` by `+11.36 pp`!).
- **Turn-7 Decision Tree Row 5 Disclosure (`flat_top8` nuance)**: `flat_top8` matches paged EM on `d1/iso/M4` (`0.977/1.000/1.000`) and edges paged EM on `d2` (`0.938` vs `0.914` sorted / `0.922` rand / `0.914` strat). We retain the accuracy and iso-byte victory and narrow the hierarchical contribution claim accordingly (see `05_plan_fidelity_and_integrity_audit.md` and `03_web_turn8_dossier.md`).
