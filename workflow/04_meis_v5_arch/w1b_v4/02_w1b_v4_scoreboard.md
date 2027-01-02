# MEIS v5 Week-1b-v4 — Final Scoreboard & Forensic Ledger (`c4_rtr` `K=4`)

- **Code Commit**: `2342f4212daa05e1d73f0429af65f47d1f0b836d` (`origin/meis-v5-hegel-attention`, 6-file whitelist only)
- **Docs/Audit Commit (pre-run)**: `526c57b863659e3fc183ba3621c577b3d80c3388`
- **Dev Split**: `split="dev"`, `dev_seed=202702`, `128` families per benchmark, checkpoint `u=512/512`, `tau=14.950115`, `K=4` balanced sub-page prototypes (`logmeanexp`, FP32)
- **Hardware**: `jtl110gpu` (`GPU0: NVIDIA GeForce RTX 3080 Ti 12 GB`, `GPU-35e219d6-005a-d858-7362-2822e62c35a0`, peak `64.0°C`, `node007` excluded, `jtl110gpu2` untouched)
- **Overall Status**: **`PARTIAL PASS — P1–P7 ALL 7/7 TRUE, F2/F3 PERFECT/NEAR-PERFECT, F1 iso=1.000 vs nb=0.109–0.133, V2-A/V3-A d1/d2 < 0.90 (NO AUTO K=8 ESCALATION)`**

## 1. Strict 4-Task Cumulative Scheduler Wall-Clock Ledger (`<= 1,800.0 GPU-s`)

| Task ID | Purpose | Node / GPU | Scheduler Wall (s) | Internal Wall (s) | Peak VRAM | Peak RAM | Status |
| --- | --- | --- | ---: | ---: | ---: | ---: | :---: |
| `t246393` | Pre-training read-only v3 `K=1/2/4/8` rescore | `jtl110gpu:0` | `18.19` | `15.74` | `710 MiB` | `1,311 MiB` | `done` |
| `t246395` | `c4_rtr_s501` `K=4` `96u` charged canary (`dev@64`) | `jtl110gpu:0` | `286.80` | `283.88` | `5,479 MiB` | — | `done` |
| `t246396` | `c4_rtr_s501` `K=4` resume `96->512` (`dev@512`) | `jtl110gpu:0` | `928.87` | — | `5,479 MiB` | — | `done` |
| `t246397` | Read-only Turn-5 forensic probe (`04_w1b_v4_forensics.json`) | `jtl110gpu:0` | `157.49` | `155.02` | `800 MiB` | `1,294 MiB` | `done` |
| **TOTAL** | **All Week-1b-v4 GPU work** | `jtl110gpu:0` | **`1,391.35`** (`0.3865 GPU-h`) | — | **`5,479 MiB`** (`< 11,059.2`) | — | **PASS (`408.65 s` under cap)** |

*(Note: `t246391` failed immediately at scheduler launch before executing any GPU code due to missing `--skip-launch-staging` in the MCP wrapper and consumed `0 GPU-s`; resubmitted cleanly as `t246393`. Separate `jtl311linux` CPU `pytest` `t246394`: `125 passed in 60.01s`.)*

## 2. Official `dev@512` Headline Comparison: Week-1b-v3 (`K=1`) vs Week-1b-v4 (`K=4`)

| Metric | v3 `c4_rtr@512` (`K=1`) | **v4 `c4_rtr@512` (`K=4`)** | Delta (`v4 - v3`) |
| --- | ---: | ---: | ---: |
| `pilot_gates` (`P1–P7`) | `7/7 TRUE` | **`7/7 TRUE`** | preserved |
| `G0` (`future / cross_doc / rej_payload`) | `0.0 / 0.0 / 0.0` | **`0.0 / 0.0 / 0.0`** | preserved |
| `G1` replay (`max_abs_diff`) | `0.0` | **`0.0`** | preserved |
| `FW_ppl` / `WT_ppl` | — | **`986.52` / `2,096.50`** | — |
| `F1 std` / `F1 reord` | `0.672` / `0.672` | **`0.773` / `0.773`** | **`+10.1 pp` / `+10.1 pp`** |
| `F1 isolated` vs `nb_iso` | `1.000` vs `0.117` (`+88.3 pp`) | **`1.000` vs `0.125` (`+87.5 pp`)** | preserved |
| `F1 no_binding (std)` | — | **`0.055`** | — |
| `F2 e2e` (`M1–M5` / `M6` / `M7`) | `0.992 / 1.000 / 0.977` | **`1.000 / 1.000 / 0.984`** | **`+0.8 / 0.0 / +0.7 pp`** |
| `F2 ctrl` (`M1–M6` / `M7`) | — | **`1.000 / 0.984`** | `0.0 pp` e2e vs ctrl |
| `F3 typed` (`joint / bal / errors`) | `1.000 / 1.000 / 0` | **`1.000 / 1.000 / 0`** (`0/2,688`) | preserved |
| `F3 learned` (`joint / bal / errors`) | `0.992 / 0.999 / 1` | **`1.000 / 1.000 / 0`** (`0/2,688`) | **`+0.8 pp` (perfect!)** |
| `F3 learned pair_alias / pair_conf` | `1.000 / 0.992` | **`1.000 / 1.000`** | **`0.0 / +0.8 pp`** |
| `F3 closure / stale / collateral` | `0 / 0 / 0` | **`0 / 0 / 0`** | preserved |

## 3. Pooling-vs-Retraining Paradox & Compression Frontier (`128f`, FP32)

### 3.1 Pre-Training v3 Checkpoint (`tau=14.449`, zero retraining) vs v4 Trained `K=4` (`tau=14.950`)

| Panel | v3 `K=1` `exh_6435` | **v3 Rescored `K=4` (zero retrain)** | **v4 Trained `K=4`** | `v4 - v3(K1)` | `v4 - v3(resc K4)` | v3 `sing_top1` | **v4 `sing_top1`** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `f1_std_d1` | `0.7839` | **`0.8751`** (`+9.12 pp`) | **`0.8270`** | `+4.31 pp` | **`-4.81 pp`** | `0.9531` | **`0.9375`** (`-1.56 pp`) |
| `f1_std_d2` | `0.7698` | **`0.8504`** (`+8.06 pp`) | **`0.8044`** | `+3.46 pp` | **`-4.60 pp`** | `0.9609` | **`0.8594`** (`-10.16 pp`) |
| `f1_isolated` | `0.9861` | **`1.0000`** (`+1.39 pp`) | **`0.9990`** | `+1.29 pp` | `-0.10 pp` | `1.0000` | `1.0000` |
| `f2_M4` | `0.9807` | **`0.9996`** (`+1.89 pp`) | **`0.9961`** | `+1.54 pp` | `-0.35 pp` | `1.0000` | `1.0000` |

### 3.2 Full `K=1, 2, 4, 8_lme, 8_max` Compression Frontier (Mean Margin in Parentheses)

| Model & Panel | `K1_lme` | `K2_lme` | `K4_lme` | `K8_lme` | `K8_max` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **v3 rescored** `f1_std_d1` | `0.7839` (`+1.104`) | `0.8194` (`+1.002`) | `0.8751` (`+0.973`) | `0.9557` (`+1.080`) | `0.9750` (`+1.697`) |
| **v4 trained** `f1_std_d1` | `0.7381` (`+1.683`) | `0.7751` (`+1.588`) | **`0.8270` (`+1.544`)** | `0.9553` (`+1.734`) | `0.9667` (`+2.161`) |
| **v3 rescored** `f1_std_d2` | `0.7698` (`+1.252`) | `0.8082` (`+1.132`) | `0.8504` (`+1.094`) | `0.9577` (`+1.246`) | `0.9792` (`+1.778`) |
| **v4 trained** `f1_std_d2` | `0.7290` (`+1.766`) | `0.7530` (`+1.568`) | **`0.8044` (`+1.542`)** | `0.9284` (`+1.750`) | `0.9250` (`+2.130`) |
| **v3 rescored** `f1_isolated` | `0.9861` (`+3.599`) | `0.9980` (`+4.135`) | `1.0000` (`+5.369`) | `1.0000` (`+7.567`) | `1.0000` (`+8.492`) |
| **v4 trained** `f1_isolated` | `0.8933` (`+4.046`) | `0.9495` (`+4.323`) | **`0.9990` (`+5.448`)** | `1.0000` (`+7.820`) | `1.0000` (`+8.462`) |
| **v3 rescored** `f2_M4` | `0.9807` (`+3.828`) | `0.9962` (`+4.427`) | `0.9996` (`+5.692`) | `1.0000` (`+8.015`) | `1.0000` (`+8.841`) |
| **v4 trained** `f2_M4` | `0.9121` (`+4.006`) | `0.9564` (`+4.258`) | **`0.9961` (`+5.315`)** | `1.0000` (`+7.671`) | `1.0000` (`+8.240`) |

### 3.3 v4 `K=4` Signed Margin Quantiles (`exh_6435`, FP32)

| Panel | `mean` | `p05` | `p25` | `p50` | `p75` | `p95` | `fp32_equiv_max_abs_diff` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `f1_std_d1` | `+1.5442` | `+0.6666` | `+1.0794` | `+1.5290` | `+1.9906` | `+2.4569` | `1.19e-6` |
| `f1_std_d2` | `+1.5425` | `+0.6566` | `+1.1262` | `+1.4883` | `+1.9815` | `+2.4465` | `9.54e-7` |
| `f1_isolated` | `+5.4477` | `+4.2752` | `+4.9603` | `+5.5345` | `+5.9768` | `+6.5214` | `9.54e-7` |
| `f2_M4` | `+5.3150` | `+3.9165` | `+4.7781` | `+5.2663` | `+5.9263` | `+6.6377` | `1.91e-6` |

## 4. 3-Layout End-to-End Evaluation & Controls (`04_w1b_v4_forensics.json`)

- **Stable `std`/`reord` membership parity**: `random_balanced` = **`0/128`** page & prototype mismatches; `rank_stratified` = **`0/128`** page & prototype mismatches.
- **Exact shared pages verified** between natural `f1_isolated` and `f1_isolated_no_binding` across **ALL 3 layouts**.

| Layout | `f1_std_d1` (`em / bkt / t\|bkt`) | `f1_std_d2` (`em / bkt / t\|bkt`) | `f1_std` (`em / bkt`) | `f1_reord` (`em / bkt`) | `f1_isolated` (`em / bkt`) | `iso_no_binding` (`em / bkt`) | `f2_M4` (`em / bkt`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `sorted` | `0.797 / 0.805 / 1.000` | `0.719 / 0.758 / 0.948` | `0.773 / 0.805` | `0.773 / 0.805` | `1.000 / 1.000` | `0.125 / 0.578` | `1.000 / 1.000` |
| `random_balanced` | `0.836 / 0.844 / 1.000` | `0.680 / 0.711 / 0.956` | `0.789 / 0.812` | `0.789 / 0.812` | `1.000 / 1.000` | **`0.109 / 0.492`** | `0.992 / 0.992` |
| `rank_stratified` | `0.805 / 0.812 / 1.000` | `0.711 / 0.734 / 0.968` | `0.742 / 0.773` | `0.742 / 0.773` | `1.000 / 1.000` | `0.133 / 0.438` | `1.000 / 1.000` |

- **Gold-page controls (`ablation="force_gold_page_only"`)**:
  - `sorted`: `d1 = 0.992` (`tHit=1.000`), `d2 = 0.961`, `isolated = 1.000`.
  - `random_balanced`: `d1 = 0.992` (`tHit=1.000`), `d2 = 0.969`, `isolated = 1.000`.
- **Physical-matched `f2_M7` (`page_layout="random_balanced"`, matched pages & `K=4` prototypes verified)**:
  - Overall: **`0.961` (`123/128`)** (`>= 0.90` **PASS**)
  - `within_page`: **`0.984` (`61/62`)** — `within_proto`: **`1.000` (`9/9`)**, `cross_proto_same_page`: **`0.981` (`52/53`)**
  - `cross_page`: **`0.939` (`62/66`)**

## 5. F3 Preservation & Fixed-Order 4-Premise Diagnostic

- **`CONF_SCOPE` (`128f`, learned tier)**: `standard = 1.000`, `dup_id_swap = 1.000`, `fixed_record_switch = 1.000` (`0` wrong-record, `0` abstain across all 3!).
- **FP32 row-level aliasing replay**: `0/256` single-vs-batched mismatches (`paired_acc = 1.000`, `s1 = 1.000`, `s2 = 1.000`).
- **Sole host-authorized typed diagnostic**: `1,920/1,920 = 1.000`.
- **Turn-5 frozen zero-shot fixed-order 4-premise diagnostic** (`32` families × `3` partitions × `6` two-revocations × `2` orders):
  - `pos = 0.000 (0/384)`, `neg = 1.000 (768/768)`, `bal = 0.500`, `vC_pos_mean = 1e-6`, `vC_neg_mean = 1e-6`.
  - Identical `pos = 0.000 / neg = 1.000` across both orders (`contiguous`, `interleaved`) and all 3 partitions (`AB|DE`, `AD|BE`, `AE|BD`).

## 6. Turn-5 Graduation Gate Scorecard

| Gate | Requirement | v4 Observed | Verdict |
| --- | --- | --- | :---: |
| `P1–P7` | Preserve all 7 passes | `7/7 TRUE`, `1,391.35 s <= 1,800 s`, `5,479 MiB < 10.8 GiB` | **PASS** |
| `V2-A` | Sorted `d1/d2/iso/M4` bkt `>= 90%` each | `d1=0.805, d2=0.758, iso=1.000, M4=1.000` | **PARTIAL FAIL (`d1/d2`)** |
| `V2-B–E` | Preserve existing thresholds | `gold_pg d1=0.992/d2=0.961`, `F2 M3–M7=1.000/0.984`, `F3 typed=1.000` | **PASS** |
| `V3-A` | `exh_6435 >= 90%` all 4 panels; rand P3/P4/V2-A/B/C; strat iso/M4 `>= 90%` | `exh d1=0.827, d2=0.804, iso=0.999, M4=0.996`; rand `iso=1.000 vs nb=0.109`, `M4=0.992`; strat `iso=1.000, M4=1.000` | **PARTIAL FAIL (`d1/d2`)** |
| `V3-B/C` | Scope, dup-swap, fixed-switch, joint F3 | All `1.000` (`0/2,688` errors on BOTH tiers) | **PASS** |
| `Physical M7` | `>= 90%` matched `random_balanced` | `0.961` (`within=0.984, cross=0.939`) | **PASS** |
| `Integrity` | `G0=0.0`, `G1=PASS`, FP32 equiv `< 1e-5` | `G0=0.0 (rej=0.0)`, `G1=0.0`, max diff `1.91e-6` | **PASS** |
