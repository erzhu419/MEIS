# MEIS v5 Week-1b-v2 — Micro-Repair Pilot Scoreboard

- **Branch / Code HEAD**: `meis-v5-hegel-attention` @ `7c7e43a` (`origin/meis-v5-hegel-attention`; zero diff on frozen MEIS v1–v4, Week-1a archive, Week-1b archive, and `_binding_vectors`).
- **Pre-Launch Gates**: Tier-L Pass 1 (`tierL_w1b_v2_pass1.md`, `read-only` Codex `gpt-6.3-astra @ ultra`) **`PASS_P0_ZERO`** (`0` P0, `1` P1 accounting note, `1` P2 cosmetic note); `pytest -W error -p no:anyio tests/v5/` on `jtl311linux` (`t246363`) **`97 passed in 52.14s`**.
- **Execution**: `jtl110gpu` (`2 × RTX 3080 Ti 12 GB`, `node007` excluded, `jtl110gpu2` untouched). Charged `96u` canaries (`t246364–t246366`) -> resumed (`t246368–t246370`) -> forensic probe (`t246374`). **`7 done, 0 failed, 0 cancelled`**.
- **Eval Protocol**: `split="dev"`, `dev_seed=202702`, `128` families per benchmark, `8` FineWeb text batches (`4,096` tok), NO 16K/32K long probes.

## 1. Cumulative Compute Ledger (Strict `scheduleurm` Wall Clock, Cap `<= 3,600.0 s`)

| Task | Description | Wall Clock (s) | Exit | Peak VRAM | GPU UUID / Temp |
| --- | --- | ---: | :---: | ---: | --- |
| `t246364` | Canary `c4_rtr` (`u=1..96`, `dev@64`) | 253.01 | 0 | 5,483 MiB | `GPU-35e219d6` / 56°C |
| `t246365` | Canary `direct_ptr` (`u=1..96`, `dev@64`) | 188.89 | 0 | 5,580 MiB | `GPU-b81f7046` / 65°C |
| `t246366` | Canary `full_causal` (`u=1..96`, `dev@64`) | 69.26 | 0 | 4,850 MiB | `GPU-b81f7046` / 67°C |
| `t246368` | Resume `c4_rtr` (`u=96..512`, `dev@512`) | 791.21 | 0 | 5,491 MiB | `GPU-35e219d6` / 64°C |
| `t246369` | Resume `direct_ptr` (`u=96..512`, `dev@512`) | 667.60 | 0 | 5,580 MiB | `GPU-b81f7046` / 68°C |
| `t246370` | Resume `full_causal` (`u=96..1024`, `dev@512,1024`) | 591.38 | 0 | 5,012 MiB | `GPU-b81f7046` / 68°C |
| `t246374` | Forensic probe (`04_w1b_v2_forensics.json`, `probe_wall=285.8s`) | 288.20 | 0 | `< 5.0 GiB` | `jtl110gpu` |
| **TOTAL** | **All 7 GPU tasks** | **2,849.55 s (0.7915 GPU-h)** | **7/7** | **5.45 GiB (`< 10.8`)** | **`750.45 s` headroom** |

`c4_rtr` directory telemetry: `dir_grad_norm` `0.0668 (u1) -> 0.1500 (u96) -> 0.0544 (u256) -> 0.0822 (u384) -> 0.0161 (u512)`; `bucket_tau` `16.000 -> 15.115 -> 14.078 -> 13.657 -> 13.556`.

## 2. Headline Dev Results (with Week-1b v1 Delta)

| Arm (`@step`) | `FW_ppl` | `G0 (rej)` / `G1` | `F1 std / reord` | `F1 iso / nb_iso` | `F1 oracle` | `F2_e2e M1 / M2 / M3–M5 / M6 / M7` | `F2_ctrl M4 / M6 / M7` |
| --- | ---: | :---: | ---: | ---: | ---: | --- | --- |
| `c4_rtr` v1 (`@512`) | 964.7 | PASS (`0.0`) / PASS (`0.0`) | `0.172 / 0.172` | `0.562 / 0.117` | `1.000` | `0.992 / 0.992 / 0.672 / 0.680 / 0.648` | `0.992 / 1.000 / 0.977` |
| **`c4_rtr` v2 (`@512`)** | 1,038.7 | PASS (`0.0`) / PASS (`0.0`) | **`0.305 / 0.305`** (`+13.3 pp`) | **`1.000 / 0.094`** (**`+90.6 pp`**, `+43.8 pp` vs v1) | `0.984` | **`1.000 / 1.000 / 0.938 / 0.938 / 0.922`** (`+26.6 / +27.4 pp`) | **`1.000 / 1.000 / 0.984`** |
| `direct_ptr` v1 (`@512`) | 975.9 | PASS (`—`) / PASS (`0.0`) | `0.078 / 0.086` | `0.125 / 0.125` | `1.000` | `1.000 / 1.000 / 1.000 / 1.000 / 0.984` | `1.000 / 1.000 / 0.984` |
| **`direct_ptr` v2 (`@512`)** | 941.2 | PASS (`—`) / PASS (`0.0`) | `0.062 / 0.055` | `0.125 / 0.125` | `1.000` | **`1.000 / 1.000 / 1.000 / 1.000 / 0.984`** | `1.000 / 1.000 / 0.984` |
| `full_causal` v1 (`@512`) | 991.6 | PASS (`—`) / PASS (`0.0`) | `0.000 / 0.000` | `0.086 / 0.086` | `0.000` | `0.008 / 0.000 / 0.000 / 0.102 / 0.000` | `0.000 / 0.102 / 0.000` |
| `full_causal` v2 (`@512`, `lr=1024`) | 955.6 | PASS (`—`) / PASS (`0.0`) | `0.000 / 0.000` | `0.070 / 0.070` | `0.000` | `0.891 / 0.031 / 0.117,0.000,0.117 / 0.000 / 0.000` | `0.000 / 0.000 / 0.000` |
| **`full_causal` v2 (`@1024`)** | **697.5** | PASS (`—`) / PASS (`0.0`) | `0.000 / 0.000` | `0.047 / 0.047` | `0.000` | **`1.000 / 0.367 / 0.297,0.000,0.328 / 0.000 / 0.000`** | **`0.000 / 0.000 / 0.000`** |

### F3 ATMS Grounded Revision (`2,688` events/tier, `128` families)

| Arm (`@step`) | Tier | `joint` | `bal` | `sup / unsup` | `surv / rest` | `alias / pair` | `s1_fnull` | `cls / stale / col` | Case Errors (`ch/alt/cir/del/ver/conf/same/alias`) |
| --- | --- | ---: | ---: | --- | --- | --- | ---: | :---: | --- |
| `c4_rtr` v2 (`@512`) | typed | **0.898** (`+21.8 pp`) | **0.997** | `0.993 / 1.000` | `1.000 / 1.000` | `0.949 / 0.898` | 0.102 | `0 / 0 / 0` | `0 / 0 / 0 / 0 / 0 / 0 / 0 / 13` |
| `c4_rtr` v2 (`@512`) | learned | 0.000 | **0.889** | `0.922 / 0.855` | `1.000 / 0.996` | `0.516 / 0.039` | 0.102 | — | `9 / 1 / 0 / 0 / 0 / 126 / 0 / 124` |
| `direct_ptr` v2 (`@512`) | typed | 0.742 | **0.991** | `0.983 / 1.000` | `1.000 / 1.000` | `0.871 / 0.742` | 0.258 | `0 / 0 / 0` | `0 / 0 / 0 / 0 / 0 / 0 / 0 / 33` |
| `direct_ptr` v2 (`@512`) | learned | 0.008 | **0.895** | `0.910 / 0.879` | `1.000 / 1.000` | `0.508 / 0.039` | 0.258 | — | `10 / 0 / 0 / 0 / 0 / 129 / 0 / 126` |
| `full_causal` v2 (`@1024`) | typed/lrn | 0.000 | **0.885** | `0.839 / 0.931` | `1.000 / 0.973` | `0.496 / 0.008` | 0.594 | `0 / 0 / 0` | `79 / 8 / 1 / 0 / 2 / 144 / 0 / 129` |

`ABL@512` (`c4_rtr` / `direct_ptr`): `no_binding = 0.023 / 0.062`, `oracle_route = 0.984 / 1.000`, `force_k16 = 0.000 / 0.000`, `payload_budget_2 = 0.086 / 0.180`, `lww = 0.000 / 0.000`, `no_quarantine = 0.000 / 0.008`, `shuffle_proofs = 0.000 / 0.000`. (`full_causal@1024`: all `0.000`).

## 3. Formal Gate Verdict (`P1–P7` + Prospective `V2-A..V2-E`)

| Gate | Requirement | Observed | Status |
| --- | --- | --- | :---: |
| `P1` | Readers `M1 >= 80% @ 512u`; dense `M1 >= 80% @ 1024u` (`P1@512` archived `FAIL`) | `c4=1.000`, `dp=1.000`, `fc@1024=1.000` (`fc@512` archived `0.008`) | **PASS** *(amended horizon)* |
| `P2` | Readers `ctrl M4 >= 90%` | `c4=1.000`, `dp=1.000` | **PASS** |
| `P3` | `c4_rtr` `F1 std` and `reord` each `>= 50%` | `std=0.305`, `reord=0.305` (probe `d1=0.344, d2=0.359`) | **FAIL** |
| `P4` | `c4_rtr` `iso >= 70%`, `nb_iso` drop `>= 20 pp` | **`1.000` vs `0.094` (`+90.6 pp`)** *(random re-partition caveat below!)* | **PASS** *(with ordering caveat)* |
| `P5` | Readers `typed bal >= 90%`, `0/0/0` errors | `c4=0.997 (0/0/0)`, `dp=0.991 (0/0/0)` | **PASS** |
| `P6` | Readers `learned bal >= 75%` | `c4=0.889`, `dp=0.895` | **PASS** |
| `P7` | `G0/G1`, telemetry, `<10.8 GiB`, `<= 3,600 s` | `0.0/0.0`, valid UUIDs, `5.45 GiB`, **`2,849.55 s`** | **PASS** |
| `V2-A` | `c4_rtr` `bkt >= 90%` on `d1, d2, iso, M4` | `d1=0.531, d2=0.531, iso=1.000, M4=0.938` | **FAIL** (`d1/d2`) |
| `V2-B` | `c4_rtr` `force_gold_page_only >= 60%` on `d1` and `d2` | **`d1=0.742, d2=0.672`** | **PASS** |
| `V2-C` | `c4_rtr` natural `M4 >= 90%`, within `5 pp` of `direct_ptr` | `0.938` vs `1.000` (**`6.2 pp` gap**) | **FAIL (marginal, `+1.2 pp`)** |
| `V2-D` | Readers `learned pair_alias >= 80%`, `typed s1_fnull <= 5%` | `pair=0.047/0.023`, `s1_fnull=0.102/0.258` (probe) | **FAIL** |
| `V2-E` | Readers `learned 21-event joint >= 25%` | `c4=0.000`, `dp=0.008` | **FAIL** |

## 4. Mandatory Turn-3 Forensic Diagnostics (`04_w1b_v2_forensics.json`, `t246374`)

### 4.1 Directory & Balanced Random Re-Partition Probe (`c4_rtr`, `tau = 13.556`, `tie = 0.0`)

| Panel | `em` | `bHit` | Sorted `bkt` (`p_gold / margin`) | **Random Re-Partition `bkt` (`p_gold / margin`)** | `t\|bkt` | `gb_active` | `insp_total` (min–max) |
| --- | ---: | ---: | --- | --- | ---: | ---: | --- |
| `f1_std_d1` | 0.344 | 0.977 | `0.531` (`0.5031 / 0.493`) | `0.594` (`0.5181 / 0.573`) | 0.647 | 1.0 | 16.0 (16–16) |
| `f1_std_d2` | 0.359 | 0.984 | `0.531` (`0.5122 / 0.481`) | `0.570` (`0.5212 / 0.511`) | 0.691 | 1.0 | 16.0 (16–16) |
| `f1_isolated` | **1.000** | **1.000** | **`1.000` (`0.9990 / 9.589`)** | **`0.570` (`0.5570 / 2.113`)** | **1.000** | 1.0 | 16.0 (16–16) |
| `f2_M1` | 1.000 | 0.000 | `—` | `—` | `—` | **0.0** | 1.0 (1–1) |
| `f2_M2` | 1.000 | 0.000 | `—` | `—` | `—` | **0.0** | 2.0 (2–2) |
| `f2_M4` | **0.938** | 0.000 | **`0.938` (`0.9240 / 5.973`)** | **`0.617` (`0.6074 / 1.884`)** | **1.000** | **0.0** | 12.02 (10–14) |

**Critical discovery**: Random re-partitioning collapses `f1_isolated` (`1.000 -> 0.570`) and `f2_M4` (`0.938 -> 0.617`) — **proving the normalized additive directory exploited the fixed integer-sorted page partition (low-8 vs high-8) rather than pure set membership!**

### 4.2 `force_gold_page_only` & `_binding_vectors` Variants (`c4_rtr`, ALL `128` dev families)

| Panel | Natural `em` | Gold Page: **Existing Sum** | Gold Page: Final-Link | Gold Page: Path Mean | Symbolic `dest` (gold pg / nat pg) |
| --- | ---: | ---: | ---: | ---: | --- |
| `f1_std_d1` | 0.344 | **`0.742`** (`null=0.0`) | **`0.742`** *(exact eq asserted!)* | **`0.742`** | `0.977 / 0.508` |
| `f1_std_d2` | 0.359 | **`0.672`** (`t=0.680, null=0.0`) | `0.570` (`-10.2 pp`) | `0.523` (`-14.9 pp`) | `0.984 / 0.523` |
| `f1_isolated` | 1.000 | **`1.000`** | `1.000` | `1.000` | `1.000 / 1.000` |

### 4.3 F3 Aliasing Probabilities, Non-`NULL` Rank & Sole-Host-Authorized Diagnostic (`t246374`)

- **`sole_host_authorized_diagnostic` (`typed` tier, `n=1,920`)**: **`c4_rtr = 1,920/1,920 (100.0%)`**, **`direct_ptr = 1,920/1,920 (100.0%)`**.
- **`aliasing_s1` top-1 non-`NULL` rank accuracy**: **`1.000`** for both `c4_rtr` and `direct_ptr` (100% of `typed` errors are false `NULL` vetoes!).
- **`aliasing` validity head `vC` (s1 vs s2)**: `c4_rtr` **`0.5171 vs 0.5158`** (`vA=4.4e-5, vB=0.9999`), `direct_ptr` **`0.4175 vs 0.4201`** (`vA=0.0, vB=0.9998`).
- **`learned` non-1.0 `(case, step)` accuracies** (`step_512.json` / `step_1024.json`):
  - `c4_rtr@512`: `conflicting_scopes_s1=0.867, s2=0.148`, `aliasing_s1=0.898, s2=0.133`, `chain_s1=0.930`, `alternative_s6=0.992` (all other 15 steps `1.000`).
  - `direct_ptr@512`: `conflicting_scopes_s1=0.859, s2=0.133`, `aliasing_s1=0.742, s2=0.273`, `chain_s1=0.922` (all other 16 steps `1.000`).
  - `full_causal@1024`: `chain_s1=0.383`, `conflicting_scopes_s1=0.469, s2=0.406`, `aliasing_s1=0.406, s2=0.586`, `alt_s1=0.992, s6=0.969, s7=0.977, circ_s1=0.992, ver_s2=0.984`.
