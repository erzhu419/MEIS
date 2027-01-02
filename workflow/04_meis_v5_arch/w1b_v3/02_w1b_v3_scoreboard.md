# MEIS v5 Week-1b-v3 — Two-Reader Micro-Repair Scoreboard

- **Branch / Code HEAD**: `meis-v5-hegel-attention` @ `6e684e1` (`origin/meis-v5-hegel-attention`; zero diff on `_binding_vectors`, `benchmarks/*`, frozen MEIS v1–v4, Week-1a/1b/1b-v2 archives).
- **Pre-Launch Gates**: Tier-L Pass 1 (`P0_FOUND`: 1 P0, 2 P1s -> fixed) -> Tier-L Pass 2 (`DIFF-ONLY`, **`VERDICT: PASS_P0_ZERO`**); `jtl311linux` `pytest -W error -p no:anyio tests/v5/` (`t246379`) **`113 passed in 54.70s`**.
- **Execution**: `jtl110gpu` (`2 × RTX 3080 Ti 12 GB`, `node007` excluded, `jtl110gpu2` untouched). Charged `96u` canaries (`t246382–t246383`) -> resumed (`t246387–t246388`) -> Turn-4 forensic probe (`t246390`). **`5 done, 0 failed, 0 cancelled`**.
- **Dense Reference**: Reused archived Week-1b-v2 `full_causal@1024` (`P1=PASS, M1=1.000, M4=M6=M7=0.000, F1_iso=0.047, FW_ppl=697.5`; `P1@512=FAIL` archived).

## 1. Cumulative Compute Ledger (Strict `scheduleurm` Wall Clock, Cap `<= 3,600.0 s`)

| Task | Description | Wall Clock (s) | Exit | Peak VRAM | GPU UUID / Temp |
| --- | --- | ---: | :---: | ---: | --- |
| `t246382` | Canary `c4_rtr` (`u=1..96`, `dev@64`) | 253.47 | 0 | 5,487 MiB | `GPU-35e219d6` / 58°C |
| `t246383` | Canary `direct_ptr` (`u=1..96`, `dev@64`) | 222.92 | 0 | 5,577 MiB | `GPU-b81f7046` / 66°C |
| `t246387` | Resume `c4_rtr` (`u=96..512`, `dev@512`) | 839.50 | 0 | 5,487 MiB | `GPU-35e219d6` / 64°C |
| `t246388` | Resume `direct_ptr` (`u=96..512`, `dev@512`) | 693.69 | 0 | 5,577 MiB | `GPU-b81f7046` / 68°C |
| `t246390` | Comprehensive Turn-4 probe (`04_w1b_v3_forensics.json`, `probe=189.86s`) | 192.38 | 0 | `< 5.0 GiB` | `jtl110gpu` |
| **TOTAL** | **All 5 GPU tasks** | **2,201.95 s (0.6117 GPU-h)** | **5/5** | **5.45 GiB (`< 10.8`)** | **`1,398.05 s` headroom** |

Telemetry progression (`u=1 -> 512`):
- `c4_rtr`: `lam_s` `4.000 -> 4.022`, `lam_e` `4.000 -> 3.999`, `eq_b` `0.0000 -> 0.0021`, `dgrad` `0.0224 -> 0.0412 (u96) -> 0.0236 (u512)`, `tau` `16.000 -> 14.226 (u256) -> 14.449`, `route_loss` `1.1066 -> 0.0556`, `valid_loss` `0.7845 -> 0.0002`.
- `direct_ptr`: `lam_s` `4.000 -> 4.021`, `lam_e` `4.000 -> 3.996`, `eq_b` `0.0000 -> 0.0036`, `valid_loss` `0.7886 -> 0.0000`.

## 2. Official Batched `dev@512` Results (Primary Gate Source, `128f`, `dev_seed=202702`)

| Arm (`ver @ step`) | `FW_ppl` | `G0 (rej)` / `G1` | `F1 std / reord` | `F1 iso / nb_iso` | `F1 oracle` | `F2_e2e M1–M5 / M6 / M7` | `F2_ctrl M4 / M6 / M7` |
| --- | ---: | :---: | ---: | ---: | ---: | --- | --- |
| `c4_rtr` (v2 `@512`) | 1,038.7 | PASS (`0.0`) / PASS (`0.0`) | `0.305 / 0.305` | `1.000 / 0.094` | `0.984` | `1.0,1.0,0.938,0.938,0.938 / 0.938 / 0.922` | `1.000 / 1.000 / 0.984` |
| **`c4_rtr` (v3 `@512`)** | 1,018.4 | PASS (`0.0`) / PASS (`0.0`) | **`0.672 / 0.672`** (`+36.7 pp`) | **`1.000 / 0.117`** (`+88.3 pp`) | **`1.000`** | **`0.992 (all M1–M5) / 1.000 / 0.977`** | `0.992 / 1.000 / 0.977` |
| **`direct_ptr` (v3 `@512`)** | 973.5 | PASS (`—`) / PASS (`0.0`) | `0.047 / 0.086` | `0.125 / 0.125` | **`1.000`** | **`0.992 (all M1–M5) / 1.000 / 0.977`** | `0.992 / 1.000 / 0.977` |
| `full_causal` (v2 `@1024`, ref) | 697.5 | PASS (`—`) / PASS (`0.0`) | `0.000 / 0.000` | `0.047 / 0.047` | `0.000` | `1.0,0.367,0.297,0.0,0.328 / 0.0 / 0.0` | `0.000 / 0.000 / 0.000` |

### F3 ATMS Grounded Revision (`2,688` events/tier, `128` families)

| Arm (`@step`) | Tier | `joint` | `bal` | `sup / unsup` | `surv / rest` | `pair_alias` | `pair_conf` | `s1_fnull` | `oth17` | `cls / stale / col` | Case Errors |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | :---: | --- |
| **`c4_rtr` v3** | typed | **`1.000`** | **`1.000`** | `1.000 / 1.000` | `1.000 / 1.000` | **`1.000`** | **`1.000`** | **`0.000`** | **0** | **`0 / 0 / 0`** | **all 0** (`0/2,688`) |
| **`c4_rtr` v3** | learned | **`0.992`** | **`1.000`** | `0.999 / 1.000` | `1.000 / 1.000` | **`1.000`** | **`0.992`** | **`0.000`** | **0** | — | **`conflicting_scopes: 1`** (`1/2,688`) |
| **`direct_ptr` v3** | typed | **`1.000`** | **`1.000`** | `1.000 / 1.000` | `1.000 / 1.000` | **`1.000`** | **`1.000`** | **`0.000`** | **0** | **`0 / 0 / 0`** | **all 0** (`0/2,688`) |
| **`direct_ptr` v3** | learned | **`1.000`** | **`1.000`** | `1.000 / 1.000` | `1.000 / 1.000` | **`1.000`** | **`1.000`** | **`0.000`** | **0** | — | **all 0** (`0/2,688`) |

`ABL@512` (`c4_rtr` / `direct_ptr`): `no_binding = 0.031 / 0.047`, `oracle_route = 1.000 / 1.000`, `force_k16 = 0.000 / 0.000`, `payload_budget_2 = 0.195 / 0.141`, `lww = 0.000 / 0.000`, `no_quarantine = 0.992 / 1.000`, `shuffle_proofs = 0.000 / 0.000`.

## 3. Formal Gate Matrix (`P1–P7`, `V2-A..E`, `V3-A..C`)

| Gate | Requirement | Observed | Status |
| --- | --- | --- | :---: |
| `P1` | Readers `M1 >= 80%`, archived `full_causal@1024 >= 80%` | `0.992 / 0.992 / 1.000` (`@512` dense archived `FAIL`) | **PASS** |
| `P2` | Readers `ctrl M4 >= 90%` | `0.992 / 0.992` | **PASS** |
| `P3` | `c4_rtr` `F1 std` and `reord` each `>= 50%` | **`0.672 / 0.672`** (rand `0.805 / 0.805`, strat `0.820 / 0.820`) | **PASS** |
| `P4` | `c4_rtr` `iso >= 70%`, `nb_iso` drop `>= 20 pp` | **`1.000` vs `0.117` (`+88.3 pp`)** (rand `0.992`, strat `0.992`) | **PASS** |
| `P5` | Typed `bal >= 90%`, `0/0/0` errors | **`1.000 / 1.000` (`0/0/0`)** | **PASS** |
| `P6` | Learned `bal >= 75%` | **`1.000 / 1.000`** | **PASS** |
| `P7` | `G0/G1`, telemetry, `<10.8 GiB`, `<= 3,600 s` | `0.0/0.0`, valid UUIDs, `5.45 GiB`, **`2,201.95 s`** | **PASS** |
| `V2-A` | `c4_rtr` `bkt >= 90%` on `d1, d2, iso, M4` | `d1=0.719, d2=0.727, iso=1.000, M4=1.000` | **FAIL (`d1/d2`)** |
| `V2-B` | `c4_rtr` `gold_page >= 60%` on `d1, d2` | **`d1=1.000, d2=0.969`** (rand: `1.000 / 0.961`) | **PASS** |
| `V2-C` | `c4_rtr M4 >= 90%`, within `5 pp` of `direct_ptr` | **`0.992` vs `0.992` (`0.0 pp` gap)** | **PASS** |
| `V2-D` | Learned `pair_alias >= 80%`, typed `s1_fnull <= 5%` | **`1.000 / 1.000`, `0.000 / 0.000`** | **PASS** |
| `V2-E` | Learned 21-event `joint >= 25%` | **`0.992 / 1.000`** | **PASS** |
| `V3-A` | Random layouts pass `P3/P4/V2-A/B/C`, `exh >= 90%` on all 4, rank-strat `iso/M4 >= 90%` | `iso/M4`: **PASS** (`exh=0.986/0.981`, strat `0.992/0.977`); `d1/d2`: **FAIL** (`exh=0.784/0.770`, rand `bkt=0.813/0.820`; **`sing=0.953/0.961`**) | **FAIL (`d1/d2` only)** |
| `V3-B` | Both readers `>= 80%` paired learned `conflicting_scopes` (+ dup-ID swap) | **`0.992 / 1.000`** (swap: **`0.992 / 1.000`**) | **PASS** |
| `V3-C` | Both readers `>= 50%` learned `joint`, `oth17 <= 14` | **`0.992 / 1.000`, `oth17 = 0 / 0`** | **PASS** |

## 4. Turn-4 Mandatory Forensic Diagnostics (`04_w1b_v3_forensics.json`, `t246390`)

### 4.1 End-to-End 3-Layout & Exhaustive `6,435`-Partition Diagnostics (`c4_rtr`)

| Panel | Sorted `em / bkt / t\|bkt` | `random_balanced` `em / bkt / t\|bkt` | `rank_stratified` `em / bkt / t\|bkt` | `exh_6435` | `exh_mrg` | **`sing_top1`** |
| --- | --- | --- | --- | ---: | ---: | ---: |
| `f1_std_d1` | `0.719 / 0.719 / 1.000` | `0.812 / 0.812 / 1.000` | `0.828 / 0.828 / 1.000` | `0.784` | `+1.104` | **`0.953`** |
| `f1_std_d2` | `0.703 / 0.727 / 0.978` | `0.781 / 0.820 / 0.962` | `0.805 / 0.820 / 0.981` | `0.770` | `+1.252` | **`0.961`** |
| `f1_std` (mix) | `0.672 / 0.688 / 0.977` | `0.805 / 0.836 / 0.963` | `0.820 / 0.828 / 0.991` | `—` | `—` | `—` |
| `f1_reord` (mix) | `0.672 / 0.688 / 0.977` | `0.805 / 0.812 / 0.990` | `0.820 / 0.828 / 0.991` | `—` | `—` | `—` |
| `f1_isolated` | **`1.000 / 1.000 / 1.000`** | **`0.992 / 0.992 / 1.000`** | **`0.992 / 0.992 / 1.000`** | **`0.986`** | `+3.599` | **`1.000`** |
| `f2_M4` | **`0.992 / 1.000 / 1.000`** | **`0.969 / 0.977 / 1.000`** | **`0.969 / 0.977 / 1.000`** | **`0.981`** | `+3.828` | **`1.000`** |

- `sorted f1_isolated_no_binding`: `em = 0.117, bHit = 1.000, bkt = 0.422, tHit = 0.055`.
- **`M7_RAND_BAL` (physical-matched `p0 == p1` asserted)**: `overall = 0.945 (121/128)` · **`within_page = 0.929 (52/56)`** · **`cross_page = 0.958 (69/72)`**.

### 4.2 4-Premise Aliasing, Conflicting-Scope Causal Probes, FP32 Replay & Sole-Auth

| Probe | `c4_rtr` | `direct_ptr` |
| --- | --- | --- |
| **4-Premise Aliasing** `(A∧D)∨(B∧E)` vs `(A∧B)∨(D∧E)` (`128` pairs) | `c1=0.000, c2=1.000, pair=0.000` (`null=1.0/1.0`, `vC=9e-6/9e-6`) | `c1=0.000, c2=1.000, pair=0.000` (`null=1.0/1.0`, `vC=5.5e-5/5.6e-5`) |
| **Conflicting Scopes** (`standard`: `s1 / s2 / pair`, wrong/abs) | `1.000 / 0.992 / 0.992` (`s2 wrong=0.008, abs=0.0`) | **`1.000 / 1.000 / 1.000`** (`0/0`) |
| **Conflicting Scopes** (`dup_id_swap`) | `0.992 / 1.000 / 0.992` (`s1 wrong=0.008, abs=0.0`) | **`1.000 / 1.000 / 1.000`** (`0/0`) |
| **Conflicting Scopes** (`fixed_record_switch`) | `1.000 / 0.992 / 0.992` (`s2 wrong=0.008, abs=0.0`) | **`1.000 / 1.000 / 1.000`** (`0/0`) |
| **FP32 Aliasing Replay** (`256` events, single vs batched) | **`0` mismatches**, `pair = 1.000 / 1.000` | **`0` mismatches**, `pair = 1.000 / 1.000` |
| **Sole-Host-Authorized** (`typed`, `n=1,920`) | **`1,920 / 1,920 (1.000)`** | **`1,920 / 1,920 (1.000)`** |
