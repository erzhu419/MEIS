# MEIS v5 Week-1a (Regime S) — Plan-Fidelity & Integrity Audit

- **Branch**: `meis-v5-hegel-attention` (worktree `/home/erzhu419/mine_code/MEIS/.meis_v5_wt`)
- **Code Commit Tested**: `28c4cc9` (`slot_08`, `slot_09` pre-patch) and `d62bf2e` (all remaining 10 slots `slot_01`–`slot_07`, `slot_10`–`slot_12`; `d62bf2e` verified strictly equivalence-preserving on `72/72` tests and `2.68×` faster batched eval)
- **Frozen Directories Diff**: **0 lines** on `remapkv/`, `hegelkv/`, `paper*/`, `phase*/`, and sibling `Assumption-Agent`
- **Cluster Execution**: `12/12` slots via `scheduleurm` (`t246294`–`t246305`, strictly `jtl110gpu` + `jtl110gpu2`, `node007` excluded, `12 done, 0 failed, 0 cancelled`). Read-only forensic checkpoint probe `t246350` on `jtl110gpu` (`done`).
- **Budget**: `7.059 GPU-h` training + `4.000 GPU-h` overhead = **`11.059 GPU-h`** (limit `24.0 GPU-h`); final-32 forecast `10.94 GPU-h`.
- **Peak VRAM**: `7,019–8,077 MiB` (`7.89 GiB` max reported by `aggregate_regime_s.py`, limit `10.8 GiB`).

---

## 1. Plan-vs-Reality Fidelity Matrix (Against Turn-1 `6.3 Astra Pro` Ruling)

| Turn-1 Contract Item | Status | Evidence / Exact Deviation |
| --- | --- | --- |
| Shared `~60M` decoder backbone (`59,785,728` params; `c2_fixed/direct_ptr/c4_rtr` `61,112,832`) | **EXACT** | Verified in `systems.params_dict` across all 12 slots (`full_causal`: `59,785,728`; `c4_rtr`: `61,112,832`). |
| 12-slot arm/seed matrix (`slot_01`–`slot_12`, seeds `501`/`502`) | **EXACT** | `12/12` completed and aggregated with zero missing or cherry-picked slots. |
| Real LM data (`FineWeb-Edu` train/val doc-disjoint + `WikiText-103` val, byte-level BPE `V=16384`) | **EXACT** | Staged via `HTTP 206` range reads (`sha256: 3a13adee...`, `34M` train / `2M` val / `280K` Wiki tokens, `overlap: 0`). |
| `512` updates × `32,768` tok (`16.78M` tok/run), curriculum `1..128 @ L=2048` → `129..512 @ L=4096` | **EXACT** | Locked post-canary repricing (`01_hot_canary_repricing.md`). Confirmed in `updates_log` of all 12 slots. |
| `G0` causality & `G1` physical raw-ID replay | **EXACT** | `G0 = 12/12 PASS` (`future=0.0`, `cross_doc=0.0`, `c4_rtr rejected_payload_max_abs_diff=0.0`); `G1 = 10/10 applicable PASS` (`max_abs_diff=0.0`). |
| `F1/F2/F3` primary eval `512` families, `EVAL_BENCHMARK_SEED=202601`, greedy, paired bootstrap `10,000` + Holm `14` contrasts | **EXACT** | Run identically via `evaluate_model` and `aggregate_regime_s.py`. |
| Intermediate eval checkpoints `[64, 128, 256, 512]` | **MODIFIED_OR_COMPROMISED** | `--eval-every` defaulted to `0` (full 512-family eval at final step `512` only) to avoid spending `~3–4×` wall time on intermediate evals. Training checkpoints saved every 64 steps; `updates_log` & gradient diagnostics logged at steps `1, 32, 64, 128, 256, 512`. |
| Batched evaluation equivalence optimization (`d62bf2e`) | **MODIFIED_OR_COMPROMISED** | Applied mid-campaign after `slot_08` & `slot_09` had already started. Verified mathematically exact across all 9 arms (`pytest -W error -p no:anyio`: `72 passed in 41.21s`) and `2.68×` faster (`t246313`, RTX 2080 BF16, `1,623 MiB` peak unchanged). |
| NVML GPU telemetry (`gpu_uuid`, `peak_temp_c`) | **MODIFIED_OR_COMPROMISED** | Pre-patch `slot_08` (`c4_rtr`, s501) and `slot_09` (`direct_ptr`, s501) hit `nvidia-smi -i <bare-uuid>` exit 6 (missing `GPU-` prefix), recording `null` for `gpu_uuid` and `peak_temp_c`. Fixed in `d62bf2e`; all `10/10` remaining slots (`slot_01`–`07`, `slot_10`–`12`) recorded valid `GPU-...` UUIDs and `peak_temp_c = 66–73°C`. |
| `F3` learned-tier training exposure & `f1_isolated` exposure | **MODIFIED_OR_COMPROMISED** | Verified by `forensic_checkpoint_probe.py`: `make_f3_sample` defaulted to `tier="typed"` in `data_mix.py`, yielding **`640 typed / 0 learned`** training sequences (`0%` learned-tier exposure). `f1_isolated` remained eval-only (as designed, though untrained isolated query tokens collapsed to `ABSTAIN_ID=8` on reader/C3 arms). |
| Synthetic sequence packing vs left-padding `<pad>` | **MODIFIED_OR_COMPROMISED** | `benchmarks/__init__.py:make_sample` left-padded short synthetic worlds to `seq_len=2048/4096`, resulting in **`91.67%` (`f1`), `96.51%` (`f2`), and `99.00%` (`f3`) `<pad>` tokens** (`7,944,829 / 16,777,216 = 47.4%` total waste; only `8,320` total supervised `answer` tokens per run). |
| Tier-L post-build Codex audit | **EXACT** | Pass 1 caught 2 P0 + 5 P1 (`68df5bc` fixed); Pass 2 DIFF-ONLY returned `PASS_P0_ZERO` (`1c18555`, 8/8 closed, `NONE` regressions). |
| `Regime M` & paper writing | **EXACT (DEFERRED)** | `Regime M = HOLD`, `PAPER_OFF`. |

---

## 2. Verbatim 12-Slot Scoreboard & Gate Verdicts (`02_regime_s_summary.json`)

| Slot | Arm | Seed | FineWeb PPL | WikiText-103 PPL | F1 std | Reord | Isolated | F2 M4 (e2e) | F2 M6 (e2e / ctrl) | F3 typed / learned | G0 | G1 | VRAM (MiB) | Train (s) | Temp (°C) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: |
| slot_01 | full_causal | 501 | 570.11 | 1274.3 | 0.00% | 0.00% | 0.00% | 0.00% | 99.80% / 99.80% | 0.00% / 0.00% | PASS | PASS* | 7019 | 403 | 70 |
| slot_02 | swa_256 | 501 | 534.43 | 1302.5 | 0.00% | 0.00% | 0.00% | 0.00% | 94.73% / 94.73% | 0.00% / 0.00% | PASS | PASS* | 7061 | 1757 | 66 |
| slot_03 | local4_swa12 | 501 | 508.94 | 1173.8 | 0.00% | 0.00% | 0.00% | 0.00% | 95.12% / 95.12% | 0.00% / 0.00% | PASS | PASS | 7156 | 1386 | 73 |
| slot_04 | c3_loglinear | 501 | **487.49** | **1092.5** | 0.00% | 0.00% | 0.00% | 0.00% | 59.18% / 59.18% | 0.00% / 0.00% | PASS | PASS | 7200 | 1758 | 72 |
| slot_05 | c1_sparse | 501 | 529.67 | 1174.4 | 0.00% | 0.00% | 0.00% | 0.00% | 91.60% / 91.60% | 0.00% / 0.00% | PASS | PASS | 7931 | 2520 | 67 |
| slot_06 | c1_diff | 501 | 534.59 | 1168.8 | 0.00% | 0.00% | 0.00% | 0.00% | 80.47% / 80.47% | 0.00% / 0.00% | PASS | PASS | 8077 | 2578 | 71 |
| slot_07 | c2_fixed | 501 | 530.33 | 1169.8 | 0.00% | 0.00% | 0.00% | 0.00% | 29.10% / 100.00% | 0.00% / 0.00% | PASS | PASS | 7497 | 2489 | 66 |
| slot_08 | c4_rtr | 501 | **503.34** | **1111.7** | 0.00% | 0.00% | 0.00% | 0.00% | 65.62% / 100.00% | 0.00% / 0.00% | PASS | PASS | 7400 | 2532 | null† |
| slot_09 | direct_ptr | 501 | 519.53 | 1157.0 | 0.00% | 0.00% | 0.00% | 0.00% | 54.30% / 100.00% | 0.00% / 0.00% | PASS | PASS | 7158 | 2575 | null† |
| slot_10 | direct_ptr | 502 | 507.78 | 1150.1 | 0.00% | 0.00% | 0.00% | 0.00% | 47.27% / 100.00% | 0.00% / 0.00% | PASS | PASS | 7495 | 2555 | 66 |
| slot_11 | c2_fixed | 502 | 546.60 | 1199.7 | 0.00% | 0.00% | 0.00% | 0.00% | 43.55% / 100.00% | 0.00% / 0.00% | PASS | PASS | 7752 | 2275 | 73 |
| slot_12 | c4_rtr | 502 | 533.63 | 1193.6 | 0.00% | 0.00% | 0.00% | 0.00% | 70.90% / 100.00% | 0.00% / 0.00% | PASS | PASS | 7625 | 2582 | 72 |

`*` `G1` marked `applicable=false` on `full_causal`/`swa_256` (still `max_abs_diff=0.0`). `†` Pre-`d62bf2e` UUID bug (`nvidia-smi` exit 6).

### Gate & Kill-Switch Verdicts
- **G0 (Causality)**: **PASS** (`12/12` applicable slots passed; `c4_rtr` `rejected_payload_max_abs_diff = 0.0`).
- **G1 (Replay)**: **PASS** (`10/10` applicable slots passed; `max_abs_diff = 0.0`).
- **G2 (LM continuity)**: **PASS** (`local4_swa12 / full_causal` FineWeb PPL ratio **`0.8927`**, 95% CI `[0.8838, 0.9025]`, `16/0` wins/losses, exact `p = 3.052e-5`, Holm `p = 0.0004272`, limit `<= 1.03`).
- **G3 (Binding)**: **FAIL** (`std 0.00%`, `reord 0.00%`, `isolated ablation drop 0.00%`).
- **G4 (Interference)**: **UNINFORMATIVE** (ordinary `c1_sparse` `M5 - M4 = 0.00% < 5%`).
- **G5 (Revision)**: **FAIL** (closure errors `0/512`, stale exposures `0/512`, learned joint `0.00%`).
- **G6 (Systems)**: **PASS** (peak `7.89 GiB < 10.8 GiB`, final-32 forecast `10.94 GPU-h <= 24.0 GPU-h`, actual `11.059 GPU-h`).
- **G7 (Confirmation)**: **FAIL** (strongest-control gains `0.00%` and `0.00%`).
- **F1 (Adaptive access)**: **FAIL** (isolated gain `0.00%`, direct `0/512` vs `12.11%` ceiling, `p = 1`).
- **F2 (Exclusion)**: **UNINFORMATIVE** (ordinary gap `0.00% < 5%`).
- **F3 (Alternative proofs)**: **FAIL** (collateral `0/512`, circular `100.00%` — **forensically traced to constant `ABSTAIN_ID=8` mode collapse!**, survival `0.00%`, restoration `0.00%`, aliasing `0.00%`).

---

## 3. Anti-Cheating, Mechanism Activation & Forensic Integrity Proof (`04_checkpoint_forensics.json`)

- **No silent cheating or stale-payload leaks**:
  - `G0` future/cross-doc perturbation diff = `0.0` across all `12/12` slots.
  - `c4_rtr` unselected-payload intervention `rejected_payload_max_abs_diff = 0.0`.
  - `F3` exact host closure errors = `0/512`; stale exposure count = `0/512`; collateral invalidation count = `0/512`.
  - `F2` retrieval-controlled (`oracle_route`) `M6` invariance = **`100.00%`** across all 6 `c2_fixed` / `c4_rtr` / `direct_ptr` slots (`slot_07`–`slot_12`).
- **No hidden retries or cherry-picking**: Exact 12 submitted jobs (`t246294`–`t246305`) all terminated `done` on first attempt (`0` failed, `0` cancelled).
- **Mechanism activation proven non-zero even under starvation**:
  - `c4_rtr` (`slot_08`) Pass-1 binding hit rate on `f1_std`: **`59.4%`** (chance `12.5%`); `f2_M4_e2e` bucket hit rate: **`92.2%`** (chance `50.0%`), terminal hit rate: **`20.3%`** (`direct_ptr 17.2%`, `c2_fixed 17.2%`, chance `6.25%`).
  - Validity head calibration on `f3_typed_surviving`: `c4_rtr` `vPos=0.912` vs `vNeg=0.103`; `c1_sparse` `0.906` vs `0.052`; `c1_diff` `0.913` vs `0.080`; `direct_ptr` `0.881` vs `0.111`; `c2_fixed` `0.794` vs `0.080`.
  - `c1_diff` (`slot_06`) `diff_lambda = 0.205` (init `0.200`), `distractor_sensitivity = 0.705`.
  - `c3_loglinear` (`slot_04`) `state_bits = 16,384`, `local_kv_mib_4k = 6.5 MiB` (vs `128.0 MiB` `full_causal`).
- **Honest negative/collapse disclosure**:
  - **`f3_typed_circular = 100.00%` is NOT revision reasoning** — all 7 probed checkpoints (`slot_01`, `04`–`09`) predicted constant `ABSTAIN_ID=8` on **100%** of `f3` queries (`circular`, `surviving`, `restoration`, `learned`).
  - **Even under `oracle_route` (`terminal_hit_rate = 100%`)**, all arms collapsed to constant single tokens (`480`, `407`, or `8`) with `answer_nll = 5.55–5.61` vs uniform base-240 entropy `ln(240) = 5.481` — proving the copy-induction circuit never formed under the starved `8,320` answer-token budget.
