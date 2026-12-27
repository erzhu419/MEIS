# Turn-7 Plan-Fidelity, Forensic Integrity & Gate-2 Confirmation Dossier — ReMapKV (MEIS v2.1.1)

**Date**: 2026-12-27
**Repository / Branch**: `https://github.com/erzhu419/MEIS` · branch `meis-v2-concentric-kv`
**Pre-Confirmation Frozen Code HEAD**: `534f19cdfea78f80d54723f393537bdb5232516c` (triage sealed at `bb0ebbaf845ca4f688d2db5f164e40555b117e9b`)
**Archived Ledger Commit**: `0067d73bbdd24d712baf34a122b9aed6770c7d2e` (zero Python source diff since `534f19c`; frozen `remapkv/phase2_benchmark.py` SHA-256 unchanged `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`; zero tracked diff across all 747 frozen MEIS v1 files)
**Tier-1 Independent Forensic Audit**: `workflow/03_diagnosis/batch_005_turn6_confirm_5seed/01_codex_forensic_audit.md` (`gpt-6.3-astra @ ultra`, `read-only`) — **`PASS WITH DISCLOSED CAVEATS` (`P0 = 0`, `P1 = 7`, `P2 = 2`)**; 132-raw-shard SHA-256 checksum manifest archived in `raw_shards_sha256_manifest.txt` (`df8fd76a5a2b3017edc58cbbdfc10dc9051d75c1be86f45657592b7e69a58b44`)

---

## 1. Executive Summary & Plan-vs-Reality Fidelity Matrix

Following the Turn-6 `GO` ruling (`workflow/03_diagnosis/batch_004_turn5_pilot_4k_16k/07_web_turn6_diagnosis.md`), we executed and independently audited the **complete 120-shard, 5-seed official Gate-2 confirmation** (`seeds 21–25`, 4K & 16K, `standard_revision` + `residual_contention`, all 6 arms `A0, A1, A2, A3, A4, A7`, `3,000` steps, `B=4`, `2,048` primary / `1,024` dev / `256` stress pairs per seed; `360,000` training steps, `245,760` primary outcomes, `0/120` Triton fallbacks) AND the **separate 12-shard, 3-seed 4,500-step 16K convergence sensitivity** (`seeds 11, 12, 13`, `A2, A3, A4, A7`, `C1B η=1`; `54,000` training steps, `24,576` primary outcomes, `0/12` Triton fallbacks, `12/12` strict plateau).

**Core Verdict (Exact Frozen `gate2()` Execution, Unchanged Since `534f19c`)**:
- **Preregistered Conditional Endpoint (`residual_contention`, `C1B η=1`)**: **`STATUS = GATE2_CONFIRMED_PASS`** (Conditional-Scope Two-Length **Quality Route PASS** at fixed 3,000-step budget; `efficiency_route = False`; `contention_valid = True`, `min_serial_local_accuracy = 99.8047%` at 4K and `99.9023%` at 16K).
  - **4K**: `A4 = 94.219%` vs `A3 89.199%` (**`+5.020 pp [+2.958, +7.082]`**, `RER = 46.47%`), `A2 85.205%` (**`+9.014 pp [+6.726, +11.302]`**, `RER = 60.92%`), `A7 77.188%` (**`+17.031 pp [+8.203, +25.860]`**, `RER = 74.66%`).
  - **16K**: `A4 = 92.549%` vs `A3 85.195%` (**`+7.354 pp [+5.496, +9.211]`**, `RER = 49.67%`), `A2 75.186%` (**`+17.363 pp [+9.917, +24.810]`**, `RER = 69.97%`), `A7 76.621%` (**`+15.928 pp [+3.871, +27.985]`**, `RER = 68.13%`).
- **Unconditional Endpoint (`standard_revision`, `C1 η=0`)**: **`STATUS = GATE2_CONFIRMED_STOP`** (preserved transparently; `A4` beats all 3 competitors on 5/5 seeds at both lengths — `+2.080 pp` vs `A3` at 4K, `+2.520 pp` vs `A3` at 16K, `+5.811 pp` vs `A2` at 16K — but remains below `+5 pp` vs `A3`).
- Under the locked Turn-6 Decision Matrix (`07_web_turn6_diagnosis.md`, Row 2), this satisfies **Conditional-Scope PASS**, making **Gate 3 (`A6` two-shell concentric)** and **Regime 2 (single-state pretrained 1.5B–3B LLM adapter)** eligible for release within that conditional scope pending Turn-7 sign-off.

### Turn-6 Plan-vs-Reality Fidelity Matrix (All 7 Codex P1 Disclosures Upfront)

| Turn-6 Commitment / Specification | Status | Exact Reality & Required Scientific Disclosure |
|---|---|---|
| Zero Python/benchmark edits after `534f19c` | **EXACT** | `0` Python diffs across 16 files in `remapkv/`; frozen `phase2_benchmark.py` SHA-256 verified; `0` diffs across 747 frozen MEIS v1 files. |
| 120 confirmation shards (`seeds 21–25`, 4K+16K, 2 regimes, 6 arms, `3,000` steps, `B=4`, `2,048` primary, `1,024` dev, `256` stress) | **EXACT** | `120/120` raw shards reconciled 100% identically to 4 merged ledgers; `0/120` Triton fallbacks (`602,220` Triton launches); zero seed substitution; `60/60` paired wins for `A4`. |
| Locked `gate2()` thresholds (`>= +5 pp`, 95% LCB `> 0`, `UnDeg <= 2 pp`, `min_local >= 90%`) | **EXACT** (with **P1-02** disclosure) | No threshold touched. **P1-02**: 4K contention clears `+5.00 pp` vs `A3` by **2 net pairs** (`514` vs `512` required over `10,240` pairs; exact `+5.01953125 pp`, 95% CI `[+2.958, +7.082]`; leave-one-seed-out means dropping seeds `21..25`: `4.309, 5.298, 5.225, 4.993, 5.273 pp`). |
| Disjoint evaluation panels | **EXACT** for primary (**P1-01** disclosure) | Primary confirmation panels are strictly disjoint across 4K (`B+50M`) and 16K (`B+60M`) and across all 5 seeds (`40,960/40,960` distinct token pairs). **P1-01**: Under the frozen generator, training (`B`), dev (`B+15M`), stress (`B+20M`), and intervention control (`B+40M`) RNG starts repeat across 4K/16K (no train→eval leakage, but introduces cross-length dependence). |
| Homogeneous `4× RTX 3080 Ti` placement | **MODIFIED_OR_COMPROMISED (P1-05)** | `seeds 21–24` (96 shards) ran per-seed pinned on RTX 3080 Ti (`jtl110gpu`/`jtl110gpu2`); `seed 25` (24 shards) ran per-seed pinned on RTX 2080 (`jtl311linux`, identical `PyTorch 2.5.1+cu121`, zero within-seed hardware mixing, identical `shared_reader_sha256` across 4K/16K). Homogeneous 4-seed RTX 3080 Ti subset (`seeds 21–24`) gives `4K_res A4−A3 = +5.273 pp [+2.406, +8.141]` (larger than 5-seed `+5.020 pp`; `seed 25` *reduced* the 4K margin by `-0.254 pp`), `16K_res A4−A3 = +6.995 pp [+4.675, +9.315]`, and `16K_res A4−A7 = +17.078 pp [-0.127, +34.282]` (CI crosses zero at `df=3` due to `seed 21 A7 = 58.4%`). |
| Exclusive 1-job-per-GPU execution & full occupancy telemetry | **MODIFIED_OR_COMPROMISED (P1-06)** | Per user throughput directive mid-run, the first `58/120` distinct shards (`48` at 4K + `10` at 16K; `63` total telemetry rows including 5 retries) ran under `gpu_occupancy_telemetry.jsonl` (`35` sole process, `14` alongside `CarlaUE4`, `4` alongside another Python proc, `5` missing mid-snapshots), while the remaining `62` shards ran bulk-packed without occupancy logs. **Consequence**: **ALL Efficiency Route and clean-latency claims are explicitly EXCLUDED** (`16K A4` latency spanned `2.868–10.012 ms/tok` on 3080 Ti). Codex independently verified that removing all latency evidence leaves `residual_contention = GATE2_CONFIRMED_PASS` **unchanged** (Quality Route depends exclusively on FP32 accuracy, matched budgets, collateral, and local validity), while qualifying `standard_revision`'s literal `GATE2_CONFIRMED_STOP` (whose final `STOP` transition checks non-null decode latency). |
| Separate 4,500-step 16K convergence sensitivity (`seed 12` → expanded to `seeds 11–13`) | **EXPANDED + CAVEATED (P1-04, P1-05)** | Completed `seed 12` (exact Turn-5 16K reader match `036846fe298c`, RTX 2080) AND expanded to `seeds 11 & 13` on `node007` (RTX 2080 Ti, `12/12` strict plateau, `0/12` fallbacks). **P1-04**: `seed 11` matched Turn-5 16K reader (`95826c769355`), while `seed 13` accidentally loaded the local RTX 4060 Turn-5 *4K* reader (`4a9ae354810f`, 93.75% warmup local) instead of the Turn-5 *16K* reader (`d9d195bdbabe`, 95.70% warmup local). Both the full 3-seed and matched-reader 2-seed (`seeds 11–12`) analyses are reported below. |
| Plateau convergence at 3,000 steps | **DISCLOSED (P1-07)** | `118/120` ordinary plateau (`101/120` strict; `120/120` strict on final interval `2750→3000`). `A4` passed `20/20` ordinary (`10/10` strict in contention; `19/20` strict overall). Only 2 ordinary failures (both `A7`: `4K η1 s25` and `16K η1 s21`). At 16K contention, `A3` passed `5/5` ordinary but `1/5` strict (`2500→2750` moved `1.27–1.76 pp`, then `2750→3000` settled to `0.00–0.78 pp`). Framed strictly as **fixed-budget (3,000-step) confirmation**. |
| Post-fork KV swap interpretation | **QUALIFIED (P1-03)** | `A4` primary `swap_post_fork_kv` has `intervention_active_fraction = 0.0` (architectural consequence of side-channel isolation); active intervention claims are restricted strictly to `swap_recurrent_state` (`active = 1.0`) and the `near_fork` / `asymmetric_probe` controls. |
| Post-confirmation ablations (`A2-DZ`, `m_stale`/`m_other` margin, clean-context CVA), Gate 3, Regime 2 | **HELD / DEFERRED AS PLANNED** | Zero premature runs launched; awaiting Turn-7 ruling below. |

---

## 2. Official 120-Shard 5-Seed Gate-2 Confirmation Results (`seeds 21–25`, `10,240` Pairs/Arm/Panel)

### 2.1 Primary Paired Exact Accuracy & `gate2()` Decisions

| Panel (`10,240` pairs/arm) | `A0` | `A1` | `A2 (laNSA)` | `A3 (Residual)` | **`A4 (ReMapKV)`** | `A7 (Resolver)` | `min_local` | `A4 UnDeg` | `A4 NuisTot` | `gate2()` Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Standard 4K** (`C1, η=0`) | 0.000% | 0.000% | 92.354% | 93.652% | **95.732%** | 80.322% | N/A | −0.361 pp | 0.0458 | `eligible=True, Q=False` |
| **Standard 16K** (`C1, η=0`) | 0.000% | 0.000% | 88.359% | 91.650% | **94.170%** | 79.043% | N/A | +0.020 pp | 0.0564 | **`GATE2_CONFIRMED_STOP`** *(qualified, P1-06)* |
| **Contention 4K** (`C1B, η=1`) | 0.000% | 0.000% | 85.205% | 89.199% | **94.219%** | 77.188% | 99.805% | −0.283 pp | 0.0756 | `eligible=True, Q=True` |
| **Contention 16K** (`C1B, η=1`) | 0.000% | 0.000% | 75.186% | 85.195% | **92.549%** | 76.621% | 99.902% | −0.332 pp | 0.0822 | **`GATE2_CONFIRMED_PASS`** *(Quality Route)* |

- **Conditional copying given paired page hits (`A4`)**: Standard 4K `99.980%` (`9,803/9,805`), Standard 16K `100.000%` (`9,643/9,643`), Contention 4K `100.000%` (`9,648/9,648`), Contention 16K **`99.9684%`** (`9,477/9,480`; common-hit `99.9641%` on `5,572` common hits).
- **Nuisance write-gate mass per sequence (`Contention 4K / 16K`)**: `A4 = 0.0756 / 0.0822` vs `A3 = 0.4343 / 1.5428` (`5.7× / 18.8×` higher), `A7 = 1.9323 / 1.4898` (`25.6× / 18.1×` higher), `A2 = 2.9123 / 6.3783` (`38.5× / 77.6×` higher).

### 2.2 Paired Seed-Level Comparisons (`A4 − baseline`, Two-Sided Student-$t$ 95% CI, `df = 4`, `t = 2.776445`)

| Panel | Competitor | Full 5-Seed Δ [95% CI] (pp) | RER (%) | Wins | Quality Pass | Homogeneous 4-Seed (`s21–24`, RTX 3080 Ti) Δ [95% CI] |
|---|---|---:|---:|---:|---|---:|
| **Standard 4K** | `A2` | +3.379 [+2.196, +4.562] | 44.19% | 5/5 | FAIL | +3.235 [+1.587, +4.882] |
| | `A3` | +2.080 [+0.910, +3.250] | 32.77% | 5/5 | FAIL | +2.112 [+0.386, +3.838] |
| | `A7` | +15.410 [+3.347, +27.473] | 78.31% | 5/5 | PASS | +18.311 [+5.020, +31.601] |
| **Standard 16K** | `A2` | +5.811 [+2.416, +9.205] | 49.92% | 5/5 | PASS | +5.762 [+0.742, +10.781] |
| | `A3` | +2.520 [+1.025, +4.014] | 30.18% | 5/5 | FAIL | +2.539 [+0.330, +4.749] |
| | `A7` | +15.127 [+2.416, +27.838] | 72.18% | 5/5 | PASS | +17.871 [+2.816, +32.926] |
| **Contention 4K** | `A2` | **+9.014 [+6.726, +11.302]** | 60.92% | 5/5 | **PASS** | +8.191 [+7.997, +8.385] |
| | **`A3`** | **+5.020 [+2.958, +7.082]** | **46.47%** | **5/5** | **PASS** | **+5.273 [+2.406, +8.141]** |
| | `A7` | **+17.031 [+8.203, +25.860]** | 74.66% | 5/5 | **PASS** | +17.883 [+5.297, +30.469] |
| **Contention 16K** | `A2` | **+17.363 [+9.917, +24.810]** | 69.97% | 5/5 | **PASS** | +18.774 [+9.403, +28.145] |
| | **`A3`** | **+7.354 [+5.496, +9.211]** | **49.67%** | **5/5** | **PASS** | **+6.995 [+4.675, +9.315]** |
| | `A7` | **+15.928 [+3.871, +27.985]** | 68.13% | 5/5 | **PASS** | +17.078 [−0.127, +34.282] |

- **60/60 positive paired seed-level comparisons** across all 4 confirmation ledgers (descriptive consistency across shared seeds/panels, not 60 independent replications).
- **Paired length interaction** $I_{\text{length}} = (A4 - b)_{16K} - (A4 - b)_{4K}$ (5 seeds): Contention `A4−A2` = `+8.350 pp [-0.472, +17.171]`, `A4−A3` = `+2.334 pp [-1.444, +6.112]`, `A4−A7` = `-1.104 pp [-13.397, +11.190]`. Standard `A4−A2` = `+2.432 pp [-1.674, +6.537]`, `A4−A3` = `+0.439 pp [-1.916, +2.795]`, `A4−A7` = `-0.283 pp [-8.919, +8.352]`. All six CIs include zero; scaling superiority with length is **not** claimed.

### 2.3 Error Decomposition, Active State-Swap Local Interference & Stress Panels

1. **Revision & Control Page Error Decomposition (`10,240` pairs/arm; format: `rev_stale / rev_other / ctrl_page`)**:
   - **Contention 4K**: `A4 = 7 / 141 / 468` vs `A3 = 11 / 338 / 805`, `A2 = 21 / 400 / 1,204`, `A7 = 232 / 473 / 1,494`.
   - **Contention 16K**: `A4 = 4 / 209 / 581` vs `A3 = 8 / 561 / 1,069`, `A2 = 17 / 790 / 2,017`, `A7 = 204 / 500 / 1,561`.
   - Confirming Turn-6's diagnosis at 5-seed scale: at 16K contention, `A4` eliminates `356` revision-world page errors vs `A3` (`4` stale-page + `352` other-page errors) and `488` control-world page errors — proving the dominant mechanism is **broader address discrimination and interference robustness under residual contention**, not exclusively stale-page suppression.
2. **Active Recurrent-State Swap Local Preservation (`swap_recurrent_state`, `20,480` directional swaps/arm, `active_fraction = 1.0`)**:
   - **Contention 16K**: `A4` achieves **`0 / 20,480` local prediction flips** (`local_kl_swap = 0.003107 nats`, `D_collateral = 0.1791`) vs `A3` (`2` flips, `0.004293 nats`, `D_col = 0.2609`), `A2` (`6` flips, `0.008173 nats`, `D_col = 0.4446`), `A7` (`9` flips, `0.018094 nats`, `D_col = 0.3217`). Nominal paired `local_kl_swap` 95% CIs (`A4 − baseline`, `df=4`) are **strictly negative against all three competitors**:
     - vs `A3`: **`-0.001186 [-0.002009, -0.000363] nats`**
     - vs `A2`: **`-0.005066 [-0.007472, -0.002660] nats`**
     - vs `A7`: **`-0.014987 [-0.020973, -0.009001] nats`**
   - **Contention 4K**: `A4` has `4 / 20,480` flips (`0.00269 nats`, `D_col = 0.1334`) vs `A3` (`3` flips, `0.00370`, `D_col = 0.1934`; paired `-0.001012 [-0.002380, +0.000355]`), `A2` (`8` flips, `0.01159`; `-0.008897 [-0.017664, -0.000129]`), `A7` (`7` flips, `0.01616`; `-0.013472 [-0.018037, -0.008907]`).
   - *(P1-03 qualification: `A4` primary `swap_post_fork_kv` has `intervention_active_fraction = 0.0`, so its zero KV-swap KL/flips are architectural inactivity rather than active interference resistance.)*
3. **Stress Panels (`256` pairs/seed = `1,280` pairs/arm at BOTH 4K & 16K, Contention 16K shown)**:
   - **In-scope interference & robustness**: `lexical_distractor` `A4 = 92.11%` vs `A3 84.06% / A7 77.11% / A2 75.62%`; `modality_only_counterfactual` `93.20%` vs `87.66% / 78.67% / 76.64%`; `quoted_hypothetical_rejected` `95.00%` vs `91.80% / 83.75% / 85.16%`; `object_only` `97.34%` vs `92.58% / 91.95% / 90.31%`; `no_revision` `97.50%` vs `94.69% / 90.08% / 89.61%`; `ood_aliases` `23.12%` vs `18.67% / 0.23% / 12.66%` (`31.02%` vs `20.55%` at 4K).
   - **Compositional & multi-hop limits (unsolved across ALL arms)**: `two_hop_chain = 0.00%` (`0/1,280`), `correlated_keys = 0.00%` (`0/1,280`), `ood_templates = 0.31%`, `global_rule_compatible = 3.44%` (`0/1,280` all-payload), `global_rule_plus_local_churn = 0.94%` (`0/1,280` all-payload).

---

## 3. Separate 12-Shard 3-Seed 4,500-Step 16K Convergence Sensitivity (`seeds 11, 12, 13`, `C1B η=1`)

All `12/12` runs hit strict `T/T` plateau (`4000→4250` and `4250→4500`, max `|ΔY| = 0.8789 pp`, `0/12` Triton fallbacks, `min_local = 99.805%`, excluded from confirmation eligibility):

| Arm | 3-Seed Exact (`6,144`) | 3-Seed Acc | 3-Seed `A4 − b` [95% CI, df=2] | 3-Seed RER | `NuisTot` | `D_col` (swap) | Matched-Reader 2-Seed (`s11, s12`) `A4 − b`: `3,000 → 4,500` steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`A4`** | **5,944** | **96.745%** | — | — | **0.0626** | **0.1013** | — *(0/6,144 stale errors; 0/12,288 local flips)* |
| `A7` | 5,798 | 94.369% | +2.376 [−1.190, +5.942] | 42.20% | 1.1055 | 0.1802 | `+6.299 pp → +1.782 pp` |
| `A3` | 5,721 | 93.115% | **+3.630 [+1.445, +5.814]** | **52.72%** | 0.7331 | 0.1508 | `+9.229 pp → +3.198 pp` *(seed 12: `+12.744 → +3.662 pp`)* |
| `A2` | 5,495 | 89.437% | **+7.308 [+4.568, +10.048]** | **69.18%** | 7.3012 | 0.2794 | `+14.990 pp → +7.251 pp` |

**Honest Interpretation**:
- Even at 4,500 steps when every arm reaches strict plateau, `A4` wins `9/9` paired comparisons, climbs to **`96.745%`** (`0/6,144` stale-page errors, `100.00%` copy, `0/12,288` local flips), cuts remaining paired errors in half (`52.7%` vs `A3`, `42.2%` vs `A7`, `69.2%` vs `A2`), and preserves `11.7×–116.6×` lower nuisance write-gate mass.
- Simultaneously, baselines recover substantially with 50% more training steps (`A3` closes ~65–71% of the 3,000-step gap on matched-reader seeds `11–12`; `A7` rises from `84.85%` to `94.37%` and its 3-seed CI vs `A4` includes zero). Thus **asymptotic superiority beyond `+5 pp` is NOT claimed**; our confirmed claim is strictly **fixed-budget (3,000-step) Quality Route superiority plus ~50% relative residual error reduction at 4,500 steps**.

---

## 4. Strategic Decision Questions for Turn-7 Ruling

With Tier-1 Codex Forensic Audit (`P0 = 0`, `P1 = 7` fully disclosed) complete and `residual_contention` formally passing `GATE2_CONFIRMED_PASS` under the locked Turn-6 Decision Matrix, please provide your adversarial ruling on four concrete questions:

1. **Formal Gate-2 Sign-Off**: Do you ratify the **Conditional-Scope `GATE2_CONFIRMED_PASS`** (Quality Route only, fixed 3,000-step budget, `residual_contention C1B η=1`, with `standard_revision` `GATE2_CONFIRMED_STOP`, zero efficiency claims, and all 7 P1 disclosures intact) and formally authorize unholding downstream stages within this conditional scope?
2. **Sequencing of the Next Major Phase (Compare ≥2 Concrete Paths)**:
   - **Path A (Fast Mechanism Pack → Regime 2 Pretrained 1.5B–3B Adapter FIRST, Gate 3 Conditional)**: Run a tight (~1-day) post-confirmation diagnostic pack (`A2-DZ` deadzone control on 4K+16K `η=1`, $m_{\text{stale}}$ vs $m_{\text{other}}$ margin decomposition on saved confirmation checkpoints, and clean-context CVA control), then immediately pivot main compute to **Regime 2 (single-state `ReMapKV` adapter on a frozen 1.5B–3B pretrained LLM over NoLiMa `https://arxiv.org/abs/2502.05167` & LongMemEval `https://arxiv.org/abs/2410.10813` vs ATTUNER `https://arxiv.org/abs/2609.36722` and planned controls)**. Keep **Gate 3 (`A6` two-shell concentric)** on hold until either Regime 2 validates transfer or a learnable compositional positive control is established.
   - **Path B (Mechanism Pack + Compositional Positive Control + Gate 3 `A6` BEFORE Regime 2)**: First construct a learnable global-rule+churn positive control in Phase II (since current 2-block `global_rule_compatible` is `0–4.7%`), run Gate 3 (`A6` vs `A4` vs periodic CMS `A5` + no-salience ablation), and only afterwards move to Regime 2.
   - **Path C (Direct Regime 2 Pretrained Adapter Immediately)**: Skip additional synthetic runs for now to test the highest-risk scientific question (real pretrained LLM transfer on NoLiMa/LongMemEval) immediately, running `A2-DZ` / $m_{\text{stale}}$ only after Regime 2 shows signal.
3. **Technical Blueprint & Critical RoPE Guardrail for Regime 2 (Pretrained Single-State Adapter)**:
   - Our cluster has `2× RTX 3080 Ti (12 GB)` × 2 + `4× RTX 2080 Ti (11 GB)` (`node007`), making a frozen **1.5B–3B** base model (e.g., `Qwen2.5-1.5B-Instruct` or `Qwen2.5-3B-Instruct` or `Llama-3.2-3B-Instruct`) ideal.
   - **Critical architectural question**: Phase II validated `ReMapKV` on a **NoPE** archive, whereas pretrained 1.5B–3B LLMs use **RoPE** on cached keys and queries! How should the single-state `ReMapKV` query-side adapter ($\tilde{q}_t = q_t + \gamma_t P_Q M \hat{q}_t$) be placed relative to RoPE (e.g., pre-RoPE query correction vs. post-RoPE / unrotated semantic head / dedicated NoPE retrieval-head subset vs. ATTUNER-matched query adapter placement) so that we do NOT break pretrained rotary geometry, do NOT overwrite frozen KV caches, and remain 100% fair against ATTUNER (`https://arxiv.org/abs/2609.36722`) and matched residual/LoRA/GDN controls? What exact **Regime 2 Stage-0 kill-switch / pilot gate** should we lock before scaling?
4. **Synthetic Decode Latency Microbenchmark**: Given that Efficiency Route is NOT claimed in Phase II and `standard_revision` already failed Quality Route, is there any scientific need to re-time inference-only decode latency on saved Phase II checkpoints under exclusive GPUs, or should we omit synthetic efficiency claims entirely and reserve end-to-end wall-clock / memory-traffic / Amdahl-ceiling profiling strictly for **Regime 2**?
