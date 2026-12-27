# ReMapKV v2.1.1 — Tier-1 Independent Forensic Audit

**Scope:** Turn-6 official 5-seed Gate-2 confirmation and 3-seed 4,500-step convergence sensitivity  
**Repository:** `/home/erzhu419/mine_code/MEIS`  
**Branch:** `meis-v2-concentric-kv`  
**Audited HEAD:** `0067d73bbdd24d712baf34a122b9aed6770c7d2e`  
**Execution mode:** Read-only, independent Python verification

---

## 1. Executive Verdict

# PASS WITH DISCLOSED CAVEATS

| Severity | Count | Disposition |
|---|---:|---|
| **P0 — Scientific invalidity** | **0** | No blocker identified |
| **P1 — Methodological caveat** | **7** | Prominent disclosure required |
| **P2 — Housekeeping** | **2** | Archive and reporting improvements |

**The official conditional-scope, two-length Quality Route PASS survives independent verification.**

| Endpoint | 4K Quality | 16K Quality | Efficiency | Recomputed final verdict |
|---|---|---|---|---|
| `residual_contention` | PASS | PASS | False | **`GATE2_CONFIRMED_PASS`** |
| `standard_revision` | FAIL | FAIL | False | **`GATE2_CONFIRMED_STOP`** |
| 4,500-step sensitivity | — | FAIL | False | `PILOT_3SEED_PRELIMINARY` |

Three material qualifications emerged during independent verification:

1. **The 4K contention pass clears the threshold by only two net correct pairs.** A4 beats A3 by 514 pairs against the required 512.
2. **The sensitivity reader-matching assertion is false for seed 13.** Its 4,500-step reader matches Turn-5 4K and differs from Turn-5 16K.
3. **The occupancy archive cannot establish an exact exclusive-versus-bulk execution split.** Only 58 distinct confirmation shards have telemetry records.

None of these findings invalidates the recorded five-seed conditional Quality Route result.

### Independently verified evidence

| Check | Confirmation | Sensitivity |
|---|---:|---:|
| Unique raw shards reconciled | 120/120 | 12/12 |
| Complete run-object equality | 120/120 | 12/12 |
| Ordered, finite training records | 360,000/360,000 | 54,000/54,000 |
| Primary outcome digits decoded | 245,760/245,760 | 24,576/24,576 |
| Dev checkpoints checked | 840/840 | 132/132 |
| Triton fallback runs | 0/120 | 0/12 |
| Competitive serial runs with positive launches | 80/80 | 12/12 |
| Recomputed merged gate reports | 4/4 exact | 2/2 exact |
| A4 paired wins | 60/60 | 9/9 |

I independently parsed the JSON, rejected duplicate keys and nonfinite values, reconstructed statistics from outcome digits, checked the training schedules and losses, regenerated primary benchmark inputs on CPU, and executed the repository's actual `gate2()` and `load_prior()` implementations.

This establishes ledger integrity and computational reproducibility of the reported decisions. Full GPU training and trained-model inference were outside this read-only audit.

---

## 2. Code Freeze & Frozen Asset Verification

### 2.1 Git integrity — PASS

| Comparison | Python changes | Frozen MEIS v1 changes |
|---|---:|---:|
| `534f19c → bb0ebba` | 0 | 0 |
| `bb0ebba → 0067d73` | 0 | 0 |
| `534f19c → 0067d73` | 0 | 0 |
| HEAD → working tree | 0 | 0 |

Independently checked the Git blobs and working-tree contents of:

- **16/16** Python files under `remapkv/`.
- **747/747** tracked files across all ten specified frozen MEIS v1 directories.
- **7/7** archived Turn-6 ledger and telemetry files.

No additional Python source files were discovered under `remapkv/`, including ignored files.

The committed changes since `534f19c` consist exclusively of six merged JSON files, one telemetry JSONL file, three diagnosis documents and the roadmap update.

### 2.2 Frozen benchmark SHA-256 — PASS

[`remapkv/phase2_benchmark.py`](remapkv/phase2_benchmark.py)

```text
c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98
```

Identical at both freeze commits, current HEAD and the working tree.

**Zero benchmark or Python source drift detected.**

The working tree contains an unstaged `workflow/ROADMAP.md` update and untracked experimental artifacts. These do not affect the frozen source verification.

---

## 3. Official 120-Shard Confirmation Reconciliation

### 3.1 Ledger-to-shard reconciliation — PASS

All four ledgers under [`turn6_confirm/`](remapkv/runs/phase2_gate2/turn6_confirm/) were compared against the specified raw shard directories.

| Merged ledger | Raw | Exact run matches | Steps | Outcomes |
|---|---:|---:|---:|---:|
| `confirm_standard_revision_4096_5seed.json` | 30 | 30 | 90,000 | 61,440 |
| `confirm_residual_contention_eta1_4096_5seed.json` | 30 | 30 | 90,000 | 61,440 |
| `confirm_standard_revision_16384_5seed.json` | 30 | 30 | 90,000 | 61,440 |
| `confirm_residual_contention_eta1_16384_5seed.json` | 30 | 30 | 90,000 | 61,440 |
| **Total** | **120** | **120** | **360,000** | **245,760** |

Verified complete equality of the canonical serialized run objects, including histories, dev panels, stress metrics, interventions, resource profiles, backend counters and decode measurements.

Also verified:

- Exactly one raw shard for each expected `(regime, length, seed, arm)` combination.
- No missing, duplicate or substituted confirmation seed.
- Exact agreement of reader warmup records.
- Exact agreement of summed shard durations and merged durations.
- Exact architecture, optimizer, conventions and precision metadata.
- All 132 individual shard-level `gate2()` reports independently reproduced.

### 3.2 Locked protocol — PASS

| Argument | Verified value |
|---|---|
| Run type | `confirmation`, `confirm=True` |
| Seeds | `[21,22,23,24,25]` |
| Arms | `[A0,A1,A2,A3,A4,A7]` |
| Sequence lengths | 4096, 16384 |
| Steps / batch | 3,000 / 4 |
| Primary / dev / stress pairs | 2,048 / 1,024 / 256 |
| Evaluation batch | 8 at 4K, 2 at 16K |
| Learning rate | 0.003 |
| Reader LR scale | 0.15 |
| Local LR scale | 1.0 standard, 0.15 contention |
| `lambda_r / lambda_e / lambda_a` | 1.0 / 2.0 / 1.0 |
| Auxiliary supervision | `path_c` |
| Soft fraction / read norm | 0.0 / False |
| Reader calibration | C1 standard, C1B contention |
| Dev checkpoints | 500, 1000, 1500, 2000, 2500, 2750, 3000 |
| Precision | FP32 |

All remaining serialized protocol arguments matched the expected configuration as well.

The training records follow the prescribed ten-slice cycle and hard-routing schedule. Maximum absolute deviation from the independently calculated cosine learning rate was below \(10^{-17}\). Reconstructing the FP32 weighted loss from its recorded components produced **zero mismatches across all 360,000 steps**.

### 3.3 Data-seed disjointness — qualified PASS

**The stronger assertion that every RNG start is disjoint between 4K and 16K is false.**

The frozen allocation in [`phase2_experiment.py:1141–1150`](remapkv/phase2_experiment.py#L1141) uses \(B=(s+1)\times100{,}000{,}000\).

| Data role | 4K | 16K | Cross-length relationship |
|---|---:|---:|---|
| Training | B | B | Shared |
| Development | B + 15M | B + 15M | Shared |
| Stress base | B + 20M | B + 20M | Shared |
| Intervention controls | B + 40M | B + 40M | Shared |
| Confirmation primary | B + 50M | B + 60M | **Disjoint** |

Expanded enumeration of actual RNG batch starts across the five seeds produced:

| Role | 4K starts | 16K starts | Intersection |
|---|---:|---:|---:|
| Training | 15,000 | 15,000 | 15,000 |
| Development | 640 | 2,560 | 640 |
| Stress, including sweeps | 3,360 | 13,440 | 3,360 |
| Intervention controls | 160 | 640 | 160 |
| Primary | 1,280 | 5,120 | **0** |

**No cross-role or cross-seed RNG collision was found.**

I additionally regenerated all 40,960 confirmation primary token pairs once per regime, length and seed using the frozen generator. All 40,960 token-pair hashes were distinct, and every revision changed both the target page and target payload.

The shared non-primary RNG starts are a frozen design property. They introduce cross-length dependence, without establishing training-to-evaluation leakage.

**Classification: P1-01.**

### 3.4 Reader, initialization and backend integrity — PASS

Within each regime, all five reader hashes match exactly across lengths and all six arms.

| Seed | Standard reader SHA-256 prefix | Contention reader SHA-256 prefix |
|---|---|---|
| 21 | `d0fc55ee7f297e64` | `9742c789c187ee87` |
| 22 | `923a8f1144ea8116` | `4e801a44f756271c` |
| 23 | `4ebd3b4363071cd1` | `c034edb46eeade3d` |
| 24 | `7b293d6683fd5aa0` | `b23ad9603e479e43` |
| 25 | `60d62f566217c7c2` | `d435156e41d7d8d8` |

All **60/60** corresponding full-model initialization hashes match across lengths. A3 and A4 also share identical initial-state hashes within each paired configuration.

The actual backend fields are `fallback_count_delta`, `fallbacks_delta`, `fallback_keys` and `launches_delta`, as defined in [`phase2_experiment.py:299–318`](remapkv/phase2_experiment.py#L299).

| Arm | 4K launches/run | 16K launches/run | Fallbacks |
|---|---:|---:|---:|
| A0 | 0 | 0 | 0 |
| A1 | 373 | 11,193 | 0 |
| A2 | 373 | 11,193 | 0 |
| A3 | 385 | 12,377 | 0 |
| A4 | 385 | 12,377 | 0 |
| A7 | 373 | 11,193 | 0 |

**602,220 recorded Triton launches**, including 486,560 on competitive serial arms. All fallback counters and failed-specialization lists were empty. A0 correctly has no recurrent scan launches.

### 3.5 Independent primary-outcome decoding — PASS

The encoding is \(d=2H+Y\), where \(H\) denotes paired page success and \(Y\) denotes paired exact payload success.

| Digit | Interpretation | Count |
|---|---|---:|
| 0 | Neither | 102,546 |
| 1 | Exact copy without paired page hit | 0 |
| 2 | Paired page hit, copy failure | 812 |
| 3 | Paired page hit and exact copy | 142,402 |
| **Total** | | **245,760** |

Every recorded marginal and conditional rate was reproduced exactly.

The following table reports **exact copies / paired page hits**. Each arm has 10,240 primary pairs per panel.

| Panel | A2 | A3 | A4 | A7 |
|---|---:|---:|---:|---:|
| Standard 4K | 9457/9457 | 9590/9590 | 9803/9805 | 8225/8299 |
| Standard 16K | 9048/9050 | 9385/9389 | 9643/9643 | 8094/8179 |
| Contention 4K | 8725/8729 | 9134/9140 | 9648/9648 | 7904/8206 |
| Contention 16K | 7699/7710 | 8724/8731 | 9477/9480 | 7846/8158 |

A0 and A1 recorded zero paired page hits and zero paired exact copies in every panel. Their conditional copy accuracy is undefined.

**Common-hit copy accuracy**, independently reconstructed by intersecting the four serial arms' page-hit masks:

| Panel | Common hits | A2 correct | A3 correct | A4 correct | A7 correct |
|---|---:|---:|---:|---:|---:|
| Standard 4K | 7,280 | 7,280 | 7,280 | 7,279 | 7,216 |
| Standard 16K | 6,742 | 6,740 | 6,740 | 6,742 | 6,665 |
| Contention 4K | 6,427 | 6,424 | 6,424 | 6,427 | 6,206 |
| Contention 16K | 5,572 | 5,566 | 5,568 | 5,570 | 5,368 |

A4 contention conditional copying is **100.0000% at 4K** and **99.9684% at 16K**. Its 16K common-hit copying is 99.9641%.

### 3.6 Independently recomputed five-seed statistics

For each eligible baseline \(b\), I calculated

\[
d_s=100(Y_{A4,s}-Y_{b,s}),\qquad
CI_{95}=\bar d\pm2.776445\frac{s_d}{\sqrt5}.
\]

Relative error reduction uses pooled paired-error rates:

\[
\mathrm{RER}=\frac{\bar Y_{A4}-\bar Y_b}{1-\bar Y_b}.
\]

The inferential unit is the training seed.

#### Primary paired exact accuracy

| Panel | A0 | A1 | A2 | A3 | **A4** | A7 |
|---|---:|---:|---:|---:|---:|---:|
| Standard 4K | 0% | 0% | 92.354% | 93.652% | **95.732%** | 80.322% |
| Standard 16K | 0% | 0% | 88.359% | 91.650% | **94.170%** | 79.043% |
| Contention 4K | 0% | 0% | 85.205% | 89.199% | **94.219%** | 77.188% |
| Contention 16K | 0% | 0% | 75.186% | 85.195% | **92.549%** | 76.621% |

#### Paired A4 advantages, pp, two-sided 95% CI, df = 4

| Panel | Baseline | Mean Δ | 95% CI | RER | Wins | Quality |
|---|---|---:|---:|---:|---:|---|
| Standard 4K | A2 | +3.379 | [2.196, 4.562] | 44.19% | 5/5 | FAIL |
| | A3 | +2.080 | [0.910, 3.250] | 32.77% | 5/5 | FAIL |
| | A7 | +15.410 | [3.347, 27.473] | 78.31% | 5/5 | PASS |
| Standard 16K | A2 | +5.811 | [2.416, 9.205] | 49.92% | 5/5 | PASS |
| | A3 | +2.520 | [1.025, 4.014] | 30.18% | 5/5 | FAIL |
| | A7 | +15.127 | [2.416, 27.838] | 72.18% | 5/5 | PASS |
| Contention 4K | A2 | +9.014 | [6.726, 11.302] | 60.92% | 5/5 | PASS |
| | **A3** | **+5.020** | **[2.958, 7.082]** | **46.47%** | **5/5** | **PASS** |
| | A7 | +17.031 | [8.203, 25.860] | 74.66% | 5/5 | PASS |
| Contention 16K | A2 | +17.363 | [9.917, 24.810] | 69.97% | 5/5 | PASS |
| | **A3** | **+7.354** | **[5.496, 9.211]** | **49.67%** | **5/5** | **PASS** |
| | A7 | +15.928 | [3.871, 27.985] | 68.13% | 5/5 | PASS |

**Total: 60/60 paired wins.** These comparisons share seeds, arms and evaluation panels. They do not constitute 60 independent statistical replications.

#### Threshold fragility

The decisive 4K contention comparison against A3 gives:

- A4 exact successes = 9,648.
- A3 exact successes = 9,134.
- Discordant outcomes = 908 A4 wins and 394 A4 losses.
- Net advantage = **514 pairs**.
- Required advantage = **512 pairs**.
- Exact mean = **5.01953125 pp**.

The frozen contract requires the mean to reach 5 pp and the lower confidence bound to exceed zero. Both conditions hold.

The leave-one-seed-out A4–A3 means, dropping seeds 21 through 25 respectively, are **4.309, 5.298, 5.225, 4.993 and 5.273 pp**.

Two of five leave-one-out estimates fall below the effect-size threshold. The confirmation supports the registered decision, with limited evidence that the population advantage itself exceeds 5 pp.

**Classification: P1-02.**

### 3.7 Independent Gate-2 execution — PASS

I executed [`gate2()`](remapkv/phase2_experiment.py#L982) on reconstructed raw-shard runs and [`load_prior()`](remapkv/phase2_experiment.py#L2001) on the matching 4K evidence.

The complete recomputed gate dictionaries matched the archived reports, including nested prior evidence.

| Field | Std 4K | Std 16K | Cont. 4K | Cont. 16K |
|---|---:|---:|---:|---:|
| `eligible_at_length` | True | True | True | True |
| `quality_route` | False | False | **True** | **True** |
| `efficiency_route` | False | False | False | False |
| Minimum serial local accuracy | N/A | N/A | 99.8047% | 99.9023% |
| A4 unrelated degradation, pp | −0.3613 | +0.0195 | −0.2832 | −0.3320 |
| Strongest competitor | A3 | A3 | A3 | A3 |
| Matched budgets | Yes | Yes | Yes | Yes |

All contention local noninferiority conditions pass. The worst mean A4 revision-local deficit is only 0.0098 pp.

I independently instantiated the CPU models and reproduced their resource profiles. Equal remote bytes and serial stages hold throughout. Maximum parameter and estimated FLOP deviations were 2.885% and 6.721%, respectively, within the frozen ±8% constraint.

Both 4K reports retain the implementation's literal `PILOT_3SEED_PRELIMINARY` status despite having five seeds. Their `eligible_at_length=True` evidence is correctly consumed by 16K confirmation.

**No broken Gate-2 arithmetic or incorrect route conjunction was identified.**

### 3.8 Revision-world error decomposition

Entries give **revision stale / revision other / control page errors**, each against 10,240 pairs per arm.

| Panel | A0 | A1 | A2 | A3 | A4 | A7 |
|---|---|---|---|---|---|---|
| Standard 4K | 79/10090/10161 | 90/10081/10150 | 11/170/652 | 7/164/503 | **5/98/346** | 329/340/1447 |
| Standard 16K | 16/10201/10224 | 16/10207/10224 | 5/301/971 | 5/274/623 | **2/152/459** | 274/458/1517 |
| Contention 4K | 87/10077/10153 | 96/10060/10144 | 21/400/1204 | 11/338/805 | **7/141/468** | 232/473/1494 |
| Contention 16K | 17/10202/10223 | 18/10205/10222 | 17/790/2017 | 8/561/1069 | **4/209/581** | 204/500/1561 |

The counts were reconstructed from the archived world-specific marginal rates, with the moved-target denominator independently verified using the generator.

A4's 16K contention improvement over A3 consists of:

- Four fewer stale-page errors.
- **352 fewer other-page revision errors.**
- **488 fewer control-world page errors.**

The principal improvement is broader routing reliability. The evidence does not support attributing the entire benefit to stale-page suppression.

### 3.9 Paired local-interference audit

The following differences are A4 minus baseline in `local_kl_swap`, measured in nats. CIs use paired seeds with df = 4.

| Length | Intervention | vs A2 | vs A3 | vs A7 |
|---|---|---|---|---|
| 4K | Recurrent state | −.008897 [−.017664, −.000129] | −.001012 [−.002380, +.000355] | −.013472 [−.018037, −.008907] |
| 16K | Recurrent state | −.005066 [−.007472, −.002660] | **−.001186 [−.002009, −.000363]** | −.014987 [−.020973, −.009001] |
| 4K | Post-fork KV | −.000321 [−.000584, −.000058] | −.000984 [−.002575, +.000606] | −.000584 [−.001984, +.000816] |
| 16K | Post-fork KV | −.000760 [−.001849, +.000330] | −.001605 [−.005113, +.001902] | −.000802 [−.002713, +.001109] |

#### Directional local prediction flips

Each cell reports the exact number of flips among 20,480 directional interventions.

| Length | Intervention | A2 | A3 | A4 | A7 |
|---|---|---:|---:|---:|---:|
| 4K | Recurrent state | 8 | 3 | **4** | 7 |
| 16K | Recurrent state | 6 | 2 | **0** | 9 |
| 4K | Post-fork KV | 3 | 5 | **0** | 2 |
| 16K | Post-fork KV | 5 | 5 | **0** | 3 |

The 16K recurrent-state claim is substantiated. A4 records **0/20,480 flips**, mean local KL of 0.003107 nats, and nominal paired 95% intervals below zero against all three competitors.

An important interpretive qualification applies to the KV results. A4's primary `swap_post_fork_kv` intervention has `intervention_active_fraction=0.0` at both lengths. Its zero KL and flips arise with no changed visible historical KV input. The recurrent-state intervention is active in every case.

This follows the intervention construction in [`phase2_models.py:897–915`](remapkv/phase2_models.py#L897). The near-fork control activates the A4 KV intervention and provides separate corroborating evidence.

**Classification: P1-03.**

### 3.10 Paired length interactions

\[
I_{\mathrm{length},s}=(A4-b)_{16K,s}-(A4-b)_{4K,s}.
\]

| Regime | Baseline | Interaction, pp | 95% CI |
|---|---|---:|---:|
| Standard | A2 | +2.432 | [−1.674, +6.537] |
| Standard | A3 | +0.439 | [−1.916, +2.795] |
| Standard | A7 | −0.283 | [−8.919, +8.352] |
| Contention | A2 | +8.350 | [−0.472, +17.171] |
| Contention | A3 | +2.334 | [−1.444, +6.112] |
| Contention | A7 | −1.104 | [−13.397, +11.190] |

**All six intervals include zero.**

The contention advantage is confirmed separately at both lengths. A statistically established increase in advantage with context length remains unsupported.

---

## 4. 12-Shard 4,500-Step 16K Sensitivity Reconciliation

### 4.1 Protocol and integrity — PASS

Verified [`sens4500_residual_contention_eta1_16384_3seed.json`](remapkv/runs/phase2_gate2/turn6_sens4500_16k/sens4500_residual_contention_eta1_16384_3seed.json) and its seed-12 snapshot against all twelve raw shards.

| Check | Result |
|---|---|
| Run type | `pilot=True`, `confirm=False` |
| Seeds | 11, 12, 13 |
| Arms | A2, A3, A4, A7 |
| Steps | 4,500 fresh cosine |
| Primary / dev / stress | 2,048 / 1,024 / 64 |
| Dev checkpoints | 500, 1000, 1500, 2000, 2500, 2750, 3000, 3500, 4000, 4250, 4500 |
| Exact raw/merged equality | 12/12 |
| Training records | 54,000/54,000 |
| Primary digits decoded | 24,576/24,576 |
| Triton launches | 165,564 |
| Triton fallback runs | 0/12 |
| Strict plateau | 12/12 |
| Common paired page hits | 4,882 |
| Minimum serial local accuracy | 99.8047% |
| Gate status | `PILOT_3SEED_PRELIMINARY` |

The seed-12 JSON contains exactly the same four runs as the full sensitivity ledger. It correctly records `complete=False` and `HOLD`.

### 4.2 Reader matching — material exception

**The requested exact three-seed reader match against the 3,000-step Turn-5 16K pilot fails.**

| Seed | Turn-5 16K reader | Turn-6 4,500-step reader | Match |
|---|---|---|---|
| 11 | `95826c7693559f8d…` | `95826c7693559f8d…` | Yes |
| 12 | `036846fe298c70f2…` | `036846fe298c70f2…` | Yes |
| 13 | `d9d195bdbabeda55…` | `4a9ae354810f8d59…` | **No** |

Exact seed-13 hashes:

```text
Turn-5 16K
d9d195bdbabeda550c302783626e1e78e0a2b11ef5ae534cc8bad13615adca4f

Turn-6 4,500-step 16K
4a9ae354810f8d597692128997f0c6f2ea2b1fe2d53186abfb99c9541cec320a
```

The latter exactly matches the [Turn-5 4K reader](remapkv/runs/phase2_gate2/turn5_pilot_4k/pilot_residual_contention_eta1_4096_3seed.json#L359). Compare the [Turn-5 16K record](remapkv/runs/phase2_gate2/turn5_pilot_16k/pilot_residual_contention_eta1_16384_3seed.json#L349) and [Turn-6 sensitivity record](remapkv/runs/phase2_gate2/turn6_sens4500_16k/sens4500_residual_contention_eta1_16384_3seed.json#L357).

Additional verification established:

- Only **8/12** reader and initialization hashes match the original 16K pilot.
- All four seed-13 arms share the same replacement reader within the sensitivity.
- Seed-13 warmup local accuracy changes from 95.7031% to 93.7500%.
- The available local reader tensors for seeds 11 and 13 reproduce their recorded SHA-256 values.
- Reconstructing the corresponding eight initial CPU models reproduces all eight sensitivity initialization hashes.
- All pilot evaluation RNG panels are reused as intended.

The specific preregistered seed-12 reader requirement is satisfied. The [Turn-6 ruling](workflow/03_diagnosis/batch_004_turn5_pilot_4k_16k/07_web_turn6_diagnosis.md#L198) also anticipates expansion to all three pilot seeds if A3 closes much of the gap.

This is a cross-budget initialization confound. Within-budget pairing remains coherent, and there is no evidence of seed-ID substitution.

**Classification: P1-04.**

### 4.3 Independently recomputed sensitivity results

Two-sided paired Student-\(t\) intervals use df = 2 and \(t_{.975}=4.302653\).

| Arm | Exact / 6,144 | Accuracy | A4 advantage, pp | 95% CI | RER |
|---|---:|---:|---:|---:|---:|
| A2 | 5,495 | 89.4368% | +7.3079 | [4.5678, 10.0481] | 69.18% |
| A3 | 5,721 | 93.1152% | +3.6296 | [1.4451, 5.8140] | 52.72% |
| **A4** | **5,944** | **96.7448%** | — | — | — |
| A7 | 5,798 | 94.3685% | +2.3763 | [−1.1897, 5.9423] | 42.20% |

A4 wins all **9/9** paired comparisons.

Its revision-world decomposition gives:

- **0/6,144** stale-page errors.
- 38 other-page errors.
- 169 control-world page errors.
- 100% conditional and common-hit copying.
- Mean nuisance write mass of 0.062638 per sequence.

A7 becomes the strongest mean competitor. Its paired interval against A4 includes zero.

### 4.4 Matched-reader sensitivity

Restricting the comparison to seeds 11–12 removes the observed reader mismatch.

| A4 advantage | 3,000-step pilot | 4,500-step sensitivity |
|---|---:|---:|
| vs A2 | +14.990 pp | +7.251 pp |
| vs A3 | +9.229 pp | +3.198 pp |
| vs A7 | +6.299 pp | +1.782 pp |

On the originally selected seed 12, the A4–A3 advantage falls from **12.7441 to 3.6621 pp**, closing approximately 71.3% of the original gap.

The shrinking advantage therefore persists among matched-reader seeds. Hardware also changes across budgets, and each budget uses a fresh cosine schedule.

**Scientific interpretation:** The sensitivity supports a substantial finite-training-budget advantage and considerable baseline recovery. Asymptotic superiority remains unresolved.

---

## 5. GPU Occupancy, Hardware Heterogeneity & Plateau Audit

### 5.1 Hardware matching

| Confirmation seed | GPU model | Runs checked | Within-seed model mixing |
|---|---|---:|---|
| 21 | RTX 3080 Ti | 24 | None |
| 22 | RTX 3080 Ti | 24 | None |
| 23 | RTX 3080 Ti | 24 | None |
| 24 | RTX 3080 Ti | 24 | None |
| 25 | RTX 2080 | 24 | None |

All 120 raw shards report PyTorch `2.5.1+cu121`. Hardware model and runtime match across arms, regimes and lengths within every confirmation seed.

Physical UUID consistency is confirmed for the monitored subset only.

The pre-confirmation [triage decision](workflow/03_diagnosis/batch_004_turn5_pilot_4k_16k/04_triage_decision.md#L16) called for homogeneous RTX 3080 Ti execution. Seed 25 therefore represents a real placement deviation.

The 4,500-step sensitivity also moves from the Turn-5 pilot's RTX 3080 Ti hardware to RTX 2080 Ti for seeds 11 and 13 and RTX 2080 for seed 12.

**Classification: P1-05.**

### 5.2 Homogeneous four-seed sensitivity

The following independently computed means exclude seed 25. Four-seed intervals use df = 3.

| Panel | Baseline | Seeds 21–24 Δ [95% CI], pp | Full Δ | Effect of adding s25 |
|---|---|---:|---:|---:|
| Standard 4K | A2 | 3.235 [1.587, 4.882] | 3.379 | +0.144 |
| | A3 | 2.112 [0.386, 3.838] | 2.080 | −0.032 |
| | A7 | 18.311 [5.020, 31.601] | 15.410 | −2.900 |
| Standard 16K | A2 | 5.762 [0.742, 10.781] | 5.811 | +0.049 |
| | A3 | 2.539 [0.330, 4.749] | 2.520 | −0.020 |
| | A7 | 17.871 [2.816, 32.926] | 15.127 | −2.744 |
| Contention 4K | A2 | 8.191 [7.997, 8.385] | 9.014 | +0.823 |
| | **A3** | **5.273 [2.406, 8.141]** | **5.020** | **−0.254** |
| | A7 | 17.883 [5.297, 30.469] | 17.031 | −0.852 |
| Contention 16K | A2 | 18.774 [9.403, 28.145] | 17.363 | −1.411 |
| | **A3** | **6.995 [4.675, 9.315]** | **7.354** | **+0.359** |
| | A7 | 17.078 [−0.127, 34.282] | 15.928 | −1.150 |

**Seed 25 reduced the decisive 4K A4–A3 advantage and increased the 16K A4–A3 advantage.**

The homogeneous subset preserves the principal mean advantages. However, its 16K A4–A7 lower confidence bound is **−0.127 pp**. Consequently, the complete intersection-test significance condition does not survive this four-seed restriction.

The four-seed analysis is descriptive and cannot satisfy five-seed confirmation eligibility independently. Hardware effects and seed effects cannot be separated from these observations.

### 5.3 GPU occupancy telemetry — incomplete evidence

I independently parsed all records in [`gpu_occupancy_telemetry.jsonl`](remapkv/runs/phase2_gate2/turn6_confirm/gpu_occupancy_telemetry.jsonl), normalized retry suffixes and joined signatures to raw shard identities.

| Coverage measure | Count |
|---|---:|
| Telemetry rows | 63 |
| Distinct confirmation shard identities | 58 |
| Retried shard identities | 5 |
| 4K identities covered | 48/60 |
| 16K identities covered | 10/60 |
| Confirmation identities without telemetry | **62/120** |
| Sensitivity identities covered | 0/12 |

Among the 58 successful-attempt records:

| Midpoint observation | Count |
|---|---:|
| Sole visible GPU compute process | 35 |
| Python alongside CarlaUE4 | 14 |
| Python alongside another Python process | 4 |
| Missing midpoint snapshot | 5 |
| **Total** | **58** |

Across all 63 attempts, `exclusive_python_ok` is true 59 times and false four times. The flag alone overlooks non-Python GPU occupants and missing snapshots.

Five retries have missing midpoint snapshots and elapsed durations shorter than their archived training runs. Their successful retry records cannot establish original training-window exclusivity.

**An exact count of exclusive versus bulk-packed shards cannot be recovered from this archive.** In particular, 62 missing records cannot automatically be classified as bulk-packed jobs.

Latency contamination is nevertheless credible. Among RTX 3080 Ti seeds alone, 16K contention A4 decode measurements range from **2.868 to 10.012 ms/token**.

#### Effect on Gate-2 validity

The Quality Route uses paired accuracy, matched logical budgets, collateral degradation and local validity. The latency conditions are isolated in the Efficiency Route in [`phase2_experiment.py:1048–1081`](remapkv/phase2_experiment.py#L1048).

I repeated the decision calculation with latency evidence removed in memory.

| Endpoint | Archived timing present | Timing evidence removed |
|---|---|---|
| Contention | `GATE2_CONFIRMED_PASS` | **`GATE2_CONFIRMED_PASS`** |
| Standard | `GATE2_CONFIRMED_STOP` | `PILOT_3SEED_PRELIMINARY` |

The standard status changes because the frozen implementation requires measured decode latency to issue a definitive STOP when neither route passes. See [`phase2_experiment.py:1128–1138`](remapkv/phase2_experiment.py#L1128).

The quality outcomes remain unchanged.

No corrupted training history, fallback, mismatched backend or direct use of elapsed time in the quality calculation was found. Co-tenancy alone does not establish numerical corruption. The available evidence cannot certify bitwise GPU reproducibility under alternative scheduling.

**Exclude all efficiency and clean-latency claims. Preserve the literal archived standard STOP with this qualification.**

**Classification: P1-06.**

### 5.4 Plateau audit

I recomputed every plateau decision directly from the development panels using the frozen criteria in [`phase2_experiment.py:406–418`](remapkv/phase2_experiment.py#L406).

- Ordinary requires \(|\Delta Y|<2\) pp and \(|\Delta CE|<0.05\).
- Strict requires \(|\Delta Y|<1\) pp and \(|\Delta CE|<0.05\).
- Both consecutive intervals must pass.

#### Confirmation

| Panel | Ordinary I | Ordinary II | Ordinary both | Strict I | Strict II | Strict both |
|---|---:|---:|---:|---:|---:|---:|
| Standard 4K | 30/30 | 30/30 | 30/30 | 27/30 | 30/30 | 27/30 |
| Standard 16K | 30/30 | 30/30 | 30/30 | 22/30 | 30/30 | 22/30 |
| Contention 4K | 29/30 | 30/30 | 29/30 | 29/30 | 30/30 | 29/30 |
| Contention 16K | 29/30 | 30/30 | 29/30 | 23/30 | 30/30 | 23/30 |
| **Total** | **118/120** | **120/120** | **118/120** | **101/120** | **120/120** | **101/120** |

Interval I is 2500→2750. Interval II is 2750→3000.

| Population | Ordinary both | Strict both |
|---|---:|---:|
| All runs | 118/120 (98.33%) | 101/120 (84.17%) |
| Competitive serial runs | 78/80 (97.50%) | 61/80 (76.25%) |
| A2/A3/A7 | 58/60 (96.67%) | 42/60 (70.00%) |
| A4 | 20/20 (100%) | 19/20 (95%) |
| A4 contention | 10/10 (100%) | 10/10 (100%) |

Two ordinary failures require explicit disclosure.

| Panel | Run | Interval I Δ | Interval II Δ |
|---|---|---:|---:|
| Contention 4K | A7 seed 25 | +2.2461 pp | −0.5859 pp |
| Contention 16K | A7 seed 21 | +4.1016 pp | −0.3906 pp |

Additional important observations:

- At 16K contention, A3 passes both strict intervals on only **1/5 seeds**.
- A4's single strict failure occurs in standard 16K seed 23, with +1.0742 pp during Interval I.
- Every confirmation run passes the final strict interval.

#### Sensitivity

| Interval | Ordinary | Strict |
|---|---:|---:|
| 4000→4250 | 12/12 | 12/12 |
| 4250→4500 | 12/12 | 12/12 |
| **Both** | **12/12** | **12/12** |

The maximum absolute sensitivity interval change is 0.8789 pp, with maximum absolute route-CE change approximately 0.01160.

The plateau results strengthen the finite-budget interpretation. Ordinary and strict plateau diagnostics are not mandatory predicates in the frozen confirmation gate.

**Classification: P1-07.**

---

## 6. Itemized Findings & Turn-7 Anti-Overclaim Checklist

### P0 — Blockers

**None identified.**

No evidence of frozen-source drift, benchmark tampering, training-to-primary leakage, raw-to-merged metric alteration, Gate-2 arithmetic corruption, Triton fallback or confirmation seed substitution was found.

### P1 — Mandatory methodological disclosures

| ID | Finding | Required treatment |
|---|---|---|
| **P1-01** | Training, dev and stress RNG starts repeat across lengths. | State that primary panels are disjoint. Preserve paired length analysis. |
| **P1-02** | Contention 4K clears the +5 pp threshold by two net pairs. | Report the exact threshold margin and leave-one-out sensitivity. |
| **P1-03** | A4 primary post-fork KV swaps are inactive. | Restrict active-intervention claims to supported comparisons and report the controls. |
| **P1-04** | Sensitivity seed 13 uses a different reader from the Turn-5 16K pilot. | Disclose the mismatch and matched-reader two-seed analysis. |
| **P1-05** | Hardware differs from the homogeneous confirmation plan and across sensitivity budgets. | Report per-seed placement and the four-seed A7 CI exception. |
| **P1-06** | Incomplete occupancy evidence and observed GPU co-tenancy compromise timing inference. | Exclude Efficiency Route claims and qualify the standard STOP. |
| **P1-07** | Two ordinary and nineteen strict confirmation plateau failures. | Frame the result as fixed-budget confirmation and disclose baseline recovery. |

### P2 — Housekeeping

| ID | Finding | Recommended action |
|---|---|---|
| **P2-01** | All 132 original raw shards are local, untracked files with mode `0600`. The current roadmap result update is unstaged. | Preserve a durable raw-shard archive and checksum manifest before external review. |
| **P2-02** | The incomplete seed-12 merge duplicates four runs in the full sensitivity merge. | Label it as an intermediate snapshot and count its runs once. |

For forensic continuity, the SHA-256 of the audit's sorted raw-shard checksum manifest is:

```text
df8fd76a5a2b3017edc58cbbdfc10dc9051d75c1be86f45657592b7e69a58b44
```

This digest covers 132 repository-relative paths in sorted order, with each manifest line formatted as `SHA256  path` followed by a newline.

### Turn-7 Web Review checklist

| Claim | Audit disposition |
|---|---|
| Official five-seed contention Quality Route passes at both lengths | **Supported** |
| Standard revision receives the archived confirmed STOP | **Supported, timing qualification required** |
| A4 wins all 60 paired seed-level comparisons | **Supported** |
| A4 retains 100% conditional copying at both contention lengths | **False — 99.9684% at 16K** |
| Homogeneous subset preserves both A4–A3 mean advantages | **Supported** |
| Homogeneous subset independently reproduces every quality condition | **False — 16K A7 CI crosses zero** |
| All cross-length data seeds are disjoint | **False** |
| All sensitivity readers match the Turn-5 16K pilot | **False** |
| Every confirmation GPU was exclusive | **Unsupported** |
| Reliable latency or efficiency superiority | **Unsupported** |
| A4's advantage significantly increases with length | **Unsupported** |
| A4 has demonstrated asymptotic superiority | **Unsupported** |
| State-swap local KL is lower against all competitors at 16K contention | **Supported, nominal paired intervals** |
| Compositional generalization is solved | **False** |

The compositional limitation is substantial. At 16K contention, A4 achieves 0/1,280 paired successes on both `two_hop_chain` and `correlated_keys`, and 0/1,280 all-payload successes on each of the three global-rule suites.

### Recommended Turn-7 claim

> Under the preregistered residual-contention condition with a jointly calibrated reader, ReMapKV achieves a five-seed, two-length Quality Route PASS at a fixed 3,000-step training budget. It improves paired exact retrieval over the strongest eligible baseline by 5.02 pp at 4K and 7.35 pp at 16K, while satisfying matched-resource, local-validity and collateral constraints. Standard revision does not meet the registered quality threshold. Longer-training pilot evidence indicates substantial baseline recovery, and efficiency and asymptotic superiority remain unestablished.

### Final release recommendation

**Proceed to Turn-7 Web Review with all seven P1 findings disclosed.**

The evidence satisfies the conditional-scope Quality Route decision under the frozen [Turn-6 decision matrix](workflow/03_diagnosis/batch_004_turn5_pilot_4k_16k/07_web_turn6_diagnosis.md#L476). Gate 3 and Regime 2 may be considered for release within that conditional scope following the planned review.

The unconditional endpoint remains unsuccessful. No efficiency claim should accompany the release.

**Final Tier-1 verdict: PASS WITH DISCLOSED CAVEATS — P0 = 0, P1 = 7, P2 = 2.**

No repository files were modified during this audit.