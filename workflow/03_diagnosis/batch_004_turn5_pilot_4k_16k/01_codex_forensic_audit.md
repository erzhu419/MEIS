# Tier-1 Forensic Audit — ReMapKV v2.1.1

## 1. Verdict

**FAIL — P0: 0 | P1: 2**

**Ledger integrity passes.** All 90 runs reconcile exactly with their original shards. All headline accuracy results and paired confidence intervals are reproducible. No evidence of fabricated results, evaluation leakage, oracle routing or reward hacking was found.

Two P1 findings prevent unconditional certification of the requested numerical-exactness and confirmation-placement guarantees. Neither finding invalidates the observed primary pilot accuracies.

## 2. Code Diff & Frozen Asset Verification

### Audited revisions

| Revision | Full commit SHA |
|---|---|
| Base | `0bf6a1f110ade6da17f709e498ee018515da48cb` |
| Graph bypass | `28375333611c663395ba935d4210b15449d2de43` |
| Placement and 4K archive | `6f41c6e063127223048bbde31985eecaa6f9659a` |
| C=1 Triton fusion | `9530a5112dbc43c50de5851138049acc299ba5c6` |
| HEAD | `055ad3cf3c543d80626abd1010dfaa94244d666e` |

Branch `meis-v2-concentric-kv` verified. Exactly five Python files changed, with 71 insertions and nine deletions.

### Code findings

| Check | Result | Evidence |
|---|---|---|
| C=1 graph bypass | PASS | `phase2_experiment.py:686–718,793–803` preserves forward computation, evaluation seeds, sweep grid, hooks and metric aggregation. Graph capture was already disabled above 4K. |
| C=1 mathematical recurrence | PASS | `triton_scans.py:173–225,677` uses `P=16`, masked padding, read-before-write, zero strict-lower WY coefficients and the correct rank-one updates. All relevant `tl.dot` calls disable TF32. |
| Bitwise FP32 equivalence | **P1** | Different floating-point operation ordering prevents an unconditional bit-exact guarantee. |
| Training, swap and family guards | PASS with qualification | `phase2_models.py:275–283,354–363` and `triton_scans.py:38–53` exclude ordinary gradient-enabled training, history, short sequences, GDN and slots from C=1 fusion. |
| Decode fairness | PASS | `phase2_experiment.py:825–838` times only single-token decode after prefill. `phase2_models.py:943–948` constructs length-one inputs, which remain eager. |
| Manifest uniqueness | PASS | Reconstructed all 90 campaign jobs with unique checkpoint, result, local-result and signature destinations. |
| Confirmation placement | **P1** | Default placement pins seeds correctly. Explicit pooled confirmation bypasses pinning. |

For \(C=1\), the fused update reduces algebraically to

\[
r=Mq,\qquad
M'=\Pi_{16}\!\left[M+\alpha(v-Mk)k^\top\right],
\qquad G'=G+\alpha kk^\top.
\]

This agrees with the eager recurrence in `core.py:355–369`.

### Frozen assets

- **Zero tracked diff** across `phase1_mvp/` through `phase5_evaluation/`, all four `paper*` directories and `reference/`. Their Git tree hashes are identical at both endpoints.
- `boxing-gym/` is an ignored, independent Git repository. Its HEAD is `b43e38cb03d09c13efa9cf4d9bae740d51157bfd`. Two modified files and an untracked results directory predate the audit interval. No files outside its `.git` directory have modification times newer than the base commit. Historical byte-level equality cannot be established from the parent repository.
- **Benchmark SHA-256 matches exactly** at base, HEAD and working tree.

```text
c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98
```

## 3. 90-Run Ledger Integrity Verification

### Independent verification coverage

Python verification established the following.

| Check | Result |
|---|---:|
| Complete merged ledgers matching HEAD | 10/10 |
| Unique original shards matching merged run objects | 90/90 |
| Zero recorded Triton fallbacks | 90/90 |
| Positive correct-family launches on serial arms | 78/78 |
| Matching protocol, reader, hardware and Torch metadata | 90/90 |
| Ordered training records and exact reconstructed FP32 loss sums | 270,000/270,000 |
| Independently decoded primary outcomes | 184,320/184,320 |
| Recomputed plateau records | 90/90 |
| Verified nuisance-mass sums where applicable | 84/84 |
| Stress metric panels checked | 1,260 |
| Offset/lag sweep cells checked | 27,504 |

All required hyperparameters match exactly, including `steps=3000`, `batch_size=4`, `eval_pairs=2048`, `lr=0.003`, `reader_lr_scale=0.15`, `lambda_e=2.0`, `path_c`, zero soft routing and disabled read normalization.

The original shards independently corroborate the merged hardware and software metadata. All ten saved `gate2` objects also reproduce exactly through the current implementation.

### Primary accuracy and paired confidence intervals

I reconstructed accuracy directly from digits `1` and `3` in `paired_outcomes`. The interval calculation uses the three paired training-seed differences, sample standard deviation and \(t_{0.975,2}=4.30265273\).

Accuracy means are percentages. Differences and confidence intervals are percentage points. **R** denotes matching reader hashes, **H** denotes matching GPU model and Torch version within seed.

| Ledger | Runs | Complete | fb=0 | R | H | A2 | A3 | A4 | A7 | A4−A2 [95% CI] | A4−A3 [95% CI] | A4−A7 [95% CI] |
|---|---:|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---|---|---|
| 4K standard | 18 | ✓ | ✓ | ✓ | ✓ | 92.46 | 94.08 | **96.09** | 81.27 | +3.63 [1.60, 5.66] | +2.02 [1.21, 2.83] | +14.83 [−11.37, 41.03] |
| 4K η1 | 18 | ✓ | ✓ | ✓ | ✓ | 85.19 | 90.04 | **94.38** | 85.35 | +9.20 [4.08, 14.31] | +4.35 [3.50, 5.19] | +9.03 [−5.87, 23.94] |
| B1 | 6 | ✓ | ✓ | ✓ | ✓ | — | 94.03 | **96.19** | — | — | +2.16 [0.97, 3.36] | — |
| B2 | 6 | ✓ | ✓ | ✓ | ✓ | — | 94.42 | **96.27** | — | — | +1.86 [−0.77, 4.48] | — |
| B3 | 6 | ✓ | ✓ | ✓ | ✓ | — | 90.36 | **95.82** | — | — | +5.45 [3.36, 7.54] | — |
| B4 | 6 | ✓ | ✓ | ✓ | ✓ | — | 89.45 | **95.33** | — | — | +5.88 [2.26, 9.49] | — |
| ISO | 3 | ✓ | ✓ | ✓ | ✓ | — | 83.19 | — | — | — | — | — |
| CVA | 3 | ✓ | ✓ | ✓ | ✓ | — | 23.06 | — | — | — | — | — |
| 16K standard | 12 | ✓ | ✓ | ✓ | ✓ | 88.48 | 92.40 | **94.87** | 84.34 | +6.40 [2.75, 10.04] | +2.47 [1.14, 3.80] | +10.53 [−4.04, 25.10] |
| 16K η1 | 12 | ✓ | ✓ | ✓ | ✓ | 78.01 | 83.11 | **91.98** | 84.85 | +13.96 [−0.09, 28.02] | +8.87 [0.0023, 17.74] | +7.13 [−0.12, 14.38] |
| **Total** | **90** | **✓** | **✓** | **✓** | **✓** | | | | | | | |

A0 and A1 achieved exactly 0% paired accuracy in both 4K pilots. ISO and CVA contain only A3, so their within-seed matching checks are necessarily single-arm checks. Their standalone accuracy CIs are [78.33%, 88.05%] and [2.07%, 44.06%], respectively.

### Pairing and initialization

- All training, primary, development and stress seeds match their prescribed values and align across arms.
- All **24 A3/A4 pairs** share identical full `initial_state_sha256` values and pretrained reader hashes. This is expected because they instantiate the same parameterized modules and differ in memory injection location (`phase2_models.py:792–808,848,883`).
- No unexpected within-ledger initialization collisions were found.
- Both available raw reader checkpoints and all 12 available 4K seed 13 model checkpoints passed additional verification. Reconstructing initial models reproduced their recorded hashes. CPU replay of their first eight primary pairs reproduced **96/96 outcome digits**.

### Contention validity

| Ledger | `contention_valid` | Minimum serial local accuracy |
|---|:---:|---:|
| 4K η1 | True | **99.8046875%** |
| 16K η1 | True | **99.853515625%** |

Both minima include control and revision worlds. Both exceed the 90% floor. All serial comparisons satisfy local noninferiority and matched-budget checks.

ISO/CVA correctly retain `HOLD`, `contention_valid=False` and null gate minima because their serial competitor sets are incomplete. Their observed A3 local minima are 100% and 99.9512%, respectively.

### Collateral, nuisance, intervention and plateau metrics

The following independently aggregated means use **A4 / A3** order. ISO and CVA report A3 alone. KL values are in nats. Plateau columns count runs passing the ordinary and strict criteria.

| Ledger | Primary `D_collateral` | State-swap `D_collateral` | `nuisance_total` | `local_kl_swap` | Plateau | Strict |
|---|---|---|---|---|---:|---:|
| 4K standard | .09191 / .14651 | .09169 / .14372 | .03980 / .05560 | — | 18/18 | 14/18 |
| 4K η1 | .12386 / .18756 | .12478 / .18674 | .07004 / .74028 | .002941 / .003729 | 17/18 | 14/18 |
| B1 | .08744 / .14372 | .08958 / .13984 | .03285 / .05398 | .717086 / .688302 | 6/6 | 3/6 |
| B2 | .08597 / .14098 | .08775 / .13885 | .03922 / .05108 | .727665 / .687969 | 6/6 | 5/6 |
| B3 | .09188 / .16951 | .09123 / .16858 | .07074 / .08727 | .595801 / .500218 | 6/6 | 6/6 |
| B4 | .10675 / .18779 | .10496 / .18488 | .07692 / .06954 | .578573 / .477908 | 6/6 | 6/6 |
| ISO | .23092 | .23247 | 1.75078 | .003817 | 2/3 | 1/3 |
| CVA | .35824 | .35728 | .30590 | .002055 | 2/3 | 1/3 |
| 16K standard | .15069 / .19754 | .15139 / .20148 | .07046 / .08653 | — | 12/12 | 9/12 |
| 16K η1 | .17339 / .24856 | .17464 / .25900 | .07991 / .96528 | .002952 / .005913 | 10/12 | 6/12 |
| **Total** | | | | | **85/90** | **65/90** |

The roadmap's reported collateral reductions generally correspond to the **state-swap KL**. The primary control-to-revision KL is a separate measurement (`phase2_experiment.py:576,615`).

The merged ledgers retain aggregate KL values without the underlying logits. Their arithmetic and source-shard agreement are verified. Independent reconstruction from raw logits for every run remains unavailable.

### Stress-suite verification

Selected independently recomputed paired accuracy means follow, again in A4/A3 order.

| Ledger | Lexical distractor | Modality-only | C=1 sweep |
|---|---|---|---|
| 4K standard | 97.01 / 92.97 | 96.61 / 93.10 | 96.88 / 98.44 |
| 4K η1 | 95.05 / 88.41 | 96.61 / 91.41 | 95.31 / 92.71 |
| B1 | 95.31 / 93.75 | 98.96 / 96.35 | 96.88 / 94.79 |
| B2 | 95.83 / 92.71 | 97.92 / 95.83 | 96.88 / 96.88 |
| B3 | 95.83 / 92.19 | 97.40 / 91.15 | 96.88 / 93.23 |
| B4 | 95.83 / 88.54 | 95.83 / 95.83 | 96.35 / 93.23 |
| ISO | 87.50 | 82.29 | 91.67 |
| CVA | 23.96 | 23.44 | 24.48 |
| 16K standard | 93.23 / 93.75 | 96.88 / 94.79 | 95.83 / 93.23 |
| 16K η1 | 91.67 / 80.21 | 93.75 / 83.33 | 96.88 / 90.10 |

## 4. Findings and Mandatory Turn-6 Disclosures

### P0 — None

No observed manipulation of primary scores, unmatched training budgets, hidden oracle access, soft-routing substitution, missing runs or falsified fallback counters.

The benchmark masks payload bytes before contextualization (`phase2_models.py:692–703`). Normal routing selects a visible page using model scores (`:546–560`). Training labels enter the loss computation after prediction (`phase2_experiment.py:161–179,371–382`).

### P1-01 — Bit-exact C=1 equivalence cannot be certified

`triton_scans.py:124–137,184` explicitly constructs the inverse through \(T^\top T\). The eager CUDA reference performs two triangular solves (`core.py:142–145`). These have equivalent real-arithmetic results and different FP32 rounding behavior.

Independent Triton CPU-interpreter testing produced the following maximum absolute errors.

| Test | Maximum error | Within regression tolerance |
|---|---:|:---:|
| Random initialized head, L=16 | 2.98×10⁻⁸ | ✓ |
| Random initialized head, L=64 | 1.19×10⁻⁷ | ✓ |
| Trained 4K η1 A3, seed 13, active-write window | 3.81×10⁻⁶ | ✓ |
| Trained 4K η1 A4, seed 13, active-write window | 7.63×10⁻⁶ | ✓ |

These are interpreter results. CUDA was unavailable locally for independent GPU replay.

The new regression (`test_triton_and_sharding.py:327–350`) uses tolerances and tests A4 only. Its comment mentions history, but the test never invokes `swap=True`.

Additionally, the low-level dispatch defines training as gradient mode **and** a gradient-requiring input. A detached direct call under enabled gradient mode can therefore fuse. A module in `.train()` under `no_grad()` can also fuse. Ordinary model backpropagation remains protected.

**Required disposition:** Describe the implementation as mathematically equivalent FP32 computation with tolerance-based parity. Reserve bit-exact claims until demonstrated.

### P1-02 — Explicit pooled confirmation defeats seed pinning

`build_pilot_manifest.py:183–190` accepts `--confirm --placement pool`.

Independent in-memory generation across both confirmation lengths produced:

| Placement | Jobs | Pinned | Pooled |
|---|---:|---:|---:|
| `auto` | 120 | 120 | 0 |
| `per-seed` | 120 | 120 | 0 |
| `pool` | 120 | 0 | 120 |

Merge validation checks GPU model and Torch version (`phase2_experiment.py:2131–2134`). It cannot establish physical GPU identity or exclusivity. Current placement tests omit confirmation (`test_triton_and_sharding.py:1170–1223`).

**Required disposition:** Reject pooled confirmation or force per-seed placement, add confirmation regression coverage and explicitly select `--batch-size 4` because the confirmation default remains one.

### P2 — Reporting and interpretation caveats

1. **Gate 2 remains unconfirmed.** The 4K η1 A4−A3 difference is exactly **+4.345703125 pp**, below the +5 pp threshold. At 16K η1, the A2 and A7 confidence intervals include zero. All four pilot ledgers correctly report `PILOT_3SEED_PRELIMINARY`.

2. **Report all five ordinary plateau failures.** The implicated runs are 4K η1 A7 seed 12, ISO seed 12, CVA seed 13, and 16K η1 A2/A3 seed 12. Both 16K runs gained **+2.1484375 pp** during steps 2500–2750 and **+0.29296875 pp** during steps 2750–3000. A4 passes strict plateau on all three 16K η1 seeds.

3. **Exclude pilot latency from efficiency claims.** On the same reported RTX 3080 Ti model, 16K η1 A4 ranged from 2.420 to 9.799 ms/token. A7 seed 12 reached 14.717 ms/token. The roadmap attributes this variation to co-tenancy. The JSON contains no occupancy telemetry or GPU UUIDs independently establishing its cause.

4. **Disclose cross-ledger reader drift.** Seed 13 changes reader hashes between the 4K pilots and corresponding 16K campaigns, including C1B `4a9ae354…` → `d9d195bd…`. GPU model and Torch version also change. Within-ledger comparisons remain matched. Cross-length and pilot-versus-ablation comparisons are less controlled. Pilot primary seed identifiers are reused across lengths.

5. **Correct the Mode-S claim.** The 16K η1 C=1 sweep gives 186/192 versus 173/192, an exact **+6.770833 pp**, rounding to +6.77 pp. Every ledger has `eval_mode_s=False`. These results come from the offset/lag sweep, with eight pairs per cell. No separate Mode-S double-flip evaluation was recorded.

6. **Avoid overstating mechanistic causality.** The B1–B4 pattern supports a calibration-dependent advantage. The paired B4−B2 difference in A4−A3 advantage is +4.02 pp [−1.86, +9.90]. The B4−B3 local-LR contrast is +0.42 pp [−2.33, +3.18]. These data cannot establish exclusive causation or LR equivalence. Revise the stronger wording in `workflow/ROADMAP.md:47`.

7. **Disclose stress failures alongside positive slices.** At 16K η1, A4 achieved 0% on two-hop chains and correlated keys, 0.52% on OOD templates and global-rule-plus-local-churn, and 1.56% on compatible global rules. Stress sampling also falls from 256 pairs per seed in the 4K pilots to 64 in the remaining campaigns.

8. **Preserve numerical precision.** The 16K η1 A4−A3 lower CI is **+0.002291 pp**, barely positive. The 2.04× figure in the roadmap describes growth in the mean advantage. The CI width grows approximately 10.44×.

---

**Final disposition:** Accept the 90-run archive as internally consistent preliminary evidence. Carry both P1 findings and the reporting caveats into `05_plan_fidelity_and_integrity_audit.md` before five-seed confirmation.

This audit was read-only. No repository files, ledgers or checkpoints were modified.