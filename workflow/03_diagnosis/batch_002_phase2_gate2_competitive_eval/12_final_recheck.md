# FAIL — Batch 002 Cycle-2 Final Audit

**P0 = 1 · P1 = 1**

**`authorize_live_multi_seed_pilot: false`**

Branch `meis-v2-concentric-kv` · HEAD `25597d1` · Repository files modified: **0**

Cycle-2 eliminates both previously demonstrated attacks. However, independent adversarial testing uncovered new shortcuts under both findings. The six previously closed findings remain closed. The competitive training loop passed inspection.

## 1. P0-02 — Benchmark shortcut re-attack

**Verdict: OPEN**

I independently executed raw-token attacks using the seed-0 validation and stress schedules, covering both regimes and both sequence lengths. Predictions were scored against the actual archive payloads. The attacks received no gold labels, fork metadata, paired counterpart, or modality information.

### Conventional attacks

Each column aggregates 8,192 pairs across four length/regime combinations.

| Solver | Primary revision | Primary paired | Modality-only revision | Modality-only paired |
|---|---:|---:|---:|---:|
| First matching | 0 | 0 | 0 | 0 |
| Middle | 656 | 64 | 664 | 0 |
| Lower middle | 619 | 46 | 679 | 0 |
| Penultimate | 321 | 48 | 314 | 0 |
| Last matching | 367 | 68 | 346 | 0 |
| Random matching | 410 | 41 | 412 | 30 |
| Most frequent destination, first tie | 137 | 0 | 115 | 0 |
| Most frequent destination, smallest-ID tie | 156 | 0 | 208 | 0 |
| Most recent destination | 148 | 0 | 151 | 0 |
| Lowest matching archive page | 444 | 73 | 421 | 0 |
| Highest matching archive page | 446 | 55 | 456 | 0 |
| **New timing attack** | **5,430** | **731** | **5,381** | **0** |

The conventional primary and modality-only solvers satisfy the requested thresholds in every individual cell.

### Rule-owner count attack

| Global-rule slice | Pairs | Identical owner positions and bodies | Blind count paired |
|---|---:|---:|---:|
| Compatible | 256 | 256/256 | 0/256 |
| Incompatible permutation | 256 | 256/256 | 0/256 |
| Local churn | 256 | 256/256 | 0/256 |
| **Total** | **768** | **768/768** | **0/768** |

Every pair contained three queried-owner clauses in both worlds. Only two `MOD_B` tokens differed. Total valid-clause counts matched across worlds.

**The previous 95.31% count attack is eliminated.**

### New attack — Recovering the fork from clause spacing

The generator independently scatters clauses on either side of the fork. This creates a detectable change in clause density and matching-subject density.

For each candidate clause start \(t\) after the first matching clause, let \(k,j\) denote all clauses before and after it, and \(b,a\) denote matching-subject clauses before and after it. Minimize

\[
\binom{t-L/2-7k}{k}
\binom{L-128-t-8-7j}{j}
\binom{k}{b}
\binom{j}{a}.
\]

Copy the winning clause's destination if its subject matches the query. Otherwise copy the first matching destination.

| Regime | Length | Primary revision | Primary paired | Modality-only revision |
|---|---:|---:|---:|---:|
| Standard | 4K | 1,339/2,048 | 178/2,048 | 1,313/2,048 |
| Contention | 4K | 1,343/2,048 | 176/2,048 | 1,315/2,048 |
| Standard | 16K | 1,375/2,048 | 190/2,048 | 1,380/2,048 |
| Contention | 16K | 1,373/2,048 | 187/2,048 | 1,373/2,048 |
| **Total** | | **66.28%** | **8.92%** | **65.69%** |
| Required maximum | | 15% | 5% | 15% |

Modality-only paired accuracy remained 0/8,192.

The same fixed attack independently reproduced **5,338/8,192 revision and 695/8,192 paired** on seed 1. Even removing the subject-density factors yielded 3,166/8,192 revision and 543/8,192 paired on seed 0.

Additional stress results using the timing attack:

| Slice | Pairs | Revision | Paired |
|---|---:|---:|---:|
| `object_only` | 2,048 | 1,351 | 1,351 |
| `lexical_distractor` | 2,048 | 1,416 | 530 |
| `global_rule_compatible` | 256 | 13 | 0 |
| `global_rule_incompatible_perm` | 256 | 4 | 0 |
| `global_rule_plus_local_churn` | 256 | 16 | 0 |

**Root cause:** `remapkv/phase2_benchmark.py:303–309,352–375,395–397`. The split, fork timestamp, and independent placement of the two clause populations expose the intervention statistically.

The existing solver coverage at `remapkv/tests/test_phase2.py:85–149` misses this attack.

## 2. P1-02 — Short learning control and isolation

**Verdict: OPEN**

I replayed the saved validation schedule with 128 unstratified pairs, seed `20_000_000 + start`, batch size eight.

### Independent heuristic attacks

| Solver | Control /128 | Revision /128 | Paired /128 |
|---|---:|---:|---:|
| Original alias + final XOR lookup | 11 | 11 | 0 |
| Lookup fitted on actual 540-step schedule | 6 | 10 | 0 |
| Global destination frequency | 28 | 12 | 0 |
| First matching | 78 | 19 | 0 |
| Middle matching | 49 | 44 | 0 |
| Last matching | 0 | 128 | 0 |
| Last valid clause, ignoring alias | 29 | 128 | 29 |
| Final XOR + first other matching destination | 93 | 128 | **93** |
| Final XOR + most frequent other matching destination | 100 | 128 | **100** |
| Final XOR + one-to-one assignment matching | 114 | 128 | **114** |
| **Destination elimination** | **128** | **128** | **128** |

The original lookup reproduces the reported **22/256 exact, 0/128 paired**. Its specific defect is closed.

### New shortcut — Perfect recovery by elimination

The generator creates four distinct initial destinations and exactly one rejected twin for each of the five destinations.

A raw-token solver can therefore:

1. Copy the final destination when its XOR is valid.
2. Otherwise collect the destinations of rejected earlier clauses.
3. Remove the final destination and the three valid destinations assigned to unrelated aliases.
4. Copy the sole remaining destination.

This solver never needs the destination of the queried alias's valid initial assignment.

| Independent verification | Paired exact |
|---|---:|
| Actual validation schedule | **128/128** |
| Fresh seed range beginning at 30,000,000 | **2,048/2,048** |
| Valid initial target destination erased | **128/128** |
| Same erasure on fresh episodes | **2,048/2,048** |

An even stricter variant that ignores every earlier clause belonging to the queried alias achieved **104/128 (81.25%)** and **1,532/2,048 (74.80%)**.

These results establish an exploitable generator structure. They do not establish that the trained models actually used it.

**Root cause:** `remapkv/phase2_benchmark.py:532–547`. The guaranteed false-twin coverage and distinct destinations permit deterministic set subtraction. The regression test at `remapkv/tests/test_phase2.py:760–787` covers only the old lookup.

### CUDA learning ledger

The saved `short_learning_check_512_A2-A3-A4-A7.json` is internally consistent, finite, complete, and marked passed.

| Arm | Paired routing | Paired exact 32-bit | Numerical threshold |
|---|---:|---:|---|
| A2 | 128/128 | 127/128 (99.22%) | PASS |
| A3 | 97/128 | 96/128 (75.00%) | PASS |
| A4 | 125/128 | 125/128 (97.66%) | PASS |
| A7 | 122/128 | 120/128 (93.75%) | PASS |

All four arms contain the expected 12 training checkpoints through step 540. Oracle copying reached 100%. The saved total runtime is 176.72 seconds.

### Protocol isolation

| Check | Result |
|---|---|
| Held-out unstratified validation | PASS |
| Raw-token inference with hard shared \(K=1\) | PASS |
| Zero validation oracle or supervision | PASS |
| `short_binding` rejected by `--pilot` | PASS — exit code 2 |
| `short_binding` rejected by `--confirm` | PASS — exit code 2 |
| Competitive `loss_terms` rejects `short_binding` | PASS |

I instrumented all 64 short-validation forward calls across the four arms. Every call used inference mode, raw tokens, hard routing, and no oracle.

Evidence in `remapkv/phase2_experiment.py:563–613,633–683,725–756` and `remapkv/phase2_models.py:421–445`.

## 3. Competitive `train()` protocol and integrity

**No competitive training implementation blocker found.**

| Audit item | Independent result |
|---|---|
| Model inputs | Tokens and query positions only |
| Routing loss | Differentiable cross-entropy on deployed routing logits |
| Payload loss | Four-byte cross-entropy against corresponding gold payloads |
| Event supervision | Enabled only under `route_plus_event`, correctly aligned |
| Optimizer | Backward, finite gradient clipping, AdamW update and cosine scheduler present |
| Training probes | **16/16 passed** across four serial arms, two regimes and two supervision policies |
| Training-label reconstruction | 26,400/26,400 page and payload labels correct |
| Event-label reconstruction | 1,103,700/1,103,700 correct |
| Contention labels | 6,000/6,000 correct |
| Full pytest suite | **171 passed, 0 failed, 0 skipped**, one CUDA initialization warning |
| Batch 001 | Requested diff empty, **9/9** committed file hashes matched |
| Frozen MEIS v1 | **741/741** file hashes matched `aeec2c0` |
| Audit modifications | **0** |

The hard page-selection operation intentionally blocks payload gradients through `argmax`. Direct routing cross-entropy trains the selector. All monitored routing and recurrent parameters received nonzero gradients and updates.

Evidence in `remapkv/phase2_experiment.py:32–87` and `remapkv/phase2_models.py:421–445,562–619`.

Whether cold-start competitive training learns adequate routing and copying within 1,000 steps remains an empirical question. The two-step smoke runs' zero paired accuracy does not independently constitute a blocker.

### CUDA smoke ledgers

| Ledger | Runs | Finite floats | Runtime | Gate status |
|---|---:|---:|---:|---|
| Standard revision | 6/6 | 2,263 | 52.50 s | HOLD |
| Residual contention | 6/6 | 2,455 | 47.08 s | HOLD |

Both contain all expected arms, two training steps per arm, 16 evaluation pairs, and primary plus 14 stress entries. Recomputing `gate2()` reproduced both saved verdicts exactly.

Neither competitive smoke ledger contains a literal `complete` field. Both are structurally complete under the incremental writer at `remapkv/phase2_experiment.py:834–869`. No blocker assigned.

### Previously closed findings

| Finding | Verdict | Evidence |
|---|---|---|
| P0-01 | PASS | Exact zero address and routing-logit changes across all six arms at both lengths |
| P0-03 | PASS | Historical-only KV mask, active near-fork controls and distinct asymmetric effects |
| P1-01 | PASS | Gradient spread 26.92× at 4K and 20.96× at 16K, below 100× |
| P1-03 | PASS | `L-1` prefill retained 128/128 and 512/512 archive pages across six arms |
| P1-04 | PASS | Paired primary metric, preliminary pilot status, five-seed confirmation safeguards |
| P1-05 | PASS | All 15 named slices, complete offset/lag grid implementation and Mode S replay retained |

The saved CUDA learning and smoke ledgers were inspected and validated. Their full training runs were not repeated during this read-only audit.

## 4. Open blockers and required remediation

| Finding | Required correction |
|---|---|
| **P0-02** | Sample clause timestamps and matching-subject placements jointly, independently of the hidden fork selection. Add the timing attack as a regression test against the existing 15% revision and 5% paired limits. |
| **P1-02** | Remove deterministic rejected-destination coverage and one-to-one elimination cues. Include counterfactuals that require reading earlier valid target assignments. Re-run the four-arm CUDA control after the new heuristic tests pass. |

## 5. Final disposition

```json
{
  "audit": "Batch_002_Tier_L_Cycle_2_Final",
  "baseline_commit": "25597d1",
  "verdict": "FAIL",
  "p0_count": 1,
  "p1_count": 1,
  "open_findings": ["P0-02", "P1-02"],
  "closed_findings": [
    "P0-01", "P0-03", "P1-01",
    "P1-03", "P1-04", "P1-05"
  ],
  "competitive_train_protocol": "PASS",
  "pytest_passed": 171,
  "pytest_failed": 0,
  "pytest_skipped": 0,
  "gate2_status": "HOLD",
  "authorize_live_multi_seed_pilot": false,
  "authorize_16k_confirmation": false,
  "authorize_gate3": false,
  "authorize_regime2": false,
  "files_modified": 0
}
```

**Do not launch the live pilot.** Both remaining blockers are benchmark-identification defects. The competitive training implementation itself passed this audit.