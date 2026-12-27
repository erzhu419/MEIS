# Tier-L Read-Only Audit — Stage 4B

**Verdict: PASS**  
**P0 = 0 · P1 = 0**  
**`authorize_stage4b_2000step_4k_canary: true`**

Independent verification against `26a097c` found no blocking defects.

## 1. Verification evidence

| Check | Result | Evidence |
|---|---|---|
| Diff scope | PASS | Six tracked changes, all whitelisted. New runner and workflow artifacts permitted. Five unrelated untracked files predate the baseline commit. |
| Anti-drift | PASS | Benchmark SHA-256 unchanged. Batch 001 **9/9** and frozen MEIS v1 **741/741** Git blob hashes matched `25597d1` and `aeec2c0`. |
| Cross-regime RNG | PASS | `local_head` initialized strictly last. All six arms have byte-identical non-head weights. `phase2_models.py:695–710`, `tests/test_phase2.py:413–423` |
| C1B isolation | PASS | Zero recurrent parameters. Independent copying and unmodified 512/768-token suffixes cover lags 32–64. `phase2_models.py:582–617,654–679`, `phase2_experiment.py:913–923,967–1013` |
| Held-out calibration | PASS | Independent validation seeds `173000000/173000001`, 256 copy examples and 256 fresh 4K pairs, perturbation scale `1.0`. `phase2_experiment.py:1015–1055` |
| Shared transfer | PASS | Identical whitelist SHA-256 across all five arms. Exact `0.0` routing and address deltas under payload inversion. `phase2_models.py:545–579,596–608` |
| Matched η causality | PASS | Full initial-state hashes matched across five arms. All 9,920 distinct scheduled pairs per condition matched byte-for-byte. `stage4b_canary.py:19–46,110–127,187–193` |
| η=0 gradient | PASS | Local CE disconnected. Materialized gradients exactly `0.0`, with unchanged classifier weights. `phase2_experiment.py:110–112`, `tests/test_phase2.py:887–935` |
| Post-fusion interference | PASS | Correct host-to-swap KL in nats, prediction flips and post-swap accuracy using fused logits. `phase2_models.py:772–783`, `phase2_experiment.py:283–287,388–394` |
| Schedule and splits | PASS | Fresh AdamW and 2,000-step cosine schedule. Disjoint training, dev, final and stress seeds. `phase2_experiment.py:186–205,244–275`, `stage4b_canary.py:25–46,130–147` |
| Interaction and plateau | PASS | Exact requested interaction for A2/A3/A7. Both final intervals require absolute accuracy change below 2 pp and route CE change below 0.05. `stage4b_canary.py:50–67,206–215` |
| Outcomes and persistence | PASS | Ordered boolean arrays, directional intervention outcomes and atomic incremental saves after every arm. `phase2_experiment.py:397–424`, `stage4b_canary.py:162–166,202–213` |
| Smoke ledgers | PASS | Both regenerated 4K ledgers remain `HOLD`. Standard JSON line 3748, contention JSON line 4057. |

## 2. Independently reproduced CUDA calibration

RTX 4060 Laptop GPU, seed 0, 2,400 standalone updates.

| Metric | Measured | Required |
|---|---:|---:|
| Remote exact copy | **100.00%** | ≥99.5% |
| Local control | **99.61%** | ≥90% |
| Local revision | **99.61%** | ≥90% |
| Attention mass on value token | 0.708325 | Diagnostic |
| Local CE | 0.030549 | Diagnostic |

All five transferred readers achieved 100% remote copying and shared the exact SHA-256 digest `6dd02648695c37a9c0b77626098e3cc79a03f86dbb1528506fba68c0d9c51d3c`.

Step-zero local accuracy was 84.38% for A0, 95.31% for A2/A7 and 96.09% for A3/A4. A0's lower transfer accuracy is diagnostic. The standalone calibration gate passes.

## 3. Runtime and VRAM

**PASS — no blocking crash risk identified.**

I executed shortened, in-memory 39-step CUDA checks at 4K B=4 across all five arms and both η conditions, using an untrained shared reader. These exercised graph capture, replay, five embedded dev evaluations, training restoration, teardown, interventions and decode profiling.

| Arm | Maximum observed allocation |
|---|---:|
| A0 | 531 MiB |
| A2 | 874 MiB |
| A3 | 1,000 MiB |
| A4 | 1,000 MiB |
| A7 | 3,568 MiB |

A7 completed all five full 512-pair dev evaluations with η=1. Each arm returned to approximately 24 MiB allocated after completion. No CUDA errors or accumulating allocations were observed.

Graph lifecycle evidence appears in `phase2_experiment.py:205–216,266–279,427–437,484–487`.

The full 2,000-step canary was not launched. Long-run numerical stability remains unverified.

## 4. Pytest

`/usr/bin/python3 -m pytest remapkv/tests/ -q`

| Passed | Failed | Skipped | Warnings |
|---:|---:|---:|---:|
| **249** | **0** | **0** | 1 |

Exit code `0`. Runtime 312.83 seconds. The sole warning concerned cuBLAS context initialization.

## 5. Nonblocking qualification

The prescribed final seed `110000000` repeats the 16 smoke evaluation pairs (`smoke_residual_contention_route_only_4096.json:46–47,121–126`). Stage 4B's training, dev, final and stress splits remain mutually disjoint.

**Disposition — authorize the one-seed Stage 4B 2,000-step 4K diagnostic. Formal Gate 2 remains HOLD.**

No repository files were modified during this audit.