VERDICT: PASS_P0_ZERO

# Tier-L Pass 2 · MEIS v4 Wave 2 Cycle-1 Reverification

**Scope** — DIFF-ONLY, `2a809ba` → `f2445ad`, limited to the 16 authorized files and Pass-1 findings.

**Result** — Both P0 findings closed. All four P1 findings closed. Track 2A Cell C verified. One P2 integration issue remains open.

## 1. Verification summary

| Checklist item | Status | Evidence |
|---|---|---|
| Protected paths against `744ff24` | PASS | Requested diff empty |
| Track 4 P0 · Physical-target deduplication | CLOSED | Both audit replays reproduced corrected counts |
| Track 4 P1 · Weighted sham reciprocity | CLOSED | 0/720 reverse-weight mismatches |
| Track 5 P1 · Reflector, bilinear H1, two-rule control | CLOSED | Causal isolation and numerical replays passed |
| Track 6 P0 · Native R2 persistence | CLOSED | Live BBB persistence, BAB rejection, nonzero ablation effect |
| Track 6 P1 · Coordinate shortcut | CLOSED | Rotated cues and training-fitted absolute-coordinate baseline |
| Track 6 P1 · Episode false commits | CLOSED | Correct pre-flip majority-write metric |
| Track 2A · Cell C | PASS | Identical compact tokens, physical coordinates, immutable prefix |
| P2 · Merged protected-path guards | **OPEN** | Three auxiliary comparisons fail after Cell C merge |

## 2. Track 4

### P0 · CLOSED

`track4_quotient_fiber.py:147–163,184–198,279–309` now reduces feasible non-STOP offers to the best path per request and physical target before class contraction. Stable ordering preserves the earliest path on ties. The reference top-B counters use the same deduplicated mask. STOP remains separately purchasable, and selected indices map back to the original supervision slate.

Independent CPU recounts matched all six allocation counters.

| R4 seed | Length | Pass 1 switches | Reverified switches | Peak width |
|---|---:|---:|---:|---:|
| 5 | 4,096 | 52/97 | **52/89** | 23 |
| 4 | 16,384 | 14/52 | **12/50** | 23 |

`t4_contract_off_matched` shares the contract-only geometry and builder with quotient contraction disabled. Its full route trace matched the manually disabled control.

### P1 · CLOSED

`track4_quotient_fiber.py:31–63,107–114` permutes recipient rows, donor IDs, weights and edge parameters consistently. The seed-1 R3 OOD-512 replay reduced weighted reciprocity violations from **288/720 to 0/720**. Padding, transitivity and gradient tests passed.

## 3. Track 5 P1 · CLOSED

- `t5_causal_reflector` derives its direction from admitted, same-key symbol writes strictly preceding the read. Missing predecessors and zero differences produce zero correction.
- `t5_metric_tensor_h1` implements trainable bilinear transport through one shared binding state. The optimizer test confirms updates to `W_Q`, `gamma` and `beta`.
- `multi_transposition_2rule` constructs two orthogonal swaps with four shuffled target probes and randomized episode-shared `probe_mix`.

Forward receives public inputs and archive addresses only. Poisoned supervision, payloads and bookkeeping left predictions unchanged. The generator uses event labels to construct initial assertions. Neither those labels nor gold pages enter model inference.

Seed 419, 32 updates, 128 evaluation pairs reproduced the reported results.

| Arm | 10b exact | Two-rule targets | All four exact |
|---|---:|---:|---:|
| Causal reflector | 128/128 | 384/512 | 0/128 |
| Metric H1 | 1/128 | 247/512 | 0/128 |
| Metric H4 | 128/128 | 512/512 | 128/128 |
| Metric H8 | 128/128 | 512/512 | 128/128 |

The single-rule result establishes rank-one sufficiency for that construction. The analytically initialized gains remain a limitation on claims about learned rank necessity.

Evidence in `track5_multihead_metric.py:43–60,125–157,189–224,251–293` and `run_track5.py:71–148,175–242`.

## 4. Track 6

### P0 · CLOSED

`run_track6.py:105–138` separates candidate eligibility, direct authority and durable commit supervision after public inference. Both OBSERVE prefixes receive positive eligibility targets. Incompatible pending observations reset the previous match.

The matched seed-1 CPU replay completed 100 updates at learning rate 0.002, training length 4,096 and batch size four.

| Native evaluation | 4,096 | 16,384 |
|---|---:|---:|
| OBSERVE entering pending | 80/96 | 80/96 |
| Positive persistence events | 16/14,464 | 16/39,040 |
| BBB three-way matches | 16/16 | 16/16 |
| BBB persistence commits | 15/16 | 15/16 |
| BAB three-way matches | 0/16 | 0/16 |
| BAB rejection | 16/16 | 16/16 |
| `native_persistence_ablation_logit_diff` | 0.02184105 | 0.02108192 |
| BAB shift logit difference | 0 | 0 |
| Overall accuracy | 28/320 | 28/320 |

Training produced **1,545/361,552** positive persistence events, compared with zero in Pass 1.

The ablation zeros only the persistence multiplier. The native pathway now demonstrably affects predictions. One BBB history per evaluation length remained below the majority threshold, and end-to-end accuracy remains low.

Evidence in `track6_m3_revival.py:97–109,141–178,216–268` and `run_track6.py:254–309`.

### P1 · CLOSED

Per-scene orthogonal surface rotations use distinct train/test seeds. The absolute-coordinate baseline fits thresholds exclusively on training draws.

The 100-update seed-1 synthetic replay reproduced:

| Metric | Absolute-coordinate baseline | Revived full |
|---|---:|---:|
| Condition 7 balanced accuracy | 54.6875% | 100% |
| Streams with false majority commits | 16/16 | 0/16 |

`episode_false_commit_rate` correctly computes `(alpha[:, :1000] >= 0.5).any(-1).float().mean()`, excluding the final flip.

Evidence in `track6_m3_revival.py:341–370` and `run_track6.py:182–196,222–237`.

## 5. Track 2A Cell C · PASS

`track2_recompress.py:297–323,375–405,414–448` confirms that C and D share compact token assembly. Cell C supplies original physical indices as `position_ids`, clones the caller's `state.next_position` into the rebuilt prefix, and continues generation using `full_kv`.

Independent instrumentation confirmed identical C/D token IDs, correct physical positions and unchanged caller prefix digests with 23, 20 and 16 retained tokens. Cell C started at position 71 in all three cases, including excluded final pages.

The tiny four-cell CLI replay reproduced all 48 predictions across three methods, two worlds and both questions with matched page selections.

| Method | C/D prefix length | A/C maximum position | B/D maximum position |
|---|---:|---:|---:|
| Oracle | 640 | 1053 | 669 |
| SnapKV | 704 | 1053 | 733 |
| Quest hierarchical tree | 704 | 1053 | 733 |

This verifies the intervention mechanics. Pretrained-model accuracy recovery remains unmeasured.

## 6. P2 · OPEN — Merged guard regression

The four scoped suites produced **163 passed, 3 failed** with CUDA available. The CPU-only rerun produced **140 passed, 23 CUDA skips, 3 failed**. Unused distributed RPC initialization was disabled during PyTorch import to accommodate the read-only environment.

All failures occur in auxiliary `d308264` comparisons.

| Failing guard | Location |
|---|---|
| `test_protected_paths` | `test_v4_track4.py:484` |
| `test_protected_paths_unchanged` | `test_v4_track5.py:446` |
| `test_protected_paths_against_baseline` | `test_v4_track6.py:397` |

The guards now exclude newly added Wave 2 siblings but still compare the following authorized Cell C changes against their pre-upgrade Wave 1 versions:

- `hegelkv/v4/run_track2.py`
- `hegelkv/v4/track2_recompress.py`

All three guards correctly skipped under simulated missing `.git` metadata. The full `744ff24` protected-path comparison passed.

**Recommended correction** — Retain the full frozen-path comparison. Compare these two Cell C files against `9727a15` and the remaining eight Wave 1 files against `d308264`. This split was independently verified clean for working-tree, staged and untracked comparisons.

## 7. Final disposition

| Severity | Open |
|---|---:|
| P0 | **0** |
| P1 | **0** |
| P2 | **1** |

The scientific Cycle-1 fixes satisfy the Pass-2 checklist. The merged test guards require a narrow baseline correction before the complete suite can be declared green.

No repository files were modified during reverification.