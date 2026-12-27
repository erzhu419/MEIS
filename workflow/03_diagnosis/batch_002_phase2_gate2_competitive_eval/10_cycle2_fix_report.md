## Batch 002 Cycle-2 — PASS

Both remaining findings, **P0-02 and P1-02**, meet the requested closure criteria. All six previously passing findings remain green.

### Verification summary

| Check | Result |
|---|---|
| Full pytest suite | **171 passed, 0 skipped**, 1 CUDA initialization warning |
| Rule-owner count shortcut | **0/768 paired (0%)**, previously 95.31% |
| Randomized short-control lookup | **22/256 exact (8.59%), 0/128 paired** |
| CUDA oracle copying | 100% |
| CUDA gradient parity, 4K/16K | PASS |
| CUDA standard-revision smoke | PASS — 52.50s |
| CUDA residual-contention smoke | PASS — 47.08s |

### P0-02 — Modality-blind shortcuts

Rule-owner clause positions and bodies now match across worlds. Invalid matching-subject counts are sampled independently on both sides of the fork, with balanced destination frequencies.

Results across 8,192 pairs per condition, covering both lengths and regimes.

| Solver | Primary revision | Primary paired | Modality-only revision | Modality-only paired |
|---|---:|---:|---:|---:|
| First | 0% | 0% | 0% | 0% |
| Middle | 8.01% | 0.78% | 8.11% | 0% |
| Lower middle | 7.56% | 0.56% | 8.29% | 0% |
| Second-to-last | 3.92% | 0.59% | 3.83% | 0% |
| Last | 4.48% | 0.83% | 4.22% | 0% |

Every individual test cell passed the requested thresholds.

### P1-02 — Randomized CUDA learning control

Fresh composite IDs, four randomized alias bindings, and a fresh destination are sampled per episode.

| Arm | Paired routing | Paired exact 32-bit | Runtime |
|---|---:|---:|---:|
| A2 | 100% | **99.22%** | 19.37s |
| A3 | 75.78% | **75.00%** | 30.81s |
| A4 | 97.66% | **97.66%** | 30.84s |
| A7 | 95.31% | **93.75%** | 58.69s |

All four exceeded 70% on 128 independent validation pairs.

The positive control uses 540 training steps with auxiliary write-validity and alias-matching supervision. Simpler supervision was insufficient for three arms. Validation uses raw tokens and hard single-page routing without an oracle. The competitive training protocol remains unchanged. Total runtime including shared copying warmup was 176.72s.

### Integrity

- `phase2_models.py` — unchanged SHA-256.
- Batch 001 — **9/9 hashes matched** `25597d1`.
- Frozen MEIS v1 — **741/741 hashes matched** `aeec2c0`.
- CUDA gradient spread — 26.92× at 4K and 20.96× at 16K, below the 100× limit.
- All edits remained within the whitelist.

**Updated ledgers:** [Short learning check](remapkv/runs/phase2_gate2/short_learning_check_512_A2-A3-A4-A7.json) · [Standard smoke](remapkv/runs/phase2_gate2/smoke_standard_revision_route_only_4096.json) · [Contention smoke](remapkv/runs/phase2_gate2/smoke_residual_contention_route_only_4096.json)

**Gate 2 remains HOLD pending re-audit.** No live pilot or formal confirmation was launched.