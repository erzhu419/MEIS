## Cycle 1 remediation — PASS

All requested P0, P1 and P2 fixes are implemented. **Genuine untrained FAIL → trained PASS verified on CUDA across all three seeds.**

### CUDA Gate 1 results

RTX 4060 Laptop GPU, 4,096 tokens, 128 pages, 2,048 held-out pairs per seed. Both checkpoints used identical episodes.

| Seed | Step-0 target | Trained target | Paired correct | Interchange | Gate 1 |
|---|---:|---:|---:|---:|---|
| 0 | 0.88% | 100% | 100% | 100% | FAIL → PASS |
| 1 | 1.07% | 100% | 99.95% | 99.95% | FAIL → PASS |
| 2 | 0.59% | 100% | 100% | 100% | FAIL → PASS |
| **Mean** | **0.85%** | **100%** | **99.98%** | **99.98%** | **3/3 PASS** |

### Fixes completed

- **P0-01/02** — Independent random projections, neutral gain, rotated embedding spaces, noisy 16-dimensional surface cues and a randomly initialized admission MLP. Analytic initialization is a separate control.
- **P0-03/P1-04** — Per-element bitwise no-ops, consistent Frobenius projection and separate state-growth and feedback-gradient telemetry.
- **P1-01** — Dense fallback at both numerical decision boundaries, with exact output and gradient regressions.
- **P1-03** — Distinct aligned probes and actual within-world elementary-write SVD.
- **P1-02/05 and P2-02** — Oracle-depth labeling, separate confirmation flags and deployed routing-margin telemetry.

Training used 200 AdamW steps, including a 64-step short-stream warm-up.

### Verification

- **70/70 pytest tests passed.**
- CUDA smoke and full three-seed experiments completed.
- OOD target accuracy reached **100%** on every seed.
- Both global-rule controls measured rank 1. Compatible joint success reached 100%, while incompatible joint success remained 0% with 50% target accuracy.
- Saved JSON metrics, aggregates and acceptance predicates independently verified.

```json
{
  "gate1_initial_3seed_passed": true,
  "gate1_confirmed": false
}
```

Five-seed confirmation remains pending. Correlated-key stress and Mode W offset sensitivity remain limitations.

**Artifacts:** [Full CUDA report](remapkv/runs/phase1_gate1/gate1_S_full.json) · [Smoke report](remapkv/runs/phase1_gate1/smoke_S_full.json)

Only the seven whitelisted files changed. All pre-existing untracked files outside `remapkv/` retained identical checksums. No frozen v1 files or HOLD components were modified.