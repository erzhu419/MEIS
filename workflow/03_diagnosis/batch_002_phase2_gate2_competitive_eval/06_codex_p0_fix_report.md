Implemented all **3 P0 and 5 P1 remediations** within the whitelist. Mandatory verification passed.

## Verification results

| Check | Result |
|---|---|
| Full pytest suite | **158 passed**, 0 skipped, 1 CUDA initialization warning |
| Payload-swap address change, all six arms | **0.0** |
| Payload-swap routing-logit change, all six arms | **0.0** |
| CUDA oracle copying | **100%** exact, 225 steps |
| CUDA standard-revision smoke | PASS — 45.96s |
| CUDA residual-contention smoke | PASS — 46.48s |
| Cached prefill | 128/128 and 512/512 pages |
| Batch 001 integrity | Clean against `25597d1` |
| Frozen v1 integrity | **741/741 hashes matched** |

## Anti-shortcut results

Evaluated 8,192 primary pairs and 8,192 modality-only pairs across both lengths and regimes.

| Heuristic | Primary paired | Modality-only paired | Primary revision |
|---|---:|---:|---:|
| Blind first-11 last-write | 0% | 0% | 4.30% |
| Blind unrestricted last-write | 0% | 0% | 5.10% |
| Frequency, first tie | 0% | 0% | 5.15% |
| Frequency, lexicographic tie | 0% | 0% | 8.67% |

Worst individual revision-frequency result was **8.94%**, below the requested 15% ceiling.

## Gradient parity and learning

| Arm | CUDA 16K gradient, lag 4,000 | Short-control paired accuracy |
|---|---:|---:|
| A2 laNSA | 1.31887e-4 | 100% |
| A3 Residual | 2.19640e-5 | 100% |
| A4 ReMapKV | 2.20324e-5 | 98.44% |
| A7 Slots | 5.29575e-6 | 99.22% |

All four gradients exceed `1e-7`, with a **24.9×** maximum spread.

The 4K gradient regression includes both the standard 128-page layout and a reduced 40-page layout permitting a 3,000-token record-ID lag.

## Important experimental qualifications

- The short learning control uses two fixed initial bindings, balanced XOR training batches, randomized archive locations, fresh payloads, shared copying warmup, and hard single-page evaluation. All four arms exceeded 70% on 128 independent validation pairs.
- The initial unstratified control failed for A3. Its ledger was preserved alongside the successful balanced rerun.
- Both smoke runs completed all six arms and stress slices. Near-fork historical-KV swaps were active, and asymmetric probes distinguished recurrent-state and correction interventions.
- These diagnostics establish the requested invariants and positive controls. Full eight-alias learned generalization remains unverified.

All ledgers are saved in [phase2_gate2](remapkv/runs/phase2_gate2/).

**Gate 2 remains `HOLD`.** No live pilot or formal confirmation was launched. No prohibited HOLD components were implemented.