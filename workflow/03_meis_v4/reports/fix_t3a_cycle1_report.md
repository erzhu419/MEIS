Implemented all five fixes and committed them on `v4/track3a-pde-m1`.

**Commit:** `03a7d59` — `v4(track3a): fix P0 symmetric scope cue, harden Gate-3 churn, and use continuous neural evidence`

### Verification

**43 tests passed**, including all six arms’ symmetric scope access, archive projection at small radii, continuous evidence, and bitwise zero-gate invariance.

The requested 100-step CPU smoke completed successfully.

| Arm | Overall accuracy | Return-A | Stay-B | Matched filler drift |
|---|---:|---:|---:|---:|
| A4 single shell | 77.34% | 0% | 100% | 0 |
| PDE 4-shell without Aufhebung | 80.47% | 0% | 100% | 0 |
| PDE 4-shell with Aufhebung | 81.25% | 15% | 100% | 0 |

All three trained models produced finite, distinct logits on **128/128 paired probes**. Both baselines still struggled to recover A after 100 steps. The structural input asymmetry is resolved, and the task remains challenging.

### Implementation notes

- At 4K, 50 churn writes draw from 64 candidates and cover at least 37 distinct keys, exceeding the 32-dimensional state. At 16K and 32K, episodes cover 96 distinct keys.
- The commit contains exactly the three whitelisted files.
- The tracked working tree is clean. Five pre-existing untracked `workflow/` files remain untouched.