**Both `P0-02` and `P1-01` are remediated.** All 77 tests passed, and all three trained seeds passed every Gate 1 criterion on the RTX 4060.

### Final CUDA results

| Metric | Step 0 | Trained |
|---|---:|---:|
| Target accuracy | 0.8301% | 100% |
| Paired correctness | 0% | 99.9837% |
| Interchange success | 0% | 99.9837% |
| Admission accuracy | 60.1175% | 100% |
| OOD target accuracy | — | 100% |
| Gate 1 passes | 0/3 | 3/3 |

### Remediation verification

- **P0-02** — Implemented deterministic, densely rotated XOR features with antipodal templates and unseen OOD nuisance vectors. Exhaustive threshold search across all 6,144 pairs achieved at most **65.63% balanced accuracy**. The fitted linear classifier stayed below 50% balanced accuracy. The fitted stump failed Gate 1 on all three seeds.
- **P1-01** — Removed `_mode_s_spans` completely. Chronological Cholesky caching and CUDA graph replay preserve per-token execution. The episode 178 adversarial regression verifies bitwise-equal preceding gates, states and routed pages.

### Runtime and scope

| Verification | Reported runtime |
|---|---:|
| Pytest — 77 passed | 20.90 s |
| CUDA smoke | 15.39 s |
| Full three-seed 4K CUDA run | 281.17 s |

The training batch increased from 16 to 32 after independent validation. Primary target, paired and interchange metrics matched the previous report. Unrelated-control accuracy decreased by one probe out of 36,864, while unrelated-revision accuracy improved.

`gate1_initial_3seed_passed = true`  
`gate1_confirmed = false`

All acceptance predicates and JSON aggregates reconciled. **Zero changes outside `remapkv/`** were verified, including unchanged checksums for pre-existing untracked workflow and review files.

[Full CUDA report](remapkv/runs/phase1_gate1/gate1_S_full.json) · [Smoke report](remapkv/runs/phase1_gate1/smoke_S_full.json)