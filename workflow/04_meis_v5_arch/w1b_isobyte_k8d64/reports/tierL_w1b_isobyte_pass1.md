## Tier-L Pass 1 — `W1B_ISOBYTE_K8D64`

**No production-path scientific P0 identified.** Two verification exceptions remain.

| Audit area | Result |
|---|---|
| Whitelist and frozen code | Six implementation/test files match. `_binding_vectors`, benchmarks, evaluator, prior trainers and tracked v1–v4 archives are unchanged. |
| Directory dimensions | Correct `[64,512]` and `[64,128]` weights. Summary allocation uses `page_key.out_features`. |
| K=8 exhaustive math | Correct FP32 midpoint shift, independent partition sums, target orientation and 6,435-split denominator. Cache is non-persistent. |
| Singleton CE | Correct scale `16.0` and weight `sqrt(2)/15`, exclusively inside `stages["bucket"]`. |
| Paired initialization | Correct reference construction, first-64-row slicing, remaining parameter copying and RNG restoration. |
| Flat top-8 | Public-address-only global selection, unchanged fine reader and single-payload authorization. Exact-zero G0 test passed. |
| Compatibility | `page_directory_dim=None` is omitted from serialization. Legacy checkpoint tests passed. |

The production generators activate exhaustive K=8 supervision on **36 of 72 synthetic worlds per update**. No train/dev leakage identified.

### Verification exceptions

- **Whitelist:** The complete worktree also contains modified `workflow/ROADMAP.md` and 28 untracked workflow files. The literal repository-wide whitelist therefore fails.
- **Gradient equivalence:** Existing scheduleurm task `t246406` reported **145 passed, 1 failed**. [The K=8 gradient assertion](tests/v5/test_w1b_isobyte_k8d64.py#L187) measured `1.17816e-5` maximum absolute error against the FP64 reference, exceeding `1e-5`. Forward margins, losses and the FP64 analytical gradient check passed. This is an unresolved numerical verification failure without demonstrated production objective corruption.

Resolve the gradient-test failure before launching the canary. No files were modified and no jobs were submitted during this audit.

VERDICT: PASS_P0_ZERO