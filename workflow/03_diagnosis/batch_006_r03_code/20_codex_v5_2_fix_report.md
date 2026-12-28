Both surgical fixes are complete.

- **CUDA Graph isolation** — Stream-local weight buffers, explicit weight propagation, forward/backward replay refresh, and storage-independent graph caching.
- **Character shortcut** — Replaced `enabled`/`disabled` with `retained`/`replaced`. The shorter-clause heuristic now scores exactly 50% across all three splits.

### Verification

| Check | Result |
|---|---|
| RTX 4060 CUDA pytest | **560 passed, 0 failed** |
| Previously failing smooth-gradient test | PASS |
| Weight-replacement and replay regressions | PASS |
| `git diff --check` | PASS |
| Both frozen SHA-256 hashes | PASS |

Only the three requested files were edited this turn. The runner remains unchanged. No commits, pushes, or remote jobs were performed.