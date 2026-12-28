**Stage B repair implemented and verified.** Only the three whitelisted files were modified.

- Added the shared causal key latch with 64-token FP64 chunks and numerically stable backward gradients.
- Enabled latch diagnostics for project tokens, vault tokens, initial pages, directives, and post-directive filler.
- Changed the default `init_bias` to `-3.0` and added 250-step sparsity warmup.
- Fixed checkpoint selection using `(val_joint4, -val_ce)`.

### Verification

| Check | Result |
|---|---:|
| CPU pytest | **102 passed** |
| CPU + CUDA pytest | **151 passed** |
| Additional CUDA-only Gate 0 suite | **24 passed** |
| FP64 maximum forward error | `7.22e-16` |
| FP64 maximum gradient error | `4.89e-15` |
| FP32 maximum error | `1.49e-8` |
| 4K and 16K causal cut mutations | **Bitwise unchanged** |
| Shared initialization across seven arms | **Identical** |
| Frozen SHA-256 hashes | **5/5 unchanged** |

Replaying the original seed-81 `a4_wy` validation scores through the repaired checkpoint selector correctly chose **step 1750** with `val_ce = 1.6458`, replacing step 250.

I also isolated latch initialization to preserve previous parameter draws. With `--no-key-latch --init-bias -4.5`, all seven arms reproduced their previous states and write gates bitwise.

The full Stage B training canary has not been rerun. Improvements in `J4` and `crossed_both` remain to be measured.