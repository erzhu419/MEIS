Implemented **Stage 0A v5.2.2** with opt-in `--writer-block-size 8`. The default remains `32`.

- Configurable writer pooling, CUDA Graph caching, and FLOP accounting.
- Correct directive-block indexing and regional telemetry.
- Block size recorded in arm reports and verification records.
- Pilot and merge safeguards prevent mixing rescue and default-size shards.

| Prefix length | BLOCK=32 | BLOCK=8 |
|---|---:|---:|
| 4K | 128 transitions | 512 transitions |
| 16K | 512 transitions | 2,048 transitions |

**Verification passed**
- CUDA Stage 0A suite — **623 passed in 61.88s**.
- Step-zero maximum absolute difference — `0.0`.
- Smooth CUDA Graph and Cholesky parity passed.
- `git diff --check` passed.
- All three frozen SHA-256 hashes unchanged.
- Only the three whitelisted files modified.

The seed-79 rescue is ready for dispatch. No experiment was launched, committed, or pushed.