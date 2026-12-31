Implemented Worker A3 in all three whitelisted files.

**Verification — 37 tests passed.**

- Exact W4 state and serialization parity across both grammars and three payload permutations.
- Shared archives resolved **128/128** scored questions correctly.
- Abstention panel produced **0/128 unauthorized resolves**.
- M3–M5 preserved physical coordinates, prefix lengths, and protected pages.

| Warm ingest | W4 | W5 | Speedup |
|---|---:|---:|---:|
| 16K | 38.26 ms | 1.92 ms | **20.0×** |
| 64K | 149.97 ms | 6.66 ms | **22.5×** |

Timings used a CPU mock tokenizer. W4’s tiny tokenizer also passed integration checks across all five load cells. Production Qwen performance remains unverified.

No commits or pushes. HEAD remains `4bf76e5`.
