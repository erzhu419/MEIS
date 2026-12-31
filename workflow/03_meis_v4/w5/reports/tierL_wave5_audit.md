VERDICT: BLOCK_P0

## P0 — BRIGHT lexical gate changes the production route

**Location:** `hegelkv/v4/w5/postings.py:108–111`, `run_t9c_bright.py:92–103,223–227,236–252`.

The gate discards ordinary angle-bracketed terms that A3 BM25 retains. Consequently, the cyclic-shift test operates on a different lexical distribution.

**Confirmed reproduction** using the pinned BRIGHT Robotics corpus, all 61,961 documents, matching Qwen tokenizer and seed 611.

| Query 13 | Production | Corrected in-memory control |
|---|---:|---:|
| c1 | 4 | 4 |
| p-value | 2/32 | 4/32 |
| Route | Strong | Weak |
| E2 | Skipped | Activated |

Query 88 also selected the wrong lexical peak, page 70979 instead of 16410. Across BRIGHT, 49/749 queries exhibit token-set discrepancies. The number of route flips remains unmeasured.

**Fix:** Derive gate contributions and lexical ranking from one A3 token-weight map. Exclude only genuine wrappers and special tokens. Assert per-page contribution sums equal lexical scores.

## Non-blocking P1

- `run_t9a_sparse.py:98–99` — KU confirmation defaults to seed 601 instead of 611.
- `run_t9a_sparse.py:409,440` — S2 changes W4 zero-score physical selection order.
- `aggregate_wave5.py:210–223,438` — Partial latency panels can receive PASS.
- `run_t9b_serving.py:102–103,609–622` — Unchecked permutation rows report zero changes.

## Verification

- Protected mainline vs `744ff24` — **0 diff**.
- Protected W3/W4 vs `4bf76e5` — **0 diff**.
- **139 selected tests passed.** All 14 BRIGHT dataset hashes matched.
- No additional blocking leakage, reader contamination, serving, intervention or statistical defects established.

Full GPU timing and scored confirmation campaigns were not executed. **No files modified.**
