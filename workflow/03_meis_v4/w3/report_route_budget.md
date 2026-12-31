# Wave 3 Track 7C router

**CPU verification passed.** `python3 -m pytest -q hegelkv/tests/test_w3_route_budget.py` passed all 24 tests. The protected paths had zero diff against `744ff24`.

## Integration

- **R0** — `route_question_gpu` reuses the frozen Quest or SnapKV selector without the vocabulary projection. Each active layer and query head votes once per eligible page. Equal counts favor earlier physical pages. Only the compact final manifest moves to the host. Tiny CPU Qwen GQA routes matched the legacy selector.
- **R1** — `SemanticPageScout.scan` combines a flat semantic scan with distinct query unigram overlap. Its `shortlist` contains up to 64 physical pages, including charged neighbors. Use `scan.route(k)` for raw top-K. At 262,144 tokens, `ScoutIndex.index_bytes` is exactly 2,097,152 bytes for BF16 vectors. The combined route also charges 8 bytes per distinct token-page posting.
- **R2** — Pass the shortlist, subqueries, page vectors, weights, proposal scores and combined byte count to `nested_coverage_routes`. The three budgets share one greedy ranking. `budget_features` uses public routing statistics. Supply measured times to `AdaptiveBudgetController` and separate development reader outcomes to `calibrate_lambda`. Defaults use page counts as a cost proxy. The unit fixture achieved mean K of 15.8 and verified the within-length shuffle.

## Synthetic retrieval check

Seed 401 used 64 pages per scene, frozen random 64-D embeddings, 2,048 training scenes, 384 reserved development scenes and 256 validation scenes. Over 200 adapter updates, mean InfoNCE loss fell from 1.350 in the first 20 steps to 0.266 in the last 20.

| Validation target hits | Scout | Unigram | Random |
|---|---:|---:|---:|
| Top 1 | 174 | 128 | 4 |
| Top 8 | 256 | 256 | 36 |
| Top 16 | 256 | 256 | 51 |

CUDA was unavailable. The 10× speedup, 20 ms latency, public answer parity and adaptive budget promotion gates remain unverified. The calibration test used constructed outcomes. Reader outcomes and latency measurements are still needed for deployment.
