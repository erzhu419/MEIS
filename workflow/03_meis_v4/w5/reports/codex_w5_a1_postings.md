Implemented Wave 5 Worker A1 in all four whitelisted files, preserving exact W4 A2/A3 behavior.

**Verification**
- `pytest tests/v4/w5/test_w5_postings.py -q` — **60 passed**
- 600 randomized BM25 comparisons — maximum absolute error `2.67e-15`
- Lazy imports and W4 function identity verified.

Cluster bootstrap `n` counts clusters. Visibility checks require complete page coverage.

No changes outside the whitelist. No commit or push.
