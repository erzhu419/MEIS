Implemented both Wave 5 B3 CLIs and their regression tests in the three whitelisted files.

- BRIGHT retrieval supports all five arms, streaming domain indexes, detached scoring, and paired bootstrap gates.
- The reducer evaluates Tracks 9A–9C and generates Markdown and JSON scoreboards with missing tracks marked `PENDING`.

**Verification:** `pytest tests/v4/w5/test_w5_t9c_agg.py -q` — **15 passed** in 10.21 seconds.

Validation used synthetic fixtures and the tiny CPU model. No full BRIGHT or GPU evaluation was performed. No commits or pushes.
