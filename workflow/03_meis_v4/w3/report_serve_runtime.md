# Wave 3 Track 7 serving runtime

Implemented both serving paths, the four comparison readers, chronological KU packing, and all five CLI stages. Run `python3 -m hegelkv.v4.w3.run_t7 --help` for options. A dry run emits a plan with no benchmark rows. Real stages require their sibling modules.

## Checks

- `python3 -m pytest -q hegelkv/tests/test_w3_serve_runtime.py` passed 19 of 19 CPU tests. All 5 shared contract tests passed.
- Read-only integration with geometry/replay at `eaada8f` and routing at `2c8badf` exercised all five stages with tiny local Qwen weights. The crossed run preserved frozen routes, R0 matched legacy Quest and SnapKV rankings, and the diagnostic produced 256 scenes × 4 interventions.
- At 65,536 tokens, the tiny CPU R6-Retained sweep kept all 12 rows across two worlds. Eight completed. Native full KV and B-static each reported `unsupported_pos_limit` in both worlds.
- A separate 262,144-token CPU check used 1,048,576 bytes of int32 IDs and 2,097,152 bytes of BF16 scout vectors, plus postings. Raw and boundary-zero warm KV agreed within FP32 tolerance for 1,600 survivors. All 32 greedy tokens matched. Repeating the gather yielded 25 hits after 25 initial misses.
- The protected diff against `744ff24` was empty.

## Interpretation

The default warm boundary reuses first-layer projections before RoPE and rebuilds causally. Positive boundaries replay from segmented lower KV and residuals and may retain discarded context. Use full reconstruction for strict deletion. The serving run labels evicted R6 as a stateless control. The archive accepts authorized update state, but the CLI supplies none. The 32K R6 and KU controls reserve 128 tokens before constructing the prefix.

Cold timing starts at ingestion. Warm timing starts at the first query on that prepared archive. Tokens 8 and 32 are observed in one uninterrupted generation. Accuracy uses a separate natural-stop pass. H2D counts cover KV and residual page payloads. Workspace bytes cover gather tensors. CPU peak is process high-water RSS.

CUDA was unavailable. Pinned DMA overlap, Triton decode, production checkpoint latency and public benchmark quality remain unverified.
