# Wave 3 geometry and causal replay

## CPU verification

`python3 -m pytest -q hegelkv/tests/test_w3_geom_replay.py` passed all 30 tests. The shared contract suite passed all 5 tests. These checks used PyTorch 2.8.0 and Transformers 5.10.1 with local random weights.

| Check | Result |
| --- | --- |
| Nine layouts vs explicit-mask eager FP32, seed 401 | 36/36 greedy predictions matched. Maximum absolute logit error was 5.96e-7 for questions and 7.15e-7 for generation. |
| Packed A | Bitwise donor gather and bitwise masked question logits on the matched SDPA fixture |
| FP32 scaled RoPE round trip | Maximum absolute error 3.58e-7 |
| Tiny Qwen2 vs frozen Wave 2 A/B/C/D, four steps each | FP32 and BF16 each matched 16/16 tokens. Maximum logit errors were 8.94e-8 and 0.001953125. Minimum top-two margins were 0.02501 and 0.02539. |
| Suffix replay | Manual references passed at 14/28, 21/28, 18/36 and 27/36. Physical replay at the final boundary recovered A exactly. |
| Dropped-token edits | Maximum KV change was 0 for full C and 0.08419 at boundary 2. The gathered residual changed by up to 0.10342. |
| Diagnostic | 256 distinct two-hop scenes, 64 per completeness/similarity cell. All default routes retain 320 of 4,096 tokens. |

## API

```python
build_survivor_indices(prefix_len, selected_pages, *, page_size=64, sink_tokens=4, local_window=512, excluded_pages=())
build_layout(name, physical_indices, token_ids, next_position, *, accepted_context_limit=32768, prefix_version="v0", gap_cap_override=None, n_online=1)
rephase_keys_fp32(k_write, write_positions, read_positions, *, inv_freq=None, cos_sin_fn=None, pre_rope_k=None, rope_theta=1000000.0)
build_packed_b_static_kv(donor_k, donor_v, layout, **rope_kwargs)
capture_donor_state(model, prefix_ids, *, capture_boundaries=(), page_size=64)
reconstruct_prefix_kv(model, layout, *, donor_state=None, layer_boundary=0, pre_rope_capture=False, **rope_kwargs)
decode_with_cache(model, kv_bundle, question_ids, *, layout, max_new_tokens=16, greedy=True)
swap_remote_tail_kv(donor_bundle, rebuilt_bundle, remote_mask, tail_mask)
reconstruct_tail_only(model, layout, *, donor_state, tail_mask)
reconstruct_with_initial_reuse(model, layout, *, donor_state)
generate_diag256_scenes(seed=401, seq_len=4096, page_size=64)
permute_internal_gaps(indices, next_position, *, seed=401)
compress_remote_to_tail_gap(indices, next_position, tail_start, *, gap_cap=0)
score_diag256_scene(model, kv_bundle, scene)
```

Pass packed IDs or the full prefix through the cut. For `Gsafe`, set the optional `n_online` to question length plus generation budget. It defaults to one token because the original signature omitted the reservation. Decode checks the actual budget. Scaled RoPE accepts absolute tables or an aligned table callback through `cos_sin_fn`. Keep the frequency basis fixed.

Bundles expose `kv` as layer pairs shaped `[1, KV heads, tokens, head dim]`, plus `byte_counts` and `timings_ms` for reconstruction. Decode returns `question_logits`, prediction `logits` and fixed-length `answer_tokens`. Swap keys are `(remote, tail)` pairs from `orig` and `C`. Masks and `tail_start` use packed offsets. Diagnostic records use single-character Qwen byte IDs. Only prefix and question IDs go to the selector.

## Limits

Use a frozen, full-attention Qwen2-style model. Local donors without a recorded model revision are scoped to the same model instance. Block `b` projects the incoming residual, so the first context-changed cache is `b+1`. Use full reconstruction from authorized tokens for strict deletion. CUDA was unavailable. CUDA timing, checkpoint accuracy and serving latency remain unverified.

The protected path diff against `744ff24` was empty. Existing v4 modules and the shared Wave 3 contracts and initializer were unchanged from the starting commit `85b03e3`.
