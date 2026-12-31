# Track 2A four-cell reconstruction

Cell C rebuilt the same tokens as D and kept the same physical position bounds as A in all 48 tiny CPU predictions. This verifies the intervention in [Turn 9, §1A, Upgrade A1](../04_web_turn9_reply.md). A pretrained-model experiment is still needed to measure accuracy recovery.

## Matched comparison

| Cell | Policy | Prefix KV | Coordinates |
| --- | --- | --- | --- |
| A | `baseline_physical_pos` | Original | Physical |
| B | `recomp_contiguous_all` | Original with shifted keys | Compact |
| C | `recomp_reprefill_physical_pos` | Rebuilt | Physical |
| D | `recomp_reprefill_selected` | Rebuilt | Compact |

When all four policies are requested, the CLI freezes one route per example and question. Oracle and saved pages are already fixed. For dynamic methods, the original prefix and question determine the voted page set before generation. All four cells replay that set across heads, layers and decode steps. Live and control questions are routed separately. The shared selection time appears as `shared_route_ms` and is included once in each reconstruction's `reprefill_route_ms`.

C and D gather the surviving sink, chronological remote pages and local tail together with their physical indices. The frozen engine accepts those indices directly as `position_ids` for C. Both readers use `local_window=len(tokens)` and `full_kv`. C starts the question at the original `next_position` even when the final page is excluded. With an excluded sink, A measures the earliest attended position and B packs only surviving tokens.

## Reconstruction check

The three-layer CPU fixture retained positions 0–3, 12–15, 28–31 and 60–70 from 71 tokens. C and D received identical 23-token inputs. The original prefix digest stayed unchanged. Maximum absolute differences on selected remote tokens were measured with zero-based layer indices.

| Layer | Tensor | C vs A | C vs D |
| --- | --- | ---: | ---: |
| 0 | Keys | 0 | 0.510372 |
| 0 | Values | 0 | 0 |
| 2 | Keys | 0.075299 | 0.532404 |
| 2 | Values | 0.070571 | 0.001144 |

First-layer keys confirm the physical RoPE coordinates. The later value differences confirm that the selected context changed the representations.

## CPU verification

- `python3 -m pytest -q hegelkv/tests/test_v4_track2.py -k "not dtype1 and not locality_and_oom"` passed 50 tests, skipped 16 and deselected 9.
- The full file passed 52 tests and skipped 23. All skips required CUDA.

```bash
python3 -m hegelkv.v4.run_track2 --part recompress --suite r6_evicted \
  --eval-lens 1024 --eval-pairs 1 --methods oracle_page snapkv quest_hiertree \
  --top-k 1 --max-new-tokens 3 --model-path tiny --device cpu \
  --policies baseline_physical_pos recomp_contiguous_all \
    recomp_reprefill_physical_pos recomp_reprefill_selected \
  --output-json /tmp/track2-fourcell.json
```

The saved JSON passed strict finite-number validation across 12 cohorts, two worlds and both questions. All four cells used identical pages within each comparison. Both position metrics were equal because the first retained position was zero. With a 28-token question and three generated tokens, the final position processed was the question start plus 29. The last generated token was never fed back.

| Method | Remote pages per question | Mean length C and D | Max absolute and relative A and C | Max absolute and relative B and D |
| --- | ---: | ---: | ---: | ---: |
| `oracle_page` | 1 | 640 | 1053 | 669 |
| `snapkv` | 2 | 704 | 1053 | 733 |
| `quest_hiertree` | 2 | 704 | 1053 | 733 |
