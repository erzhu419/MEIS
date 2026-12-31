Implemented all seven requested fixes. The tracked diff is limited to the eight whitelisted files.

| Issue | Fix |
|---|---|
| P0-01 | `both_world_exact` now uses pair-level denominators. Other metrics retain world-level denominators. Incomplete pairs return `None`. |
| P0-02 | B1 and its shared K=16 filler exclude digit-4 token IDs before scoring. B0 and reader prompts remain unchanged. |
| P1-02 | NoLiMa bootstrap collapses 10 experiment IDs into five families while preserving item-level pairing. |
| P1-04 | B2 matches B3’s record-page count, fills remaining slots deterministically, and records `matched_record_count`. |
| P1-05 | Native Full KV promotion is limited to lengths ≤32768. Long-context contrasts have a separate reporting section. |
| P1-06 | Oldest-first KU packing reserves 128 tokens only at 32768. The parity test uses identical `seq_len` inputs. |
| P1-08 | T6 reports include unique UUIDs and use exclusive JSON creation, preventing overwrites. |

**Verification**

- `python3 -m pytest -q tests/v4/w4/ hegelkv/tests/test_w3_*.py` — **365 passed in 57.88s**
- `git diff --check` — **passed**

Additional Qwen2 tokenizer verification reproduced the corrected B1 score of `0.18229882` with token ID `19` excluded. B2 and B3 matched at 14 record pages for W3 retained and 2 for held-out wording at K=16, in both worlds. All three payload permutations passed.