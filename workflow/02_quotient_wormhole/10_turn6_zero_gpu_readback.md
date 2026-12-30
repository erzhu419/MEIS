# Turn-6 Zero-GPU Readbacks — 3B R6 Item-Level Agreement & 3B KU 32-Token Cap Check

- **Date**: 2026-12-31
- **Compute**: **0 GPU** (`Part A` pure local CPU stdlib; `Part B` CPU-only `CUDA_VISIBLE_DEVICES=""` on `jtl110gpu` using local `Qwen2.5-3B-Instruct` tokenizer and `longmemeval_s_cleaned.json`).
- **Sources**: Frozen Route-B outputs under `/home/erzhu419/mine_code/MEIS/hegelkv/runs/routeB/` (`meis-v3-hegel-kv @ 6f627e5`, untouched).
- **Scripts / Raw JSONs**: `run_turn6_partA_r6.py`, `turn6_partA_r6.json`, `run_turn6_partB_ku32.py`, `turn6_partB_ku32.json`.

---

## Part A — 3B R6 Item-Level Paired Agreement, Flip Matrix & 10,000-Bootstrap CI

Verified across all `640` rows per condition (`64 pairs × 2 worlds × 5 arms`): unique `(arm, seed, pair_id, world)` keys, identical `question_sha256` across all 5 arms on every `(pair_id, world)`, identical neutralized `prefix_sha256` across worlds 0 and 1 for `full_kv` in Evicted (`64/64`), and `forced_pages == [selected_page]` on all routed rows.

| Condition | Arm | Pairs Routed | Pairs Correct | Eq-Page Worlds | Token-ID Mismatches | Code Mismatches | vs Oracle (`+`/`-`) | vs Full KV (`+`/`-`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `r6_retained` (16K) | `full_kv` | — | 13 | — | — | — | — | — |
| `r6_retained` (16K) | `oracle_page` | 64 | 26 | 128 | — | — | — | — |
| `r6_retained` (16K) | `b1_symtree_s1` | 63 | 26 | 127 | **0** | **0** | **0 / 0** | 25 / 12 |
| `r6_retained` (16K) | `b1_symtree_s2` | 61 | 25 | 125 | **0** | **0** | **0 / 1** | 24 / 12 |
| `r6_retained` (16K) | `b1_symtree_s3` | 64 | 26 | 128 | **0** | **0** | **0 / 0** | 25 / 12 |
| `r6_evicted` (16K) | `full_kv` | — | 0 | — | — | — | — | — |
| `r6_evicted` (16K) | `oracle_page` | 64 | 24 | 128 | — | — | — | — |
| `r6_evicted` (16K) | `b1_symtree_s1` | 63 | 24 | 127 | **0** | **0** | **0 / 0** | 24 / 0 |
| `r6_evicted` (16K) | `b1_symtree_s2` | 61 | 23 | 125 | **0** | **0** | **0 / 1** | 23 / 0 |
| `r6_evicted` (16K) | `b1_symtree_s3` | 64 | 24 | 128 | **0** | **0** | **0 / 0** | 24 / 0 |

### Pair-Level 10,000-Resample Bootstrap (RNG seed `20261231`, keeping both worlds & all 3 fits together)

| Condition | Contrast | Empirical Max `|Δ|` Bound | Mean Δ (pp) | 95% Percentile CI (pp) |
|---|---|---:|---:|---:|
| `r6_retained` (16K) | `B1 - Oracle-Page` | `4 / 192 = 2.08 pp` | **-0.52 pp** | `[-1.56, 0.00]` |
| `r6_retained` (16K) | `B1 - Full KV` | — | **+19.79 pp** | `[+1.56, +36.98]` |
| `r6_evicted` (16K) | `B1 - Oracle-Page` | `4 / 192 = 2.08 pp` | **-0.52 pp** | `[-1.56, 0.00]` |
| `r6_evicted` (16K) | `B1 - Full KV` | — | **+36.98 pp** | `[+25.00, +48.44]` |

*Zero token-ID and zero code mismatches on all `380/384` equal-page worlds per condition confirm exact deterministic readout parity on matched pages for the 3B reader.*

---

## Part B — 3B KU 32-Token Truncation & Frozen-Scorer Re-Scoring

Full `token_ids` decode + frozen `score_longmemeval_item` verification reproduced **100%** of saved scores:
- `ku_8k` (`375` rows = `75 × 5`): **`repro_mismatches_hit = 0`, `repro_mismatches_f1 = 0`**.
- `ku_16k` (`390` rows = `78 × 5`): **`repro_mismatches_hit = 0`, `repro_mismatches_f1 = 0`**.

| Cohort | Arm | `n` | 64-cap Hits / F1 | `len > 32` (%) | 32-cap Hits / F1 | `ΔHits` (`+`/`-`) | `ΔF1` |
|---|---|---:|---:|---:|---:|---:|---:|
| `ku_8k` | `full_kv` | 75 | 39 / 0.3073 | 6 (8.0%) | 39 / 0.3071 | 0 (0/0) | -0.0002 |
| `ku_8k` | `S` | 75 | 40 / 0.3011 | 6 (8.0%) | 40 / 0.3020 | 0 (0/0) | +0.0009 |
| `ku_8k` | `Q` | 75 | 31 / 0.2664 | 3 (4.0%) | 31 / 0.2668 | 0 (0/0) | +0.0004 |
| `ku_8k` | `Oold` | 75 | 40 / 0.3072 | 10 (13.3%) | 40 / 0.3043 | 0 (0/0) | -0.0029 |
| `ku_8k` | `Orole_replay_k16` | 75 | 38 / 0.3135 | 7 (9.3%) | 38 / 0.3143 | 0 (0/0) | +0.0007 |
| `ku_16k` | `full_kv` | 78 | 41 / 0.3882 | 6 (7.7%) | 41 / 0.3882 | 0 (0/0) | +0.0000 |
| `ku_16k` | `S` | 78 | 40 / 0.3783 | 3 (3.8%) | 40 / 0.3783 | 0 (0/0) | +0.0000 |
| `ku_16k` | `Q` | 78 | 30 / 0.2970 | 5 (6.4%) | 30 / 0.2970 | 0 (0/0) | +0.0000 |
| `ku_16k` | `Oold` | 78 | 40 / 0.3959 | 5 (6.4%) | 40 / 0.3959 | 0 (0/0) | +0.0000 |
| `ku_16k` | `Orole_replay_k16` | 78 | 42 / 0.4095 | 3 (3.8%) | 42 / 0.4095 | 0 (0/0) | +0.0000 |

*Conclusion: The 64-vs-32 output token cap does NOT explain the 3B-vs-1.5B KU gap. At 16K, truncating all saved 3B generations to 32 tokens changes zero binary hits and zero F1 across all 5 arms (`ΔF1 = 0.0000`); at 8K, it changes zero binary hits across all 5 arms and F1 by at most `0.0029`.*
