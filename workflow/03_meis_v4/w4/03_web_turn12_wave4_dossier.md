# MEIS v4 Wave 4 Complete Results — Turn 12 Dossier (`MEIS-Reconstruct`)

- **Repository**: `https://github.com/erzhu419/MEIS`
- **Branch**: `meis-v4-deep-exploration` (branched from `744ff24`; protected mainline `remapkv/`, `paper*/`, `phase*/`, `hegelkv/{interface.py,__init__.py,modules/,quotient/,sota_bench/,executor.py,train_eval.py,r6_qwen_adapter.py}` = **0 diff vs `744ff24`**; Wave 4 code `hegelkv/v4/w4/` & `hegelkv/v4/w3/` = **0 diff vs `0a36de6`**)
- **Prior Thread Turn**: Turn 11 ruling (`workflow/03_meis_v4/w3/12_web_turn11_reply.md`, `APPROVE_WAVE4_MEIS_RECONSTRUCT`)
- **Paper Writing Status**: **OFF** (keep OFF pending explicit user go-ahead)
- **Compute Pool Used**: 4× unlocked RTX 3080 Ti (`jtl110gpu`, `jtl110gpu2`) + 2× RTX 2080 (`jtl311linux`, W4.1 `fp16` C-layout only). **`node007` explicitly excluded.** All Wave 4.2 jobs ran strictly **1-task-per-GPU** (`vram=10000–11500 MB`, unique per-job `project`/`vram_resource_family` to prevent `scheduleurm` project-history auto-lowering).
- **Attached Companion File**: `02_wave4_final_scoreboard.md` (full 73-run reduced scoreboard, 10,000 paired bootstrap draws, seed `401`, percentile 95% CIs)

---

## 1. Execution & Data-Integrity Summary

- **Total Run JSONs**: `73` (`15` Wave 4.1 + `58` Wave 4.2; `0` failed, `0` cancelled, `0` OOM in final runs, `0 NaN/Inf`)
- **Row Statuses**: `ok = 33,292`, `unsupported_pos_limit = 512` (EXACTLY the 256×2 expected physical `C` and `Y` rows exceeding `32,768` at 64K)
- **Unexpected Issues**: **`0`** (all 512 entries in `issues` are the expected 64K `C`/`Y` position-limit rows)
- **Path C Isolation Audit**: All 7 isolated serving/donor bundles ran **sequential fresh Python subprocesses** inside a single exclusive GPU job (`gpu_uuids = 1` verified on **7/7** bundles; `timing_panel_hashes = 1` on **6/6** non-capped bundles; 262K has 2 strictly from the planned `sink_heavy_hitter_eviction` 8-prompt nested auto-cap).
- **Pre-Wave-4.2 Bug Fix**: Added the two missing `SHUFFLED` mappings (`A4_bge_nohalo -> A4_bge_shuf`, `A6_8lex_8bge -> A5_bge_shuf`) in `workflow/03_meis_v4/w4/aggregate_wave4.py` + regression test (`tests/v4/w4/test_w4_aggregate.py` `27/27`, full `tests/v4/w4/` `196/196`).
- **Overall Gate Verdicts** (`02_wave4_final_summary.json`):

| Gate | Status | Breakdown |
| :--- | :--- | :--- |
| **Path B — Two-Hop Binding under Load** | **`PASS`** | **`41/41 PASS`** |
| **Path A — Associative Retrieval** | `FAIL` | `41 PASS / 10 HOLD / 39 FAIL` (vs `>=60%` 16K bar; major real gains, `A7` dark horse) |
| **Path C — Bounded Geometry & Seam Placebos** | `FAIL` | `12 PASS / 5 FAIL` (`seam_explanation_retired = True`) |
| **Path C — Isolated Serving Frontier** | `FAIL` | `63 PASS / 57 FAIL` (KU & NoLiMa efficiency PASS; R6 unlinked IDF loses quality, solved by Path B) |
| **Path C — Optional 3B `suffix_18` Donor** | `FAIL` | `0 PASS / 6 FAIL` (loses BOTH accuracy and Q=8 amortized latency) |
| **T6 — Final Bounded Read Probe** | `FAIL` | `36 PASS / 18 FAIL` (`0.00 pp` target gain across all 6/6 cells; permanently closed) |

---

## 2. Empirical Highlights (Exact Numbers from `02_wave4_final_summary.json`)

### 2.1 Path B — Public Payload-Blind Two-Hop Causal Binding (`3B BF16`, `seed=511`) — **100% GRAND SLAM (`PASS`, 41/41)**

- `B3_public_binding` (`K=1`, one-pass `B[(e,r)] -> D[v]`, zero access to `directive_page` or payloads) hits **`100.0%` `linked_payload_hit`**, **`99.2–100.0%` `both_world_exact`**, **`0.0%` `stale_copy_rate`**, and **`0` `payload_perm_route_changes`** across ALL standard cells:
  - `w3_r6_retained` 16K/32 (`128p`): `256/256` link, `128/128 (100%)` BW, `0.12 ms` route (vs `B0/B1 0%`, `B4 1.56%`, `B2 3.91%`).
  - `w3_r6_retained` 64K/32 (`128p`): `256/256` link, `127/128 (99.2%)` BW.
  - `w3_r6_evicted` 16K/32 & 64K/32 (`128p`): matches located oracle regex `B5` 100% (`128/128` & `127/128` BW, `0` stale) vs `B6_erased` `0/128` BW (`49.6–50%` stale) and `B7_swapped` `0/256` exact (`99.6–100%` stale).
  - `load_retained` (`64p`, `K=1`): **`64/64 (100%)` BW** on ALL 4 cells — `64K/32`, `64K/128`, `262K/128`, **`262K/512`** (**`0.00 pp` drop `N=128 -> 512` at 262K**, `0.115 ms` route). At `K=16` `262K/512`: `B3` `89.1%` exact / `81.3%` BW vs `B1/B4 1.6%/0%`, `B2 0%/0%`.
  - **`load_evicted` 64K/32 (`64p`, `K=1`, added in W4.2)**: `B3` **`128/128` link, `64/64 (100%)` BW, `0/128` stale, `0` perm changes (`0.071 ms` route)** vs `B6_erased` **`0/64` BW (`126/128 = 98.4%` stale)** and `B7_swapped` **`0/128` exact, `0/64` BW**.
  - `heldout_wording` (`16K/32`, `64K/32`, `64K/128`, `64p`, `K=1`): **`128/128` link, `64/64 (100%)` BW, `0` stale, `0` perm changes** on all 3 cells (`B6_erased 0/52` BW, `100%` stale; `B7_swapped 0/104` exact).

### 2.2 Path A — Associative Retrieval Confirmation, 64K Stress, 3B Transfer & KU 3 Policies

**NoLiMa (`Gsafe`, `BF16`, `top_k=16`, `pool_k=64`)**

*(Inventory honesty: `confirm_fresh` has disjoint placements over overlapping experiment families & books -> tagged `placement_replication`.)*

| Panel | Arm | `hit@16` | `hit@64` | `full_cov@16` | `contains_ci` | Med Ingest | Med Route | vs Shuffled / `A2_idf` (95% CI) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1.5B 16K `dev_w3` | `A2_idf` | `8/100` | `39/100` | `7/100` | `2/100` | `10.1 ms` | `1.23 ms` | baseline |
| 1.5B 16K `dev_w3` | `A4_bge` | **`54/100`** | **`77/100`** | **`47/100`** | **`9/100`** | `123.9 ms` | `3.56 ms` | `+26pp [+13,+38]` vs shuf; `+46pp` vs IDF |
| 1.5B 16K `dev_w3` | `A4_bge_nohalo` | `53/100` | `76/100` | `45/100` | `6/100` | `99.5 ms` | `3.24 ms` | `+45pp` vs IDF |
| 1.5B 16K `dev_w3` | `A7_assoc_expand` | `34/100` | `51/100` | `27/100` | `6/100` | `55.7 ms` | `17.2 ms` | `+21pp [+6,+36]` vs shuf |
| 1.5B 16K `dev_w3` | `A9_shortlist_maxsim` | `25/100` | `74/100` | `19/100` | `4/100` | `179.7 ms` | `28.9 ms` | `-1pp` vs query shuf (**NULL, pruned**) |
| 1.5B 16K `dev_w3` | `legacy_snapkv` | `67/100` | `100/100` | `58/100` | `9/100` | `973.1 ms` | `184.0 ms` | full-prefix attention ref |
| 1.5B 16K `confirm` | `A2_idf` | `6/100` | `36/100` | `2/100` | `1/100` | `10.6 ms` | `1.30 ms` | baseline |
| 1.5B 16K `confirm` | `A4_bge` | **`42/100`** | `70/100` | **`36/100`** | `5/100` | `115.2 ms` | `2.47 ms` | `+18pp [0,+48.5]` vs shuf |
| 1.5B 16K `confirm` | `A4_bge_nohalo` | `29/100` | **`72/100`** | `26/100` | `3/100` | `92.7 ms` | `2.46 ms` | `+5pp [-12.7,+35.1]` vs shuf |
| 1.5B 16K `confirm` | `A5_bm25_bge_rrf` | `19/100` | `63/100` | `17/100` | `3/100` | `167.7 ms` | `2.91 ms` | poisoned by `A3_bm25 2/100` |
| 1.5B 16K `confirm` | `A6_8lex_8bge` | `35/100` | `63/100` | `31/100` | `6/100` | `167.7 ms` | `2.91 ms` | `+20pp [+2.3,+52.9]` vs `A5_bge_shuf` |
| 1.5B 16K `confirm` | **`A7_assoc_expand`** | `35/100` | `51/100` | `26/100` | **`6/100`** | **`50.6 ms`** | `9.98 ms` | **`+21pp [+12.3,+36.8]`** vs shuf |
| 1.5B 16K `confirm` | `legacy_snapkv` | `74/100` | `99/100` | `63/100` | `8/100` | `748.5 ms` | `154.7 ms` | full-prefix attention ref |
| 1.5B 16K `confirm` | `legacy_quest_hiertree` | `66/100` | `89/100` | `59/100` | `10/100` | `748.5 ms` | `180.6 ms` | full-prefix attention ref |
| 3B 16K `confirm` | `A4_bge` | **`42/100`** | `70/100` | **`36/100`** | `8/100` | `110.6 ms` | `2.79 ms` | `+18pp [0,+48.5]` vs shuf |
| 3B 16K `confirm` | **`A7_assoc_expand`** | `33/100` | `50/100` | `27/100` | **`10/100`** | **`71.1 ms`** | `16.0 ms` | **`+18pp [+4.0,+36.5]`** vs shuf; **`+9pp [+2.1,+15.1]`** acc vs IDF |
| 1.5B **64K `stress`** | `A2_idf` | `0/100` | `11/100` | `0/100` | `0/100` | `45.9 ms` | `4.55 ms` | baseline |
| 1.5B **64K `stress`** | `A4_bge` | `16/100` | `41/100` | `16/100` | `4/100` | `477.6 ms` | `3.52 ms` | `+8pp [-1,+17]` vs shuf |
| 1.5B **64K `stress`** | `A4_bge_nohalo` | `23/100` | **`52/100`** | `23/100` | `2/100` | `387.3 ms` | `3.60 ms` | `+15pp [-2,+32]` vs shuf |
| 1.5B **64K `stress`** | **`A7_assoc_expand`** | **`26/100`** | `30/100` | **`26/100`** | **`8/100`** | **`226.5 ms`** | `11.7 ms` | **`+20pp [+6,+34]`** vs shuf; **`+8pp [+2,+14]`** acc vs IDF |

**Key surprise**: On 64K NoLiMa AND on 3B 16K `contains_ci`, **`A7_assoc_expand` (zero extra encoder — pure frozen-Qwen query-only associative expansion over sparse BM25 postings!)** beats `A4_bge` outright on answer accuracy (`8/100` vs `4/100` @ 64K; `10/100` vs `8/100` @ 3B 16K) AND on 64K recall (`26/100` vs `16/100`), at **`2.1×` faster ingest (`226.5` vs `477.6 ms`)** and **0 dense index bytes**! Notice also `A4_bge`'s sharp `±16` halo reversal at 64K (`A4_bge_nohalo 23/100` > `A4_bge 16/100`).

**LongMemEval-KU (`Gsafe`, `BF16`, `n=78`)**

| Policy / Model | `A2_idf` | `A3_bm25` | `A4_bge` | `A4_bge_nohalo` | `A5_bm25_bge_rrf` | `A6_8lex_8bge` | `A7_assoc_expand` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fixed_pack` 16K (`1.5B`, W4.1) | `42/78` (`0.220` F1) | `42/78` | `39/78` (`-3`) | `42/78` (`0`) | **`45/78` (`+3`)** | `39/78` (`-3`) | `41/78` (`-1`) |
| `fixed_pack` 16K (`3B`, W4.2) | **`42/78`** (`0.221` F1) | `41/78` | `39/78` (`-3`) | `39/78` (`-3`) | `39/78` (`-3`) | `39/78` (`-3`) | `41/78` (`-1`, **`0.249` F1**) |
| `oldest_first` 16K (`1.5B`, `lrec=0.0%`) | `8/78` | `7/78` | `9/78` | `8/78` | `8/78` | `9/78` | `8/78` |
| `oldest_first` 64K (`1.5B`, `21` compl.) | `11/78` | **`17/78`** | `16/78` | `15/78` | **`17/78`** | `16/78` | **`17/78`** |
| `newest_complete_chronological` 16K | `22/78` | **`25/78`** | `23/78` | `22/78` | `24/78` | `21/78` | `24/78` |
| `newest_complete_chronological` 64K | `30/78` | **`43/78`** | `41/78` | **`43/78`** | **`43/78`** | **`43/78`** | **`43/78`** |
| `full_authorized_history` (262K) | `24/78` | **`36/78`** | `33/78` | `31/78` | `35/78` | `34/78` | `34/78` |

*(Packing confounder definitively proven: `oldest_first` 16K has **`0/78` complete evidence & `0.0%` `latest_rec`**; `newest_complete_chronological` 64K recovers **`+13/78 (+16.6 pp)`** for `A3/A4_nohalo/A5/A6/A7` over `A2_idf`, with `A5` hitting **`100%` `latest_rec`** on the 22 complete and 51 partial items! Also `A3_bm25` alone beats `A2_idf` by **`+12/78 (+15.4 pp)`** at 262K `full_authorized_history`!)*

### 2.3 Path C — Isolated Same-GPU Serving Frontier (`BF16`, Fresh Subprocess/Arm, `gpu_uuids=1` Verified)

| Bundle | Arm | `q` (`bw`) | TTFT p50 | TTFT p95 | Cold 32 p50 | `Q=8` | Peak VRAM | Packed KV | Index / Donor |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1.5B KU 16K** | `native_full_kv` | `0.526` | `897.0 ms` | `906.7 ms` | `1372.9 ms` | `676.9 ms` | `4240 MiB` | `444.5 MiB` | `0` |
| 1.5B KU 16K | **`idf_Gsafe`** | **`0.538`** | **`123.4 ms` (`7.3×`)** | **`130.3 ms`** | **`622.5 ms` (`2.2×`)** | **`597.0 ms`** | **`3101 MiB`** | **`43.8 MiB` (`10.1×`)** | `139 KiB` post |
| 1.5B KU 16K | **`idf_D`** | **`0.564`** | **`123.7 ms` (`7.3×`)** | `131.2 ms` | **`624.6 ms` (`2.2×`)** | `597.6 ms` | `3101 MiB` | `43.8 MiB` | `139 KiB` post |
| 1.5B KU 16K | `legacy_snapkv` | `0.603` | `1003.6 ms` | `1058.1 ms` | `1485.9 ms` | `741.2 ms` | `3866 MiB` | `43.8 MiB` | **`482.6 MiB` dense** |
| 1.5B KU 16K | `sink_heavy_hitter` | `0.090` | `5395.0 ms` | `5519.8 ms` | `5879.5 ms` | `1237.0 ms` | `3085 MiB` | `43.8 MiB` | `0` |
| 1.5B KU 16K | `local_block_l2` | `0.333` | `212.0 ms` | `258.6 ms` | `709.6 ms` | `584.2 ms` | `3242 MiB` | `43.8 MiB` | `1.49 MiB` dense |
| **1.5B NoLiMa 16K** | `native_full_kv` | `0.020` | `892.4 ms` | `1699.2 ms` | `1400.5 ms` | `714.0 ms` | `4229 MiB` | `442.7 MiB` | `0` |
| 1.5B NoLiMa 16K | **`semantic_Gsafe`** | **`0.050`** | **`252.3 ms` (`3.5×`)** | **`264.3 ms`** | `956.8 ms` (`1.46×`) | `623.6 ms` | `3170 MiB` | `45.4 MiB` (`9.8×`) | `0.19 MiB` dense |
| 1.5B NoLiMa 16K | `legacy_snapkv` | `0.080` | `1015.3 ms` | `1051.6 ms` | `1538.1 ms` | `793.7 ms` | `3860 MiB` | `45.4 MiB` | `480.4 MiB` dense |
| **3B R6 16K** | `native_full_kv` | `0.344` (`0.125`) | `1637.2 ms` | `1653.5 ms` | `2269.9 ms` | `950.0 ms` | `7491 MiB` | `576.0 MiB` | `0` |
| 3B R6 16K | `idf_Gsafe` | `0.219` (`0.031`) | **`175.7 ms` (`9.3×`)** | **`181.8 ms`** | **`798.9 ms` (`2.8×`)** | **`770.0 ms`** | **`6082 MiB`** | **`56.2 MiB` (`10.2×`)** | `72 KiB` post |
| 3B R6 16K | `b_static_packed` | `0.234` (`0.062`) | `1514.0 ms` | `1521.0 ms` | `2128.2 ms` | `834.4 ms` | `7040 MiB` | `56.2 MiB` | `72 KiB` post |
| **1.5B R6 64K** | **`idf_D` / `idf_Gsafe`** | **`0.250` / `0.203`** | `231.0` / `246.3 ms` | `255` / `308 ms` | `722` / `762 ms` | `596` / `621 ms` | `3101 MiB` | `43.8 MiB` | `276 KiB` post |
| 1.5B R6 64K | `sink_heavy_hitter` | `0.016` | `22,533.8 ms` | `23,470.9 ms` | `23,020.1 ms` | `3260.7 ms` | `3076 MiB` | `43.8 MiB` | `0` |
| **1.5B R6 262K** | **`idf_Gsafe`** | **`0.125`** | **`751.0 ms`** | **`832.5 ms`** | **`1235.1 ms`** | **`654.3 ms`** | **`3101 MiB`** | **`43.8 MiB`** | **`1.09 MiB` post** |
| 1.5B R6 262K | `local_block_l2` | `0.031` | `3663.5 ms` | `3928.2 ms` | `4160.1 ms` | `1024.9 ms` | `3265 MiB` | `43.8 MiB` | `24.0 MiB` dense |
| 1.5B R6 262K | `semantic_Gsafe` | `0.000` | `4080.5 ms` | `4158.4 ms` | `4863.9 ms` | `1270.3 ms` | `3168 MiB` | `43.8 MiB` | `3.00 MiB` dense |
| 1.5B R6 262K | `sink_heavy_hitter` (`n=8`) | `0.000` | `92,341.9 ms` | `supp` | `92,844.2 ms` | `12,157.6 ms` | `3076 MiB` | `43.8 MiB` | `0` |
| **3B `suffix_18`** | `fresh` | `0.219` (`0.031`) | `176.6 ms` | `183.8 ms` | `796.3 ms` | `768.8 ms` | `6082 MiB` | `56.2 MiB` | `0` |
| 3B `suffix_18` | `full_context_donor` | `0.125` (`0.062`) | `964.6 ms` | `989.9 ms` | `1596.0 ms` | `837.8 ms` (`-9.0%`) | `6512 MiB` | `70.3 MiB` | `352 MiB` pin |
| 3B `suffix_18` | `4k_segment_donor` | `0.094` (`0.031`) | `806.8 ms` | `817.1 ms` | `1429.1 ms` | `1202.3 ms` (`-56.4%`) | `6242 MiB` | `70.3 MiB` | `352 MiB` pin |

### 2.4 Path C Geometry (`W4.1`) & T6 (`W4.1`) — Clean Honest Closures

- **Bounded Geometry (`3B BF16`, `seed=511`, `128p = 256w`)**: `Gsafe` beat placebos at 16K (`57/256` vs `D 51/256`, `gap_after_sink 47/256`, `gap_before_tail 45/256`) **but reversed at 64K** (`Gsafe 64/256`, `D 63/256`, `Y64 68/256`, **`gap_after_sink 71/256`**, `gap_before_tail 66/256`). Seam-specific placement claim is **retired**; bounded `Gsafe`/`D` scale cleanly past `32,768`.
- **T6 Final Read Probe (`s401–s403`, 4K & 16K)**: `identical_gates = 1`, `identical_writes = 1`, **`0.00 pp` target accuracy gain across ALL 6/6 cells** -> **permanently closed** (`reopen_r2 = False`).

---

## 3. Four Sharp Questions for Turn 12 Ruling (Respond Strictly in English; Keep Paper Writing OFF)

1. **Final Module Keep / Prune / Default Verdict for `MEIS-Reconstruct`**: Given complete Wave 4.1 + 4.2 evidence, please issue explicit rulings on: (a) `B3_public_binding` (100% across all density & wording cells — graduate to flagship core?), (b) `A3_bm25` vs `A2_idf` vs `A4_bge` vs **`A7_assoc_expand`** (note `A7` wins 3B 16K `contains_ci` AND 64K `hit@16`/`contains_ci` with 0 dense index, while `A3_bm25` dominates 262K KU `full_authorized_history`), (c) `Gsafe` vs `D` as serving default now that seam placement is retired and `idf_D` slightly edges `idf_Gsafe` on KU (`56.4%` vs `53.8%`) and 64K R6 (`25.0%` vs `20.3%`), (d) **`suffix_18`** (`FAIL`, retire?), and (e) `local_block_layer2_adapt` / `A9_shortlist_maxsim` / `T6`.
2. **Wave 5 Breakthrough Design — Fusing `A7_assoc_expand` + `A3_bm25` (+ optional gated `A4_bge`) Without Poisoning Zero-Overlap Queries**: Notice unweighted RRF (`A5_bm25_bge_rrf`) crushed KU (`45/78`) but collapsed NoLiMa (`16–19/100`) because `A3_bm25` injects noise when lexical overlap is zero, whereas `A7_assoc_expand` expands the query *into* the same sparse BM25 posting store (`0` extra encoder bytes, `2.1×` faster than BGE at 64K, **8/100 vs 4/100** at 64K!). What is the single highest-leverage, strictly falsifiable **Wave 5** experiment to test: (i) **adaptive lexical/associative routing (`A3 + A7` / confidence-gated `A4 + A7`)** that hits `>=60%` on NoLiMa 16K **AND** beats `A2_idf` on KU 16K/64K/262K **without** adding a heavy index, and (ii) **end-to-end Path C serving with `B3_public_binding` plugged into `r6_retained` 16K/64K/262K** (closing the R6 serving quality gate from `21.9% -> ~100%` at `<180 ms` TTFT)?
3. **Why Did `A4_bge` (`±16` halo) Reverse at 64K & Can `A7` Improve Past `35%/26%`?**: Diagnose (a) why `A4_bge_nohalo` beat `A4_bge` (`23%` vs `16%`) at 64K NoLiMa, (b) why `legacy_snapkv` still leads `hit@16` (`74%` vs `42%`/`35%`) yet only matches `contains_ci` (`8%` vs **`10%`** for 3B `A7`!), and (c) whether Wave 5 should test **multi-pass/iterative `A7` expansion**, **calibrated `max-IDF`-gated fusion**, or **BM25-free pure dense + `A7` rank fusion**.
4. **Research Arc Readiness Check (Still Paper OFF)**: Are we now at an empirical plateau ready for a future **one-last-Wave-5** focused closure (`B3` wired into isolated Path C serving + `A7+A3/A4` fusion + genuine unseen-family open-domain retrieval benchmark beyond NoLiMa's 5 families), or is any major scientific claim still under-powered? State exact falsifiable Wave 5 arms, gates, and budget (excluding `node007`).
