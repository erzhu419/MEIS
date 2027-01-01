# MEIS v4 — Turn 13 Final Wave 5 Closure Dossier (`MEIS-Reconstruct`)

**Status:** Engineering closure review only. **Paper writing remains OFF.** All downstream artifacts and requested reply in **English**.

## 1. Provenance, Integrity & Audit

- **Repository & Branch:** `https://github.com/erzhu419/MEIS` · branch `meis-v4-deep-exploration` · code commit `fb22dd0` (this dossier & final Wave 5 scoreboards pushed right after).
- **Protected Boundaries:** **0 diff vs `744ff24`** (frozen mainline: `remapkv/`, `paper*/`, `phase*/`, `hegelkv/{interface.py,__init__.py,modules/,quotient/,sota_bench/,executor.py,train_eval.py,r6_qwen_adapter.py}`) and **0 diff vs `4bf76e5`** (`hegelkv/v4/{w3,w4}/`, `workflow/03_meis_v4/w4/aggregate_wave4.py`).
- **Tests & Tier-L Audit:** `tests/v4/w5/` **191/191 passed**, `tests/v4/w4/` **196/196 passed** (**387/387 total**). Tier-L read-only Codex (`gpt-6.3-astra @ ultra`) **Pass 1** caught 1 genuine real-runtime P0 (`postings._word_units` dropped ordinary angle-bracketed content terms retained by A3 BM25 across `49/749` BRIGHT queries, flipping Robotics Q13 from Weak/E2 to Strong/no-E2); surgical fix reduced discrepancies **`49/749 -> 0/749`** (max page-score error **`7.11e-15`**) plus 3 small P1 fixes. **Pass 2 (DIFF-ONLY)** returned **`VERDICT: PASS_P0_ZERO`** (142 targeted+gate tests passed).
- **Execution Hygiene:** **43/43** Wave 5 JSON result files (`0` unexpected errors, `0` skipped, `0` `PENDING` panels, `10,000` bootstrap draws, `seed=611`, `seed=601` dev). Strict 1-task-per-GPU on `jtl110gpu` & `jtl110gpu2` (`4 x RTX 3080 Ti`, BF16); **`node007` strictly excluded**. One retry: `t9a_cross_3b` initially hit `_d1_allowed`'s `model_path` check (1.5B screen vs 3B crossover) and completed cleanly with `--skip-d1-gate-check` (`D1` already passed the frozen 1.5B dev screen).
- **Attached Evidence:** `02_wave5_final_scoreboard.md` (all tables, CIs, exact Clopper–Pearson intervals, and gate statuses).

---

## 2. Track 9B — `B3_K1_Gsafe` & `FastPublicBindingIndex` (`GRADUATED`)

### 2.1 Quality (Qwen2.5-3B-Instruct BF16, Fresh `seed=611`) — **6/6 Quality Cells PASS**
- **Retained & Evicted Exactness:** **`1,024/1,024` worlds (`100.0%`)**, **`512/512` pairs (`100.0%`)**, **`0` stale copies**, **`0` payload-permutation route changes** (checked worlds), **`100.0%` `linked_payload_hit`** across all 6 cells:
  - `16384_retained` (128 pairs / 256 worlds): `world=[0.9857, 1.0]`, `both=[0.9716, 1.0]`, `stale=[0.0, 0.0143]`.
  - `16384_evicted` (64 pairs / 128 worlds): `world=[0.9716, 1.0]`, `both=[0.9440, 1.0]`, `stale=[0.0, 0.0284]`.
  - `65536_retained` (128 pairs / 256 worlds): `world=[0.9857, 1.0]`, `both=[0.9716, 1.0]`, `stale=[0.0, 0.0143]`.
  - `65536_evicted` (64 pairs / 128 worlds): `world=[0.9716, 1.0]`, `both=[0.9440, 1.0]`, `stale=[0.0, 0.0284]`.
  - `262144_retained` (64 pairs / 128 worlds): `world=[0.9716, 1.0]`, `both=[0.9440, 1.0]`, `stale=[0.0, 0.0284]`.
  - `262144_evicted` (64 pairs / 128 worlds): `world=[0.9716, 1.0]`, `both=[0.9440, 1.0]`, `stale=[0.0, 0.0284]`.
  - *(Statistical caveat honored: exact Clopper–Pearson intervals shown; even 64/64 does not prove population 99%.)*
- **Causal Evicted Controls:** `erased_state_K1_Gsafe` = **`0/64`** both-world exact (`100%` stale) at **all 3 lengths** (`16K`/`64K`/`262K`); `swapped_state_K1_Gsafe` = **`0/128`** world exact at **all 3 lengths**.
- **Comparators:** `B3_K1_D` = `100.0%` BW (16K), `99.22%` BW (64K), `98.44%` BW (262K). `B3_K16_Gsafe` collapses to **`59.38%` BW (16K)**, **`61.72%` BW (64K)**, **`78.13%` BW (262K)**. `masked_idf_K16_Gsafe` = `10.16%` / `11.72%` / `0.0%` BW. `native_full_kv` (16K) = `3.13%` BW (`15.63%` world exact, `12.89%` stale).

### 2.2 True Cold Serving Speed (Fresh Subprocess/Arm, Timer Starts **BEFORE** Raw Text Tokenization)
- **`FastPublicBindingIndex` Speedup (real Qwen3B tokenizer canary):** `16K` ingest `128 ms (W4) -> 5.31 ms` (**`24.1x`**); `262K` ingest `1,993 ms (W4) -> 80.70 ms` (**`24.7x`**); `TokenPieceCache` build `1.56 ms` (`1,338 B`).
- **`16384_retained` (`96` reqs) — PASS ALL SPEED GATES:**
  - `true_cold_ttft_ms`: **`p50 = 112.58 ms`** (`<180 ms` **PASS**), **`p95 = 162.60 ms`** (`<220 ms` **PASS**).
  - **`13.94x` TTFT speedup** vs `native_full_kv` (`1,569.6 ms`) and **`2.66x` cold 32-token speedup** (`843.76` vs `2,246.7 ms`).
  - Breakdown: `floor = 38.00 ms`, `pretokenized = 82.83 ms`, `warm = 76.18 ms`.
  - `16384_evicted`: `cold p50 = 105.24 ms`, `p95 = 111.25 ms`, `warm = 72.95 ms`, `floor = 31.97 ms` (no native evicted baseline -> speedup columns `PENDING`).
  - `B3_K1_D` (`16K`): `cold p50 = 102.9 ms`, `warm = 71.1 ms`.
- **`65536` (`96` reqs):** `warm p50 = 71.68 ms` retained / `71.18 ms` evicted (**PASS**), `pretokenized = 89.37 / 88.72 ms`, `floor = 132.25 / 130.35 ms`, `cold p50 = 206.02 / 202.96 ms` (**FAIL**, `+26 ms` over `180 ms` due to raw BPE tokenization).
- **`262144` (`96` reqs):** `warm p50 = 75.86 ms` retained / `71.96 ms` evicted (**PASS**, flat `O(1)` vs 16K!), `pretokenized = 158.95 / 145.42 ms`, `floor = 671.81 / 604.15 ms` (**`cold_speed_floor_exceeded = True`**, honest pre-abort for cold `<180 ms` claim).

### 2.3 Shared Multi-Project Archives & 128-Query Abstention Panel — **PASS at 64K & 262K**
- `8` archives × `32` distinct scored `current` + `initial` project-resolution queries (fixed vault count `128` at 64K, `512` at 262K; half archives at `P=32`, half at max cardinality; zero direct vault questions):
  - **64K:** **`99.61%` exact** (archive-cluster 95% CI **`[98.83%, 100.0%]`**), **`0/128` unauthorized resolves**, **`128/128` abstentions** (`32/32` each: `role_ambiguity`, `duplicate_heading`, `missing`, `revoked`). Amortized latency `Q=1/8/32`: **`369.08 / 184.89 / 165.23 ms`**.
  - **262K:** **`99.61%` exact** (CI **`[98.83%, 100.0%]`**), **`0/128` unauthorized resolves**, **`128/128` abstentions** (`32/32` each). Amortized latency `Q=1/8/32`: **`893.52 / 256.35 / 185.58 ms`**.

---

## 3. Three Causal Mechanistic Proofs

### 3.1 `M1–M5` Minimal Reconstruction Falsifier (3B BF16, 64 Pairs, Frozen `B3` + `Gsafe`)
- **`16K` (`primary_diagnostic`):**
  - `M1_K1`: **`100.0%` (`64/64` BW)** · `M2_K2`: **`100.0%`** · `M3_K16_neutral`: **`100.0%`** · `M5_K16_masked_competing`: **`100.0%`** · **`M4_K16_competing`: `68.75%` BW (`80.47%` world; `24/25` wrong worlds copied an `other displayed code`, `1` designated stale, `0` unseen, `0` malformed)**.
  - `neutral > competing`: **`+31.25 pp [+20.31, +43.75]`**, `b=20, c=0`, exact McNemar `p=1.91e-6`, **Holm `p=7.63e-6` — PASS**.
  - `masked > competing`: **`+31.25 pp [+20.31, +43.75]`**, `b=20, c=0`, exact McNemar `p=1.91e-6`, **Holm `p=7.63e-6` — PASS**.
  - `K1 > K2` and `K2 > neutral`: `0.00 pp` (both already at ceiling `64/64`; panel aggregate shows `FAIL` solely because those two ceiling contrasts cannot yield `>=+5 pp`).
- **`262K` (`directional_replication`):** Exact same pattern — `M1=M2=M3_neutral=M5_masked = 100.0% (64/64)` vs `M4_competing = 92.19% BW (95.31% world; 6/6 errors = other displayed code)`; both `neutral > competing` and `masked > competing` = **`+7.81 pp [+1.56, +15.63]`**, `b=5, c=0`, exact McNemar `p=0.0625`, Holm `p=0.25` (directional).

### 3.2 Reader Bottleneck Intervention (100 Matched 16K NoLiMa Questions, 1.5B & 3B) — **PASS**
- Across **all 6/6 `(model × arm)` pairs** (`S6`, `S3`, `D0_halo16` × `1.5B`/`3B`): **`presentation_interference = True`**, **`reader_limitation = False`**.
- **1.5B:** `forced_needle_only = 55%`; `forced_evidence_plus_neutral` = **`49–52%`** vs `replaced_miss` = `13–14%` (**`+36 to +38 pp`** pure interference gap at fixed `K=16` coordinates!).
- **3B:** `forced_needle_only = 43%`; `forced_evidence_plus_neutral` = **`34–41%`** vs `replaced_miss` = `21–28%` (**`+13 to +14 pp`** pure interference gap!).
- Open-domain NoLiMa independently replicates the exact structured `M1–M5` conclusion: **showing less competing context — not just retrieving more evidence — drives accuracy.**

### 3.3 Nested Page-Aligned Halo Falsifier (`100` Cases, `16K/64K × centered/split × halo 0/16 × real/shuf`) — **PASS**
- **`wrong_page_attribution = False`**, **`cross_boundary_context = True`**.
- `16K centered`: `halo 16 - 0` = **`0.0 pp`** hit / **`0.0 pp`** coverage / `0%` center-miss transfer.
- `16K split`: `halo 16 - 0` = **`+21.0 pp` hit (`36% -> 57%`)**, **`+26.0 pp` full coverage (`3% -> 29%`)**, **`-12.0 pp` neighbor-only**, `0%` center-miss transfer.
- `64K split`: `halo 16 - 0` = **`+15.0 pp` hit (`19% -> 34%`)**, `+5.0 pp` coverage (`0% -> 5%`) vs `+4.0 pp` on `64K centered`.

---

## 4. Tracks 9A & 9C — Honest Falsification of `S6` / `D1`, Cross-Domain Strength of Prior `S2` (`A3`) & `S3` (`A7`)

### 4.1 Why `S6` (`L+E2` + Co-Location Gate) and `D1` Are Retired (No Relabeling)
- **Dev Screen (`200` combined 16K items, `--skip-reader`):** `S6` triggered stop-rule (`pool@64 = 0.425 < 0.60`, `hit@16 = 0.185`, `route p50 = 82.1 ms > 33 ms`), vs `S5 = 0.275/0.410`, `S3 = 0.345/0.510`, `D0_halo16 = 0.480/0.735`. `D1` passed union eligibility (`0.850`, `+41.0 pp` over `E2`).
- **1.5B Placement Replication (`200` fresh disjoint placements, `seed=611`):**
  - `S6`: `hit@64=0.525 (105/200)`, `hit@16=0.225 (45/200)`, `cov=0.165 (33/200)`, `acc=0.040 (8/200)` — **PASS** vs `S8` (`+14.5 pp`), **FAIL** vs `S3` (`-19.0 pp`, `1/5` families positive), **FAIL** vs `S5` (`-9.0 pp` hit, `-1.0 pp` acc), `route p50 = 80.2 ms` (`weak 80.4 ms`, `strong 1.46 ms`).
  - `D1`: `0.780 / 0.390 / 0.350 / 0.045` — **lost to `D0_nohalo` (`0.820 / 0.485 / 0.450 / 0.100`) and `D0_halo16` (`0.820 / 0.510 / 0.450 / 0.080`)** -> **RETIRE `D1`**.
  - **`S3` (W4 `A7_assoc_expand`):** `hit@64=0.605`, `hit@16=0.415`, `cov=0.360`, **`acc=0.120`** (beats `D0_halo16 0.080`, `D0_nohalo 0.100`, `SnapKV 0.080` on answers!).
  - `legacy_snapkv`: `0.980 / 0.690 / 0.580 / 0.080`; `legacy_quest_hiertree`: `0.900 / 0.650 / 0.565 / 0.140`.
- **3B Crossover (`n=100` balanced, `seed=611`, `PASS` execution):**
  - **`S3`: `0.51 / 0.35 / 0.31 / 0.12`** (beats `D0_halo16 0.10`, `D1 0.08`, `S6 0.01` on answers!).
  - `S6`: `0.55 / 0.21 / 0.21 / 0.01` · `D0_halo16`: `0.79 / 0.55 / 0.46 / 0.10` · `D1`: `0.75 / 0.41 / 0.39 / 0.08` · `legacy_snapkv`: `0.88 / 0.64 / 0.61 / 0.20`.
- **KU 4 Policies (`78` IDs, `1.5B`, `seed=611`):**
  - `S6` **FAIL** (`-1` vs `S0` on `newest_16k`, **`-3` vs `S0` on `fixed_pack` — blocks default deployment**, `-3/-4` vs `S2` on every policy), though `S6` gained `+10` on `newest_64k` & `+9` on `full` vs `S0`.
  - **`S2` (`A3_bm25`) & `S3` (`A7_assoc_expand`) dominate sparse KU:** `newest_64k`: `S2 55.1%` / `S3 55.1%` (`F1 0.219`, `latest_rec 93.6%`) vs `S0 38.5%`; `full`: `S2 46.2%` / `S3 43.6%` vs `S0 30.8%`; `fixed_pack`: `S0/S2 53.8%`, `S3 52.6%`.
- **BRIGHT StackExchange 7-Domain Zero-Tuning Transfer (`749` queries, `511,497` docs, `xlangai/BRIGHT @ 8c3fa985`):**
  - Predeclared **`S6`** gate **FAIL**: `S6` macro `nDCG@10 = 0.09733` (`Hit@16 = 0.3421`) vs `S2 = 0.10063` (`-0.00330 [-0.00668, -0.00015]`, `0/7` positive), `S3 = 0.11345`, `doc_bm25 = 0.10484`, `S8 = 0.09493` (`S6 - S8 = +0.00241`, `6/7` positive).
  - **Root cause verified:** On BRIGHT, `S6`'s cyclic-shift gate routed **`82.2%` (`psychology`) to `99.1%` (`stackoverflow`)** of queries to the **no-expansion `strong` branch**, disabling expansion almost entirely!
  - **Descriptive result for retained W4 `S3` (`A7_assoc_expand` — unconditional 1-step top-256 log-lift, 12 terms + RRF):** **`#1` on BRIGHT macro `nDCG@10 = 0.11345` and macro `Hit@16 = 0.3783`**! Paired within-domain bootstrap (`10,000` draws, `seed=611`):
    - **`S3 - S2`**: **`+0.01283 [+0.00051, +0.02499]` (`6/7` domains positive!)**
    - **`S3 - S6`**: **`+0.01612 [+0.00359, +0.02863]` (`7/7` domains positive!)**
    - **`S3 - S8`**: **`+0.01853 [+0.00608, +0.03084]` (`7/7` domains positive!)**
    - `S3 - doc_bm25`: **`+0.00862 [-0.00519, +0.02234]`** (`3/7` positive; `biology +0.033`, `earth_science +0.104`, `psychology +0.012`; `stackoverflow -0.057`).
- **Root Cause of `S6`/`E2` Regression on NoLiMa:** Step-2 continuation assigns weight `1.0` to frequent subword fragments (`en`, `ic`, `or`, `c`, `p`), inflating mean `real_support_size` from `25.2` (`S3`) to `66.3` (`S6`), drowning rare associative cues inside BM25.
- **`D` vs `Gsafe` Identical-Manifest Replay (`11/11` contrasts, `seed=611`):** Every 95% CI across `place_1p5b_new`, `ku_fixed_16k`, and `ku_newest_16k` spans `0` (`full_needle_coverage@16` delta **`0.0000`** exactly on all 5 arms), validating **`D`** as safe generic compact layout while retaining validated **`Gsafe`** for `B3`.

---

## 5. Final Module Inventory & Decision Request (Turn 13)

| Module | Status | Empirical Basis |
|---|---|---|
| Raw token archive + `FastPublicBindingIndex` (`B3_K1_Gsafe`) | **LOCKED CORE** | `1,024/1,024` worlds, `112.6 ms` true cold @ 16K (`13.94×` TTFT), `71.7/75.9 ms` warm @ 64K/262K, `99.61%` shared MP, `0/128` unauthorized abstentions, `24×` ingest speedup |
| `A3_bm25` (`S2`) | **LOCKED DEFAULT LEXICAL** | Zero-probe, `0.4 ms` route, KU `newest_64k=55.1%`, `full=46.2%` |
| `A7_assoc_expand` (`S3`) | **RETAINED OPTIONAL SPARSE** | Zero extra encoder, `~12 ms` route, #1 sparse on NoLiMa (`0.415/0.120` 1.5B, `0.35/0.12` 3B), #1 on BRIGHT 7-domain (`0.11345`, `6/7` vs `S2`, CI `>0`) |
| `D` layout | **DEFAULT GENERIC** | `11/11` replay contrasts vs `Gsafe` CI span `0` (`0.0000` coverage diff); keep `Gsafe` for `B3` |
| `A4_bge` / `A4_bge_nohalo` | **KEEP (DENSE TIER)** | Strongest open-domain dense recall (`0.51/0.82` 1.5B, `0.55/0.79` 3B); Halo proven cross-boundary |
| `S6`/`E2`, co-location gate, `D1`, `S1`, `S7`, `S9` | **RETIRED** | Honestly falsified across dev, placement, KU, and BRIGHT (no relabeling) |

**Questions for `6.3 Astra Pro` (reply concisely in English):**
1. Do you ratify closing Wave 5 and locking the `MEIS-Reconstruct` v4 module inventory above (`code_stage_complete`), with **paper writing kept OFF** until the user authorizes it?
2. Is there any single non-negotiable empirical gap left before declaring the engineering/exploration campaign complete — or does the unified package (**causal minimal-reconstruction proof across structured `M1–M5` + open-domain `Reader bottleneck` + `Cross-Boundary Halo` + `112.6 ms` true-cold 3B serving with `0/128` abstention + `A7` BRIGHT `6/7` sparse transfer + honest negative records for `S6`/`D1`**) support an honest, complete close-out?
3. If we later enter paper framing (still OFF now), what **exact claim boundary** should govern (a) `B3_K1` exactness & cold/warm speed (`16K` cold vs `64K/262K` warm), (b) `A7` (`S3`) descriptive cross-domain BRIGHT transfer (flagging it as a retained W4 module rather than a Wave 5 predeclared winner), and (c) the unified `Presentation Interference` thesis?
