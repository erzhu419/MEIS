# MEIS v4 · Turn 11 Dossier: Wave 3 (76/76) + 5-Seed Confirmation (404–408) + Zero-Training IDF/Hybrid Router Upgrade (58/58)

Please respond strictly in **English**. Be bold, mechanistic, and architecturally ambitious — we want sharp causal diagnosis, honest module verdicts, and **at least 2 concrete architectural breakthrough paths for Wave 4**, not timid defensive nitpicking. Paper writing remains **OFF**.

**Pre-send decision**: **REUSE** canonical bound thread `meis-v3-hegel-kv-gpt` (Turn 11 — continuous delta update delivering the complete Wave 3 `76/76` execution of Turn 10's `MEIS_v4_wave3_dispatch.md` spec, plus our proactive `58/58` follow-up batch: 5-seed confirmation `404–408` for Tracks 8A/8B and the `R1_idf_lexical` / `R1_hybrid_idf` router upgrade plugged directly into Track 7D serving).

---

## 1. Repository, Verification & Integrity Anchor

- **Repo**: `https://github.com/erzhu419/MEIS` · **Branch**: `meis-v4-deep-exploration` (prior Wave 3 commit `c56fce8`, this dossier + confirmation commit pushed at `HEAD` via `codex_review=true`).
- **Protected boundary**: **`0 diff` vs `744ff24`** across all frozen mainline/quotient paths (`remapkv/`, `paper*/`, `phase*/`, `hegelkv/{interface.py,__init__.py,modules/,quotient/,sota_bench/,executor.py,train_eval.py,r6_qwen_adapter.py}`).
- **Data completeness & hygiene**:
  - **Wave 3 discovery matrix (`09_wave3_scoreboard.md`, attached)**: **`76/76` JSONs**, **`0 NaN/Inf`**, **`0 model_load OOMs`** (every non-`ok` row in Track 7D is strictly Qwen2.5's real `unsupported_pos_limit` for `native_full_kv` and `b_static_packed` at `>=65536` exceeding `32,768`). Note: Track 7D serving used `--warmup 1 --repetitions 1 --eviction-chunk-size 512` after BF16-matmul/FP32-softmax speedup + immutable `PackedReader` reuse for quality decode (31/31 pytest verified; `sink_heavy_hitter_eviction` sped up `3.4×` @ 64K with identical streaming math).
  - **Wave 3 confirmation + router upgrade (`10_wave3_confirmation_and_router_scoreboard.md`, attached)**: **`58/58` JSONs** (25 T8B + 25 T8A across fresh confirmation seeds `404–408`, plus 8 Track 7C/7D router-upgrade jobs), **`58/58 status=ok`**, **`0 NaN/Inf`**, **`0` OOM/errors**. Local pytest after Codex `gpt-6.3-astra @ ultra` router upgrade: **`170 passed in 31.95s`**.
- **Cluster hygiene**: Strictly `jtl110gpu`, `jtl110gpu2`, and `jtl311linux` (`node007` excluded per user mandate).

---

## 2. Executive Verdict: What Truly Worked vs. What Was Honestly Falsified

| Track / Module | Status | Core Evidence (Exact Verified Numbers) |
| :--- | :--- | :--- |
| **Track 7A — Crossed Write/Read + Remote/Tail Swap + Diag256** | **GRADUATE (Core Mechanism Proven)** | R6-Evicted 16K: 1.5B `A=53.91%`, `B_static=38.28%`, **`C=100.00%` (64/64)**, `D=98.44%`, `X=98.44%`, `Y=99.22%`, `G64_G64=94.53%`, `P_G64=96.88%`. 3B `C/D/X/Y=100.00%`. **2×2 KV swap**: remote-only swap gives **`+35.16pp` (1.5B) / `+38.28pp` (3B)** vs tail-only `+10.16pp / +19.53pp`. **KU 16K `snapkv`**: **`Y=65.38%/69.23%`** vs `C=60.26%`, `D=57.69%`, `X=53.85%`. **KU `quest`**: **`D=58.97%/64.10%`** vs `C=50.00%`. **Diag256**: `complete=True` drives accuracy (`37.5–46.9%` vs `3.1–7.8%`); `compress_tail` matches/slightly exceeds `C/D`. |
| **Track 7B — Partial-Layer Suffix Replay** | **KEEP (Strong 3B Compute Lever)** | 3B R6-evicted: **`suffix_18=97.66%` (95.31% BW)** at **`25.4 ms` replay** vs `C=53.1 ms` (**2.1× faster**); `suffix_27=63.28%`. 1.5B: `suffix_14=86.72%` (`23.8 ms` vs `49.4 ms`), `suffix_21=55.47%`. |
| **Track 7C — Router Redesign (`R0 / R1_lexical / R1_idf_lexical / R1_hybrid_idf / R1_semantic / R2`)** | **MAJOR WIN (`R1_idf_lexical`) · `R1_semantic`/`R2` Falsified** | `R0` matches legacy **`100.00%`** (`~325–402 ms` route, `~1613 ms` ingest). Synthetic-trained **`R1_semantic` collapsed** on real KU (`26.92%`) & NoLiMa (`1.00%`), dragging `R2_*` down (`16.67%` @ K=8.3). Zero-training **`R1_idf_lexical`** hit **`53.85% / 56.41%` (`54.25%` all-evid rec, `88.46%` latest rec)** on KU — **beating `legacy_quest_hiertree` (`50.00%/52.56%`) at `4.7 ms` route (`85×` faster) and `2.9 ms` ingest (`556×` faster)** with `97.4 KiB` postings! *(NoLiMa trade-off: `R1_lexical=20%` needle rec / `2%` acc vs `R1_idf_lexical=8% / 1%` vs `legacy_snapkv=67% / 11%`.)* |
| **Track 7D — Integrated Serving `16K–262K` + Stateful Control** | **GRADUATE (Breakthrough System Result)** | **1.5B R6-Evicted Stateful (`16K & 64K`)**: **`native_state=100.00%`, `stateless_control=50.00%`, `swapped_state=0.00%`** (`1.6/7.0 ms` ing, `17.5 MiB` KV, `3066–3513 MiB` VRAM). **3B R6-Retained (`16K`)**: **`idf_lexical` `raw_archive`/`warm_hybrid` hit `37.50%`** (`3.4 ms` ing, `1.2 ms` route, `6192 MiB` VRAM, `0.0 KiB` scout) — **beating `native_full_kv` (`28.12%`, `1411.6 ms` ing, `7790 MiB` VRAM, `576 MiB` KV) by `+9.38pp` with `415×` faster ingest and `10.2×` smaller KV**! At **`64K`**: **`3B idf_lexical = 28.12%`** vs `semantic 0.00%` (`14.2 ms` ing). **1.5B R6-Retained (`16K–262K`)**: `16K` `lexical/idf_lexical=28.12%` (vs `semantic=3.12%`, `native_full_kv=18.75%`); **`262K`**: **`hybrid_idf=21.88%` (`retrieved_text_contiguous_prefill`, `59%` rec) / `18.75%` (`raw_archive`)**, `lexical/idf_lexical=15.62%`, `semantic=0.00%` — **`48.2–49.5 ms` ingest, `2.7–5.4 ms` route, `3196–3204 MiB` VRAM** (vs `sink_heavy_hitter_eviction`: `24,193 ms` ing = **~500× slower**, `0%` acc & `0%` full-page rec!). **1.5B KU-Blind `64K`**: **`idf_lexical=16.7%/16.7%` (`41%` rec)** vs `lexical=11.5%` (`32%` rec) vs `semantic=10.3%/9.0%` (`13%` rec) vs `sink_heavy_hitter_eviction=5.1%` (`5903 ms` ing). |
| **Track 8A — Shadow Portal (R4, `401–408`, n=8)** | **HONEST NULL (Prune / Pause)** | `hard_shadow_hops=0` everywhere; `mixed_B`/`mixed_SB` cleanly balance `max_chart_mass` (`0.37–0.38` vs `0.76–0.82`). **Pooled `n=8`**: `16K` `mixed_S - mixed_V = +0.75pp (±3.47, CI [-1.30, +3.04])`; `4K` `+0.33pp (±4.74)`; **`mixed_SB - mixed_B = -1.01pp` @ 16K** (conf-only `404–408`: `[-4.56, -0.23]`). `mixed_H` slightly highest mean (`27.83%` @ 16K, 21 hard hops), not significantly above `mixed_V` (`+1.69pp, CI [-1.45, +6.41]`). |
| **Track 8B — Joint-Address Residual Bloom (R5, FP32, `401–408`, n=8)** | **3-SEED MIRAGE CAUGHT! (Stability Only, NOT Peak Win)** | On dev `401–403`, `J - H256 = +0.0711` @ 16K came **100% from a single `s401` collapse** in `U`/`H256`/`Exact1024` (`0.010–0.016`). On **fresh confirmation `404–408` (n=5)**: **`0/5` collapses across ALL 5 arms**, and **`U (0.2407)`, `H256 (0.2311)`, `Exact1024 (0.2306)` ALL BEAT `J (0.2138)`** (`J - H256 = -0.0174, CI [-0.0337, -0.0053]` @ 16K; **`-0.0224, CI [-0.0414, -0.0104], W/L 0/5`** @ 4K!). Pooled `n=8` @ 16K: `J=0.2206±0.0294` (`0/8` collapses, `2044 KiB` vs `original_soft128`'s `32712 KiB` = `16×` smaller!) vs `U=0.2118±0.0854` (`1/8`), `Exact1024=0.2079±0.0827` (`1/8`), `H256=0.2048±0.0834` (`1/8`). Note `Exact1024` achieved `0.0000` FPR across all depths (`d0=None`). |
| **Track 8C — Bounded Probes (T5 & T6)** | **CLEAN CLOSURE (Mechanism Proven, E2E Gap Isolated)** | **T5**: `two_reflector` (zero-training, **effective rank `1.00`**) and `h4_frozen_analytic` (rank `2.00`) both hit **`100.00%`** on ALL 10 conditions incl. Cond 10b & 2-Rule; random gain controls fail (`0.00%` Cond 10b & 2-Rule both-exact). **T6**: `native_slow_gain` commits `47/48` BBB, `0` early, `0` BAB, identical frozen gates, `slow_gain=1.0` grows `write_key_delta_norm` from `0.15 -> 1.14`, yet R2 E2E shift acc stays `0%/2.08%`. `three_match_vs_cusum` cleanly proves **CUSUM rejects `weak_triples` (`0%` vs `100%` 3-match-only)** while keeping `strong_triples` at `100%`. |

---

## 3. Sharp Questions for `6.3 Astra Pro` Max (Turn 11)

1. **System Thesis & Paper-Level Framing (`MEIS-Reconstruct` vs. Everything Else)**:
   - Our **strongest end-to-end story** is now extraordinarily coherent and fast:
     - *Write/Read Recontextualization* (`C/D/Y`, remote KV swap `+35–38pp` vs `B_static −15.6pp`)
     - *`suffix_18` partial-layer replay* (`97.66%` @ `2.1×` faster replay on 3B)
     - *Zero-training `R1_idf_lexical` / `R1_hybrid_idf` sparse inverted-index router* (`0 KiB` adapter, `4.7 ms` route, `2.9 ms` ingest, **beats `native_full_kv` on 3B 16K by `+9.38pp` at `415×` faster ingest and `10.2×` smaller KV**, scales cleanly to **`262K` tokens in `3.2 GB` VRAM**!)
     - *Authorized-state causal control* (`100%` vs `50%` stateless vs `0%` swapped @ `16K` and `64K`, `17.5 MiB` KV).
   - **Question**: Is `Y > C > D` on `snapkv` KU (`65.38%` vs `60.26%` vs `57.69%`) vs `D > Y > C` on `quest` KU (`58.97%` vs `56.41%` vs `50.00%`) actually explaining a deeper law (e.g., *compact write reduces cross-gap dilution when pages are noisy, while physical read preserves recency/distance contrast*)? Should we test a **selector-conditioned or soft write/read gap schedule**, or simply standardize on `C`/`Gsafe` + `Y` as a key ablation?
   - Notice on **3B R6-Retained 16K `idf_lexical`**, `raw_archive` (`Gsafe`) & `warm_hybrid` (`Gsafe`) both hit **`37.50%`** vs `retrieved_text_contiguous_prefill` (`D`) **`21.88%`** (`+15.62pp` for `Gsafe` over `D` at identical `53%` page recall!!), AND at `262K` 1.5B `hybrid_idf`, `D=21.88%` vs `Gsafe=18.75%`. Why did `Gsafe` beat `D` by `+15.62pp` on 3B 16K? Is that the exact same *gap-preservation* law at `K=16`?

2. **Closing the Sole Remaining Retrieval Gap (`NoLiMa` & Paraphrase Recall)**:
   - `R1_idf_lexical` crushes `KU` (`53.85% / 56.41%`, `88.46%` latest rec) and `R6-Retained` (`37.50%` @ 16K, `28.12%` @ 64K), and `hybrid_idf` lifts `1.5B R6-Retained 262K` to `21.88%` (`59%` rec).
   - **Honest weakness**: On **NoLiMa 16K**, `R1_lexical` (`20%` rec / `2%` acc) and `R1_idf_lexical` (`8%` rec / `1%` acc) trail **`legacy_snapkv` (`67%` rec / `11%` acc)** massively because NoLiMa clues avoid exact rare-word overlap!
   - **Question**: Can we build a **zero-or-minimal-prefill semantic/lexical hybrid router** (e.g., *frozen pretrained embeddings/BM25/Qwen layer-1–4 query-key MaxSim* or *real-text contrastive training* replacing synthetic R6 tokens in `SemanticPageScout`) that closes the NoLiMa `4% -> 60%+` recall gap **without** paying the `1.6s` full-prefix prefill cost? Please propose concrete architectures and falsification criteria.

3. **Confirmation Honesty — Module Pruning (`8A`, `8B`, `8C`)**:
   - **Track 8B (`R5`)**: Confirmation `404–408` proved `J` does **not** beat `U`/`H256`/`Exact1024` in non-collapsed runs (`−1.74pp` to `−2.24pp`, 0/5–1/5 wins), though it shows `0/8` collapses vs `1/8` for `U`/`H256`/`Exact1024`. **Verdict?** Should we investigate why `s401` collapsed in `U/H256/Exact1024` (initialization? LR?) or simply archive `J` as a *variance-reduction / stability observation* and compare `U` (compact 2044 KiB) vs `Exact1024` (0 FPR) vs `original_soft128` (32.7 MiB)?
   - **Track 8A (`R4` Shadow Portal)**: Pooled `n=8` shows `mixed_S - mixed_V = +0.33pp/+0.75pp` (CI crosses 0) and `mixed_SB - mixed_B = -1.01pp`. Should we **formally retire R4 Shadow Portal** and freeze R4 as an honest negative / boundary result?
   - **Track 8C (`T5` & `T6`)**: T5 cleanly proved analytic rank-1/rank-2 reflector sufficiency (`100%` all 10 conditions); T6 cleanly proved CUSUM (`0%` weak vs `100%` strong) and isolated that `slow_gain` is NOT the R2 E2E bottleneck (`0%/2.08%`). Are both T5 & T6 ready to close, or is there one high-leverage R2 read-path test worth running?

4. **Propose ≥2 Concrete Wave 4 Breakthrough Paths**:
   - Give us **≥2 distinct, ambitious, falsifiable Wave 4 execution paths** (with exact metrics, arms, estimated GPU cost on 4× RTX 3080 Ti + 2× RTX 2080 Ti — **no `node007`** — and clear kill/graduate criteria): e.g., combining `Gsafe`/`Y` + `R1_idf_lexical`/`BM25`/low-layer-sketch hybrid router + `suffix_18` + `native_state`, real-benchmark expansion (e.g., RULER/Needle/full LongMemEval/QMSum/InfiniteBench at 32K–256K), and/or a strong **SOTA serving comparison** (e.g., Quest/SnapKV/H2O/InfLLM-style page index under matched latency & VRAM budgets).
   - Include a concrete recommendation on **what to lock as our flagship paper architecture** (while keeping paper writing OFF until the user authorizes it).

---

## 4. Attached Scoreboards
- `09_wave3_scoreboard.md` — full `76/76` Wave 3 discovery scoreboard (Tracks 7A–7D, 8A–8C).
- `10_wave3_confirmation_and_router_scoreboard.md` — full `58/58` confirmation (`404–408`) + router upgrade (`lexical`, `idf_lexical`, `hybrid_idf`) scoreboard.
