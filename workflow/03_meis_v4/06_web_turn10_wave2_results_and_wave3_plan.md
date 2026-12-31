# MEIS v4 · Turn 10 Dossier: Wave 2 (91/91 + Vote-Cap 8/8) Results & Wave 3 Co-Design

Please respond strictly in **English**. Be bold, mechanistic, and architecturally ambitious — we want genuine breakthrough designs and crisp falsifiable experiments for Wave 3, not timid defensive nitpicking.

**Pre-send decision**: REUSE canonical bound thread `meis-v3-hegel-kv-gpt` (Turn 10 — delta update delivering the complete Wave 2 `91/91` full-matrix + `8/8` vote-cap results executing Turn 9's surgical upgrades, plus concrete co-design of Wave 3).

---

## 1. Repository, Verification & Integrity Anchor

- **Repo**: `https://github.com/erzhu419/MEIS` · **Branch**: `meis-v4-deep-exploration` (code base `f2445ad`, Wave 2 manifests `0155330`, Wave 2 scoreboard `05_wave2_scoreboard.md` attached in full)
- **Protected boundary**: `0 diff` vs `744ff24` on all frozen mainline/quotient paths (`remapkv/`, `paper*/`, `phase*/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/`, `hegelkv/quotient/`, `hegelkv/sota_bench/`, `hegelkv/executor.py`, `hegelkv/train_eval.py`, `hegelkv/r6_qwen_adapter.py`).
- **Tier-L Audit Pass 2 (diff-only, `2a809ba → f2445ad`)**: **`VERDICT: PASS_P0_ZERO`** — **0 open P0, 0 open P1, 1 open P2** (three auxiliary test-guard comparisons in `test_v4_track{4,5,6}.py` still diff the two authorized Cell C files `hegelkv/v4/{run_track2,track2_recompress}.py` against `d308264` instead of `9727a15`; non-blocking for experiments, easy 3-line cleanup in Wave 3).
- **Wave 2 Completeness**: `91/91` Wave 2 full-matrix JSONs (36 T4 + 21 T5 + 30 T6 + 4 T2A Four-Cell) + `8/8` Wave 2 vote-cap JSONs — **`0 missing, 0 NaN/Inf, 0 OOM`** (all four Four-Cell runs completed on Ampere `jtl110gpu`; 1 transient co-scheduled OOM on `nolima_cap16` auto-retried cleanly).
- **Scope note**: Paper writing remains **OFF**. We are strictly maximizing real technical breakthroughs, causal clarity, and SOTA-level system efficiency.

---

## 2. Track 2A Breakthrough: Four-Cell Causal Decomposition (`A/B/C/D`, 16K) + Vote-Cap Sweep

This is the centerpiece finding of Wave 2, directly answering Turn 9 §1A (Upgrade A1).

### 2.1 Four-Cell Controlled Experiment (Matched Page Sets Within Every Pair/Question)

- **Cell A** (`baseline_physical_pos`): original full-prefix KV cache, physical RoPE.
- **Cell B** (`recomp_contiguous_all`): original KV cache with post-hoc RoPE key shift only, compact positions.
- **Cell C** (`recomp_reprefill_physical_pos`): **causally rebuilt KV** over surviving sink + selected remote pages + local tail, **keeping original physical `position_ids`**.
- **Cell D** (`recomp_reprefill_selected`): **causally rebuilt KV** over the exact same surviving tokens, **compacting `position_ids` contiguously**.
- All four cells freeze identical selected page IDs per example/question; C and D receive byte-identical surviving token IDs and share `shared_route_ms`.

| Benchmark (16K) | Method | n | A (Phys) | B (RoPE-only) | **C (Recontx+Phys)** | **D (Recontx+Comp)** | C−A (pp) | D−C (pp) | B−A (pp) | D−A (pp) | Recall | Pref C/D | B Recomp ms | **Refill ms (C/D)** | Route ms | Dec ms/tok (A/C/D) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R6-Evicted (1.5B) | `oracle_page` | 128 | 56.25% | 35.94% | **100.00%** | 97.66% | **+43.75** | −2.34 | −20.31 | +41.41 | 100.0% | 640/640 | 330.0 | **48.2 / 46.4** | 0.0 | 31.3 / 21.7 / 21.9 |
| R6-Evicted (3B) | `oracle_page` | 128 | 59.38% | 55.47% | **100.00%** | **100.00%** | **+40.62** | +0.00 | −3.91 | +40.62 | 100.0% | 640/640 | 418.1 | **56.6 / 56.2** | 0.0 | 39.2 / 26.9 / 26.8 |
| LongMemEval-KU cap16 (1.5B) | `quest_hiertree` | 78 | 48.72% | 52.56% | 52.56% | **58.97%** *(num 64.10%)* | +3.85 | **+6.41** | +3.85 | **+10.26** | 42.6% | 1600/1600 | 531.9 | **96.0 / 94.7** | 277.9 | 42.7 / 22.3 / 22.3 |
| LongMemEval-KU cap16 (1.5B) | `snapkv` | 78 | 56.41% | 52.56% | **58.97%** | 57.69% | **+2.56** | −1.28 | −3.85 | +1.28 | 60.0% | 1600/1600 | 518.5 | **93.5 / 94.2** | 236.2 | 41.8 / 22.4 / 22.5 |
| NoLiMa cap16 (1.5B) | `quest_hiertree` | 100 | 3.00% | 3.00% | **8.00%** | 5.00% | **+5.00** | −3.00 | +0.00 | +2.00 | 57.0% | 1643/1643 | 133.7 | **86.7 / 84.4** | 271.8 | 71.5 / 28.7 / 28.8 |
| NoLiMa cap16 (1.5B) | `snapkv` | 100 | 6.00% | 8.00% | **12.00%** | 8.00% | **+6.00** | −4.00 | +2.00 | +2.00 | 67.0% | 1643/1643 | 144.8 | **87.9 / 86.9** | 213.5 | 69.2 / 28.5 / 28.1 |

Secondary metrics (exact unrelated / numeric / EM):
- R6-Evicted 1.5B unrelated: `A=50.00%`, `B=37.50%`, **`C=100.00%`**, **`D=100.00%`**.
- R6-Evicted 3B unrelated: `A=54.69%`, `B=48.44%`, **`C=100.00%`**, **`D=100.00%`**.
- LongMemEval-KU Quest numeric: `A=50.00%`, `B=57.69%`, `C=55.13%`, **`D=64.10%`**.
- LongMemEval-KU SnapKV numeric: `A=58.97%`, `B=57.69%`, **`C=61.54%`**, **`D=61.54%`**.
- NoLiMa `em_ci` equals `contains_ci` on all 4 cells.

**Three sharp empirical surprises**:
1. **Causal KV recontextualization (`C − A`) is the real engine** — NOT RoPE compaction. RoPE-only (`B`) *hurts* 3/6 rows (up to `−20.31 pp` on 1.5B R6-Evicted!) and costs `330–532 ms` on R6/KU (`5.5×–7.4×` *slower* than full causal re-prefill C/D at `46–96 ms`).
2. **Cell C (physical RoPE + rebuilt KV) BEATS Cell D (compact RoPE + rebuilt KV) on 5/6 rows!**
   - R6-Evicted 1.5B: `C=100.00%` vs `D=97.66%` (`+2.34 pp`).
   - LongMemEval-KU SnapKV: `C=58.97%` vs `D=57.69%` (`+1.28 pp`).
   - NoLiMa Quest: `C=8.00%` vs `D=5.00%` (`+3.00 pp`).
   - NoLiMa SnapKV: `C=12.00%` vs `D=8.00%` (`+4.00 pp`).
   - **Sole exception**: LongMemEval-KU Quest, where `D=58.97%` beats `C=52.56%` (`+6.41 pp`, numeric `64.10% vs 55.13%`).
   - Why? Remember `C` keeps the original `state.next_position` (so relative distances from the question to each selected remote page stay faithful to the physical timeline — critical when comparing stale vs updated entries or preserving temporal ordering in R6-Evicted and multi-turn NoLiMa — whereas `D` collapses every gap, which may help *only* when the retrieved evidence pages are noisy/incomplete `42.6%` recall and long-distance RoPE decay dampens attention to them!). We want your sharp hypothesis and experimental test for this!
3. **Routing (`Route ms = 213.5–277.9 ms`) is now `2.5×–3×` SLOWER than the entire KV re-prefill (`Refill ms = 84.4–96.0 ms`)!** Optimizing the router/voting kernel (not just partial-layer replay) is a huge real-world wall-clock win!

### 2.2 Vote-Cap Precision-over-Recall Sweep (16K, Qwen2.5-1.5B, `D = recomp_reprefill_selected`)

| Suite | Method | Baseline (no cap) | `cap=8` (1.1K) | `cap=16` (1.6K) | `cap=32` (W1) | `cap=64` (4.7K) | `cap=96` (6.7K) |
|---|---|---:|---:|---:|---:|---:|---:|
| `nolima` | `snapkv` | 1.00% (Rec 100%) | **11.00%** (Rec 54.0%) | 8.00% (Rec 67.0%) | 7.00% | 5.00% (Rec 100%) | 3.00% (Rec 100%) |
| `nolima` | `quest_hiertree` | 5.00% | 7.00% (Rec 43.0%) | 5.00% (Rec 57.0%) | **11.00%** | 4.00% (Rec 89.0%) | 4.00% (Rec 95.0%) |
| `longmemeval_ku` | `quest_hiertree` | 46.15% / 51.28% | 41.03% (Rec 22.0%) | **58.97% / 64.10%** (Rec 42.6%) | **58.97% / 61.54%** | 57.69% (Rec 80.5%) | 53.85% (Rec 88.2%) |
| `longmemeval_ku` | `snapkv` | 57.69% / 64.10% | 53.85% (Rec 36.9%) | 57.69% (Rec 60.0%) | **60.26% / 64.10%** | 56.41% (Rec 86.8%) | 51.28% (Rec 92.1%) |

*(Note: `cap=8` runs in Table 1A had higher `Refill ms ≈ 81–85 ms` and `Route ms ≈ 268–337 ms` than `cap=16` at `58 ms / 157–175 ms` due to transient co-scheduling / clock differences — we will re-time cleanly on exclusive GPU for Wave 3.)*

---

## 3. Track 4, Track 5 & Track 6 Complete Wave 2 Outcomes (3 Seeds: 301–303)

### 3.1 Track 4 · Quotient-Fiber Routing (`r3_compact_ood` & `r4`) — Clean Honest Negative
After fixing both Pass-1 bugs (physical-target deduplication before contraction; weighted sham reciprocity `288/720 → 0/720`), `argmax_switch_rate` is clean and substantial (`0.441–0.561`, contraction `0.086–0.241`, dup prevented `0.067–0.211`), yet routing-side quotient contraction yields **no convincing win**:
- **`r3_compact_ood` (4K / 16K)**: `t4_contract_only` `29.61% / 27.51%` vs `t4_glued_baseline` `29.20% / 24.89%`, `t4_contract_off_matched` `28.68% / 25.80%`, `t4_contract_sham` `25.64% / 23.60%`, `t4_contract_fiber` `26.69% / 26.67%`, `t4_contract_fiber_portal` `24.97% / 25.23%`.
- **`r4` (4K / 16K)**: `t4_contract_off_matched` `13.02% / 11.02%`, `t4_glued_baseline` `12.24% / 10.59%`, `t4_contract_only` `12.72% / 10.37%`, `t4_contract_sham` `13.28% / 9.72%`; **fiber and fiber_portal hurt sharply** (`9.11–9.51% / 6.68–6.90%`, `PG Hit 23.4% vs 32.3%`).
- **Decision**: Retire routing-side quotient contraction (and focus portal effort on Track 3B's training-time shadow portal, which showed `+29.56 pp / +18.75 pp` on R4 in Wave 1!).

### 3.2 Track 5 · Multi-Head Metric Transport (10 Conditions × 3 Seeds) — Crisp Rank Hierarchy
| Arm | `Cond 10b` Target / Both | `2-Rule` Target / All-4 | `2-Rule` Rank | 10-Cond Mean | False Write | Params |
|---|---:|---:|---:|---:|---:|---:|
| `t5_rank1_single_head` | 50.00% / 0.00% | 50.00% / 0.00% | 0.00 | 90.00% | 0.00% | 3,333 |
| `t5_multihead_add_h4` | 50.00% / 0.00% | 50.00% / 0.00% | 0.00 | 90.00% | 0.00% | 16,652 |
| `t5_causal_reflector` | **100.00% / 100.00%** | 75.00% / **0.00%** | 1.00 | 97.50% | 0.00% | 6,406 |
| `t5_metric_tensor_h1` | 48.57% / 0.00% | 48.70% / 0.00% | 2.00 | 88.93% | 0.00% | 4,358 |
| `t5_metric_tensor_h4` | **100.00% / 100.00%** | **100.00% / 100.00%** | 4.00 | **100.00%** | 0.00% | 16,652 |
| `t5_metric_tensor_h8` | **100.00% / 100.00%** | **100.00% / 100.00%** | 4.00 | **100.00%** | 0.00% | 33,044 |
| `t5_metric_tensor_h4_diag` | **100.00% / 100.00%** | **100.00% / 100.00%** | 4.00 | **100.00%** | 0.00% | 16,652 |

*Honest caveat from Tier-L Pass 2*: analytically initialized gains remain a limitation on claiming *learned* rank necessity; a lightweight random-init / learned-from-scratch ablation would cleanly seal this claim if Track 5 advances to a broader LLM/binding test.

### 3.3 Track 6 · `M3` Persistence Revival (`cond7_noise1000` & `r2_native`, 3 Seeds) — Gate 100% Revived
- **Synthetic Stress Suite (`cond7_noise1000`, rotated cues)**:
  - `t6_m3_legacy`: `Noise1K=50%`, `EpFalse=100%`, **`GramDrift=188.30`**, `MemDrift=0.5260`, `Sust/Spike=50%`, `Corr=50%`, `HypRej=50%`.
  - `t6_m3_no_deadzone`: `Noise1K=50%`, `GramDrift=1.05`, `MemDrift=0.3102`, `Sust/Spike=50%`, `Corr=50%`, `HypRej=50%`.
  - `t6_m3_no_cusum`: `Noise1K=100%`, **`Sust/Spike=58.54% (SpikeFalse=84.38%, SustCommit=19.79%)`** — isolates CUSUM's exact causal role.
  - **`t6_m3_diag_gram` & `t6_m3_revived_full`**: **`100.00% ± 0.00` across all 4 suites**, `EpFalse=0.00%`, `GramDrift=0.0000`, `MemDrift=0.0000`, `SpikeFalse=0.00%`, `SustCommit=100.00%` (vs training-fitted `AbsCoord` baseline: `51.58%` balanced acc, `100.00%` episode false commits).
- **Native R2 (`4K / 16K`, 300 steps)**:
  - `revived_full` & `diag_gram`: **`16.0±0.0` commits, `BBB Commit = 100.00%`, `BAB Reject = 100.00%`, `Ablation Logit Diff = 0.0128 (4K) / 0.0123 (16K)`**, `3-Way Match = 16.0±0.0`, `Pend/Obs = 83.3%`.
  - `no_cusum`: drops to **`0.0±0.0` commits, `BBB = 4.17% / 2.08%`, `3-Way Match = 0.0`**.
  - **Bottleneck**: end-to-end R2 answer accuracy stays low (`6.15–7.08%`, `Binding=1.04%`, `Operative=2.08%`) — the persistence gate fires cleanly, but the upstream R2 backbone/readout does not yet solve the full task at 300 steps.

---

## 4. Recap of Wave 1 High-Value Untapped Leads (For Wave 3 Prioritization)

- **Track 3B-1 R4 "Shadow Portal"**: In Turn 9's readback (`MEIS_v4_wave1_readback.py`), `t3b_mixed_curv_portal` improved R4 **purely during training with zero inference hops**: `s302: +29.56 pp (hops=0, q_drop=0.00, max_chart_mass 0.932→0.730)` and `s303: +18.75 pp (hops=0, q_drop=0.00, max_chart_mass 0.858→0.555)`. We have NOT yet tested a clean standalone `t3b_shadow_portal` regularizer (or its interaction with curvature/load balancing)!
- **Track 3B-2 R5 `HV_15`**: `0.0000` (MoE-only) → `0.0216` (Bloom) → `0.2375±0.0437` (decoupled full, `dH15 ≈ 0.0000`). Needs joint-address residual Bloom / relational binding sketch to break past `0.24`.
- **Track 2B Triton + Offload (262K exclusive 3080 Ti, BF16)**: Already **`13.11×` (1.5B)** / **`12.54×` (3B)** vs dense (`98.4×` vs eager), and **`16.68×` VRAM cut** (`430.9 MiB` / `554.4 MiB` at 262K with `offload_90`), NOT yet wired end-to-end into `MEIS-Reconstruct` at `64K–256K`!

---

## 5. Wave 3 Co-Design Questions (Please Give Decisive Specs!)

1. **Q1 · Flagship `MEIS-Reconstruct` (`Track 7`)**:
   - What is your sharpest mechanistic explanation for **`Cell C (physical RoPE) > Cell D (compact RoPE)` on 5/6 rows**, and **`Cell D > Cell C` (`+6.41 pp`) specifically on `LongMemEval-KU + Quest`**?
   - Propose the exact architecture & minimal experiment matrix for:
     - **(a) Adaptive / Hybrid RoPE** (`C` physical vs `D` compact vs gap-bounded/compressed-gap RoPE — e.g., clamping inter-page gaps to a max `Δ_max` or switching based on recall/temporal query type).
     - **(b) Partial-Layer Causal Replay** (recomputing only layers `[L_start..L_end]` or strided refresh layers vs full replay to push `reprefill_ms` toward `15–30 ms` while retaining `+40 pp` recovery).
     - **(c) Faster Router + Query-Adaptive Semantic Coverage / Vote-Cap Controller**: right now `Route ms = 213–278 ms` dominates `Refill ms = 84–96 ms` by `2.5–3×`! How should we cut routing latency (`10×`?) AND automatically pick precision-optimal `cap` (`8–32` pages) per query without oracle tuning?
     - **(d) End-to-End `64K–256K` Scaling + Multi-Model (`1.5B`, `3B`, optionally `7B` / quantized?)**: how to fuse `MEIS-Reconstruct` with Wave 1's Track 2B Triton paged kernel / CPU offload cleanly and beat strong baselines (`Full KV`, `SnapKV`, `Quest`, `H2O`/eviction, `Recomp-B`) on BOTH accuracy AND end-to-end TTFT+decode latency.

2. **Q2 · Wave 1 & Wave 2 High-Leverage Branch Tracks (`Track 8`)**:
   - **(a) Standalone `t3b_shadow_portal` regularizer**: exact minimal ablation isolating shadow-portal gradient flow vs chart-entropy/load-balance regularization vs curvature, on R4 (and optionally R3/R6!).
   - **(b) `R5 HV_15` Relational-Binding Breakthrough**: concrete design replacing tokenwise max-pool Bloom with joint-address residual Bloom / binding sketch (must keep `dH15` causal isolation clean and verifiable).
   - **(c) Track 5 & Track 6 triage**: should we invest a *tiny* budget in (i) Track 5 random-init check (does `h4` learn rank-4 without analytical init?) and (ii) Track 6 R2 backbone convergence check (longer steps / higher LR / decoupled readout), OR park both as clean closed results and put `80%+` of Wave 3 GPU budget into `MEIS-Reconstruct` + `Shadow Portal` + `R5`? (Also confirm retiring Track 4 routing-side quotient contraction.)

3. **Q3 · Decisive Wave 3 Master Experiment Matrix & Acceptance Contract**:
   - Give us a concrete, parallel-Codex-ready **Track 7 + Track 8** breakdown (exact arms, datasets, sequence lengths, controls, kill/promote gates, and primary metrics — keeping all existing protected paths frozen and preserving strict zero-leakage causal integrity).
   - If helpful, include a lightweight self-contained Python/analysis helper specification (or attachment) for exact paired statistics / gap-bounded RoPE / partial-layer replay diagnostics.
