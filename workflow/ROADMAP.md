# Research Roadmap — ReMapKV (MEIS v2.1)

## 1. Ground-Truth Project Anchors (Anti-Compaction North Star)

- **Repository & Active Branch**:
  - Remote: `https://github.com/erzhu419/MEIS` (`git@github.com:erzhu419/MEIS.git`)
  - Active Branch: `meis-v2-concentric-kv` (branched from frozen MEIS v1 `master@aeec2c0`; NEVER modify frozen MEIS v1 code/paper directories `phase1_mvp/`..`phase5_evaluation/`, `paper/`, `paper1/`, `paper3/`, `paper_unified/`).
  - Active Implementation Package: `remapkv/` (PyTorch 2.8.0+cu128 on WSL RTX 4060 Laptop GPU 8 GiB VRAM, `/usr/bin/python3`).
- **Original Conception & Genesis Docs**:
  - Epistemological origin (Quine web of belief / Lakatos hard core + protective belt / minimal revision): `md/Claude_comment.md`, `md/MEIS_plan.md`, `md/SESSION_2026-04-25_to_2026-04-26.md` (MEIS v1 9-page paper `paper_unified/main.tex` proved encoding-invariance impossibility for two tested $\sigma$-normalization rule families under LLM→PyMC translation).
  - Neural-native KV pivot (`kv-cache-gemini` 4-turn dialogue + 3 user diagrams: concentric circles $R/r$ leverage, continuous gradient sphere, MAML gradient geometry): `md/kv_cache_gemini_dialogue.md` and `md/assets/kv_cache_gemini/fig{1,2,3}_*.png`.
  - Verified 2024–2026 literature audit & locked v2.1.1 implementation spec (GPT-6.3 Astra Pro Turn-2 `CONDITIONAL GO`): `md/kv_cache_literature_and_math_audit.md`, `md/MEIS_v2_1_remapkv_plan.md`, `reviews/20261227_0959_meis_v2_plan_gpt63_astra_pro_review.md`, `reviews/20261227_1020_meis_v2_1_gpt63_astra_pro_review.md`.
- **External Benchmark URLs (Verbatim)**:
  - **NoLiMa** (Modarressi et al., Feb 2025): `https://arxiv.org/abs/2502.05167` — literal-match-free long-context retrieval (Regime 2 only, HOLD until Gate 2 passes at 16K).
  - **LongMemEval** (Wu et al., ICLR 2025): `https://arxiv.org/abs/2410.10813` (V2 agentic benchmark `https://arxiv.org/abs/2605.12493`, kept distinct) — multi-session knowledge updates & temporal reasoning (Regime 2 only).
  - **BABILong** (Kuratov et al., NeurIPS 2024): `https://arxiv.org/abs/2406.10149` — long-context multi-hop state tracking in PG-19 distractors.
  - **RULER** (Hsieh et al., COLM 2024): `https://arxiv.org/abs/2404.06654` — synthetic variable tracking & multi-key NIAH.
- **Key Prior-Work / Baseline Anchors (Zero Bare Name-Drops)**:
  - **laNSA** (`https://arxiv.org/abs/2510.20787`): 1:1 interleaved Gated DeltaNet + Native Sparse Attention — **Primary full-package competitor (Arm A2)**.
  - **Recurrent Address Construction** (Zeng et al., `https://arxiv.org/abs/2611.01909`): Recurrent layers build downstream softmax queries in Qwen3.5/Granite4.0 (97–99% transplant redirect) — motivates our Conditional Residual Separation ($\operatorname{Im}(P_Q) \subseteq W_Q(\ker C)$) and counterfactual interchange interventions.
  - **ATTUNER** (`https://arxiv.org/abs/2609.36722`): Query-only adapters over frozen artifact KV caches — Regime 2 adapter baseline.
  - **LISA** (`https://arxiv.org/abs/2607.19358`): Linear + sparse hybrid with teacher-derived indexer supervision.
  - **MMLA** (`https://arxiv.org/abs/2606.28876`): Editable request-local memory with overwrite/protection tests & sparse fallback.
  - **Compute, Commit, Retrieve** (`https://arxiv.org/abs/2612.23920`): Prefill recurrent-to-KV commitment confound — controlled via independent post-fork contextual KV vs. recurrent state swaps in Phase II.
  - **Titans / MIRAS / ATLAS / Nested Learning (CMS/HOPE)**: `2501.00663`, `2504.13173`, `2505.23735`, `2512.24695`.
  - **Gated DeltaNet / GDN-2 / Q-Delta / Kalman Delta / Dual DeltaNet / Integral DeltaNet / SDG**: `2412.06464`, `2605.22791`, `2606.08804`, `2609.07816`, `2610.38578`, `2611.32063`, `2611.26637`.
  - **Native Sparse DeltaNet (NSD) / SDM / FwPKM / NSA / MoBA / Quest / SIEVE / Log-Linear / MesaNet / KV-MemNN**: `2612.30355`, `2607.07386`, `2601.00671`, `2502.11089`, `2502.13189`, `2406.10774`, `2612.40324`, `2506.04761`, `2506.05233`, `1606.03126`.

## 2. Central Scientific Thesis & Competing Hypotheses

- **Thesis (`ReMapKV`)**: A compact, selectively editable associative address state $(M, G)$ communicating through a dedicated query side-channel ($\tilde{q}_t = q_t + \gamma_t P_Q M \hat{q}_t$) reorganizes access to a large immutable NoPE token-level archive after contextual revisions — delivering rank-1-characterized **one-to-many leverage** ($\Delta m(q)$), **near-zero collateral damage** ($D_{\text{collateral}}$), **counterfactually verifiable causal attribution** ($\operatorname{do}(\Delta q_{\text{host}} \leftarrow \Delta q_{\text{donor}})$), and **superior accuracy–efficiency trade-offs** over interleaved `GDN → NSA` (`laNSA`, Arm A2), explicit residual query control (Arm A3), and equal-capacity alias resolvers (Arm A7) under matched serial stages, parameters, FLOPs, remote fetch budgets ($K=1$ shared across heads), and metadata byte accounting.
- **Competing Candidates Under Identical Budget**:
  - `A0`: Standard NSA-style sparse router (no recurrent state)
  - `A1`: Parallel `GDN + NSA` (output fusion only)
  - `A2`: Interleaved `GDN → NSA` (`laNSA`-style — primary full-package baseline)
  - `A3`: Explicit residual query control (exact same editable `(M, G)` as A4, differing ONLY in residual vs. side-channel topology)
  - `A4`: **Single-state `ReMapKV`** (Stage-1 primary model)
  - `A7`: Equal-capacity explicit alias table / learned resolver + identical sparse router (raw inputs in Phase II)
  - *(Stage 2 HOLD until Gate 2 passes at 16K)*: `A5` (2-state periodic CMS / random admission matched-plasticity) vs. `A6` (2-shell concentric `ReMapKV` for Gate 3).

## 3. Staged Milestones & Preregistered Kill-Switches

| Stage | Target | Pass Criteria / Hard Stop | Status |
| :--- | :--- | :--- | :--- |
| **Gate 0** | Mathematical reference (`remapkv/core.py`) + test suite (`remapkv/tests/test_gate0_math.py`) | FP64 WY err `7.11e-15` ($<10^{-10}$), FP32 `2.38e-6` ($<10^{-5}$), finite-diff `1.85e-9` ($<10^{-4}$), per-element mixed-batch bitwise no-op on `(M, G)`, exact bitwise causal Mode S, `f_sup(0)=0`, guarded empty `delta=0`, exact residual simulator `7.99e-15`, NoPE consistency | **PASSED (`Batch 001`, 77/77 tests, `P0=0`)** |
| **Gate 1 (Phase I)** | Address-isolated 4K counterfactual alias + global-rule benchmark (`remapkv/benchmark.py`, `remapkv/phase1_experiment.py`) | Genuine random-init Step-0 FAIL (`0.83%` target, `0%` paired/interchange, 0/3 seeds) → Trained PASS (`100.0%` target, `99.98%` paired & interchange, `100%` OOD, `3/3` seeds, 6,144 pairs); single-coord stump max `65.63%` bal-acc (FAILs Gate 1); linear `<50%`; Mode W `C=16` lag-1 `6.25%` (chunk-delayed only); correlated keys `74.87%` probe; 5-seed confirmation pending | **INITIAL 3-SEED PASSED (`Batch 001`, `P0=0, P1=0`)** |
| **Gate 2 (Phase II)** | Exact 2-Block serial end-to-end token competition (`A0/A1/A2 laNSA/A3 Residual/A4 ReMapKV/A7 Slot Resolver`) at 4K + 16K. **Stage 4B (`66dc685`) DECISIVE GO SIGNAL**: Fixed RNG-confound (`local_head` init order + matched $\eta \in \{0,1\}$), verified standalone Stage C1B joint calibration (`100.0%` remote copy, `99.61%/99.61%` local, SHA `6dd02648...`), and completed 2,000-step 4K canary (`1,024` fresh pairs) across ALL 3 conditions: **`matched_eta0`**: **`A4 = 79.79%`** vs `A7 63.57%` (`+16.21 pp`), `A3 57.81%` (`+21.97 pp`), `A2 30.18%` (`+49.61 pp`); **`matched_eta1`** (all arms `99.9–100.0%` local): **`A4 = 75.29%`** (`P(Y|H)=100.0%`, `loc=100%/100%`, `flip=0.0%`, `D_loc_swap=0.0073`, `nuis=0.05`) vs `A3 56.93%` (`+18.36 pp`), `A7 33.11%` (`+42.19 pp`), `A2 27.05%` (`+48.24 pp`); **`original_standard`**: **`A4 = 85.45%`** vs `A3 81.54%` (`+3.91 pp`), `A2 74.22%` (`+11.23 pp`), `A7 71.00%` (`+14.45 pp`). Active **Perf & Cluster Detour #2**: cross-cluster portable Triton fused scans (`A2/A3-A4/A7`) + multi-GPU `scheduler.py` sharding across `jtl110gpu2`/`jtl311linux`/`jtl110gpu`/`local`, followed by Turn-5 Web review & cluster-parallel 3-seed 4K pilot. | Beat strongest eligible `A2/A3/A7` across paired training seeds on the **same route** at 4K & 16K: Quality ($\ge +5$ pp paired 32-bit exact, 95% CI $>0$, $\le 2$ pp collateral, $\le 1$ pp local-probe non-inferiority in contention) OR Efficiency (within $1$ pp non-inferiority, $\ge 15\%$ latency drop). | **STAGE 4B PASSED → PERF/CLUSTER DETOUR #2 → TURN-5 PILOT GO** |
| **Gate 3 (Stage 2)** | Two-shell Concentric `ReMapKV` (`A6`) vs. `A4` & `A5` on Global-Rule + Local-Churn stress | Beat `A4` by $\ge +3$ pp composite OR $\ge 30\%$ relative collateral-error cut (passing `no-salience` ablation) | HOLD |
| **Regime 2** | 1.5B–3B Pretrained Adapter on NoLiMa (`2502.05167`) & LongMemEval (`2410.10813`) vs. 6 controls | Only after Gate 2 passes at 16K | HOLD |

## 4. Negative-Result Memory (Do Not Repeat)
- **MEIS v1 LLM→PyMC translation** (`aeec2c0`): Orphan-last collapsed $3/3 \to 1/3$ under LLM translators; PR-7 and K $\sigma$-rules failed held-out validation. Do NOT reintroduce external discrete NL→PPL translation.
- **v2.0 Turn-4 lower-triangular WY & sigmoid gate floor** (`e817bdf`): Lower-triangular WY preserved stale bindings (`+1` instead of `-1`); sigmoid floor $\sigma(-0.35\times 8)=0.0573$ violated `<0.05` distractor gate; raw `LSE(0)=log C` saturated Core; raw `||Mk||_2` was non-identifiable under non-orthogonal keys; unrotated Quest envelope failed to bound RoPE logits and inflated $8\times$ under dense rotated queries; raw `||ΔM||_F^2` Option B was algebraically tautological with its own gate. Never reintroduce any of these.
