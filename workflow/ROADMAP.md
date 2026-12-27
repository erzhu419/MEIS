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
| **Gate 2 (Phase II)** | Exact 2-Block serial end-to-end token competition (`A0/A1/A2 laNSA/A3 Residual/A4 ReMapKV/A7 Slot Resolver`) at 4K + 16K. **Turn-5 3-Seed 4K Pilot + 30-Shard Mechanistic Ablation Wave (`6f41c6e`, 66/66 shards, 3,000 cosine steps, `B=4`, `2,048` fresh pairs/seed, `0` Triton fallbacks)**: **(1) `standard_revision` (`C1, η=0`)**: **`A4 = 96.09%`** vs `A3 94.08%` (`+2.02 pp`, 95% CI `[+1.21, +2.83]`), `A2 92.46%` (`+3.63 pp`, `[+1.60, +5.66]`), `A7 81.27%` (`+14.83 pp`), `A0/A1 0.00%`; `D_col = 0.092 vs 0.144` (`-36.2%`), `unrelated_degradation = -0.02 pp`. **(2) `residual_contention` (`C1B, η=1`, `contention_valid=True`, `min_serial_local=99.80%`)**: **`A4 = 94.38%`** (`94.7, 94.4, 94.0`) vs `A3 90.04%` (**`+4.35 pp`, 95% CI `[+3.50, +5.19]`**), `A2 85.19%` (**`+9.20 pp`, `[+4.08, +14.31]`**), `A7 85.35%` (`+9.03 pp`), `A0/A1 0.00%`; `NuisTot = 0.070 vs 0.740/seq` (**`10.6×` lower than A3, `38×` vs A7, `60×` vs A2**), `D_col = 0.125 vs 0.187` (`-33.2%`), `lexical_distractor = 95.05% vs 88.41%` (`+6.64 pp`), `modality_only = 96.61% vs 91.41%` (`+5.20 pp`), `plateau = T/T` on 3/3 seeds. **(3) 30-Shard Mechanistic Ablations (`seeds 11–13`, `2,048` pairs)**: `B1 (C1, lr=1.0) = +2.16 pp [+0.97, +3.36]`, `B2 (C1, lr=0.15) = +1.86 pp [-0.77, +4.48]`, **`B3 (C1B, lr=1.0) = +5.45 pp [+3.36, +7.54]`**, **`B4 (C1B, lr=0.15) = +5.88 pp [+2.26, +9.49]`** — proving `local_lr` is NOT a confounder (`<0.9 pp`) while pre-calibrated backbone (`C1B`) is the causal moderator; `ISO (A3 --isolate-local-qkv)` drops to `83.19%` (`NuisTot = 1.751`), `CVA (A3 --centered-va-loss)` collapses to `23.06%`. **(4) 16K `B=4` End-to-End Preflight on `jtl110gpu` & `jtl110gpu2` (`RTX 3080 Ti 12 GiB`)**: ALL 4 serial arms (`A2, A3, A4, A7`) PASS at `2.64–2.83 GB` peak VRAM (`21.5–23.0%` of 12 GiB) with `0` fallbacks. **Next**: 3-seed 16K `B=4` Pilot (`seeds 11–13`, pooled across `4× RTX 3080 Ti`) to test 4K ceiling hypothesis before Turn-6 Web review & 5-seed confirmation (`seeds 21–25`). | Beat strongest eligible `A2/A3/A7` across paired training seeds on the **same route** at 4K & 16K: Quality ($\ge +5$ pp paired 32-bit exact, 95% CI $>0$, $\le 2$ pp collateral, $\le 1$ pp local-probe non-inferiority in contention) OR Efficiency (within $1$ pp non-inferiority, $\ge 15\%$ latency drop). | **4K 3-SEED PILOT + 30-SHARD ABLATIONS DONE → 16K 3-SEED PILOT → TURN-6 REVIEW** |
| **Gate 3 (Stage 2)** | Two-shell Concentric `ReMapKV` (`A6`) vs. `A4` & `A5` on Global-Rule + Local-Churn stress | Beat `A4` by $\ge +3$ pp composite OR $\ge 30\%$ relative collateral-error cut (passing `no-salience` ablation) | HOLD |
| **Regime 2** | 1.5B–3B Pretrained Adapter on NoLiMa (`2502.05167`) & LongMemEval (`2410.10813`) vs. 6 controls | Only after Gate 2 passes at 16K | HOLD |

## 4. Negative-Result Memory (Do Not Repeat)
- **MEIS v1 LLM→PyMC translation** (`aeec2c0`): Orphan-last collapsed $3/3 \to 1/3$ under LLM translators; PR-7 and K $\sigma$-rules failed held-out validation. Do NOT reintroduce external discrete NL→PPL translation.
- **v2.0 Turn-4 lower-triangular WY & sigmoid gate floor** (`e817bdf`): Lower-triangular WY preserved stale bindings (`+1` instead of `-1`); sigmoid floor $\sigma(-0.35\times 8)=0.0573$ violated `<0.05` distractor gate; raw `LSE(0)=log C` saturated Core; raw `||Mk||_2` was non-identifiable under non-orthogonal keys; unrotated Quest envelope failed to bound RoPE logits and inflated $8\times$ under dense rotated queries; raw `||ΔM||_F^2` Option B was algebraically tautological with its own gate. Never reintroduce any of these.
