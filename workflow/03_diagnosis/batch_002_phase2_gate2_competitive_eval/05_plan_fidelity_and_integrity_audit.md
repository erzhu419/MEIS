# Batch 002 Tier-W Plan-Fidelity, Integrity & Cold-Start Root-Cause Dossier (Pre-Pilot Gate)

- **Project / Branch**: ReMapKV (MEIS v2.1.1) — `https://github.com/erzhu419/MEIS`, branch `meis-v2-concentric-kv`
- **Pushed Code `HEAD` Under Audit**: `cee87bec46e804a94e9cb8dbc58db33fa8b707ef` (Batch 001 verified baseline: `25597d13b78402a1087494fd2fa13ad25a3b4aba`; frozen MEIS v1 baseline: `master@aeec2c0`, **741/741 files untouched**)
- **Locked Blueprint**: `md/MEIS_v2_1_remapkv_plan.md` & `workflow/ROADMAP.md` (following GPT-6.3 Astra Pro Turn-2 `CONDITIONAL GO` in `reviews/20261227_1020_meis_v2_1_gpt63_astra_pro_review.md`)
- **Hardware / Runtime**: Local WSL Ubuntu-22.04, NVIDIA GeForce RTX 4060 Laptop GPU (8 GiB VRAM), PyTorch `2.8.0+cu128`
- **Purpose of This Tier-W Review**: Local forensic code/cheating/leakage/equivalence audits on Batch 002 are complete (`188/188` pytest passed, `16×` 4K CUDA speedup verified, `P0 = 0` on code & benchmark shortcuts). Before burning 2–3 GPU hours on the full 4K 6-arm 3-seed competitive pilot, a 6-minute 4K learning-curve canary revealed an exact-chance cold-start saddle point across **both** `A2 (laNSA)` and `A4 (ReMapKV)`. We completed four controlled RTX 4060 X-ray diagnostics identifying the exact four causes and pause here—without blind micro-patching—for deep analytical review and co-design of the cleanest, 100%-arm-fair Phase II training and architectural alignment before launching the live 4K pilot.

---

## 1. Completed Milestone Recap: Batch 001 (Gate 0 & Phase I Gate 1 — PASSED at `25597d1`)

All Stage-1 mathematical reference checks and Phase I address-isolated experiments passed an independent fresh `read-only` Codex `gpt-6.3-astra @ ultra` audit (`P0 = 0, P1 = 0`, 77/77 pytest passed):
- **Gate 0 (`remapkv/core.py`, `remapkv/tests/test_gate0_math.py`)**: FP64 corrected upper-triangular WY max error `7.11e-15` (`< 1e-10`); FP32 `2.38e-6` (`< 1e-5`); analytical vs. finite-diff `1.85e-9` (`< 1e-4`); per-element mixed-batch bitwise no-op on `(M, G)` preserving `-0.0`; exact bitwise causal Mode S; `f_sup(0) = 0`; guarded empty innovation `delta = 0`; exact linear residual simulator `7.99e-15`; single-write leverage identity `2.22e-15`.
- **Gate 1 (`remapkv/benchmark.py`, `remapkv/phase1_experiment.py`, `remapkv/runs/phase1_gate1/gate1_S_full.json`)**: CUDA RTX 4060, 4K tokens, 128 pages, 3 seeds × 2,048 fresh pairs = 6,144 pairs:
  - Genuine randomized orthogonal init Step-0: **FAIL** (`0.83%` target, `0.00%` paired/interchange, `0/3` seeds).
  - Trained single-state `ReMapKV`: **PASS** (`100.00%` target, `99.9837%` paired & counterfactual interchange, `0.00 pp` collateral degradation, `100.0%` OOD aliases, `3/3` seeds; marked `gate1_initial_3seed_passed=true, gate1_confirmed=false` pending 5-seed confirmation).
  - Adversarial checks: single-coordinate decision stump max `65.63%` balanced accuracy (fails Gate 1), linear classifier `< 50%`, Mode W (`C=16`) lag-1 `6.25%` (correctly scoped as chunk-delayed), correlated keys `74.87%`.

---

## 2. Batch 002 Plan-Fidelity & Anti-Cheating Matrix (`HEAD = cee87be`)

| Component (`md/MEIS_v2_1_remapkv_plan.md`) | Status | Evidence & Exact Details |
| :--- | :--- | :--- |
| Exact 2-Block Serial 6-Arm Matrix (`A0/A1/A2/A3/A4/A7`) | **EXACT** | `remapkv/phase2_models.py`: shared NoPE sparse remote reader (`K=1` across heads) + local RoPE (`W=128`); `A3` & `A4` have byte-identical `state_dict()` and `resource_profile()`; `A2/A3/A4/A7` params within `2.95%` (`±8%` cap), all `1` serial recurrent + `1` serial sparse stage. |
| Raw 512-Token Vocabulary & 4-Byte (32-Bit) Payloads | **EXACT** | `remapkv/phase2_benchmark.py`: 2-token compositional XOR modality (`8` valid / `8` invalid pairs with identical token marginals), 2-token composite IDs (`64×64 = 4,096`), 4 random bytes (`256^4`) per page. |
| Payload-Independent Page Addresses & Routing (`P0-01`) | **EXACT** | Audited `0.0` exact delta in `addresses` and `route_logits` across all 6 arms at 4K & 16K under 1-byte and 4-byte payload swaps (`remapkv/tests/test_phase2.py`). |
| Zero Modality-Blind / Structural Benchmark Shortcuts (`P0-02`) | **EXACT** | All 11 conventional solvers (`<= 0.83%` primary paired, `0%` modality-only paired), rule-owner count attack (`0/768` paired, down from `95.31%`), and non-causal binomial clause-spacing change-point attack (eliminated via single joint-uniform timestamp sampling + hypergeometric floating distractor split: `single_alias_flip` rev `66.28% -> 6.54–7.23%`, paired `8.92% -> 0.78–1.07%`; `modality_only` paired `0.00%`; `lexical_distractor` paired `25.88% -> 2.49%`; `object_only` `65.97% -> 21.34%` uniform chance over ~4.7 matching clauses). |
| Strict Historical-Only KV Swaps & Controls (`P0-03`) | **EXACT** | `HistoricalKV` mask enforces `fork <= j < query_pos` inside visible window; active `near_fork` (`lag=32`) and `asymmetric_probe` controls verified distinct across `swap_post_fork_kv`, `swap_recurrent_state`, `swap_address_correction`. |
| 4K & 16K Long-Range Gradient Parity (`P1-01`) | **EXACT** | Long-horizon init for `A2` (`a_t in [0.9986, 0.99995]`) and `A7` (`write.bias = -4.5`); CUDA lag-1600 (4K) spread `26.92×`, lag-4000 (16K) spread `20.96×` (well below `100×`). |
| Full 15-Slice Stress Suite, Mode S Replay & `L-1` Cached Decode (`P1-03, P1-05`) | **EXACT** | All 15 slices implemented; `L-1` cached prefill retains all 128/512 pages; `offset_and_lag_sweep` covers every `offset mod C` across `C in {1, 4, 16, 32}` and all 8 lags; Mode S replay matches `core.py` reference. |
| 4K CUDA Performance Optimization Detour (§2D) | **EXACT** | `cProfile` + `CUDAGraph` (disabling redundant 4K checkpointing while preserving 16K checkpointing) delivered **16.07×** steady-state speedup on `A4` (`2,439 -> 151.8 ms/step`), **15.98×** on `A2` (`1,015 -> 63.5 ms/step`), **9.90×** on `A7` (`723 -> 73.1 ms/step`); `16/16` CUDA Graph equivalence tests passed (`< 1e-4` train, `< 1e-5` eval); `188/188` pytest passed. |
| **`L_addr` Objective Term (Plan §3.1.4)** | **DROPPED (CAUSED COLD-START STALL)** | `remapkv/phase2_experiment.py` implemented only `route_only` (`task + route`) and unweighted `route_plus_event` (`task + route + 0.5*BCE`), omitting both candidate-balanced event weighting and §3.1.4's $\mathcal{L}_{\text{addr}}$. |
| **`A3`/`A4` vs. `A2` Internal Mixer Parity** | **MODIFIED / UNINTENDED ASYMMETRY** | `A2` received full 128-dim `write(context)` + unnormalized `v` + `read_norm = RMSNorm(32)`. `A3`/`A4` received only a 32-dim per-head shared `admission` MLP (1/4 channel visibility) + unit-normalized `v` + NO `read_norm`. See Section 4 diagnostics for the severe quantitative impact (`562–596` false writes vs. `4`, and `34×` smaller `||droute||`). |
| Isolated 512-Token Sanity Check `short_control_batch` (`P1-02`) | **MODIFIED (P2 NON-BLOCKING)** | Lookup shortcut fixed (`0/128` paired; all 4 serial arms `A2=99.22%`, `A3=75.00%`, `A4=97.66%`, `A7=93.75%` under hard `K=1` raw eval). Independent audit noted a set-complement elimination solver requiring full 10-clause XOR decoding + tracking 3 unrelated bindings; downgraded to P2 because `short_control_batch` is isolated from `--pilot`/`--confirm` (strictly rejected with exit code 2). |
| Stage 2 (`A5/A6`, Gate 3), Quest, Fetch-Skipping, Regime 2 | **DEFERRED (HOLD)** | Properly held until Gate 2 passes at 4K + 16K. |

---

## 3. Verified 4K Resource Parity & Measured CUDA Decode Latency (`cee87be`)

Measured on RTX 4060 Laptop GPU (`seq_len = 4096`, `128` pages, `B = 1`, `128` decode steps via `torch.cuda.Event`, `standard_revision` smoke ledger `smoke_standard_revision_route_only_4096.json`):

| Arm | Trainable Params | Persistent State (FP32 B) | Remote Read/Tok (B) | Total Logical Read/Tok (B) | Est. Decode FLOPs | Measured CUDA `ms/tok` | Train/Eval Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A0` (`nsa_only`) | 539,008 | 0 | 81,920 | 2,025,472 | 1,007,616 | `1.950` | 525 MiB |
| `A1` (`parallel_gdn_nsa`) | 606,509 | 16,384 | 81,920 | 2,314,932 | 1,166,592 | `3.163` | 627 MiB |
| `A2` (`lansa_gdn_nsa`) | 540,973 | 16,384 | 81,920 | 1,921,716 | 969,984 | **`2.526`** | 625 MiB |
| `A3` (`residual_remap`) | 541,090 | 32,768 | 81,920 | 1,947,392 | 1,010,603 | `2.950` | 625 MiB |
| `A4` (`remapkv`) | 541,090 | 32,768 | 81,920 | 1,947,392 | 1,010,603 | `2.980` | 625 MiB |
| `A7` (`slot_resolver`) | 556,933 | 32,768 | 81,920 | 2,001,940 | 1,009,920 | **`2.432`** | 903 MiB |

*(Note on Gate 2 Route: Because `A4` pays a per-16-token Cholesky support solve (`2.98 ms/tok` vs. `2.43–2.53 ms/tok` for `A7/A2`), `A4` will NOT win the Efficiency Route at 4K; Gate 2 will hinge strictly on the **Quality Route**: `>= +5 pp` paired 32-bit exact accuracy over strongest eligible `A2/A3/A7`, 95% CI `> 0`, `<= 2 pp` collateral degradation.)*

---

## 4. Empirical Cold-Start Diagnostics & Root-Cause Evidence (RTX 4060, `cee87be`)

### 4.1 Probe A — Cold-Start 4K Canary (`seq_len=4096, B=4 pairs, steps=500, lr=2e-3`, 256 eval pairs)

| Supervision | Arm | Time | `route_loss` (step 0 -> 250 -> 500) | `task_loss` (0 -> 500) | Page Acc `(C / R / Paired)` | 32-Bit Exact Paired |
|---|---|---:|---|---|---:|---:|
| `route_only` | `A2` | 71.0s | `5.04 -> 4.88 -> 4.86` | `5.78 -> 5.57` | `0.4% / 1.2% / 0.0%` | `0.0%` |
| `route_only` | `A4` | 126.7s | `5.06 -> 4.87 -> 4.86` | `5.79 -> 5.57` | `0.0% / 0.8% / 0.0%` | `0.0%` |
| `route_plus_event` (unweighted) | `A2` | 68.5s | `5.04 -> 4.86 -> 4.86` | `5.78 -> 5.55` | `0.4% / 0.8% / 0.0%` | `0.0%` |
| `route_plus_event` (unweighted) | `A4` | 124.8s | `5.06 -> 4.86 -> 4.86` | `5.79 -> 5.57` | `0.0% / 0.0% / 0.0%` | `0.0%` |

Both `A2` and `A4` remained at exact uniform chance (`ln(128) = 4.852`, `ln(256) = 5.545`).

### 4.2 Probe B — Controlled 512-Token Ablation Cascade (`generate_batch(seq_len=512), B=16 pairs`, 128 fresh hard `K=1` eval pairs)

| Diagnostic Condition | Arm | Steps | `route_loss` | `ev` / Gate Quality | Hard-Eval Page `(C / R / Paired)` | Hard-Eval 32-Bit Paired | Key Mechanism Finding |
|---|---|---:|---:|---|---:|---:|---|
| 1. `route_only` (`lr=3e-3`) | `A2` | 400 | `2.82 -> 2.78` | `pos/neg=0.116/0.118` | `4.7% / 5.5% / 0.0%` | `0.0%` | Gate never differentiates (`ln(16)=2.773`). |
| 2. Balanced `ev (pw=50)` | `A2` | 400 | `2.82 -> 2.78` | **`0.983 / 0.022`** | `3.9% / 5.5% / 0.0%` | `0.0%` | **Write gate learned to 98.3%, yet `route_loss` STILL frozen at `ln(16)`!** |
| 3. `short_control_batch` (`4 aliases, 1 rel`), NO `alias` loss (`ev_bal` only) | `A2` / `A4` | 500 | `A2: 0.96`, `A4: 2.78` | `ev` learned | **`A2: 68.0/71.1/52.3%`**, `A4: 7.0/9.4/0.0%` | `0.0%` | `A2` escapes saddle on 4 keys; `A4` stays stuck. |
| 4. Full `512` (`48×64=3,072` keys) + `ev_bal` + lexical `QK` alignment | `A2` | 900 | **`2.82 -> 0.998`** | `ev=0.0035`, `neg_max=-2.05` | **`62.5% / 64.8% / 44.5%`** | `0.0%` | Phase transition ignites at step ~400 once `sum_neg < 0.3` and `q·k > 0.9`! |
| 4b. Same (`ev_bal + QK`) | `A3` / `A4` | 700–900 | `2.78` / `2.77` | `ev=0.0005` (`A4`), `qk=0.027` | `A3: 6.2/3.9/0%`, `A4: 4.7/8.6/0%` | `0.0%` | **`A3`/`A4` stay at `ln(16)` despite LOWER `ev` and `qk` loss than `A2`!** |
| 5. **Full `512` + `ev_bal` + Self-Supervised Lexical `L_addr (QK + VA)`** (`soft_routing=True` in train, **hard `K=1` raw eval**) | **`A2`** | 500 | **`2.82 -> 0.171`** | **4 / 15,986 FP (`max_neg=0.55`)** | **`82.0% / 92.2% / 78.1%`** | **`0.0%`** | **Saddle point 100% broken for all 3 arms!** |
| 5b. Same (`ev_bal + QK + VA`) | **`A3`** | 500 | **`2.80 -> 0.700`** | **596 / 15,986 FP (`max_neg=+11.03`)** | **`78.9% / 84.4% / 68.8%`** | **`0.0%`** | False writes hit `REC_OPEN` (`tok=1`) & filler! |
| 5c. Same (`ev_bal + QK + VA`) | **`A4`** | 500 | **`2.80 -> 0.447`** | **562 / 15,986 FP (`max_neg=+11.71`)** | **`78.1% / 82.0% / 68.8%`** | **`0.0%`** | `A4` beats `A3` route loss (`0.447` vs `0.700`), but hurt by 562 FPs! |

### 4.3 Probe C — Internal State & Gradient X-Ray (Why `A3`/`A4` Lagged `A2`)

1. **Bilinear Saddle Point ($\mathbb{E}[\nabla W_K] = \mathbb{E}[\nabla W_V] = 0$)**: In `RecurrentMixer._context`, binding clauses place `(alias, rel)` at conv offsets `(0, 1)` while queries place `(alias, rel)` at conv offsets `(1, 2)`, and `v(id1, id2)` vs. `a_b(id1, id2)` use independent random projections. Across `3,072` `(alias, rel)` keys × `4,096` `(id1, id2)` composite IDs with loss on only 2/4,096 tokens, both first-order gradients have zero expectation until one factor aligns. Purely self-supervised lexical `L_addr` (`QK` matching identical `(alias, rel)` tokens + `VA` matching a clause's `(id1, id2)` tokens to the archive header containing `(id1, id2)` — using **zero** gold query, world, or modality labels) broke the saddle point in < 250 steps across ALL tested arms (`A2`, `A3`, `A4`).
2. **Unintended `admission` Visibility & Readout Scale Handicap on `A3`/`A4`**:
   - Step-0 initialization norms: `||remote_q|| = 6.87`, `A2 ||corr|| = 3.49` (`||g_qkv|| = 0.555`), vs. `A3/A4 ||corr|| = 0.348` (**10× smaller**, `||g_qkv|| = 0.061–0.102`), `A7 ||corr|| = 0.080` (`||g_qkv|| = 0.0069`).
   - Step-250 X-ray (`A2` vs. `A3`): `A2` had `||M|| = 61.69, ||dM|| = 16.06, ||corr|| = 45.08, ||droute|| = 0.0740, ev_logit(neg_max) = -2.05`; `A3` had `||M|| = 4.71, ||dM|| = 1.04, ||corr|| = 1.75, ||droute|| = 0.0022` (**34× smaller!**), `ev_logit(neg_max) = +9.52`.
   - On `A4` without `VA` alignment, `||corr||` collapsed from `6.78 -> 0.011` (`600×` shrinkage) during early noisy steps because `q_tilde = remote_q(z) + corr` minimized random-noise entropy by zeroing `out.weight`.
   - In Probe B.5, `A3`/`A4` suffered **562–596 false-positive writes** (`max_neg_logit = +11.71`, notably on archive `REC_OPEN` token `1`!) vs. **only 4** (`+0.55`) on `A2`. Root cause: `A2` (`write = Linear(128, 4)`) and `A7` (`write = Linear(128, 4)`) inspect all **128** context channels, whereas `A3`/`A4` (`admission = MLP(32+3 -> 32 -> 1)`) was shared across heads and saw only **32** channels/head (1/4 of depthwise conv channels).
3. **4-Byte (32-Bit) Payload Copy Bottleneck Across ALL Arms (`task_loss = 5.56 = ln(256)` even at `92.2%` page routing!)**:
   - In `NoPESparseRemotePlusLocalAttention._remote`, the **same** corrected query `q_tilde` both (i) scores `q_tilde @ a_b` across 4,096 zero-mean random `(id1, id2)` directions and (ii) attends inside the fetched 16-token page via `q_tilde @ (k + role)` to extract 4 independent 256-way bytes at slots `4..7`.
   - In `short_learning_check`, all 4 arms achieved `75–99%` 32-bit exact accuracy **only** because `oracle_copy_check` pretrained the shared non-recurrent byte-copy reader on 40,960 all-page examples (+ 50-step byte-match warmup) before routing training! Without shared copy warmup (or far more copy examples), `task_loss` stayed flat at `ln(256)` across `A2`, `A3`, and `A4` alike.

---

## 5. Questions & Concrete Candidate Paths for GPT-6.3 Astra Pro Review

Please act as a strict but constructive senior research architect and evaluate **both** scientific fairness (zero bias toward `A4`, zero leakage, strict fidelity to our locked v2.1.1 thesis) and experimental tractability on our single RTX 4060 (8 GiB, ~1–3 hr per 4K multi-seed pilot):

1. **Question 1 — Fixing the Unintended `A3`/`A4` Architectural Asymmetries Fairly**:
   - Giving `A3`/`A4` a full-width context projection into `admission` (e.g., `Linear(128, 4*d_a)` trunk + per-head `(f_sup, s_resp, delta)` scalars, matching `A2`/`A7`'s 128-dim visibility while keeping params within `±3%` of `A2` and `A3 == A4` identically) and adding `read_norm` (`RMSNorm(32)`) on `A3`/`A4` (and optionally `A7`) to match `A2`'s `read_norm`:
   - **Audit check**: Is this strictly restoring architectural parity (removing an accidental implementation handicap in `phase2_models.py`), or does adding `read_norm` conflict with any theoretical property of `ReMapKV` (note: in Gate 0 / linear analysis, `RMSNorm` is a scalar rescaling per head, or we can alternatively test a learnable per-head output gain / unnormalized `v` vs. `read_norm`)? What about `A7`'s `||corr|| = 0.080` (`write.bias = -4.5`)?

2. **Question 2 — Choosing the Cleanest, 100%-Arm-Symmetric Cold-Start Training Protocol (Propose ≥2 Concrete Paths & Recommend Best)**:
   - **Path A (Two-Stage Pretrain-Then-Compete — Mirroring Real Pretrained LLMs)**:
     - *Stage 1 (Shared Non-Recurrent Reader & Embedding Warmup — Identical Checkpoint Loaded Into All 6 Arms)*: Train ONLY the shared non-recurrent embedding + archive encoder + NoPE sparse reader + 4-byte payload head on **direct-ID archive lookup queries** (`[QUERY_OPEN, id1, id2, QUERY_CLOSE] -> fetch matching page & copy 4 bytes`, zero alias/revision/recurrent involvement, zero oracle!). This mirrors a real pretrained LLM that already knows how to read/copy tokens and embed IDs before learning recurrent memory revision.
     - *Stage 2 (Competitive Phase II Training — Pure `task + route` or `task + route + balanced_event`, Identical Across All 6 Arms)*: Load the exact same Stage-1 non-recurrent weights into `A0/A1/A2/A3/A4/A7` (with freshly seeded recurrent modules) and train end-to-end on the full Phase II mix!
   - **Path B (Single-Stage End-to-End With Locked-Plan §3.1.4 Objective)**:
     - Train from random init in one stage using `L_task + lambda_r * L_route + lambda_a * L_addr(self-supervised lexical QK + VA) + lambda_e * L_ev(candidate-weighted)` identically across all recurrent arms (`A1/A2/A3/A4/A7`), plus dense all-page copy auxiliary loss on non-query archive tokens (or higher `task` weight / 1,500–2,000 steps) so 4-byte copying converges in the same run.
   - **Path C (Hybrid: Path A Shared Reader Warmup + Path B §3.1.4 Objective Ablated Against `route_only` Stage 2)**:
     - Use Stage-1 direct-ID archive lookup warmup to solve the 4-byte copy + `a_b` representation cleanly with zero oracle, then test BOTH `route_only` (can Stage 2 escape the `QK` saddle point once `a_b` and 4-byte copying are already warm?) AND `route_plus_event_plus_addr` on 4K!
   - **Which path is scientifically cleanest and most defensible against skeptical NeurIPS/ICLR reviewers (especially regarding zero leakage, zero unfair advantage for `A4`, and fair competition for `A2`, `A3`, `A7`)?**

3. **Question 3 — Shared `q_tilde` Tension in 4-Byte Positional Copying**:
   - Even with `92.2%` page routing accuracy, `task_loss` stayed at `ln(256)` across `A2`, `A3`, `A4` because `q_tilde` must encode 4,096 random `(id1, id2)` directions for coarse routing `q_tilde @ a_b` while ALSO attending sharply to fixed byte slots `4..7` via `q_tilde @ (k + role)`.
   - Does Stage-1 direct-ID archive lookup warmup resolve this cleanly **while keeping exact same-score-space `q_tilde`** (by teaching `remote_q(QUERY_CLOSE)` a constant byte-slot component orthogonal to the `(id1, id2)` address subspace), or is there an architectural flaw in reusing the same `q_tilde` for random-ID page matching AND fixed-slot 4-byte extraction?

4. **Question 4 — Honest Strategic Check on Gate 2 Viability**:
   - Look closely at Probe B.5 (`512` tokens, 500 steps): `A2 = 78.1%` paired page vs. `A4 = 68.8%` (with 562 FPs). Once `A3/A4`'s 562-FP admission handicap is fixed, **where specifically should `A4 (ReMapKV)` genuinely beat `A2 (laNSA)`, `A3 (residual)`, and `A7 (slot resolver)` at `4K` and `16K`?**
   - Specifically: at `4K` and `16K` (`standard_revision` + `residual_contention` + `global_rule_plus_local_churn`), will `A4`'s **exact zero-leakage deadzone gate (`sum_neg = 0.000` vs. `A2`'s `L × noncand`) + Gram-Cholesky support + dedicated side-channel isolating local RoPE queries** create a genuine `>= +5 pp` Quality Route advantage, OR is `A2` (`laNSA`) with balanced `ev` supervision already strong enough to saturate near `95–100%` on `single_alias_flip` (making our primary slice too easy to differentiate `A4` vs `A2` unless long-horizon distractor accumulation / `residual_contention` / sparse-supervision `route_only` separates them)? Give us your most ruthless, honest technical assessment!
