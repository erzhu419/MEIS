# Turn-11 Milestone Breakthrough & Adversarial Audit Request — Option 2a Probes 1–4c (`NoPEPageRouter` on Frozen `Qwen2.5-1.5B-Instruct`)

- **Repository / Branch**: `https://github.com/erzhu419/MEIS` · branch `meis-v2-concentric-kv`
- **Context Since Turn-10 (`4d96a93`)**: After Turn-10 ratified the stop-loss on the v5.2.2 pre-RoPE `top_k=4` adapter interface, the user opted to explore **Option 2a** (a bounded mechanistic bridge on real pretrained `Qwen2.5-1.5B-Instruct`) before closing the code stage. Rather than modifying any production `remapkv/` files (zero diffs in `remapkv/core.py`, `remapkv/phase2_benchmark.py`, `remapkv/regime2/*.py`, or frozen MEIS v1), we ran a strictly staged sequence of diagnostic probes (`Probes 1, 2, 2b, 3, 4, 4b, 4c`), archiving **every exact runner script and raw JSON** under `remapkv/runs/regime2_stage0a/option2a_probes_s79/`.

---

## Executive Summary: Two Negative Controls + One Major Architectural Breakthrough

1. **Probes 1 & 3 Confirmed Turn-10's Stop-Loss on Pre-RoPE `top_k=4` Surgery (`W_K` LoRA Alone Still Fails)**:
   - Even after adding pre-RoPE `W_K` LoRA (`r=16` and `r=32`), expanding train vaults to 274 disjoint single-token nouns, removing the rank-7 bottleneck (`READ_RANK=32`), breaking the `0×0` bilinear saddle point with quasi-NoPE tail initialization (`B_K = 0.5`), and aligning `key_bias`/`q_bias`, **all 7 `top_k=4` pre-RoPE runs (`P1a..P1d`, `P3a..P3c`) scored `0.0%–3.1%` on unseen `dev` pairs (and `0.0%–12.5%` even on `in_dist_train`)**.
   - **Root-cause diagnosis**: Under `top_k=4` hard-`amax` page scoring (`rope_adapter.py:276`), (i) hard `amax` over 384 head-token pairs per page routes gradients to high-norm template tokens (`"Locker"`, `"->"`) rather than the distinguishing vault token, and (ii) `top_k=4` admits contradictory `init_page` / stale archive pages alongside `gold_page` (`P3c` reached `37.5%` late-8 `top_k=4` hit rate on `rev` yet only `3.1%` exact generation).
2. **Probes 2 & 2b Proved Token-Level Chunkwise WY Breaks the 4K Writer Bottleneck**:
   - Replacing `BLOCK=32/8` bag-of-words mean pooling (which Turn-10 showed mixes both competing vaults inside `[8, 16)`) with exact **token-level chunkwise WY (`core.mode_w_chunk_wy`, `C=64`)** + RMSNorm + mild sparsity (`0.02 * mean(alpha)`) on the exact same 4 seen evicted 4K pairs (`A1/A2 = 0/4, 1/4`) drove loss to `0.0003` and **`100% (4/4)` paired exact** (`zero=0%, swap=0%`), spontaneously learning `7.5×` token selectivity (`alpha_confirmed = 0.746` vs `alpha_post_filler = 0.099`) without write-level supervision (`fresh_rebind = 0/4` on 4-pair overfit due to small-panel code memorization).
3. **Probes 4, 4b & 4c Achieved the Breakthrough — Mirroring Native Phase II's Dedicated `NoPESparseArchiveRouter` (`top_k=1`) Directly on Frozen `Qwen2.5-1.5B-Instruct`!**
   - Instead of fighting 28 layers of frozen RoPE `W_K` with hard-`amax` `top_k=4` scoring, we attach a lightweight **Dedicated Layer-12 Shared-Subspace `NoPEPageRouter`** (`d_state = 64`, ~0.4M params):
     - **100% Frozen `Qwen2.5-1.5B-Instruct` & 100% Immutable Prefix KV**: Zero modifications to backbone weights during prefix prefill; each remote archive token stores a unit NoPE address vector `a_s = signed_norm(W_addr(RMSNorm(h_12[s])))` derived strictly from the neutral directive-free host.
     - **Token-Level Causal Writer**: Scans the full 4,096-token **redacted** (`0000`-masked codes!) prefix `h_12` via exact `core.mode_w_chunk_wy` (`C=64`) to build `M ∈ R^{64×64}` mapping entity keys `k_t = signed_norm(W_ent(h) + k_res(h))` → vault addresses `v_t = signed_norm(W_addr(h) + v_res(h))`.
     - **Zero-Leakage Query & Smooth Page Routing**: Encodes standalone `question_ids` through frozen layers `0..12` (zero access to prefix KV!), computes `q_hat = signed_norm(W_ent(attn_pool(h_12_q)) + q_res)`, reads `r = M q_hat`, and scores every remote archive page (with `sink` page 0 and evicted `directive_page` hard-masked!) via smooth `LogSumExp` (`tau = 0.08`) over token similarities `r · a_s`.
     - **`top_k=1` Single-Page Delivery**: Hands ONLY `{Page 0 sink, single winning page p*, Local Window}` to frozen `Qwen2.5-1.5B-Instruct` for greedy 4-digit decoding. Because zero-shot frozen `Qwen2.5-1.5B` refused ~53% of single-page prompts with placeholder `"1234"` when `directive_page` was absent (`single_page_oracle`: `28.1%` paired, `56.2%` ctrl, `37.5%` rev; 100% of errors literally `"1234"`), we report **BOTH**:
       - `(a)` **100% zero-edit frozen `Qwen2.5-1.5B-Instruct`** (`frozen_gen_*`), AND
       - `(b)` **One shared 60-step static `Copy Q-LoRA`** (pure static `attuner_qlora`, **ZERO recurrent state `M`**, trained once on single-page copy on `train` pairs to suppress `"1234"` refusals, shared identically across ALL 4 arms -> `copy_gen_*`).

---

## 1. Complete Converged 4-Arm Ledger (`Probe 4c`: 2,000 Steps, Shared 800-Pair RAM Cache, Seed 79)

- **Raw JSON**: `remapkv/runs/regime2_stage0a/option2a_probes_s79/probe4c_converged_2000st/probe4c_converged_2000st.json`
- **Exact Scripts Archived**: `remapkv/runs/regime2_stage0a/option2a_probes_s79/scripts/{probe2a_wall1_wk_ood,probe2a_wall2_token_wy,probe2b_token_wy_sparse,probe2a_wall1_r32_diagnostic,probe4_nope_router_qwen,probe4b_nope_router_fair,probe4c_converged_nope}.py`
- **Training Split (Disjoint Broad Vocab)**: `120` train projects, `194` train vaults, `10` train containers, `12` train verb pairs — **100% disjoint** from the unchanged `dev` split (`Gold..Granite`, `Air..West`, `Locker`, `selects/rejects`, `approves/declines`); `test` split remains **100% sealed & untouched**.
- **Training Protocol**: Pre-extracted `800` distinct 4K evicted pairs into host RAM (~18 GB) so all 4 arms train on the exact same stream for `2,000` steps (`B=2` pairs/step = 5 epochs, cosine LR `2e-3 -> 2e-4`, `50/50` target/unrelated CE page-routing loss, `lambda_sparse = 0.01`).
- **4 Matched Arms**:
  - `A4+` (`remapkv_innov`): Token-level Chunkwise WY (`rho=1`, zero passive decay) + ReMapKV pre-chunk predictive admission statistics `[f_sup_diag, s_resp, delta_innov]` via `stats: R^3 -> R^1` (zero-init).
  - `A4` (`remapkv_wy`): Token-level Chunkwise WY (`rho=1`, zero passive decay, plain `gate_net(h)`).
  - `A2` (`gdn`): Matched slow-decay Gated DeltaNet (`decay_bias = 7.5` -> `0.99945/tok`, fixing Probe 4's unfair `3.5` init!).
  - `C0` (`static`): Zero recurrent state (`M = 0`).

### 1.1 4K Unseen OOD `dev` (`64` Balanced Pairs — Turn-9 §7.2 Criteria Checked Directly!)

| Metric | `A4+` (`remapkv_innov`) | `A4` (`remapkv_wy`) | `A2` (`gdn`, fair `b=7.5`) | `C0` (`static`) | Turn-9 §7.2 Bar |
|---|---:|---:|---:|---:|---|
| **`copy_gen_paired` (OOD)** | **57.81%** (`37/64`) | **48.44%** (`31/64`) | 31.25% (`20/64`) | **0.00%** (`0/64`) | `>= 40.6%` (`26/64`) |
| `copy_gen_ctrl / rev` | `70.3% / 71.9%` | `62.5% / 75.0%` | `53.1% / 46.9%` | `6.2% / 4.7%` | — |
| **`copy_gen_fresh_rebind`** | **59.38%** (`38/64`, **102.7%**) | **45.31%** (`29/64`, **93.5%**) | 32.81% (`21/64`) | **0.00%** (`0/64`) | `>= 85%` of orig |
| **`copy_gen_donor_redirect`** | **71.09%** (`91/128`) | **68.75%** (`88/128`) | 50.00% (`64/128`) | 5.47% (`7/128`) | `>= 30.5%` (`39/128`) |
| `copy_gen_zero / swap` | **`0.0% / 0.0%`** | **`0.0% / 0.0%`** | `0.0% / 0.0%` | `0.0% / 0.0%` | `net_shuf >= 13p` |
| **`copy_gen_unrelated`** *(GAP!)* | **27.34%** | **32.03%** | **50.78%** | 4.69% | `>= 80%` (**OPEN GAP!**) |
| `frozen_gen_paired` *(0 edits)* | **18.75%** (`rebind 17.2%`) | 15.62% (`rebind 14.1%`) | 6.25% (`rebind 6.2%`) | 0.00% | Diagnostic |
| `alpha_conf / alpha_rej` | `0.665 / 0.0019` (**350×**) | `0.662 / 0.0008` (**828×**) | `0.570 / 0.0224` (`25×`) | `0 / 0` | Zero write sup. |
| `alpha_init / alpha_filler` | `0.046 / 0.0079` | `0.059 / 0.00016` (**4,138×**) | `0.027 / 0.0048` | `0 / 0` | Zero write sup. |

### 1.2 Zero-Shot `4K -> 16K` Length Extrapolation (`32` Unseen `dev` Pairs, `248` Remote Pages — Never Trained on 16K!)

| Metric | `A4+` (`remapkv_innov`) | `A4` (`remapkv_wy`) | `A2` (`gdn`, fair `b=7.5`) | `C0` (`static`) |
|---|---:|---:|---:|---:|
| **`route_paired` (16K-ZS)** | **43.75%** (`14/32`) | **34.38%** (`11/32`) | 15.62% (`5/32`) | **0.00%** (`0/32`) |
| **`copy_gen_paired` (16K-ZS)** | **40.62%** (`13/32`) | **31.25%** (`10/32`) | 15.62% (`5/32`) | **0.00%** (`0/32`) |
| `copy_gen_ctrl / rev` | `53.1% / 65.6%` | `40.6% / 75.0%` | `28.1% / 50.0%` | `6.2% / 6.2%` |
| **`copy_gen_fresh_rebind`** | **31.25%** (`10/32`, `77%`) | 25.00% (`8/32`, `80%`) | 12.50% (`4/32`) | **0.00%** |
| **`copy_gen_donor_redirect`** | **59.38%** (`38/64`) | **57.81%** (`37/64`) | 39.06% (`25/64`) | 6.25% (`4/64`) |
| `copy_gen_unrelated` | 31.25% | 31.25% | **42.19%** | 3.12% |
| `mean_within_pair_dM` (4K→16K) | `0.759 -> 0.716` (`94.3%`) | `1.143 -> 0.934` (`81.7%`) | `0.763 -> 0.747` (`97.9%`) | `0.0` |

---

## 2. Transparent Self-Audit & Honest Open Caveats (Flagged Proactively for Turn-11!)

We deliberately flag 5 potential reviewer objections right up front so you can stress-test them ruthlessly:

1. **Unrelated Preservation Gap (`A4+ = 27.3%`, `A4 = 32.0%` vs `GDN = 50.8%` @ 4K; `31.2%` vs `42.2%` @ 16K)**:
   - Why did `A4+` beat `GDN` by **`+26.6 pp` @ 4K and `+25.0 pp` @ 16K** on evicted counterfactual revision, yet LOSE to `GDN` on `unrelated` (`27.3%` vs `50.8%`)?
   - Mechanistic clue: In `eval_router`, `unrelated` ALSO had to be retrieved purely through `M` (from `init_page`), where `M = 0` so `A4+`'s `guarded_directional_innovation(0, v) = 0` and `s_resp = 0`, depressing `alpha_init_page` (`0.046`). Meanwhile, in `train`, `init_page` had ONLY 1 fixed template (`"Initial registry: ... initially used ... officially uses ..."`), shifting to `"Opening record: ..."` in `dev`, and `unrelated` was NEVER augmented with diverse templates!
   - Crucial architectural question: Should `unrelated` be solved (a) by fixing `init_page` write admission (e.g., training with diverse `init_page` templates + `1 - f_sup` novelty signal for empty-`M` writes so `M` achieves `>= 85%` on BOTH target AND unrelated!), OR (b) by letting the router gracefully fall back to native `Qwen2.5` sparse/static attention on non-revised queries (preserving `90%+` unrelated & general LLM tasks)? Option (a) is cleaner and avoids any static-fallback ambiguity!
2. **Explicit Page-Routing Supervision (`CE(logits, gold_page)`) vs. End-to-End LM Loss**:
   - Probe 4c trained `NoPEPageRouter` with cross-entropy directly against `gold_page` (`L_route`), rather than backpropagating through discrete `top_k=1` page selection from 4-digit answer tokens (just as LISA `2607.19358` trains a sparse indexer directly with routing supervision, and our Stage 0A v5.2 also used `lambda_route = 0.5`). Is explicit `CE(gold_page)` supervision scientifically acceptable for a dedicated KV-page router paper if **all** compared routers (`A4+`, `A4`, `A2 GDN`, `C0 Static`, plus a new `A3` residual-contention control) receive the exact same supervision — OR should we ALSO verify a differentiable soft-page / Straight-Through end-to-end LM loss variant?
3. **GDN Loss Trajectory & Hyperparameter Fairness**:
   - Note `losses` logged single 2-pair minibatch CE (`gdn` printed `0.2371` at step 1500 and `1.2261` at step 2000; `remapkv_wy` `0.6904 -> 0.7573`; `remapkv_innov` `0.7275 -> 0.7186`). We should verify smoothed train/dev loss curves AND tune `gdn`'s `decay_bias` / `lr` fairly across multiple seeds so no reviewer can argue `GDN` overfit at step 2,000 (e.g., evaluate best-val checkpoint or multi-seed cosine schedules for BOTH `A4+` and `A2`!).
4. **Broad Disjoint Train Vocabulary (`120p / 194v / 10c / 12vb`) vs Original `36v / 2vb`**:
   - Expanding train vocabulary while keeping `dev` (`Gold..Granite`, `Air..West`, `Locker`, `selects/approves`) and `test` (`Fox..Elephant`, `Azure..Wood`, `Vault`, `chooses/trusts`) **100% disjoint** unlocked zero-shot OOD transfer. Clearly, any formal Regime 2 protocol must declare this broad disjoint train pool upfront and keep `test` sealed until final confirmation.
5. **Shared 60-Step `Copy Q-LoRA` vs 100% Zero-Edit Frozen `Qwen2.5`**:
   - Zero-edit frozen `Qwen2.5` (`frozen_gen`) reached `18.75%` (`A4+`) vs `6.25%` (`GDN`) vs `0%` (`Static`) solely because frozen `Qwen2.5` outputs dummy `"1234"` ~53% of the time when `directive_page` is absent. A single 60-step static `Copy Q-LoRA` (zero state `M`, shared identically across all 4 arms) raises single-page copy fidelity to ~100% (`copy_gen == route`). Is reporting **both** `route_acc`, `frozen_gen` (zero edits), and `copy_gen` (shared stateless copy adapter) clean, OR can we make even `frozen_gen` reach `90%+` simply by feeding a neutral system prompt / formatting note that the retrieved archive snippet is the active vault (without leaking any entity or answer)?

---

## 3. Specific Decisions Requested in Turn-11

Please give a sharp, constructive Senior Area Chair ruling:

1. **Scientific Validity Verdict on `NoPEPageRouter` (`Probe 4c`)**:
   - Does `Probe 4c` (`A4+ = 57.8%` OOD paired, `59.4%` fresh rebinding, `71.1%` donor redirects, `0%` zero/swap, `+26.6 pp` over fair `GDN` @ 4K and **`+25.0 pp` @ zero-shot 16K**, `0%` Static) constitute a **genuine, scientifically valid breakthrough** that reverses the Turn-10 stop-loss for Regime 2 (via the new dedicated NoPE page-router interface — while preserving our Turn-10 negative-transfer result for pre-RoPE `top_k=4` adapters as an awesome ablation contrast!)?
2. **Minimum Bulletproof Protocol to Promote `NoPEPageRouter` to a Main-Paper Regime 2 Result**:
   - Specifically rule on:
     - **(a) Fixing `unrelated` preservation** (from `27–32%` to `>= 80%`, eliminating the `GDN` lead on `unrelated`): e.g., diverse `init_page` phrasing + novelty feature `1 - f_sup` in `A4+` (or `init_page` write-gate warm start), AND testing whether `A4+` beats `GDN` on **BOTH** `target` AND `unrelated` simultaneously!
     - **(b) Fair `GDN` tuning & checkpoint selection**: Matched LR/decay sweep + best-dev / multi-seed (`3` seeds on `dev`, sealed `test` confirmation on `64` pairs @ 4K + `32–64` pairs @ 16K zero-shot).
     - **(c) `Copy Q-LoRA` vs prompt-only `frozen_gen`** & **`CE(gold_page)` routing supervision**: What exact framing and control keeps this 100% immune to reviewer pushback?
     - **(d) Optional Stage 0B Reality Check (`LongMemEval` `2410.10813` / `NoLiMa` `2502.05167`)**: Once Stage 0A `NoPEPageRouter` hits `>= 75%` paired AND `>= 80%` unrelated on `Qwen2.5-1.5B` (3 seeds, sealed `test`), should we run a compact **Stage 0B real-NL evaluation** (or close Code Stage right after Stage 0A 3-seed confirmation and enter `paper-writing-relay`)?
