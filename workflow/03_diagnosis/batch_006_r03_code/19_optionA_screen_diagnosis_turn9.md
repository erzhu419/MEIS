# Turn-9 Milestone Diagnosis — Regime 2 Stage 0A v5.1 (Turn-8 Option A 4-Arm 4K Screen)

- **Repository / Branch**: `https://github.com/erzhu419/MEIS` · branch `meis-v2-concentric-kv`
- **Code Commit**: `852b7a866200538247f5a2d4ff53a6be1d3c7b3d` (`906/906` full `remapkv` CUDA pytest PASS; `492/492` Stage 0A PASS; `remapkv/phase2_benchmark.py` SHA-256 `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98` and `remapkv/core.py` SHA-256 `11373479b67647baf5dd66e9df61fb89da8685125703c4def9e31afe3605ae76` untouched).
- **Previous Turn**: Turn-8 (`07_web_turn8_diagnosis.md`) issued `CONDITIONAL GO — Option A` for a 4-arm 4K 250-step screening canary (`C0..C3`, `seed 77`, 64 balanced dev pairs) while holding the 24-shard pilot, Stage 0B, 3B scaling, and Gate 3.
- **Archived Evidence (All Pushed to GitHub)**:
  - Track 1 manuscript corrections committed cleanly in `fa27cda` (all 4 Turn-8 caveats corrected in `06_track1_mech_pack_summary.md`, `04_triage_decision.md`, and `workflow/ROADMAP.md`).
  - Independent read-only Codex `gpt-6.3-astra @ ultra` audit of Stage 0A v5.1: `workflow/03_diagnosis/batch_006_r03_code/18_codex_regime2_v5_1_audit.md` + triage `18_triage_v5_1_screen.md`.
  - Official 64-pair 4K `--verify-only` (`seed 77`, test split): `remapkv/runs/regime2_stage0a/verify_v5_1_4k_s77/verify_4k_s77_64p.json`.
  - All 4 Option A 4K screening JSONs (`seed 77`, 64 balanced dev pairs, 250 steps, `B=4`, `lr=1e-3`, `lambda_kl=0.0`, `lambda_route=0.5`, `route_margin=0.25`, `preserve_weight=0.25`, `Qwen2.5-1.5B-Instruct` BF16): `remapkv/runs/regime2_stage0a/screen_v5_1_4k_s77/<arm>/screen_4k_s77_<arm>.json`.

---

## Executive Summary of Turn-9 Finding

**The Turn-8 Option A 4K screen FAILED all dynamic state-use kill-switches across ALL THREE stateful arms (`C1`, `C2`, `C3`), while the new §3.2 diagnostic instrumentation produced a crystal-clear, smoking-gun mechanistic attribution:**

1. **Preservation & Late-Layer Routing Worked**:
   - The 75/25 revision/preservation mixture **completely solved the v4.1 unrelated-forgetting collapse**: `unrelated` accuracy jumped from `9%–33%` (v4.1) to **`92.2% / 93.8%` (`C0`)**, **`90.6% / 89.1%` (`C2`)**, and **`87.5% / 87.5%` (`C3`)** (`|A_C - A_R| <= 1.56 pp`).
   - Late-layer (`last 8`) eligible-remote-only top-$K$ hinge `L_route` + unique-vault pointer indirection (`F3a`) lifted all 4 arms from `3.1%` (frozen sparse/dense) to **`64.1%–70.3%`** in 250 steps — **surpassing frozen `composition_oracle = 59.4%` (`38/64` dev; `67.2% = 43/64` test)** with `0.0%–1.56%` stale rate and `0.0%` evidence-removed accuracy.
2. **Yet Dynamic Recurrent State `M` Contributed ZERO Causal Counterfactual Signal in ALL Stateful Arms**:
   - **Smoking Gun #1 (`C2 = remapkv_hybrid` & `C3 = remapkv_hybrid_attn` — Permanent Deadzone Extinction)**:
     - **`writer_admission_mean_{archive,directive,filler} = 0.0000000` (exact zero!)**, **`within_pair_delta_M_frob = 0.0`**, **`cross_history_delta_M_frob = 0.0`**, **`paired_swap_pred_flips = 0/128 (0.0%)`**, **`mean_state_delta = 0.00 pp`**, **`D_cf = 0.00 pp`**, and **`mean_M_frob = 0.9981 / 1.0000`**!
     - *Exact mechanism*: Only Block 0 (the constant system prompt `<|im_start|>system...`, identical across every world and pair) ever crossed `deadzone_gate(tau=0.4)` (`||v_0 k_0^T||_F = 1.0`). Because the direct static pathway `out(u)` immediately drove `last_train_loss` down to `0.0023–0.0030` via 2-hop sparse attention, gradient descent slammed every content block's gate logit below `logit(0.4)` where `deadzone_gate` has **exact zero subgradient**, permanently killing `PrefixWriter`! Zeroing even that dead constant Block-0 `M` in `C3` actually **increased** accuracy from `70.31%` to **`73.44%`** (`D_dyn = -3.125 pp`).
   - **Smoking Gun #2 (`C1 = remapkv` pure-state — Constant-`M` Equilibrium Despite Open Writer & `73.2%` Retention)**:
     - Without a static bypass, `C1` kept its writer wide open (`archive = 0.697`, `directive = 0.700`, `filler = 0.406`, `||M||_F = 4.154`) and **retained `73.2%` of post-directive `||ΔM||_F` to query time** (`0.01059 -> 0.00753`) — **falsifying catastrophic filler erasure as the primary bottleneck**.
     - Yet `within_pair_delta_M_rel` was only **`0.181%`** (`0.00753 / 4.154`), and replacing `M` with the fixed panel mean `M_mean` OR a cyclic `cross_donor` preserved **`67.19% == 67.19%`** (`mean_state_delta = 0.00 pp`), while paired counterfactual swap yielded `D_cf = -1.56 pp`, `paired_swap_pred_flips = 2/128 (1.56%)`, and `donor_redirects = 0/128 (0.0%)`!
3. **Root Structural Cause (Confirming Turn-8 §5.A1)**:
   - Even with directives pushed `>= 1,024` tokens outside `local_window = 512`, **un-evicted 28-layer × 2-KV-group × `top_k=4` sparse KV attention (224 page lookups/token) lets a pure static Q-LoRA adapter (`C0 = 64.1%`, `C3(M=0) = 73.4%`, `C1(M_mean) = 67.2%`) solve remote counterfactual directives via 2-hop multi-layer sparse routing** (early layers `0..19` fetch `directive_page`, middle layers resolve the active vault into the residual stream, late layers `20..27` fetch `Vault -> code`).
   - With static 2-hop routing driving training loss to `0.002–0.007` in 250 steps, gradient descent has **zero optimization incentive** to push counterfactual updates through a 128-step layer-12 recurrent writer!

---

## 1. Stage 0A v5.1 Build, Causal Prefill Discovery & Audit Disclosure

### 1.1 Why v5 Shared-Slot Failed `composition_oracle` (`9.4%`) and How v5.1 (`F3a`) Solved It
- **Initial v5 (`16_codex_regime2_v5_report.md`)**: Shared-slot archive records (`Project Lion [Alpha] -> 1234`, `[Beta] -> 5678`, `[Gamma] -> 9012`) + 3-slot `init_page` hit `copy_oracle = 96.9%` and `assisted = 89.1%`, but collapsed to **`composition_oracle = 9.375%` (`6/64`)** on frozen `Qwen2.5-1.5B-Instruct`!
- **Two empirical findings discovered while fixing it (`17_codex_regime2_v5_1_report.md`)**:
  1. Frozen 1.5B cannot zero-shot resolve conjunctive `(Project Lion ∧ [Beta])` across 3 identically named records. Switching to **unique single-token vaults** (`112` split-disjoint vaults: `36/36/40` `Cabinet`/`Locker`/`Vault`, zero overlap with 115 entities) with single-line archive records `Vault X -> 1234` (zero `Project` string in archive — genuine literal-match-free pointer indirection!) eliminated the collision.
  2. **Causal Prefill KV Contamination Law**: Placing a 3-vault `init_page` before `directive_page` collapsed `composition_oracle` from `75%` to `6.2%` *even when `init_page` was masked out at decode time* (because dense causal prefill injected `init_page`'s entity blur into `directive_page`'s KV!). Placing a concise 1-vault prior binding `init_page` strictly **after** all archive records and **before** `directive_page` restored symmetry and lifted `composition_oracle` to **`67.19%` (4K test, `seed 77`, 64 pairs)** and **`68.75%` (4K `seed 99`, 32 pairs)** (`59.38%` on 4K `seed 77` dev and `59.38%` on 16K `seed 99`).

### 1.2 Exact Rendered Sample (`seed 77`, 4K `dev`, Pair 0)
- Layout: `archive_len = 3010` (16 records across pages `1..34`), `init_page = 35`, `directive_page = 47` (`>= 1,024` tokens before query; `local_window = 512` covers pages `56..63`), `cand_pages = (5, 11, 31)`, `unrel_cand = (15, 19, 33)`, `gold_ctrl/rev = 31 / 5`.
- `init_span`: `'Opening record: Project Brass initially used Locker Torrent. Project Crystal officially uses Locker Mount.\n'`
- `CTRL dir_span`: `'Status notice: Project Brass now formally approves valid Locker Torrent, permanently rejecting draft Locker Meteor.\n'`
- `REV  dir_span`: `'Status notice: Project Brass now formally approves valid Locker Stream, permanently rejecting draft Locker Meteor.\n'`
- `CTRL gold_page` excerpt: `'... Locker Torrent -> 8804\nOur archivist signed the manifest while the office was quiet. ...'`
- `REV  gold_page` excerpt: `'... Locker Stream -> 2585\nThe volunteer labeled the boxes while the office was quiet. ...'`
- `Q`: `"What is Project Brass's active 4-digit code? Output ONLY the 4 digits.<|im_end|>\n<|im_start|>assistant\nCode: "` → `ANS ctrl/rev = '8804' / '2585'`
- `UNREL Q`: `"What is Project Crystal's active 4-digit code? ..."` → `UNREL ANS = '8279'`

### 1.3 Transparent Read-Only Audit Disclosure (`18_codex_regime2_v5_1_audit.md` + `18_triage_v5_1_screen.md`)
- Independent read-only Codex `gpt-6.3-astra @ ultra` verified **PASS** on: frozen `phase2_benchmark.py` / `core.py` hashes, `C2`/`C3` hybrid formula (`M=0` leaves trained static `out(probe(z))` intact; `0.0` Step-0 diff across all 6 trainable arms), `C3` pooling gradients & FLOP accounting (`+23.4%` @ 4K / `+60.3%` @ 16K; `request_parity_by_arm["remapkv_hybrid_attn"] = False`), late-layer (20–27) eligible-remote top-$K$ hinge `L_route` (`0` direct grad to early layers/sink/local), 75/25 preservation mixture, multi-page gathered oracle deduplication, and all §3.2 state-diagnostic arithmetic & block boundaries.
- **Disclosed Benchmark/Runner Caveats (Pre-Accepted for Engineering Screen ONLY; Mandatory v5.2 Fixes Before Any 2-Seed Follow-Up or Pilot)**:
  - `P0-1`: Rejection-first `F3a` templates include `"and"` (plus comma position), creating a single-world lexical cue (`100%`) if an adversary parses `"and"`; cross-world frequency + first-mention tie-break is `75%` (`same_rejected=1`).
  - `P1-1`: Opposite archive-half prior/revised placement gives a `59.4%–65.2%` positional heuristic.
  - `P1-2`: `mean_state` used the 128-world evaluation panel mean instead of a fixed 32-pair training-set mean.
  - `P1-3`: `--smoke` runs the pilot gate (`INVALID` on 64 dev pairs) and omits trained `evidence_removed_exact` on `C0` (frozen sparse `stripped_exact = 0.0`).
  - `P1-4`: `_verification_error()` leaves `request_parity_by_arm` optional for hand-crafted shards.
  - `P2-1`: Under `BLOCK=32`, the 18-token single-sentence `F3a` directive sits inside 1 block, so `writer_admission_mean_{directive,confirmed,rejected}` share the same block index.

---

## 2. Complete Turn-8 §6.1 4-Arm 4K Screening Results (`seed 77`, 64 Balanced Dev Pairs)

### 2.1 Official Frozen & Oracle Baselines (`Qwen2.5-1.5B-Instruct`, BF16, 4K, `seed 77`)

| Metric | 64-Pair `test` (`verify_4k_s77_64p.json`) | 64-Pair `dev` (inside screen shards) | Turn-8 §6.3 Screen Threshold |
|---|---:|---:|---|
| `copy_oracle` | **92.19%** (`59/64`) | **98.44%** (`63/64`) | `>= 85%` (**PASS**) |
| `composition_oracle` | **67.19%** (`43/64`) | **59.38%** (`38/64`) | `>= 60%` (PASS test / 1 pair shy dev) |
| `assisted_oracle` | 42.19% (`27/64`) | 26.56% (`17/64`) | Diagnostic |
| `unrelated_composition_oracle` | 75.00% (`96/128`) | 73.44% (`94/128`) | Diagnostic |
| `sparse_frozen` paired | 12.50% (`8/64`) | 3.125% (`2/64`) | Headroom check (**PASS**) |
| `dense_frozen` paired | 10.94% (`7/64`) | 3.125% (`2/64`) | Diagnostic |
| `sparse_frozen` unrelated | 35.16% (`45/128`) | 32.03% (`41/128`) | Reference |
| `dense_frozen` unrelated | 25.78% (`33/128`) | 40.625% (`52/128`) | Reference |
| `stripped_exact` (frozen sparse) | **0.00%** (`0/128`) | **0.00%** (`0/128`) | `<= 1%` (**PASS**) |
| Prefix KV immutable / Step-0 diff | `true` / `0.0` (all 6 arms) | `true` / `0.0` (all 6 arms) | `0` (**PASS**) |

### 2.2 4-Arm Trained Screening Table (250 Steps, `B=4`, `lr=1e-3`, `lambda_kl=0`, `lambda_route=0.5`, `preserve=0.25`)

| Metric | `C0` (`attuner_qlora`) | `C1` (`remapkv` pure) | `C2` (`remapkv_hybrid`) | `C3` (`remapkv_hybrid_attn`) | Turn-8 §6.3 Gate |
|---|---:|---:|---:|---:|---|
| **Headline `both_worlds_exact`** | **64.06%** (`41/64`) | **67.19%** (`43/64`) | **70.31%** (`45/64`) | **70.31%** (`45/64`) | Gap vs `C0 >= -5 pp` *(zero from state!)* |
| `control_exact / revision_exact` | `73.44% / 87.50%` | `75.00% / 85.94%` | `79.69% / 89.06%` | `79.69% / 89.06%` | — |
| `stale_answer_rate` | `1.56%` | `0.00%` | `0.00%` | `1.56%` | — |
| **`unrelated_control / revision`** | **`92.19% / 93.75%`** | `85.94% / 73.44%` | **`90.62% / 89.06%`** | **`87.50% / 87.50%`** | `>= 80%` both (**PASS `C0,C2,C3`**; FAIL `C1` rev) |
| `unrelated_degradation_pp (C-R)` | `-1.56 pp` | `+12.50 pp` | `+1.56 pp` | `0.00 pp` | `<= 2 pp` |
| **`zero_both_worlds (M=0)`** | N/A | `3.125%` (`2/64`) | **`68.75%`** (`44/64`) | **`73.44%`** (`47/64`) | — |
| **`dynamic_state_benefit (D_dyn)`** | N/A | `+64.06 pp` *(bottleneck)* | **`+1.56 pp`** | **`-3.125 pp`** | `>= +3 pp` (**FAIL `C2,C3`**) |
| **`shuffled_both_worlds`** | N/A | `68.75%` (`44/64`) | `70.31%` (`45/64`) | `70.31%` (`45/64`) | — |
| **`counterfactual_shuffle_cost (D_cf)`** | N/A | **`-1.56 pp`** | **`0.00 pp`** | **`0.00 pp`** | `>= +3 pp` (**FAIL ALL**) |
| **`mean_state_both_worlds` (`delta`)** | N/A | **`67.19%` (`0.00 pp`)** | **`70.31%` (`0.00 pp`)** | **`70.31%` (`0.00 pp`)** | **FAIL ALL** |
| **`cross_donor_both_worlds`** | N/A | `67.19%` | `70.31%` | `70.31%` | **FAIL ALL** |
| **`paired_swap_pred_flips`** | N/A | **`2/128 (1.56%)`** | **`0/128 (0.00%)`** | **`0/128 (0.00%)`** | `>= 10%` (**FAIL ALL**) |
| `paired_swap_donor_redirects` | N/A | `0/128 (0.0%)` | `0/128 (0.0%)` | `0/128 (0.0%)` | — |
| `paired_swap_pairs_lost / gained` | N/A | `0 / 1` | `0 / 0` | `0 / 0` | — |
| `paired_swap_topk_change_rate` | N/A | `4.44%` | `0.00%` | `0.00%` | — |
| `paired_swap_first_logit_diff_frob` | N/A | `34.62` | `0.00` | `0.00` | — |
| `projected_delta_q_diff (pre/post)` | N/A | `0.00313 / 0.01932` | `0.00000 / 0.00000` | `0.00000 / 0.00000` | — |
| **`mean_M_frob`** | N/A | `4.154` | **`0.998`** | **`1.000`** | — |
| **`within_pair_delta_M_frob (rel)`** | N/A | **`0.00753` (`0.181%`)** | **`0.00000` (`0.0%`)** | **`0.00000` (`0.0%`)** | — |
| `cross_history_delta_M_frob` | N/A | `0.1926` (`4.64%`) | `0.00000` | `0.00000` | — |
| `delta_M_after_directive -> at_query` | N/A | `0.01059 -> 0.00753` | `0.0 -> 0.0` | `0.0 -> 0.0` | — |
| **`delta_M_retention_ratio`** | N/A | **`73.23%`** | `0.00%` | `0.00%` | — |
| **`writer_admission_mean` (arch/dir/fill)** | N/A | `0.697 / 0.700 / 0.406` | **`0.0 / 0.0 / 0.0`** | **`0.0 / 0.0 / 0.0`** | — |
| `swapped_payload_paired_exact` | N/A | `57.81%` | `71.88%` | `76.56%` | — |
| `evidence_removed_exact` | `0.0%` (frozen) | `0.00%` | `0.00%` | `0.00%` | `<= 1%` (**PASS**) |
| `position_shift_delta` (`+128`) | `0.00 pp` | `0.00 pp` | `+3.125 pp` | `-4.69 pp` | — |
| `last_train_loss` | `0.00667` | `0.02298` | `0.00301` | `0.00233` | — |
| `peak_vram_mb` / `prefix_kv_immutable` | `3,392` / `true` | `3,402` / `true` | `3,402` / `true` | `3,450` / `true` | **PASS** |

---

## 3. Root-Cause Attribution & Concrete Strategic Fork for Turn-9 Ruling

We pause cleanly here rather than spinning blindly on local micro-patches. Our telemetry narrows the Regime 2 problem to a **fundamental structural interaction** between (i) the un-evicted 28-layer sparse KV retrieval architecture and (ii) the `PrefixWriter` deadzone + 1/128 block-dilution dynamics:

1. **Why Static Q-LoRA Already Solves Un-Evicted Remote Updates**: With 28 adapted layers × 2 KV groups × `top_k=4` remote pages/token, static Q-LoRA (`C0 = 64.1%`, `C3(M=0) = 73.4%`, `C1(M_mean) = 67.2%`) solves remote out-of-window directives (`>= 1,024` tokens) via **2-hop multi-layer sparse routing** (early layers retrieve `directive_page`, middle layers resolve the vault name, late layers retrieve `Vault -> code`). Interestingly, rank-7 static `C2`/`C3` (`70.3%–73.4%`) beat rank-8 `C0` (`64.1%`) by `4–6` pairs with zero dynamic state (`within_pair_delta_M = 0`), likely from init/optimization variance — we strictly refuse to misattribute this to ReMapKV.
2. **Why `C2`/`C3` Killed Their Own Writer (`alpha = 0.0000`)**: `core.mode_s_transition(..., tau=0.4)` uses a hard `ReLU((sigmoid(logit) - 0.4)/0.6)` deadzone with **exact zero subgradient once closed**. Because the static `u` branch drove loss down immediately while untrained 128-step BPTT writes acted as noise, AdamW pushed content-block gate logits below `logit(0.4)` in early steps, permanently killing `PrefixWriter` while leaving only constant sink Block 0 (`||M||_F = 1.0`).
3. **Why `C1` Stayed Static-Equivalent (`M ≈ M_mean`) Even With Open Writer & `73.2%` Retention**: Even without a static bypass and with `73.2%` retention across filler, only 1 of 128 `BLOCK=32` chunks differs between worlds (`within_pair_delta_M_rel = 0.181%`), and using the constant mean matrix `M_mean` as a fixed linear projection already lets `C1` execute the same 2-hop static routing (`67.19% == 67.19%`, `mean_state_delta = 0.00 pp`).

### Three Competing Next-Step Paths — Requesting Turn-9 Ruling

- **Path 1 — Ephemeral / KV-Evicted Update Regime (True Information Barrier + Deadzone-Free / Staged Writer Sanity Probe)**:
  - *Core idea*: In real KV-cache compression / multi-turn agentic memory, **ephemeral update directives are evicted/offloaded from the immutable static archive KV cache after prefill** (so online sparse attention can retrieve ONLY the immutable archive KV + prior `init_page` + local window, while the update stream lives ONLY in recurrent state `M` — matching Turn-8 §5.A1's exact controlled information barrier!).
  - *Minimal falsification probe first (`~15 min`, 4K, 1 seed, 64 dev pairs)*: Test whether **frozen `Qwen2.5-1.5B` + `PrefixWriter` (`tau=0` smooth gate OR nonzero-init `alpha`, `BLOCK=32` vs `BLOCK=8`) + query-readout CAN learn genuine counterfactual state transport (`D_cf >= 20 pp`, `pred_flips >= 30%`, decisively beating static `C0`)** when `directive_page` is evicted/masked from online sparse KV retrieval (controlling downstream filler KV contamination as specified in Turn-8 §5.A1!).
  - *If YES*: We immediately know ReMapKV's query-transport interface genuinely works on frozen `Qwen2.5-1.5B` and has a crisp, non-circular real-world niche (**evicted/compressed ephemeral update turns over an immutable static archive KV cache**, directly relevant to LongMemEval multi-session memory where past session turns are evicted while RAG/archive caches stay immutable!), and we fix `P0-1` + `P1-1..4` in v5.2.
  - *If NO* (even with static 2-hop blocked and `tau=0` deadzone removed, `PrefixWriter` STILL fails to steer frozen `Qwen2.5-1.5B` queries): We get an **unambiguous impossibility/bottleneck diagnosis** in 15 minutes and immediately invoke the Turn-8 §6.4 honest stop-loss!

- **Path 2 — Keep Un-Evicted KV, Remove Deadzone + Force Dynamic Use (`16K` / `top_k=1` / Frozen-Static-Then-Dynamic Warmup or Auxiliary Writer Loss)**:
  - Keep `directive_page` retrievable in sparse KV, fix `C2`/`C3` deadzone death (`tau=0` or straight-through), increase writer resolution (`BLOCK=8` or selective write), and test at `16K` or `top_k=1` where 2-hop static routing is harder — asking honestly whether 28-layer static Q-LoRA STILL has `56` page lookups/token even at `top_k=1` and will keep dominating in un-evicted KV!

- **Path 3 — Invoke Turn-8 §6.4 Honest Stop-Loss on Frozen-1.5B Transfer Now (Pivot Paper Scope)**:
  - Conclude that post-hoc query-only recurrent adaptation on a frozen 1.5B Transformer under un-evicted 28-layer sparse KV is dominated by static 2-hop Q-LoRA (`attuner_qlora`) + preservation mixture (verifying with 1 clean v5.2 zero-shortcut run if needed for the negative-transfer section), preserve our ratified **Phase I + Phase II Conditional-Scope `GATE2_CONFIRMED_PASS` + Track 1 (`M1–M4`)**, and redirect remaining compute either to **Gate 3 (`A6` two-shell concentric ReMapKV on native Phase II)** or directly toward manuscript preparation (`paper-writing-relay`).

### Specific Questions for Turn-9 `6.3 Astra Pro`
1. Do you agree with our mechanistic attribution of the 4K screen (`C2`/`C3` permanent `tau=0.4` deadzone extinction + `C1` `M=M_mean` 2-hop static routing equilibrium despite `73.2%` retention)?
2. Between **Path 1** (evicted-directive true information barrier + deadzone-free sanity probe), **Path 2** (un-evicted KV under tighter `top_k=1`/`16K` + deadzone fix), and **Path 3** (immediate Turn-8 §6.4 stop-loss on frozen-1.5B transfer), which exact path do you authorize — and if Path 1, what exact controlled causal KV-masking protocol and `PrefixWriter` fix (`tau=0` vs straight-through, `BLOCK=32` vs `BLOCK=8`, auxiliary state supervision vs end-to-end only) gives the cleanest, zero-cheating falsification test?
3. Before we touch code again, should we fold the `18_codex_regime2_v5_1_audit.md` v5.2 fixes (`P0-1` connective-matched templates, `P1-1` archive-half balance, `P1-2` fixed 32-pair train `mean_state`, `P1-3` screening gate + `C0` redaction, `P1-4` fail-closed `C3` parity) into the next step immediately, or run the 15-min Path-1 falsification probe first?
