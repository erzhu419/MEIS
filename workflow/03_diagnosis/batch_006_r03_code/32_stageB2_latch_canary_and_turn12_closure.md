# Turn-12 Milestone Dossier: Stage B Repair Canary #2 (`Causal Key-Latch`) Forensic Post-Mortem & Turn-11 §7 Stop-Loss / Regime 2 Closure

**Date**: 2026-12-29  
**Repository / Branch**: `https://github.com/erzhu419/MEIS` · branch `meis-v2-concentric-kv`  
**Codebase Base Commit**: `766cc2f` (Stage B Causal Subject Key-Latch repair + Stage B Canary #1 archive; Turn-12 archive & dossier pushed on top of `766cc2f`, exact SHA noted in the send header)  
**Target Thread**: Canonical reused thread `meis-v2-review-gpt` (`6.3 Astra Pro`, `max` effort)  
**Audit Integrity**: All 5 frozen production/benchmark files verified bit-for-bit unchanged:
- `remapkv/core.py`: `11373479b67647baf5dd66e9df61fb89da8685125703c4def9e31afe3605ae76`
- `remapkv/phase2_benchmark.py`: `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`
- `remapkv/regime2/rope_adapter.py`: `a806360fac1b2e386d20c93296e8a0383fc29210950eff8ec9a44d87c3a70215`
- `remapkv/regime2/stage0a_benchmark.py`: `c2ac3348fbaa227cf96cbc0c90f7dd5aa570af3969a4404589d0f08d45658c18`
- `remapkv/regime2/stage0a_runner.py`: `56e7a96fce7ac452b26a1acb6b677aad6ac1649b5eabf0d0d6e3bcc24a5704f6`
- Sealed `test` split (`Fox..Elephant`, `Azure..Wood`, `Vault`, `chooses/trusts`): **ZERO exposure** (untouched).

---

## 1. Executive Summary & Hard Stop-Loss Activation (Turn-11 §7)

Following Turn-11 (`CONDITIONAL GO`, `26_web_turn11_diagnosis.md`), we completed:
1. **Stage A (Correctness Lock, `e945d6e`)**: Isolated `remapkv/regime2/nope_router.py` + `nope_router_runner.py` + `test_nope_router.py` (`107/107` tests), independent read-only Codex Tier-L audit caught 1 P0 (`R2` initial-vault shortcut) + 7 P1s -> all fixed & re-verified (`P0=0, P1=0`).
2. **Stage B0 (Prompt-Only Oracle Check, `766cc2f`)**: Original prompt scored `18.75%` @ 4K (`142/147` errors `"1234"`), Turn-11 neutral prompt scored `34.38%` @ 4K (`100/101` errors `"1234"`, `0` stale/archive errors) and `9.38%` @ 16K (`83/89` errors `"1234"`). Per Turn-11 §5.2 (`< 95%`), we locked `--reader-mode copy` (shared 60-step stateless rank-8 `Copy Q-LoRA`, `688,128` params, `copy_reader_sha256 = 1b813917c83d...`) while reporting `route`, `copy_gen`, and `frozen_gen` separately.
3. **Stage B Canary #1 (`seed 81`, `--no-key-latch`, `init_bias=-4.5`, `sparse_warmup=0`, `766cc2f`)**:
   - `a4_wy` achieved `66.4%` 4K paired exact (`59.4%` 16K-ZS, `79.7%` genuine donor redirect, `100%` fixed & rerouted rebind retention, `0%` zero/swap, `0.0 pp` filler drop across `M_I -> M_B` and `M_D -> M_F`), **yet collapsed to `unrelated = 12.5%`, `J4 = 0.0%`, `crossed_both = 0.0%`**.
   - `a4_innov` and `a2_gdn (b=9.5 exact)` stalled on the dead-gate initialization plateau (`0.0%`).
   - `query_blind` hit `45.3%` @ 4K (`46.9%` @ 16K, `unrelated = 33.2%`, `J4 = 0.0%`, `crossed_both = 0.0%`).
4. **One Diagnosis-Driven Repair (Turn-11 §7 Permitted Repair #2, `766cc2f`)**:
   - Implemented an arm-symmetric **Causal Subject Key-Latch** (`c_t = (1 - \lambda_t) c_{t-1} + \lambda_t e_t`, custom FP64 chunked forward + reverse-scan adjoint `_LatchScan`, fwd err `7.22e-16`, grad err `4.89e-15`, bitwise-invariant causal cuts, `151/151` CUDA+CPU tests pass) so write keys could carry the project entity representation forward to the vault token.
   - Raised `--init-bias` from `-4.5` to `-3.0`, added `--sparse-warmup-steps 250` (`0 -> lambda_sparse`), and fixed `best_val` tie-breaking to `(val_joint4, -val_ce)`.
5. **Stage B Repair Canary #2 (`seed 81`, `--key-latch`, `init_bias=-3.0`, `sparse_warmup=250`, JUST COMPLETED)**:
   - **Verdict: `STAGE B REPAIR #2 FAILED` on multi-entity preservation & crossed updates.**
   - **`J4 = 0.000% (0/128)`** and **`crossed_both_targets_quartet = 0.000% (0/64)`** across **EVERY SINGLE ARM** (`a4_wy`, `a4_innov`, `a2_gdn`, `query_blind`, `c0_static`) at both 4K and 16K!
   - **Hard Stop-Loss Executed**: Strictly obeying Turn-11 §7 (*"If the second canary fails, stop the specific preservation-repair line and retain Probe 4c as exploratory evidence. Do not start an open-ended sweep."*), we have **NOT** launched a 3rd preservation sweep or Stage C/D GPU burn.

---

## 2. Full Verified Ledger: Stage B Canary #1 vs. Repair Canary #2 (`seed 81`, `dev`, `exchangeable`)

### 2.1 Bitwise Provenance & Cross-GPU Reproducibility
Across **all 4 Stage B runs** (Canary #1 B1/B2 and Canary #2 B1/B2, run across GPU 0 and GPU 1 on `jtl110gpu`):
- `cache_sha256` = `835df5642c3effcb7a1472c7d4a8bea88efd04fcb67e46d0e9f3dc555be4e446` (identical)
- `validation_sha256` = `bda06d3ba73f54a54f5cfafbe19b3452f7eb43a81b5bcf99dd7b3e1ddfc76716` (identical)
- `presentation_order_sha256` = `2ba0f972ba67c6c3efdf84ed139be83a18d1e5e276073d1a726efef5add4affe` (identical)
- `copy_reader_sha256` = `1b813917c83da71207477563e1dc53171e18208fb9f24b7d310c726f9e381324` (identical)
- `shared_init_sha256` = `a7fdc93225db...` (Canary #1 B1 & B2 identical); `25cf29dfaf6c...` (Canary #2 B1 & B2 identical)
- `prefix_kv_immutable` = `True` (0 KV mutations across every pair and every quartet)
- Cross-GPU `query_blind` exact-match verification: GPU 0 (`b1_remapkv_latch`) and GPU 1 (`b2_baselines_latch`) produced bitwise-identical metrics on every single endpoint (`ma100_ce=0.7782`, `4K paired=0.5781`, `4K unrelated=0.2148`, `16K paired=0.4688`, `crossed p0=0.2422 / p1=0.1875`).

### 2.2 Headline Table (Final 2,000-Step Endpoint; 128p 4K Exchangeable, 32p 16K-ZS, 64q 4K Crossed)

| Arm | Canary | Train `ma100_ce` | Val `t_ce / u_ce` | 4K `route_paired` | 4K `unrelated` (`ctrl/rev`) | **4K `J4`** | 4K `redir` | 4K `copy_gen` | 4K `rebind` (`fix/rer`) | **16K `route_paired`** | 16K `copy_gen` | 16K `unrelated` | **4K `crossed_both`** (`p0/p1/p2`) | **16K `crossed_both`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`a4_wy`** | #1 (no latch) | `0.9013` | `0.601 / 2.816` | `66.4%` | `12.5%` (`18.0/7.0`) | **`0.0%`** | `79.7%` | `66.4%` | `100 / 100%` | `59.4%` | `56.2%` | `12.5%` | **`0.0%`** (`35.9/30.5/8.2`) | **`0.0%`** |
| **`a4_wy`** | **#2 (latch)** | `0.7829` | `0.802 / 1.499` | **`59.4%`** | `25.4%` (`28.1/22.7`) | **`0.0%`** | `75.0%` | `59.4%` | `100 / 98.7%` | **`75.0%`** | **`68.8%`** | `14.1%` | **`0.0%`** (`38.3/35.2/2.7`) | **`0.0%`** |
| **`a4_innov`** | #1 (no latch) | `2.7088` | `2.903 / 2.750` | `0.0%` | `3.1%` (`3.1/3.1`) | **`0.0%`** | `0.0%` | `0.0%` | `N/A` | `0.0%` | `0.0%` | `9.4%` | **`0.0%`** (`0/0/12.5`) | **`0.0%`** |
| **`a4_innov`** | **#2 (latch)** | `0.8232` | `0.968 / 1.781` | **`33.6%`** | `28.1%` (`36.7/19.5`) | **`0.0%`** | `51.6%` | `33.6%` | `100 / 100%` | **`40.6%`** | `31.2%` | `17.2%` | **`0.0%`** (`25.0/21.1/6.6`) | **`0.0%`** |
| **`query_blind`** | #1 (no latch) | `0.8024` | `0.835 / 1.677` | `45.3%` | `33.2%` (`29.7/36.7`) | **`0.0%`** | `62.5%` | `45.3%` | `100 / 100%` | `46.9%` | `43.8%` | `25.0%` | **`0.0%`** (`14.1/21.9/11.3`) | **`0.0%`** |
| **`query_blind`** | **#2 (latch)** | `0.7782` | `0.719 / 2.284` | **`57.8%`** | `21.5%` (`14.8/28.1`) | **`0.0%`** | `74.2%` | `57.8%` | `100 / 100%` | `46.9%` | `43.8%` | `17.2%` | **`0.0%`** (`24.2/18.8/10.9`) | **`0.0%`** |
| **`a2_gdn (9.5)`** | #1 (no latch) | `2.7171` | `2.845 / 2.742` | `0.0%` | `3.1%` (`3.1/3.1`) | **`0.0%`** | `0.0%` | `0.0%` | `N/A` | `0.0%` | `0.0%` | `15.6%` | **`0.0%`** (`0/0/14.1`) | **`0.0%`** |
| **`a2_gdn (9.5)`** | **#2 (latch)** | `2.7073` | `2.847 / 2.740` | `0.0%` *(best `5.5%`)* | `5.5%` (`5.5/5.5`) | **`0.0%`** | `0.0%` | `0.0%` | `N/A` | `0.0%` | `0.0%` | `3.1%` | **`0.0%`** (`0/0/17.2`) | **`0.0%`** |
| **`c0_static`** | #2 (latch) | `2.7353` | `2.843 / 2.770` | `0.0%` | `3.9%` (`3.9/3.9`) | **`0.0%`** | `0.0%` | `0.0%` | `N/A` | `0.0%` | `0.0%` | `3.1%` | **`0.0%`** (`0/0/7.8`) | **`0.0%`** |

*(All learned arms satisfied `zero = 0.0%`, `swap = 0.0%`, `pred_exchange_rate_informative = 100.0%`, and `frozen_gen_paired = 3.1%–18.8%`. On 4K legacy protocol, `a4_wy` Canary #2 scored `53.1%` paired, `26.2%` unrelated, `J4 = 0.8%` [1/128].)*

### 2.3 Four-Cut State Diagnostics & Latch Telemetry (Canary #2, 4K & 16K)

| Arm | 4K Cuts `M_I -> M_B -> M_D -> M_F` (`acc [mean margin]`) | 16K Cuts `M_I -> M_B -> M_D -> M_F` (`acc [mean margin]`) | Latch Mean (`project / vault / init_page / directive / post_filler`) |
|---|---|---|---|
| **`a4_wy`** | `49.2%(-1.99) -> 49.2%(-1.99) -> 25.4%(-0.89) -> 25.4%(-0.89)` | `50.0%(-2.44) -> 50.0%(-2.44) -> 14.1%(-1.61) -> 14.1%(-1.61)` | `0.0001 / 0.0001 / 0.0761 / 0.2342 / 0.0018` |
| **`a4_innov`** | `46.9%(-0.08) -> 46.9%(-0.08) -> 28.1%(-0.86) -> 28.1%(-0.86)` | `37.5%(-0.33) -> 37.5%(-0.33) -> 17.2%(-1.21) -> 17.2%(-1.21)` | **`0.4113 / 0.0000 (9.87e-8) / 0.2034 / 0.5214 / 0.0892`** |
| **`query_blind`** | `54.7%(-0.02) -> 53.9%(-0.01) -> 11.3%(-1.82) -> 21.5%(-1.16)` | `43.8%(-0.41) -> 43.8%(-0.36) -> 9.4%(-2.46) -> 17.2%(-1.76)` | `0.9997 / 1.0000 / 0.6922 / 0.9889 / 0.5677` |
| **`a2_gdn (9.5)`** | `5.5%(-0.47) -> 5.5%(-0.47) -> 5.5%(-0.47) -> 5.5%(-0.47)` | `3.1%(-0.55) -> 3.1%(-0.55) -> 3.1%(-0.55) -> 3.1%(-0.55)` | `1.0000 / 1.0000 / 0.5098 / 0.9991 / 0.2149` |

---

## 3. Forensic Proof of Root Cause: The Rank-1 Single-Slot Overwrite Attractor

Auditing the per-example JSONL ledgers (`stageB_s81_b1_remapkv_examples.jsonl` and `stageB2_s81_b1_remapkv_latch_examples.jsonl`) proves **four irrefutable facts** that Turn-11's `R2 (Crossed-Update)` + `J4` + `query_blind` controls exposed (and that Probe 4c alone completely hid):

| Arm (Canary #2, 4K Final) | Pair: `p_nat == p_unrel` (`w0 / w1`) | Pair: `M_I` hits `unrel` vs `target_init` | Pair: `unrel \| target_right` vs `unrel \| target_wrong` | Crossed: `p0 == p1 == p2` (`256` world queries) | Crossed: `p0(LAST)` vs `p0(FIRST)` (`n=34 / 30`) | Crossed: `p1(LAST)` vs `p1(FIRST)` (`n=30 / 34`) |
|---|---:|---:|---:|---:|---:|---:|
| **`a4_wy`** | **`94.5% / 93.0%`** (`121/128`, `119/128`) | `63/128` vs `64/128` (**`99.2%`**) | **`3.9%`** (`n=76`) vs `56.7%` (`n=52`) | **`93.4%`** (`239/256`) | **`72.1%`** vs **`0.0%`** | **`75.0%`** vs **`0.0%`** |
| **`a4_innov`** | **`96.1% / 99.2%`** (`123/128`, `127/128`) | `60/128` vs `64/128` (**`96.9%`**) | **`0.0%`** (`n=43`) vs `42.4%` (`n=85`) | **`99.2%`** (`254/256`) | **`42.6%`** vs **`5.0%`** | **`45.0%`** vs **`0.0%`** |
| **`query_blind`** | `100.0% / 100.0%` (`128/128`, `128/128`) | `70/128` vs `55/128` (`97.7%`) | `0.0%` (`n=74`) vs `50.9%` (`n=54`) | `100.0%` (`256/256`) | `36.8%` vs `10.0%` | `35.0%` vs `4.4%` |

*(Canary #1 `a4_wy` showed the exact same collapse: `p_nat == p_unrel` in `100.0% / 98.4%`, `p0 == p1 == p2` in `95.3%`, `p0(LAST) = 66.2%` vs `p0(FIRST) = 1.7%`, `p1(LAST) = 65.0%` vs `p1(FIRST) = 0.0%`.)*

### Mechanistic Synthesis (What Worked vs. What Fundamentally Collapsed)
1. **What genuinely worked (Zero filler drift & 4K→16K single-slot transport)**:
   - On `a4_wy` (Canary #2), filler degradation over **both 4K and 16K** is literally **`0.0 pp`** (`M_I -> M_B`: `49.2% -> 49.2%` @ 4K and `50.0% -> 50.0%` @ 16K; `M_D -> M_F`: `25.4% -> 25.4%` @ 4K and `14.1% -> 14.1%` @ 16K).
   - On 16K zero-shot target routing, `a4_wy` actually jumped to **`75.0% (24/32)`** (`68.8%` `copy_gen`, `81.2%` genuine donor redirect, `90.9%` fixed/rerouted rebind retention, `0%` zero/swap, `0` KV mutation), far outperforming `query_blind` (`46.9%` @ 16K) on 16K target selectivity.
   - `a4_innov` escaped Canary #1's dead-gate plateau (`0% -> 33.6%` @ 4K, `40.6%` @ 16K) and learned the **exact intended latch gating pattern** (`latch_project = 0.411`, `latch_vault = 9.87e-8`, `latch_post_filler = 0.089`).
2. **What decisively collapsed (Rank-1 single-slot overwrite basin — even on the training set!)**:
   - Every learned arm (`a4_wy`, `a4_innov`, `query_blind`) converged to the **same training CE floor (`ma100_ce = 0.78–0.82`)** and behaved as a **rank-1 "last-written vault" register**:
     - At `M_I` (initial binding clause), the second-listed entity overwrites the first-listed entity (`96.9%–99.2%` exact sum of `unrel` + `target_init`).
     - At `M_D` (directive clause), the updated target vault overwrites the single slot, causing `p_nat == p_unrel` on `93%–99%` of pairs and driving `unrel | target_right` down to `0.0%–3.9%` and `J4 = 0.0%`.
     - On `R2 (Crossed-Update)`, the second directive overwrites the first (`p_LAST = 72–75%` vs `p_FIRST = 0.0%`, `crossed_both = 0.0%`).
   - **Why even the Causal Key-Latch did not break this basin**:
     - Under single-update retrieval CE (`0.5 * ce_t + 0.5 * ce_u`) on a frozen `Qwen2.5-1.5B` layer-12 backbone, the isolated question `"What is the active vault code for Project [X]? Code: "` shares 13/14 boilerplate tokens across all entities, and distinct unseen entity nouns share a strong common proper-noun/syntax subspace in layer-12 residual space.
     - Collapsing `q_pool` + `W_ent` to a constant rank-1 key direction drops CE immediately from `ln(16) = 2.77 -> 0.78` with zero OOD entity-orthogonalization effort — trapping SGD permanently in the `query_blind` attractor.
     - **Contrast with Ratified Native Co-Trained Phase II (`A4 = 94.22% @ 4K / 92.55% @ 16K, 0.0000% local flip`)**: Co-training aligns the token embedding / residual geometry *jointly* with the Delta-Rule associative state $M \in \mathbb{R}^{d \times d}$, whereas a small frozen-backbone router trained only from retrieval CE without entity-level key supervision or co-trained entity geometry falls into rank-1 overwrite collapse.
   - **Honest Retroactive Downgrade of Probe 4c**: Because Probe 4c lacked `J4`, `R2 (crossed)`, and `query_blind`, its `57.8%` @ 4K / `40.6%` @ 16K (`unrelated = 27%–32%`) cannot be claimed as multi-entity associative addressing; it must be reported transparently alongside Stage B as single-slot counterfactual routing evidence only.

---

## 4. Three Specific Questions for Turn-12 `6.3 Astra Pro` Ruling

Please give a sharp, decisive ruling on three concrete points:

1. **Formal Stop-Loss & Code-Hub Closure (`code_stage_complete`)**:
   - Do you ratify closing the Regime 2 `NoPEPageRouter` preservation-repair line right here per Turn-11 §7 (zero further preservation sweeps, zero Stage C/D compute burn on a collapsed multi-entity router), and transitioning our main effort to **`paper-writing-relay`**?
2. **One Optional Micro-Diagnostic vs. Immediate Paper Handoff**:
   - Before writing the paper, is it better to **close Code Hub immediately** with our current irrefutable Stage B ledger (Canaries #1 + #2 + `R2` LAST-vs-FIRST forensic table), **OR** should we run at most **ONE** tiny (`< 15 min`, strictly diagnostic — NOT a sweep or method rescue) frozen-feature geometry probe (e.g., measuring raw `cos(h_12[entity_A], h_12[entity_B])` and trained `cos(q_hat_target, q_hat_unrelated)` on the archived Canary #2 checkpoints/cache) to sharpen the exact mechanistic explanation in the paper's Regime 2 boundary section?
3. **Top-Venue Paper Framing & Claim-Boundary Stress Test**:
   - We plan to structure the manuscript as a rigorous **two-regime empirical & mechanistic study** of ReMapKV under immutable prefix KV:
     - **Centerpiece (Regime 1 — Native Co-Trained, Ratified `GATE2_CONFIRMED_PASS` on `residual_contention`, 5 seeds × 120 shards + `M1–M4`)**: Dedicated query/address transport (`A4`) reaches `94.22%` @ 4K (`+5.02 pp` vs `A3`, `+9.01 pp` vs `A2`, `+17.03 pp` vs `A7`) and `92.55%` @ 16K-ZS (`+7.35 pp` vs `A3`, `+17.36 pp` vs `A2`, `+15.93 pp` vs `A7`), `0.0000%` local flip across `20,480` swaps, `100%` counterfactual swap exchange, `0` KV mutation, and `M2` lower-tail nonpositive distractor margin `-3.457 pp [-4.705, -2.209]` (with `standard_revision = STOP` / `A3` tie and Quality/Mechanism scope — zero efficiency claims — transparently disclosed).
     - **Honest Pretrained Boundary Chapter (Regime 2 — Frozen `Qwen2.5-1.5B-Instruct`, 2-Level Negative/Boundary Progression)**:
       - *Level 1 (Frozen pre-RoPE `top_k=4` adapter, Stage 0A v4.1–v5.2.2 + Probes 1/3)*: `0–3.1%` OOD under immutable KV + hard-`amax` multi-page competition.
       - *Level 2 (Isolated Layer-12 `NoPEPageRouter`, `top_k=1`, Stage A–B)*: Breaks the single-slot counterfactual transport & 4K→16K zero-shot extrapolation barrier (`a4_wy` reaches `75.0%` @ 16K-ZS, `0.0 pp` filler drift across 16K, `90.9%–100%` rebind retention), **yet** our `R2` crossed-update + `J4` + `query_blind` controls reveal a sharp **rank-1 single-slot overwrite collapse** (`J4 = 0.0%`, `crossed_both = 0.0%`, `p_LAST = 72–75%` vs `p_FIRST = 0.0%`, `p0==p1==p2` `93–99%`), isolating **frozen-backbone entity-key orthogonalization** (rather than filler forgetting or KV immutability) as the exact remaining barrier for plug-and-play pretrained deployment.
   - Does this two-regime framing stand up to top-venue (`ICLR` / `NeurIPS` / `ICML`) peer review without overclaiming? Please list any **exact claim boundaries or mandatory caveats** we must lock into our `Claims-Evidence Matrix` before starting `paper-writing-relay`.
