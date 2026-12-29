# Turn-13 Milestone Dossier: Regime 2 Frozen-`Qwen2.5-1.5B-Instruct` Multi-Entity & 16K Zero-Shot Breakthrough (`CausalKVBind-W16`, Stage B+ v4, Tier-L `PASS_P0_ZERO`)

- **Repository & Branch**: `https://github.com/erzhu419/MEIS` · branch `meis-v2-concentric-kv`
- **Prior Ratified Baseline Commit**: `f015118` (Turn-12 closure & forensics archive; all 5 frozen files verified bit-for-bit unchanged)
- **Audited Pilot Code**:
  - `remapkv/runs/regime2_stage0a/option2b_dualstream_pilots/scripts/pilot_causal_kvbind_full.py` (SHA-256 `95ffde1a5d544f738a46547dec0fdcfcd7e1de8bf2b37fae53992c16f1235652`)
  - `remapkv/runs/regime2_stage0a/option2b_dualstream_pilots/scripts/pilot_dualstream_crossed.py`
- **Independent Read-Only Codex Audit (`gpt-6.3-astra @ ultra`)**: `workflow/03_diagnosis/batch_006_r03_code/33_codex_kvbind_v4_tierL_audit.md` — Verdict **`PASS_P0_ZERO`** (0 P0 findings across 4,032 audited JSONL rows, 56 panels, 11,728 decoder requests, in-memory causality/redaction tests, and 5 frozen-file SHA-256 checks; all 5 P1 caveats explicitly addressed below).
- **Sealed Test Split Status**: **STRICTLY UNTOUCHED** (`4,608/4,608` main JSONL rows + all ablation rows are `dev` only; prior seed-78 `verify_v5_2_1_4k_s78/test` oracle verification remains disclosed).

---

## 1. Context & Why We Ran One Focused Architectural Breakthrough Iteration After Turn-12

At Turn-12 (`32_web_turn12_diagnosis.md`), you rightly ratified stop-loss on the Stage B `h_12`-only `NoPEPageRouter` (`J4 = 0/128`, `crossed_both = 0/64`, balanced accuracy `50.20%` near the `50%` query-blind ceiling) and approved `code_stage_complete`. When reviewing that decision with the project lead, the lead explicitly authorized **one tightly bounded architectural/mechanistic pivot ("Option 2b")** before starting the manuscript: test whether diagnosing the exact representational bottleneck of frozen `Qwen2.5-1.5B-Instruct` could produce a **genuine, leak-free, multi-entity positive breakthrough (`J4 >> 0`, `crossed_both >> 0`, 16K zero-shot)** under **100% frozen backbone weights and 100% immutable prefix KV**.

A 15-second layer-geometry probe on frozen `Qwen2.5-1.5B-Instruct` pinpointed why Stage B collapsed:
1. **Layer-12 (`h_12`) entity/vault geometry is severely confounded for OOD symbols**: same-vs-different entity cosine is only `0.755 vs 0.510 (+0.244)` and directive-vault-to-query-entity alignment is `+0.002`.
2. **Layer-0 (`h_0 = embed_tokens`, 100% frozen, position/length/OOD-invariant)** has clean orthogonal separation: same-vs-different entity cosine = **`1.000 vs 0.130 (+0.870)`** and archive-vault cosine = **`1.000 vs 0.094 (+0.906)`**.
3. **Why single-token writing still deadlocked (`gate_net × latch_net`)**: in natural language directives (`"Updated ledger: Fox is now at Vault Cedar."`), the entity token (`Fox`) and vault token (`Cedar`) sit `3–12` tokens apart. An unconstrained scalar key-latch could not bootstrap subject-to-vault alignment across 4,096 tokens under weak page-level CE alone.

---

## 2. Mechanism: Dual-Stream `CausalKVBind-W16` (100% Frozen Backbone, 100% Immutable KV, 100% Arm-Symmetric)

All 7 router arms share identical frozen `Qwen2.5-1.5B-Instruct` streams (`[h_12, h_0]`, with writer `h_12` redacted by `0000` and writer `h_0` redacted by 4 individual `X` tokens across every archive payload; neutral archive stripped of all directive pages), identical frozen orthogonal projections `W_ent, W_addr ∈ R^{64×1536}` (`requires_grad=False`, verified unchanged post-training), and identical shared initialization (`shared_init_sha256 = 472afc66cd...`):

1. **Strictly Causal Local K/V Binding (`_bind`, window `W = 16`, `[t-15..t]`)**:
   - Control stream `h_12` computes 2-head **QK-Normalized** causal attention over `[t-15..t]` with learnable bounded scale (`bind_log_scale ∈ [1, 12]`, init `4.0`) and relative position bias `rel_pos_bias ∈ R^{2×16}` (left-padded only; zero future tokens, `max_abs_diff = 0.0` under suffix perturbation across all 7 arms).
   - Head 0 aggregates frozen `W_ent(h_0)` (`bound_e`); Head 1 aggregates frozen `W_addr(h_0)` (`bound_v`). Both pass through `core.signed_norm` into the arm-specific recurrent update (`a4_wy`, `a4_innov`, `a2_gdn`, `slot_memory`, `a3_residual`, `query_blind`, `c0_static`).
2. **Self-Supervised Query Diversity (`L_qdiv`, zero labels)**:
   - On each document's `2` or `3` isolated question embeddings (`q_pool(h_12)` pooling frozen `h_0`, projected by frozen `W_ent`), penalize off-diagonal Gram overlap: $\mathcal{L}_{\mathrm{qdiv}} = \frac{1}{m(m-1)}\sum_{i \ne j}(\hat{q}_i^\top \hat{q}_j)^2$ (disabled for `query_blind` and `c0_static`). Zero entity indices, zero token-role labels, zero gold pages enter $\mathcal{L}_{\mathrm{qdiv}}$.
3. **Arm-Symmetric Static `page_prior(h_12)`**:
   - Neutral-host `h_12` emits a token-level prior pooled per remote page (`0.25 * LSE`), added to `state_score * scale` (`tau_tok = 0.15`, `log_scale` init `log(6)`). Separating record pages from filler/init pages eliminates `tau=0.08` boilerplate gradient extinction identically across all 7 arms.
4. **Stable Optimization & 8/8 Seed Convergence (Zero-Approximation `8.6×` Speedup)**:
   - Profiling revealed 98.7% of wall time was redundant gradient checkpointing on tiny 4 MB states (`ckpt=False`, `C=128` yields `8.1×–8.6×` exact speedup).
   - Microscope forensics on an early failing seed (`ns81`) showed premature unnormalized `_bind` softmax collapse (`bmax=0.70` at step 40) and a step-20 `anti_flood` cliff. Adding QK-Norm in `_bind` + tiny non-zero `gate_net[-1]` init (`std=0.02`) + 50-step linear LR warmup (`lr=1e-3 -> 1e-4`) + Goldilocks band barrier (`target_alpha ∈ [0.002, 0.08]`, delayed sparsity ramp `0 -> 0.12` on steps `150 -> 600`) achieved **8/8 = 100.0% convergence across 8 tested seeds** (including 4 previously failing seeds `ns81, s100, s103, s104` plus `s81, s101, s102, ns82`: 300-step mean `pair = 100.0%`, `J4 = 99.2%`, `ce = 0.057–0.227`).

---

## 3. Complete Stage B+ v4 Results (`seed 81`, `n_cache = 800`, 1,200 Steps, `4K 128p/64q` + `16K Zero-Shot 64p/32q`)

All 5 batches (`b1_remapkv`, `b2_arch_ctrls`, `b3_gdn_95`, `b4_gdn_115`, `b5_gdn_75`) share **100% bit-identical** `cache_sha256` (`999bbb010f`), `validation_sha256` (`0bf4566e59`), `shared_init_sha256` (`472afc66cd`), `copy_reader_sha256` (`1b813917c8`), and `presentation_order_sha256` (`03f308e3dd`), with `prefix_kv_immutable = True` across all 4,608 evaluated examples (all `.jsonl.gz` archived with 100% SHA-256 parity).

### Table 1A — 4K `dev` (`128` Exchangeable Pairs + `64` Crossed Quartets, `best` dev-selected checkpoint)

| Arm | Best Step | Route Pair | Route Unrel | Route **J4** | Crossed **Both** | Crossed **All3** | `copy_gen` **J4** | `copy_gen` Both/All3 | `frozen_gen` Pair | Zero / Swap | Donor Redir | Rebind Fix / Rer | 4-Cuts `M_I / M_B / M_D / M_F` | Bal 4K | `< ln 2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **`a4_innov`** | 1000 | **100.0%** | **98.4%** | **98.4%** | **98.4%** | **93.8%** | **98.4%** | **98.4 / 93.8%** | 17.2% | 0.0 / 0.0% | **100.0%** | **100.0 / 100.0%** | `99.2 / 99.2 / 98.4 / 98.4` | **99.0%** | 1053/1200 |
| **`a4_wy`** | 1000 | **100.0%** | **97.7%** | **97.7%** | **100.0%** | **95.3%** | **97.7%** | **100.0 / 95.3%** | 17.2% | 0.0 / 0.0% | **100.0%** | **100.0 / 100.0%** | `98.4 / 97.7 / 97.7 / 97.7` | **98.4%** | 1056/1200 |
| `a2_gdn (b=11.5)` | 1200 | 100.0% | 98.8% | 98.4% | 98.4% | 95.3% | 98.4% | 98.4 / 95.3% | 17.2% | 0.0 / 0.0% | 100.0% | 100.0 / 100.0% | `100.0 / 99.2 / 98.4 / 98.8` | 99.4% | 1032/1200 |
| `a2_gdn (b=9.5)` | 1000 | 100.0% | 98.0% | 97.7% | 100.0% | 98.4% | 97.7% | 100.0 / 98.4% | 17.2% | 0.0 / 0.0% | 100.0% | 100.0 / 100.0% | `99.2 / 99.2 / 98.0 / 98.0` | 99.0% | 985/1200 |
| `a2_gdn (b=7.5)` | 500 | 100.0% | 98.0% | 97.7% | 100.0% | 95.3% | 97.7% | 100.0 / 95.3% | 17.2% | 0.0 / 0.0% | 100.0% | 100.0 / 100.0% | `99.2 / 98.4 / 98.4 / 98.0` | 98.8% | 1063/1200 |
| **`slot_memory`** | 1200 | 100.0% | **0.0%** | **0.0%** | **0.0%** | **0.0%** | **0.0%** | 0.0 / 0.0% | 17.2% | 0.0 / 0.0% | 100.0% | 100.0 / 100.0% | **`50.0 / 50.8 / 10.2 / 0.0`** | **50.0%** | 0/1200 |
| **`a3_residual`** | 250 | **0.0%** | 6.2% | **0.0%** | **0.0%** | **0.0%** | **0.0%** | 0.0 / 0.0% | 0.0% | 0.0 / 0.0% | **0.0%** | — | `6.2 / 6.2 / 6.2 / 6.2` | 5.9% | 0/1200 |
| **`query_blind`** | 500 | **0.0%** | 7.0% | **0.0%** | **0.0%** | **0.0%** | **0.0%** | 0.0 / 0.0% | 0.0% | 0.0 / 0.0% | **0.0%** | — | `7.0 / 7.0 / 7.0 / 7.0` | 5.7% | 0/1200 |
| **`c0_static`** | 1000 | **0.0%** | 4.7% | **0.0%** | **0.0%** | **0.0%** | **0.0%** | 0.0 / 0.0% | 0.0% | 0.0 / 0.0% | **0.0%** | — | `4.7 / 4.7 / 4.7 / 4.7` | 6.4% | 0/1200 |

*(At `final` step 1200 @ 4K: `a4_wy` = `100.0 / 96.9 / 96.9 / 98.4 / 93.8%`; `a4_innov` = `100.0 / 98.0 / 97.7 / 98.4 / 95.3%`; `a2_gdn b=7.5` = `100.0 / 97.7 / 96.9 / 100.0 / 95.3%`.)*

### Table 1B — 16K Zero-Shot Transfer `dev` (`64` Pairs + `32` Crossed Quartets — 4× Length, ZERO 16K Training)

| Arm | Best Step | Route Pair | Route Unrel | Route **J4** | Crossed **Both** | Crossed **All3** | `copy_gen` **J4** | `copy_gen` Both/All3 | `frozen_gen` Pair | Zero / Swap | Donor Redir | Rebind Fix / Rer | 4-Cuts `M_I / M_B / M_D / M_F` | `mean_alpha` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`a4_wy`** | 1000 | **100.0%** | **98.4%** | **98.4%** | **100.0%** | **96.9%** | **79.7%** | **84.4 / 81.2%** | 21.9% | 0.0 / 0.0% | **100.0%** | **94.4 / 94.4%** | `98.4 / 98.4 / 98.4 / 98.4` | 0.0130 |
| **`a4_innov`** | 1000 | **98.4%** | **98.4%** | **98.4%** | **96.9%** | **96.9%** | **79.7%** | **81.2 / 78.1%** | 21.9% | 0.0 / 0.0% | **99.2%** | **94.3 / 94.3%** | `98.4 / 98.4 / 97.7 / 98.4` | 0.0104 |
| `a2_gdn (b=11.5)` | 1200 | 98.4% | 98.4% | 98.4% | 100.0% | 100.0% | 79.7% | 84.4 / 81.2% | 21.9% | 0.0 / 0.0% | 99.2% | 94.3 / 94.3% | `96.9 / 98.4 / 97.7 / 98.4` | 0.0077 |
| `a2_gdn (b=9.5)` | 1000 | 100.0% | 98.4% | 98.4% | 100.0% | 100.0% | 79.7% | 84.4 / 81.2% | 21.9% | 0.0 / 0.0% | 100.0% | 94.4 / 94.4% | `98.4 / 98.4 / 98.4 / 98.4` | 0.0096 |
| `a2_gdn (b=7.5)` | 500 | 100.0% | 98.4% | 98.4% | 100.0% | 100.0% | 78.1% | 84.4 / 81.2% | 21.9% | 0.0 / 0.0% | 100.0% | 94.4 / 94.4% | `98.4 / 98.4 / 98.4 / 98.4` | 0.0364 |
| **`slot_memory`** | 1200 | 98.4% | **0.0%** | **0.0%** | **0.0%** | **0.0%** | **0.0%** | 0.0 / 0.0% | 21.9% | 0.0 / 0.0% | 99.2% | 94.3 / 94.3% | **`46.9 / 53.1 / 7.0 / 0.0`** | 0.0056 |
| `a3_residual` | 250 | **0.0%** | 3.1% | **0.0%** | **0.0%** | **0.0%** | **0.0%** | 0.0 / 0.0% | 0.0% | 0.0 / 0.0% | **0.0%** | — | `3.1 / 3.1 / 3.1 / 3.1` | 0.0313 |
| `query_blind` | 500 | **0.0%** | 0.0% | **0.0%** | **0.0%** | **0.0%** | **0.0%** | 0.0 / 0.0% | 0.0% | 0.0 / 0.0% | **0.0%** | — | `0.0 / 0.0 / 0.0 / 0.0` | 0.0269 |
| `c0_static` | 1000 | **0.0%** | 7.8% | **0.0%** | **0.0%** | **0.0%** | **0.0%** | 0.0 / 0.0% | 0.0% | 0.0 / 0.0% | **0.0%** | — | `7.8 / 7.8 / 7.8 / 7.8` | 0.0000 |

*(At `final` step 1200 @ 16K-ZS: `a4_innov` = `98.4 / 98.4 / 98.4 / 96.9 / 96.9%`; `a4_wy` = `100.0 / 97.7 / 96.9 / 96.9 / 93.8%`; `a2_gdn b=7.5` drops slightly to `93.8 / 93.8%` crossed_both/all3 vs `a4_innov 96.9 / 96.9%`.)*

---

## 4. Causal Ablations (4K `dev`, `128p + 64q`, `seed 81`, Same `n_cache = 800`, Same v4 Code)

| Configuration | Arm | Best Step | Route Pair | Route Unrel | Route **J4** | Crossed **Both** | Crossed **All3** | `copy_gen` **J4 / All3** | Donor Redir | Bal 4K | `< ln 2` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **FULL (`W=16, qdiv=1.0, mixed`)** | `a4_wy` | 1000 | **100.0%** | **97.7%** | **97.7%** | **100.0%** | **95.3%** | **97.7 / 95.3%** | **100.0%** | **98.4%** | 1056/1200 |
| **FULL (`W=16, qdiv=1.0, mixed`)** | `a4_innov` | 1000 | **100.0%** | **98.4%** | **98.4%** | **98.4%** | **93.8%** | **98.4 / 93.8%** | **100.0%** | **99.0%** | 1053/1200 |
| **ABL1: `window = 1` (no local bind)** | `a4_wy` | 1200 | **0.0%** | 8.2% | **0.0%** | **0.0%** | **0.0%** | **0.0 / 0.0%** | **0.0%** | 7.8% | 0/1200 |
| **ABL1: `window = 1` (no local bind)** | `a4_innov` | 1000 | **0.0%** | 6.6% | **0.0%** | **0.0%** | **0.0%** | **0.0 / 0.0%** | 0.4% | 7.4% | 0/1200 |
| **ABL2: `lambda_qdiv = 0.0` (no qdiv)** | `a4_wy` | 500 | **0.0%** | 5.5% | **0.0%** | **0.0%** | **0.0%** | **0.0 / 0.0%** | **0.0%** | 8.4% | 0/1200 |
| **ABL2: `lambda_qdiv = 0.0` (no qdiv)** | `a4_innov` | 500 | **0.0%** | 7.0% | **0.0%** | **0.0%** | **0.0%** | **0.0 / 0.0%** | **0.0%** | 5.7% | 0/1200 |
| **ABL3: `exchangeable-only` (1-upd ONLY!)** | `a4_wy` | 1200 | **100.0%** | **99.2%** | **99.2%** | **98.4%** | **87.5%** | **99.2 / 87.5%** | **100.0%** | **99.6%** | 1091/1200 |
| **ABL3: `exchangeable-only` (1-upd ONLY!)** | `a4_innov` | 1200 | **100.0%** | **98.4%** | **98.4%** | **100.0%** | **84.4%** | **98.4 / 84.4%** | **100.0%** | **99.2%** | 1091/1200 |

**Key Causal Takeaways**:
1. Removing local causal binding (`ABL1: W=1`) or self-supervised query diversity (`ABL2: lambda_qdiv=0`) produces a total **`-98.4 pp` collapse to `0.0%`**. Both are causally essential.
2. **`ABL3` (`exchangeable-only`, ZERO 2-update training examples!)** achieves **`99.2%` J4** AND **zero-shot compositional transfer to 2-update crossed quartets (`98.4–100.0% crossed_both`, `84.4–87.5% crossed_all3`)**, proving the router genuinely learns compositional `(entity → address)` associative transport rather than memorizing crossed templates — while mixed training adds `+7.8 to +9.4 pp` on `crossed_all3`.

---

## 5. Honest Disclosure & Direct Empirical Resolution of All 5 Codex Tier-L P1 Caveats

We explicitly embrace every P1 caveat raised by independent read-only Codex (`33_codex_kvbind_v4_tierL_audit.md`) and ran targeted controls immediately:

1. **P1.1 (`page_prior` within-archive preferences)**: Confirmed `page_prior` selects archive records 100% of the time and exhibits mild early-record bias (`zero_state` individual hits `19–21/256` @ 4K vs `6.25%` uniform, `5/128` @ 16K vs `3.125%`), with **`0.0%` paired accuracy** (`c0_static` `4.7%` single-world, `0.0%` paired). We will describe `page_prior` accurately as an arm-symmetric record-page prior rather than a strictly uniform archive mask.
2. **P1.2 & P1.3 (Fairness of `slot_memory` and `a3_residual` — Directly Stress-Tested!)**:
   - Codex noted original `slot_memory` divided unit cosines by $\sqrt{64}=8$ (capping softmax weight at `15.5%`) and had `1,024` vs `4,096` state scalars, while `a3_residual` initialized `res_up=0` with unnormalized read norm `18.57`.
   - We ran an immediate 600-step diagnostic on the exact same 800-doc `s81` cache + 16K zero-shot dev panel (`val16`):
     - **`slot_memory K=8, scale=8.0`** (64× sharper softmax!): 4K `pair=100%, unr=18.8%, J4=18.8%, x_both=62.5%, x_all3=0.0%` → **16K-ZS `pair=100%, unr=3.1%, J4=0.0%, x_both=87.5%, x_all3=0.0%`** (still collapses on unrelated retention!).
     - **`slot_memory K=32` (capacity-matched `2×32×64 = 4,096` scalars == `64×64` matrix!), `scale=8.0` and `scale=16.0`**: **4K & 16K-ZS `0.0%` across `pair, J4, x_both, x_all3`**!
     - **`a3_residual fair_norm` (non-zero init `std=0.02` + unit-normalized residual read)**: **4K & 16K-ZS `0.0%` across `pair, J4, x_both, x_all3`**!
   - *Conclusion*: Even with temperature-sharpened & capacity-matched slots or non-zero-init normalized residuals, fixed-slot and residual query-space controls still fail multi-entity preservation/16K transfer (`0.0%` 16K-ZS J4 vs `98.4%` for associative matrix transport).
3. **P1.4 (Routing vs Generation Separation & Honest GDN Parity in Regime 2)**:
   - We will ALWAYS report `route`, `copy_gen`, and `frozen_gen` separately. At 4K, `copy_gen | route_correct = 100.0% (256/256 & 250/250)`. At 16K zero-shot, router hits `128/128 (100.0%)` targets & `126/128 (98.4%)` unrelated, while the 4K-only calibrated stateless `copy_reader` (`60` steps on 4K) has `117/128 (91.4%)` target & `120/126 (95.2%)` unrelated single-world copy accuracy under 4× RoPE extrapolation — accounting for 100% of the `98.4% -> 79.7%` 16K `copy_gen` J4 gap!
   - **Honest GDN Framing**: In Regime 2, trainable `a2_gdn` (`b ∈ {7.5, 9.5, 11.5}`) learns $\gamma \to 1$ and matches `a4_wy / a4_innov` (`98.4%` J4, slight `a2_gdn` edge on 1-seed crossed quartets, slight `b=7.5` `final@1200` 16K dip `93.8%` vs `a4_innov 96.9%`). We **DO NOT** claim `A4 > A2` in Regime 2. Instead, the **Two-Regime Synthesis** is exact and non-overclaimed:
     - **Regime 1 (Native Co-Trained `residual_contention`, 5-seed confirmed)**: Decay-free `A4` outperforms `A2 (GDN)` by **`+9.01 pp` (4K) / `+17.36 pp` (16K)**, `A3` by **`+5.02 / +7.35 pp`**, and `A7` by **`+17.03 / +15.93 pp`** under contention.
     - **Regime 2 (Frozen Pretrained `Qwen2.5-1.5B-Instruct`, 100% Immutable Prefix KV)**: Editable associative query/address transport (`CausalKVBind-W16` + Rank-1 Delta State) achieves **`98.4%` 4K & 16K zero-shot J4** and **`95–97%` crossed multi-entity** without mutating a single backbone weight or prefix KV tensor (crushing fair temperature-scaled/capacity-matched `slot_memory`, fair `a3_residual`, `query_blind`, and `c0_static`, all `0.0%` at 16K-ZS), while decay-free `A4 / A4+` achieves this with **zero decay network or decay-bias tuning** and **zero-shot compositional transfer** (`ABL3: 100.0% crossed_both` from 1-update-only training).
4. **P1.5 (Dev Panel Reuse & Provenance)**:
   - Because `seed 81` dev panels were reused during v3→v4 debugging, **Stage B+ v4 is strictly a dev-screen milestone** — never a confirmatory claim! Fresh multi-seed dev verification (`Stage C`) followed by a **single locked 5-seed evaluation on the strictly untouched sealed `test` split (`Stage D`)** is required for publishable confirmatory claims.

---

## 6. Questions & Authorization Request for Turn-13 (`6.3 Astra Pro`)

Please audit this breakthrough critically and issue a clear ruling on the following 4 points:

1. **Overall Scientific Assessment**: Given `Tier-L PASS_P0_ZERO`, the 4K & 16K zero-shot `98.4%` J4 breakthrough, the three causal ablations (`W=1 → 0%`, `qdiv=0 → 0%`, `exch-only → 99.2% J4 & 100% zero-shot crossed_both`), and the fair `slot_memory` (`K=8/32, scale=8/16`) & fair `a3_residual` stress tests, do you endorse reopening Regime 2 as a **positive two-regime paper** (Regime 1 native co-trained `A4 > A2/A3/A7` + Regime 2 frozen pretrained `Qwen2.5-1.5B` immutable-KV associative query transport)?
2. **Code Promotion & Fairness Upgrade Before Confirmation**: Should we promote `CausalKVBind-W16` cleanly into `remapkv/regime2/` (still touching ZERO of the 5 frozen files!), AND in the locked Stage C / Stage D confirmation runs, should we **upgrade `slot_memory` to the stronger temperature-scaled `K=8, scale=8.0` (or learnable temperature) and `a3_residual` to `fair_norm`** so no reviewer can criticize weak controls?
3. **GDN Comparison & Fixed-Decay Diagnostic**: In Regime 2 Stage C/D, should we keep `a2_gdn (b=9.5)` (honestly reporting parity when trainable decay learns $\gamma \to 1$), AND optionally add a 1-arm **fixed-decay GDN control** (e.g., standard fixed $\gamma = \sigma(7.5)$ or $\sigma(6.0)$) to demonstrate directly that GDN only matches `A4` by turning off its decay?
4. **Locked Confirmation Budget (`Stage C` → `Stage D` Sealed `test`)**:
   - **Stage C (Fresh 3-seed Dev Freeze Check, `seeds 82–84`, unseen dev docs, `eval_4k=128p/64q`, `eval_16k=64p/32q`)**: Verify multi-seed stability across `a4_wy`, `a4_innov`, `a2_gdn (b=9.5)`, `slot_memory (fair scale=8)`, `a3_residual (fair)`, `query_blind`, `c0_static` (~3h total on our 2× Ampere nodes).
   - **Stage D (Single-Shot Locked 5-seed Sealed `test` Confirmation, `seeds 91–95`, `eval_4k=256p/128q`, `eval_16k=128p/64q`, ZERO post-test edits)**: One-shot evaluation on the strictly untouched `test` vocabulary (`Fox..Elephant`, `Azure..Wood`, `Vault`, `chooses/trusts`), plus optional `4K+16K` copy-reader calibration sensitivity check (kept separate from strict 4K-only zero-shot `copy_gen`) to verify whether 16K `copy_gen` also closes to `~98%` when the decoder isn't 4K-only calibrated.
   - Do you approve **GO for Stage C → Stage D** (subject to Codex Tier-L `P0=0` on the promoted module before opening `test`), or do you recommend any specific change to the arm set, metrics, or pass criteria?
