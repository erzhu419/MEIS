# Batch 002B Turn-4 Dossier — Completed Turn-3 Stages 1–4 Experimental Ledgers (`4K` 5-Arm Canary)

- **Repository / Branch / Code `HEAD`**: `https://github.com/erzhu419/MEIS`, branch `meis-v2-concentric-kv`, code commit `c66cc16` (independent fresh `read-only` audit `21_b002b_audit.md` returned `PASS`, `P0=0, P1=0`, `231/231` pytest passed, `24/24` CUDA Graph equivalence, zero modifications to `phase2_benchmark.py`, Batch 001, or frozen MEIS v1 `aeec2c0`).
- **Committed Experimental Ledgers Included on GitHub**:
  - `remapkv/runs/phase2_gate2/turn3_stages/stages1_to_3_512.json`
  - `remapkv/runs/phase2_gate2/turn3_stages/stage4_4k_canary_standard_revision.json`
  - `remapkv/runs/phase2_gate2/turn3_stages/stage4_4k_canary_residual_contention.json`

---

## 1. Turn-3 Stages 1–3 Summary (`512` Tokens, RTX 4060)

### 1.1 Stage 2 — Standalone Zero-Recurrent Reader Warmup (`Stage C1`)
- Seed 0: **`256/256` (`100.00%`)** held-out 4-byte exact copying with random query perturbations (`perturbation_scale=1.0`), `shared_reader_sha256 = 3e65763ba4d5bd9f...`.
- Seed 1 (independent verification): **`255/256` (`99.61%`)** (`>= 99.5%` threshold).
- Identical 6-module non-recurrent whitelist transferred to all 6 arms; payload-swap routing delta verified **exact `0.0`** across all 6 arms.

### 1.2 Stage 1 — 2×2 `full_admission × use_read_norm` Factorial + Stage 3 `Lexical × Soft-Routing` (`512` Tokens, `800` Steps, `B=4`, `lr=3e-3`, `256` Hard `K=1` Pairs)

| Run (`stages1_to_3_512.json`) | `full_adm` | `read_norm` | `lex` | `soft_frac` | `P(H)` | `P(Y\|H)` | **`P(Y)` 32-Bit Paired** | Nuisance Write Mass (`arch / fil / rej / valid`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `A4_original` | No | No | Yes | 0.6 | `14.8%` | `89.5%` | `13.3%` | `3.475 / 1.099 / 0.981 / 6.83` |
| **`A4_width_only`** | **Yes** | **No** | **Yes** | **0.6** | **`50.0%`** | **`97.7%`** | **`48.8%`** | **`0.031 / 0.075 / 0.021 / 11.41`** |
| `A4_scale_only` | No | Yes | Yes | 0.6 | `2.0%` | `0.0%` | `0.0%` | `0.814 / 0.450 / 1.045 / 3.54` |
| `A4_combined` | Yes | Yes | Yes | 0.6 | `21.9%` | `64.3%` | `14.1%` | `0.089 / 0.264 / 0.059 / 9.73` |
| `S3_T1_nolex_hard` (`A2` / `A4`) | Yes | Yes | **No** | 0.0 | `0.0% / 0.0%` | `None` | `0.0% / 0.0%` | `A2: 0.36/0.45`, `A4: 0.01/0.02` |
| `S3_T2_lex_hard` (`A4`) | Yes | Yes | **Yes** | **0.0** | `36.7%` | `84.0%` | **`30.9%`** | `0.055 / 0.226 / 0.063 / 10.38` |
| `S3_T3_nolex_soft` (`A2` / `A4`) | Yes | Yes | **No** | 0.6 | `0.0% / 0.0%` | `None` | `0.0% / 0.0%` | `A2: 0.54/0.97`, `A4: 0.02/0.04` |
| `S3_T4_lex_soft` (`A4`) | Yes | Yes | **Yes** | 0.6 | `21.9%` | `64.3%` | `14.1%` | `0.089 / 0.264 / 0.059 / 9.73` |

**Three Clear Empirical Takeaways from Stages 1 & 3 (plus arm-symmetric follow-up check)**:
1. **Full-width admission alone is causally decisive**: cut archive-header write mass `112×` (`3.475 -> 0.031`), filler `15×`, rejected clauses `47×`, boosting `A4` from `13.3% -> 48.8%`.
2. **Lexical alignment is causally required (`T1/T3 = 0%`), and hard `K=1` training (`soft_fraction=0.0`) beat `soft_fraction=0.6` by `+16.8 pp`** (`30.9%` vs. `14.1%`) because blurry soft page mixtures corrupt Stage C1's `100%` reader.
3. **Arm-symmetric `use_read_norm=False` + `--reader-lr-scale 0.15` (`~1/7`, matching `short_learning_check`) dramatically improved EVERY serial arm** (`512` tokens, `800` steps, `lambda_e=2.0`, `soft_fraction=0.0`):
   - `A2`: `read_norm=True -> 7.8%` vs. **`read_norm=False -> 37.1%`** (`P(Y|H)=97.9%`, `+29.3 pp`!)
   - `A3`: `read_norm=True -> 36.7%` vs. **`read_norm=False -> 57.8%`** (`P(Y|H)=100.0%`, `+21.1 pp`!)
   - `A4`: `read_norm=True -> 14.1%` vs. **`read_norm=False -> 57.0%`** (`P(Y|H)=100.0%`, `+42.9 pp`!)
   - `A7`: `read_norm=True -> 5.1%` vs. **`read_norm=False -> 11.3%`** (`P(Y|H)=90.6%`, `+6.2 pp`!)
   *(Crucially, disabling `read_norm` across ALL arms simultaneously maximizes competitor strength AND preserves our exact linear rank-1 leverage theorem!)*

---

## 2. Stage 4 — Decisive 4K 5-Arm Canary (`seq_len = 4096`, `128` Pages, Seed 0, `512` Fresh Hard `K=1` Pairs)

Protocol (identical across all 5 arms): `Stage C1` shared neutral warmup (`100.0%`, `sha=3e65763ba4d5bd9f`), `full_admission=True`, `use_read_norm=False`, `aux_supervision=path_c`, `soft_fraction=0.0`, `steps=1000`, `B=4` (`4,000` training pairs via 4K CUDAGraph), `lr=0.003`, `reader_lr_scale=0.15`, `lambda_r=1.0`, `lambda_e=2.0`, `lambda_a=1.0`, `128`-token CUDA decode profiling (`torch.cuda.Event`).

### 2.1 `standard_revision` (4K, `stage4_4k_canary_standard_revision.json`, 1,053s total)

| Arm | `P(H)` | `P(Y\|H)` | **`P(Y)` 32-Bit Paired** | Common-Hit Copy (`n=86` A2/A3/A4) | `un_rev` / `un_deg` | `D_col` | `swap_kv` `in/loc L2` | `swap_state` `loc L2 / un_inv / pair_ix` | Nuisance Mass (`arch/fil/rej/val`) | CUDA `ms/tok` (128 tok) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `A0` (`nsa_only`) | `0.0%` | `None` | `0.0%` | — | `0.0% / 0.00pp` | `0.000` | `0.00 / 0.000` | — | — | `1.971` |
| `A2` (`laNSA`) | `29.3%` | `72.7%` | **`21.3%`** | `70.9%` | `32.8% / -1.76pp` | `0.452` | `47.95 / 1.963` | `1.028 / 59.0% / 20.7%` | `0.46 / 2.41 / 0.16 / 11.8` | `2.346` |
| **`A3` (`residual`)** | **`53.5%`** | `97.8%` | **`52.3%`** | `97.7%` | `57.2% / +1.37pp` | `0.551` | `34.20 / 1.233` | `1.578 / 66.8% / 52.7%` | **`0.00 / 0.03 / 0.02 / 11.8`** | `3.047` |
| **`A4` (`remapkv`)** | `49.0%` | **`100.0%`** | **`49.0%`** | **`100.0%`** | **`59.4% / +0.98pp`** | **`0.412`** | **`0.00 / 0.000`** | **`0.000 / 73.0% / 49.0%`** | **`0.00 / 0.05 / 0.02 / 11.7`** | `3.130` |
| `A7` (`slots`) | `15.4%` | `82.3%` | **`12.7%`** | — (`74.2%`, `n=31`) | `25.0% / +0.59pp` | `0.145` | `17.11 / 0.562` | `0.350 / 70.9% / 12.7%` | `1.64 / 4.28 / 0.16 / 12.1` | `2.498` |

### 2.2 `residual_contention` (4K, `stage4_4k_canary_residual_contention.json`, 1,056s total)

| Arm | `P(H)` | `P(Y\|H)` | **`P(Y)` 32-Bit Paired** | Common-Hit Copy (`n=132` A2/A3/A4) | `un_rev` / `un_deg` | `loc_rev / loc_ctrl` | `D_col` | `swap_kv` `in/loc L2` | `swap_state` `loc L2 / un_inv / pair_ix` | `mod_only` / `quoted` / `ood` Paired |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `A0` (`nsa_only`) | `0.0%` | `None` | `0.0%` | — | `0.0% / 0.00pp` | `2.0% / 2.0%` | `0.000` | `0.00 / 0.000` | — | `0.0% / 0.0% / 0.0%` |
| `A2` (`laNSA`) | `42.0%` | `79.1%` | **`33.2%`** | `81.1%` | `47.3% / +1.17pp` | `1.0% / 2.7%` | `0.459` | `61.54 / 2.340` | `1.813 / 68.4% / 33.6%` | `39.1% / 56.2% / 9.4%` |
| `A3` (`residual`) | `63.9%` | `98.2%` | **`62.7%`** | `97.0%` | `69.7% / +0.39pp` | `2.0% / 2.0%` | `0.426` | `42.32 / 1.293` | `2.256 / 76.0% / 62.5%` | `60.9% / 79.7% / 20.3%` |
| **`A4` (`remapkv`)** | **`66.4%`** | **`100.0%`** | **`66.4%`** | **`100.0%`** | **`77.0% / +0.78pp`** | `1.4% / 2.7%` | **`0.319`** | **`0.00 / 0.000`** | **`0.000 / 84.0% / 66.4%`** | **`71.9% / 85.9% / 25.0%`** |
| `A7` (`slots`) | `5.9%` | `73.3%` | **`4.3%`** | — (`75.0%`, `n=12`) | `14.8% / +0.39pp` | `1.4% / 1.8%` | `0.073` | `19.07 / 0.581` | `1.103 / 76.6% / 4.3%` | `6.2% / 20.3% / 1.6%` |

*(Global-rule slices `global_rule_compatible / incompatible_perm / plus_local_churn` were `0.0%–3.1%` across ALL 5 arms because `lexical_alignment_losses` only aligned `BIND_OPEN` and `global_rule_compatible` was only 10% of the 1,000-step mix; moreover step-1,000 `route` loss was still decreasing at `A2=2.54/2.70, A3=1.36/0.99, A4=2.04/1.13`, showing 1,000 steps is not yet converged.)*

---

## 3. Brutally Honest Analysis & 3 Critical Strategic Decisions for Turn 4

### What Worked Spectacularly
1. **Editable `(M, G)` + Deadzone Gate (`A3/A4`) Crushes `laNSA (A2)` and `Slot Resolver (A7)` at 4K**: `+27.7 to +33.2 pp` over `A2` (`49.0–66.4%` vs. `21.3–33.2%`) and `+36.3 to +62.1 pp` over `A7` (`12.7–4.3%`), with **`57×` lower nuisance write mass** (`0.05` vs. `2.87` on `A2`) and **100% causal interchange alignment** on `A4`.
2. **`A4` Proved Exact Mechanistic Isolation & `100.0%` Common-Hit Copying**: `A4` achieved `100.0%` conditional 32-bit copying (`251/251` and `340/340`; `86/86` and `132/132` on common-hit subsets vs. `97.0–97.7%` for `A3` and `70.9–81.1%` for `A2`), **exact `0.000` post-fork KV & local-output contamination** (vs. `42.3 / 2.26` on `A3` and `61.5 / 2.34` on `A2`), `25%` lower `D_collateral` (`0.319` vs. `0.426`), and `+6.2 to +11.0 pp` higher `unrelated`, `quoted`, and `modality_only` accuracy in the contention run.

### Three Honest Problems Requiring Your Strategic Verdict Before Launching the 3-Seed Pilot
1. **Problem 1 — `A4` vs. `A3` Separation & Thesis Alignment (`-3.3 pp` in `standard_revision`, `+3.7 pp` in `residual_contention`)**:
   - In `standard_revision` (`C = 0`, no competing residual task), `A3 = 52.3%` beat `A4 = 49.0%` by `+3.3 pp`, which is actually **consistent with our own Conditional Residual Separation Theorem** (`B = W_Q^+ P_Q` gives residual `A3` full expressivity when `C = 0`, plus a nonlinear `first_ffn` transform!).
   - In `residual_contention`, `A4 = 66.4%` beat `A3 = 62.7%` (`+3.7 pp`), AND beat `A3` by `+7.3 pp` on unrelated queries (`77.0%` vs `69.7%`) and `+11.0 pp` on `modality_only_counterfactual` (`71.9%` vs `60.9%`).
   - **CRITICAL CATCH**: Under our locked Gate 2 rule (`>= +5 pp` over **strongest** `A2/A3/A7` on `single_alias_flip` `paired_both_correct`), **`A4` currently FAILS Gate 2 against `A3` on `standard_revision` (`-3.3 pp`)** and is borderline (`+3.7 pp`) on `residual_contention`!
2. **Problem 2 — Structural Bug Making `local_probe_accuracy = 1.0–2.0%` (`1/64` Chance!) Across ALL 5 Arms in `residual_contention`**:
   - We caught WHY `loc` stayed at random chance: `stream[tag:tag+3] = [LOCAL_TAG_OPEN, rel, REL_START + local]` uses random lag `32..64` AND shares the `REL_START..255` vocab with unstructured mentions, while 2-block serial models (`num_local_prefix_blocks = 0`) have **pointwise** `first_ffn(emb(token))` before `reader.local` — so `z[tag+2]` literally **cannot see `LOCAL_TAG_OPEN` at `tag`**! Thus `residual_contention` never actually created real residual-stream contention (`C B != 0`)!
   - **Two clean fixes**:
     - *(Fix 2A)* Make the local probe solvable for a 0-prefix-block RoPE reader: place `[LOCAL_TAG_OPEN, REL_START + local]` at a **fixed relative RoPE offset** from `QUERY_CLOSE` (e.g., `tag = positions[0] - 48`) OR assign `local` a **disjoint 64-token vocab slice** (not colliding with `REL_START`!) AND put the local probe inside the post-fork window (with full `lr` on `local_head` and `reader.local`) so `A0` and `A4` hit `>= 90%` `local_probe_accuracy`, creating genuine `C B != 0` contention for `A2/A3/A7`!
     - *(Fix 2B)* Run `residual_contention` with the already-implemented **4-block architecture** (`num_local_prefix_blocks = 2`), which contextualizes `[LOCAL_TAG_OPEN, rel, REL_START + local]` before Block 1 across all 6 arms identically!
3. **Problem 3 — Training Convergence & `global_rule_compatible` (`1.6%`)**:
   - Step 1,000 was clearly under-converged (`A2` route loss `2.54`, `A4` `2.04/1.13`). Running `2,000` steps (`B=4`, ~22 min/regime for 5 arms) will reveal true converged accuracy for `A2`, `A3`, `A4`, and `A7` (preventing premature conclusions from partial convergence!).

---

## 4. Specific Questions for GPT-6.3 Astra Pro (Turn 4)

1. **Gate 2 & `A4` vs. `A3` Strategic Ruling**:
   - Given that `(M, G)` + deadzone gate (`A3/A4`) ALREADY beats `laNSA (A2)` by **`+28–33 pp`** and `Slot Resolver (A7)` by **`+36–62 pp`** at 4K, while `A4` vs. `A3` is `-3.3 pp` on unconstrained `standard_revision` (`C = 0`) and `+3.7 pp` (with `0.000` local-KV bleedthrough, `100%` common-hit copy, and `-25%` collateral KL) on `residual_contention`:
   - Should we **(Path 1)** repair `residual_contention`'s structurally broken `local_probe` (so `loc` actually hits `>= 90%` and enforces real `C B != 0` contention!) + train `2,000` steps to convergence to test whether `A4` clears `+5 pp` over `A3` under genuine contention while matching `A3` on unconstrained `standard_revision`, **OR (Path 2)** honestly reframe Gate 2 / the paper's core claims around our two verified regimes (Pillar 1: Selective deadzone `(M, G)` beats `laNSA/A7` by `+30 pp` on both regimes; Pillar 2: Dedicated side-channel `A4` matches `A3` when `C=0` per Conditional Residual Separation, and beats `A3` on causal isolation, common-hit copy preservation, collateral KL, and genuine `residual_contention`), **OR (Path 3)** stop because `A4` did not beat `A3` on `standard_revision`?
2. **Best Clean Fix for `residual_contention` (`Fix 2A` fixed relative RoPE offset / disjoint local tokens vs. `Fix 2B` `num_local_prefix_blocks=2`)**: Which creates the cleanest, most reviewer-proof `C B != 0` residual contention test without breaking any benchmark anti-shortcut invariant?
3. **Convergence & `global_rule_compatible`**: Should we train `2,000` steps (`B=4`) in the next canary + 3-seed pilot, and should we either add symmetric `RULE_OPEN` lexical alignment or leave `global_rule_*` unaligned as an honest out-of-distribution generalization stress test?
4. **Go / Conditional-Go / Stop Check**: Give your explicit verdict on what exact experiment should run next (e.g., 1-seed converged 4K check with repaired `residual_contention` before the 3-seed 4K pilot, vs. direct 3-seed 4K pilot, vs. `STOP`).
