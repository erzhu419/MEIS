# Turn-7 Dossier: Quotient-Space Poincaré Wormhole Breakthrough (`exp/quotient-wormhole`)

> **Language instruction**: Please respond strictly in **English**.

---

## 1. Git Provenance, Frozen Mainline Isolation & Audit Verification

- **Repository**: `https://github.com/erzhu419/MEIS`
- **Frozen Mainline (UNTOUCHED)**: branch `meis-v3-hegel-kv`, pushed HEAD `6f627e5e5d929f04f8fb7c8fba4fae1c21f7c9ba` (Turn-6 `APPROVE_CODE_STAGE_COMPLETE`, `MEIS_T6_Paper_Lock.md`).
- **Experimental Branch (Isolated Worktree `.meis_v3_quotient_wt`)**: branch `exp/quotient-wormhole`, code SHA `730e5c2688eb26ea25334964cd09107e1ea16fec`, sealed 27-run scoreboard SHA `3085d362e6c31b5b107ddaa7c929225744cab25d`.
- **Protected Paths Inside `exp/quotient-wormhole` (`0 diff` vs `6f627e5`)**:
  - `remapkv/` — 0 diff
  - `hegelkv/interface.py` — 0 diff
  - `hegelkv/__init__.py` — 0 diff
  - `hegelkv/modules/` — 0 diff
  - `hegelkv/executor.py` — 0 diff
- **Only 6 Code/Test Files Created or Modified (`730e5c2`)**:
  - `hegelkv/quotient/__init__.py` (NEW)
  - `hegelkv/quotient/equivalence.py` (NEW — strictly causal, per-row FP64 level-mean-centered, bounded `O(U * K)` LSH + mutual top-`D` disjoint equivalence classes with `|C| <= 3`)
  - `hegelkv/quotient/m4_quotient.py` (NEW — `PoincareQuotientGeometry` inheriting full `m4_vanilla` `PoincareHierarchy`, `QuotientDirectory` subclassing `_Directory`, modes `glued` and `portal`)
  - `hegelkv/tests/test_quotient_wormhole.py` (NEW — 69 unit & CUDA tests)
  - `hegelkv/train_eval.py` (additive arm wiring + pooled-counter automatic `quotient_off` eval replay)
  - `hegelkv/r6_qwen_adapter.py` (additive arm wiring + pooled-counter automatic `quotient_off` eval replay)
- **Verification**:
  - **Tier-L Read-Only Codex (`gpt-6.3-astra @ ultra`) Forensic Audit**: caught 3 P0s + 2 P1s in Cycle 0 (`02_tierL_audit.md`) -> all 3 real P0s and both P1s repaired & verified (`02_tierL_reverify.md`, `02_tierL_reverify2.md`):
    - **P0-1 (masked suffix width & FP32 centering drift)** -> level-local greedy matching `(rank - start) % (K + 1)` + per-row ascending-order FP64 visible-only mean centering (bit-identical across widths `24/25/29`).
    - **P0-2 (double `log(w)` toll on reciprocal links)** -> `glued_source_id` waives inner `log(w)` solely on exact reverse links (`-0.22314353` single toll, `1.25` gradient).
    - **P0-3 (unweighted rate averaging)** -> pooled detached integer counts (`active_nodes`, `eligible_nodes`, `overrides`, `candidates`) reset cleanly per eval cell and divided once.
    - **P1-1 (`clamp_min(1e-6)` sham clipping)** -> lowered to `1e-12` (finite grads at `2.5e-7`).
    - **P1-2 (duplicate inactive portal destinations)** -> deduplicated per query row via `_duplicate_purchases` keeping highest-weight, earliest-tie offer.
    - Residual Cycle-2 note: adversarial 1-ULP AVX2 CPU `torch.sigmoid` tie-break (`0.80000085` vs `0.80000097`) in `sham_quotient=True` mode -> downgraded to non-blocking P2 (`02_triage_decision.md`) + hardened with 1-line sort by `sim.detach()` instead of `weight.detach()`.
  - **Remote CUDA Test Suite (`jtl311linux:GPU0`)**: **`69 passed, 0 failed in 5.40s`**.
  - **Remote Compute**: **27 / 27** completed runs (`1` canary + `4` diagnostic + `22` controlled portal verify), strictly on unlocked Ampere **`jtl110gpu` + `jtl110gpu2`** (`0` failed, `0` cancelled).

---

## 2. Original User Geometric Insight (Motivation for Branch `exp/quotient-wormhole`)

After Turn-6 closed `meis-v3-hegel-kv @ 6f627e5`, the user raised a sharp foundational critique contrasting why the **standalone Poincaré disk (`m4_vanilla`) worked strongly** while the **2D hyperbolic wormhole (`m4_hegel`) underperformed**:

1. **Wormhole as Equivalence Relation (`d = 0` & Shared Form)**: The user's mental model is that a wormhole establishes an **equivalence relation**: two connected nodes should have **effective distance `0` and share form/representation**, regardless of whether the ambient space is topological, Euclidean, or hyperbolic.
2. **Function Pipe vs. Metric Identification (`y = x + 1` Intuition)**: Looking from the perspective of a continuous Poincaré disk, how can two distinct horizontal same-level nodes ever be given distance `0`? A continuous function/map such as `y = x + 1` satisfies `y - x = 1` everywhere, yet **no two non-coincident points have metric distance `0`** — it is only a **transport pipe**, not metric identification. The user asked whether Hegel Machine's topological wormhole works naturally in discrete/topological space yet breaks down when forced into a continuous hyperbolic disk.

---

## 3. Code-Verified Audit & 5 Root Causes (Before This Branch)

Inspecting the actual codebase (`hegelkv/modules/m4_hegel.py`, `m4_vanilla.py`, `m2_hegel.py`, `executor.py`, and `Assumption-Agent @ feat/hegel-2d-hybrid`) confirmed the user's intuition: **neither the original Hegel Machine nor MEIS v3 implemented `d = 0` equivalence gluing**. Both implemented **tolled, bounded coordinate-transport pipes**:
- Original Hegel Machine (`Assumption-Agent`, `paper_negative_results.py:210`): explicitly defines wormholes as bounded affine morphisms `u_w(x) = diag(s_w) P_w x + t_{0,w}` (*"Bounded morphism is useful but not a theorem prover or semantic-equivalence proof"*).
- `m4_hegel.py:258-288`: computes `z = log_a^c(q)`, applies low-rank affine `_transport(z)`, maps `moved = exp_b^c(transport(z))`, projects back via `log_0^c`, and charges a **positive toll** plus negative `edge_bias=-0.75` and `logsigmoid(guard) <= 0`:
  $$\text{score}_{\text{edge}} = -\frac{d^2}{\text{temp}} - \text{toll} + \text{edge\_bias} + \log\sigma(\text{guard})$$
- `m2_hegel.py:261-344`: links structurally similar sketches via LSH, but still runs competing edge slots with `perm/scale/shift/out_low_rank_u,v/err_eps/lip_L` and reverse `_push`.

### Five Concrete Root Causes Isolated on `meis-v3-hegel-kv @ 6f627e5`

1. **RC1 — Architecture Asymmetry (`m4_hegel` Deleted `m4_vanilla`'s Core Mechanisms)**:
   - `m4_vanilla` (`PoincareHierarchy`) owes its strength to: (i) learned radial depth heads (`query_radius`, `feature_radius`), (ii) 4-channel radial timescale mixing (`_mix`), and (iii) content dot-product residual + radius/curvature/temperature regularization.
   - `m4_hegel` inherited **none** of them, passing raw `_exp_offset` vectors straight into the ball. That explains why even with ALL edges turned off (`all_off = 78.98%`), `m4_hegel` still trailed `m4_vanilla` (`87.88%`) by **`-8.9 pp`** on `R3` 16K.
2. **RC2 — Fake Equivalence Edges in Standalone `m4_hegel`**:
   - `train_eval.py:283` enabled `_Directory._peers` (`executor.py:559-585`), which blindly linked **adjacent physical siblings (`rank ± 1`)** with `standalone_peer=True` — not semantic/structural equivalents. Worse, `_score_distance2` (`m4_hegel.py:72-82`) bypassed `moved` and scored `d(q, x)^2` directly, so hops never even shortened effective distance; they only warped `path_q` for subsequent steps.
3. **RC3 — Tolled Pipe vs. Quotient Gluing (`phys_drop < 0`)**:
   - Competing edge slots + `toll` + `edge_bias=-0.75` + `logsigmoid(guard)` + transport noise hurt retrieval whenever physical traversal fired. Across `R3` 16K, `phys_drop` was negative for all three legacy edge models (`m4_hegel -0.44%`, `m4_hegel_eucl -1.87%`, `m2_hegel -1.80%`), while logical redirect `ic_e_s = 0.94–0.95` came from the `relation_links` ledger.
4. **RC4 — Hyperbolic Conformal & Gyration Amplification**:
   - On a simply-connected tree/Poincaré disk, identifying distinct branches creates nontrivial loops ($\pi_1 \neq 0$) that cannot be isometrically embedded back into a single disk. Near the boundary ($\|x\| \to 1/\sqrt{c}$), the conformal factor $\lambda_x = 2/(1 - c\|x\|^2)$ explodes and Möbius non-associativity amplifies lateral jump errors. Empirically on `R4` 16K, `m4_hegel` hit **`t_cyc = 1,192`, `t_hop = 417`** (`10.96%`), whereas the identical Euclidean control `m4_hegel_eucl` learned **`hop = 0.00, t_cyc = 0`** (`19.90%`).
5. **RC5 — `m2_hegel` Unnormalized Interior Tree Pooling**:
   - On real frozen Qwen `R6-v4 opt1`, removing lateral edges (`m2_hegel_edgesoff`) only lifted 16K accuracy from `2.60%` to `17.71%` (vs `b1_symtree 88.02%`) because `m2_hegel.py:156-165` lacked `_Directory(..., normalize_interior_keys=True)`, diluting sparse record descriptors under background mean pooling.

---

## 4. Complete Route-B Blueprint (Quotient Gluing & Fiber-Bundle Separation)

Core principle: **stop forcing point-to-point transport pipes inside a single Riemannian disk; instead model true `d = 0` equivalence via quotient gluing ($\mathbb{B}_c^d / \sim$) or base/fiber separation.**

1. **Base Alignment (Fixes RC1)**: Full inheritance of `m4_vanilla` (`PoincareHierarchy`) + `_Directory` balanced 4-ary tree (`normalize_interior_keys=True` via `prepare_direct_frozen_space()` on R6), guaranteeing bit-for-bit reduction to `m4_vanilla` when `quotient_off=True`.
2. **True `d_~ = 0` Equivalence-Class Gluing Replacing Tolled Pipes (Fixes RC2–RC4)**:
   - **Type I — Strict Equivalence Wormhole (*Implemented & Tested in `exp/quotient-wormhole`*)**:
     - Level-local, strictly causal, per-row FP64 mean-centering (`centered_norm > 1e-3` filters identical boilerplate/filler pages!).
     - Bounded `O(U * K)` (`K = 8`) 4-bit LSH probing + mutual top-`D` (`D <= 2`) symmetric disjoint equivalence classes (`|C| <= 3`, zero cross-level edges, zero dense `[N, U, U]` matrix).
     - Learnable `equiv_proj` (initialized to `I_d`) and threshold `tau = 0.25 + 0.70 * sigmoid(raw_tau)` (init `0.55`), differentiable weight `w_uv = sigmoid(8.0 * (s_uv - tau))`.
     - **Bias-free quotient pseudometric** (zero `+log 2` inflation, zero Möbius warp on `tq`, zero negative `edge_bias`, `guard = 12.0` -> `logsigmoid(12) ≈ -6.1e-6`, single `log(w)` toll on reciprocal links via `glued_source_id`):
       $$s_{\text{quot}}(q, u) = \max\!\Big(s_{\text{base}}(q, u),\; \max_{v \in C(u) \setminus \{u\}} \big(s_{\text{base}}(q, v) + \log w_{uv}\big)\Big)$$
       When $w_{uv} \to 1$, $\log w_{uv} \to 0$, so $d_\sim(u, v) = 0$ and $s_{\text{quot}}(q, u) = s_{\text{quot}}(q, v)$ identically!
     - Two traversal realizations tested head-to-head:
       - **`m4_quotient_glued`** (0-hop, `edges=None`, injects 4 partner children/leaves into vertical slate, `j_rt = 32` on R3).
       - **`m4_quotient_portal`** (1-hop, explicit 2-slot `Kind.EDGE` portal with frontier dedup & per-query target dedup, `j_rt = 22` on R3; exposes native `hop_rate`, `trunc_cycle`, and `physical_edge_drop`).
   - **Type II — Cross-Variable Structural Isomorphism via Fiber Bundle (*Not Yet Implemented — Proposed Future Architecture*)**:
     - **Base Space** (Poincaré disk): stores de-lexicalized, permutation-invariant structural skeletons where isomorphic branches `A, B` truly satisfy $d_{\text{base}}(\pi(A), \pi(B)) = 0$ and share form.
     - **Fiber Space**: stores local role-permutation tables $P_w$ applied *once* at final value unpacking, never inside hyperbolic geodesic iterations.
3. **`m2_hegel` Interior Key Normalization (*Not Yet Implemented — Fixes RC5*)**:
   - Add `normalize_interior_keys=True` to non-semantic directory levels in `m2_hegel.py` to recover Qwen sparse-archive SNR.
4. **Two-Stage Warmup**:
   - Applied on `R6-v4 opt1` (`--route-warmup-steps 150`); `R3`/`R4` kept exact Wave-4 schedules for strict apples-to-apples comparison.

---

## 5. Exact 27-Run Controlled Results (`exp/quotient-wormhole @ 3085d36`)

*(Full tables also attached verbatim in `03_pilot_scoreboard.md`.)*

### 5.1 `R3 compact OOD` (`top_pages=4`, `eval_pairs=128`, `diag_prefix_pairs=32`)

| Arm | n | 4K Acc | 16K Acc | 16K Branch E | `q_drop` 4K / 16K | `phys_drop` 4K / 16K | `t_cyc` 16K | `hop` 16K | `j_rt` 16K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`m4_quotient_portal` (5s)** | 5 | **`96.45±0.58%`** | **`92.86±1.20%`** | **`82.77±2.81%`** | **`+1.93±1.02% / +1.70±0.73%`** | **`+1.20±0.68% / +3.36±1.32%`** | `254±32` | `0.082` | **`22±1`** |
| `m4_quotient_portal` (3s, `s301–303`) | 3 | `96.76±0.51%` | `93.50±0.95%` | `84.51±1.89%` | `+1.96±1.08% / +2.11±0.42%` | `+1.56±0.52% / +2.99±0.72%` | `239±34` | `0.077` | `22±1` |
| `m4_quotient_portal_OFF` (step 0) | 3 | `95.31±1.54%` | `92.65±1.36%` | `81.28±3.32%` | — | `0.00 / 0.00%` | `0` | `0.000` | `20` |
| `m4_quotient_portal_sham` (step 0) | 3 | `95.28±1.32%` | `91.32±0.75%` | `77.96±2.51%` | `-0.34±0.39% / -0.37±0.33%` | `0.00 / 0.00%` | `0` | `0.000` | `26±1` |
| `m4_quotient_glued` (pruned) | 1 | `32.49%` | `19.14%` | `10.35%` | `-0.94% / -2.25%` | — | `0` | `0.000` | `32` |
| `m4_quotient_glued_OFF` (step 0) | 1 | `90.62%` | `88.15%` | `68.85%` | — | — | `0` | `0.000` | `20` |
| `FROZEN m4_vanilla` (5s) | 5 | `91.04±2.26%` | `87.88±1.90%` | `68.50±5.19%` | — | — | `0` | `0.000` | `20` |
| `FROZEN m4_vanilla` (3s) | 3 | `90.32±2.62%` | `87.40±1.59%` | `67.12±5.03%` | — | — | `0` | `0.000` | `20` |
| `FROZEN m4_hegel` (5s) | 5 | `77.86±1.54%` | `76.91±3.37%` | `39.34±7.95%` | — | **`-1.22±1.52% / -0.44±1.13%`** | `1242±1073` | `0.404` | `28` |
| `FROZEN m4_hegel_eucl` (3s) | 3 | `77.59±4.14%` | `73.19±12.02%` | `38.51±19.70%` | — | **`-1.65±1.50% / -1.87±4.62%`** | `3771±3542` | `1.227` | `28` |
| `FROZEN b0_flat` (5s) | 5 | `93.93±1.12%` | `93.96±1.13%` | `82.54±3.30%` | — | — | `0` | `0.000` | **`1019`** |
| `FROZEN b1_symtree` (5s) | 5 | `72.32±4.52%` | `72.36±4.24%` | `29.16±9.59%` | — | — | `0` | `0.000` | `16` |

- **5/5 seeds positive `q_drop`** at BOTH 4K and 16K (`s301:+2.08%, s302:+1.69%, s303:+2.54%, s304:+0.59%, s305:+1.60%` at 16K).
- **5/5 seeds positive `phys_drop`** at BOTH 4K and 16K (`s301:+3.78%, s302:+2.86%, s303:+2.34%, s304:+5.47%, s305:+2.34%` at 16K; `no_hop_flips = 0` on all 10 cells; `df_flips = 4` total across 10 cells, solely on `s303 16K`, `0` on the other 9 cells).
- **Exact 3-Way Confound Decomposition (Paired 3-Seed `s301–s303`)**:
  - **(A) Shared-basis init (`portal_OFF - m4_vanilla`)**: **`+4.99 pp` (4K) / `+5.25 pp` (16K)** (`16K Branch E +14.16 pp`) — triggered because `self.lateral=True` causes `executor.py:878` to run `self.address.weight.copy_(self.context.weight)` at init!
  - **(B) Sham portal (`portal_sham - portal_OFF`)**: **`-0.03 pp` (4K) / `-1.33 pp` (16K)** (`16K Branch E -3.32 pp`, `hop=0.000`, `ovr=0.12%`, `q_drop=-0.34% / -0.37%`).
  - **(C) True `d_~ = 0` Equivalence-Portal Gain**:
    - vs `portal_sham` (exact same init + width + active rate): **`+1.48 pp` (4K) / `+2.18 pp` (16K)** (**`16K Branch E +6.54 pp`**).
    - vs `portal_OFF` (exact same init, separate training): **`+1.44 pp` (4K) / `+0.85 pp` (16K)** (**`16K Branch E +3.22 pp`**).
    - Same-weight causal drops: `q_drop = +1.93 / +1.70 pp` (5/5 positive), `phys_drop = +1.20 / +3.36 pp` (5/5 positive).
- **Note on `m4_quotient_glued` failure (`32.49% / 19.14%` vs `glued_OFF 90.62% / 88.15%`)**:
  - In `phase=direct (512)`, loss converged cleanly (`5.10 -> 0.79`); in `phase=one_hop (1024)` / `crossed (4096)`, loss stalled at `2.52 / 3.55`, with single-page controls (`D/F`) at `60–63%` while multi-role chains (`B/E`) collapsed to `10–25%` (`gold_role_page_recall` `70.3%` vs `m4_vanilla 98.4%`).
  - Analytical suspicion: under `_role_loss`, vertical `torch.maximum(s_base, best_peer)` can propagate a non-zero gradient cutoff (`dL/db_0 = 0`) when a peer masks a gold node, compounded by injecting 4 arbitrary partner children directly into vertical beam slots (`j_rt=32`). By contrast, `m4_quotient_portal`'s explicit 2-slot `Kind.EDGE` interface (`j_rt=22`) separates vertical descent from lateral equivalence hops cleanly.

### 5.2 `R4 native` (`top_pages=1`, strict 3-level hierarchy, no horizontal equivalence)
- `m4_quotient_portal` (3s): **`26.61±15.71%` (4K) / `20.66±9.53%` (16K)**, **`hop = 0.000, t_cyc = 0, t_hop = 0`**, `q_drop = -0.22% / +0.09%`.
- `m4_quotient_portal_OFF` (2s): `33.92±20.35% / 21.88±11.60%` (`hop = 0.000`).
- `m4_quotient_portal_sham` (2s): `36.91±8.38% / 24.41±7.46%` (`hop = 0.000`).
- vs `FROZEN m4_vanilla` (3s): `13.63±2.29% / 11.24±1.28%` (~2× lift mainly from `self.lateral=True` shared-basis init!).
- vs `FROZEN m4_hegel` (3s): `15.97±1.88% / 12.20±1.23%` (`hop = 1.327`, **`t_cyc = 1,019`**!).
- vs `FROZEN m4_hegel_eucl` (3s): `30.77±6.74% / 23.22±5.49%` (`hop = 0.000`).

### 5.3 `R6-v4 opt1` Real Frozen `Qwen2.5-1.5B-Instruct` (`route_warmup=150`, `amp=bf16`)
- `m4_quotient_portal` (3s): **`94.79±0.90%` (4K) / `89.06±4.69%` (16K)**, `3/3` converged, **`hop = 0.000, q_drop = 0.00%`**, `j_rt = 21 / 23` (beats `m4_hegel 90.62% / 81.25%` by `+4.17 / +7.81 pp`, `b1_symtree 88.02%` at 16K, and `b0_flat 85.94% / 84.90%` by `+8.85 / +4.16 pp` at `10.7×` narrower width).
- `m4_quotient_portal_sham` (2s): `92.19±2.21% / 86.72±3.31%` (`hop = 0.000, q_drop = 0.00%`).
- `FROZEN m4_vanilla` (3s): `94.79±0.90% / 90.62±5.41%` (`j_rt = 20`).

---

## 6. Focused Questions for `6.3 Astra Pro` (Turn 7)

1. **Paper Integration Decision**: Turn-6 already signed `APPROVE_CODE_STAGE_COMPLETE` on `meis-v3-hegel-kv @ 6f627e5`. With `m4_quotient_portal` now delivering **5/5 positive causal `q_drop` and `phys_drop`** on `R3` (plus clean `hop=0` self-gating on `R4` & `R6` and an honest 3-way confound decomposition), should we:
   - **(Option 1)** Fold `m4_quotient_portal` (and the shared-basis init discovery!) into the current MEIS v3 paper — upgrading the wormhole chapter from negative-only diagnosis to *"diagnosis -> `d=0` quotient-portal rescue"* — OR
   - **(Option 2)** Keep `6f627e5` frozen for immediate manuscript drafting and publish quotient/fiber-bundle wormholes as a dedicated follow-up paper?
2. **Minimal Closing Experiments (If Option 1)**: What is the *strictly smallest* Ampere batch (we have unlocked 4× RTX 3080 Ti; 10 jobs take ~10 min!) needed to make the `m4_quotient_portal` claims ironclad against a strict top-venue reviewer? Specifically weigh:
   - Completing `R3` `portal_OFF` and `portal_sham` from 3 -> 5 seeds (`s304, s305`, 4 jobs);
   - Adding a clean `R3` `m4_vanilla_sharedinit` control (`self.address.weight.copy_(self.context.weight)` without `QuotientDirectory`, separating init even more sharply);
   - Adding `R6-v4 opt1` `portal_OFF` (2–3 seeds);
   - Checking `s303 16K`'s 4 `df_flips` (why `df_flips=4` there while `0` on the other 9/10 cells?);
   - Testing RC5 (`m2_hegel` + `normalize_interior_keys=True` on `R6-v4 opt1`, 1–3 seeds) — worth it now or skip?
   - Note an interesting observation too: on `R3` 16K, `portal`'s `all_off_acc` (`90.31±3.14%`) is lower than `portal_OFF`'s `all_off_acc` (`94.88±1.17%`), and `portal`'s `16K` accuracy (`92.86±1.20%`) vs `portal_OFF` (`92.65±1.36%`) shows a subtle nuance — **please inspect that honestly!** (Why is `portal_OFF`'s `all_off_acc` on the 32-pair diag prefix `94.88%` while its full 128-pair accuracy is `92.65%`, whereas `portal`'s `all_off_acc` drops to `90.31%` when trained *with* portals and then having portals stripped at eval? Notice `portal` adapted to rely on portals (`+3.36 pp` `phys_drop`), and on the full 128 pairs `portal` beats `portal_OFF` by `+0.85 pp` (`93.50%` vs `92.65%`) and `Branch E` by `+3.22 pp`!)
3. **Theory & Next-Step Architecture (`>= 2` Concrete Paths)**:
   - Stress-test the mathematical distinction between **Type I Quotient Pseudometric (`B_c^d / ~`)** and **Type II Fiber-Bundle Separation** (base-space structural skeleton + fiber-space local permutation table $P_w$ applied once at readout).
   - Diagnose why `m4_quotient_glued` collapsed on `R3` while `m4_quotient_portal` succeeded (`dL/db_0 = 0` + vertical beam hijacking vs explicit `Kind.EDGE` isolation).
   - Propose **>= 2 concrete next-step engineering/research directions** (and give a crisp **single recommended verdict**: e.g., `OPTION_1_FOLD_IN_AFTER_MINIMAL_BATCH` vs `OPTION_2_FREEZE_6f627e5_AND_WRITE_NOW`).
