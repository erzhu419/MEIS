# MEIS v4 Wave 1 Complete Results & Wave 2 Architecture Review (Turn 9)

**Pre-send decision**: REUSE canonical bound thread `meis-v3-hegel-kv-gpt` (Turn 9 — continuous MEIS v3 -> v4 research line; `thread_limit_reached: false`, healthy `6.3 Astra Pro` tab).

**Repository & Frozen Boundary Anchor**:
- Repo: `https://github.com/erzhu419/MEIS`
- Active branch: `meis-v4-deep-exploration` (base Wave 1 results commit: `6835fc6`; this dossier committed & pushed on top)
- Frozen mainline: `meis-v3-hegel-kv @ 6f627e5` (untouched)
- Frozen quotient baseline: `exp/quotient-wormhole @ 744ff24` (untouched)
- Protected boundary diff vs `744ff24`: **0 files modified** across `remapkv/`, `paper*/`, `phase*/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/`, `hegelkv/quotient/`, `hegelkv/sota_bench/`, `hegelkv/executor.py`, `hegelkv/train_eval.py`, `hegelkv/r6_qwen_adapter.py`. All v4 work lives strictly under `hegelkv/v4/`, `hegelkv/tests/test_v4_*.py`, and `workflow/03_meis_v4/`.

**Framing**: Please respond strictly in **English**. Please adopt a **constructive, innovation-oriented research posture** (do not be overly conservative; our goal is to pinpoint mechanisms, diagnose Wave 1 surprises, and sharpen Wave 2 hypotheses so the strongest architecture emerges).

---

## 1. Wave 1 Executive Summary (86 / 86 Jobs Complete, 0 Failed, 0 NaN/Inf, 0 OOMs through 262K)

Full per-arm tables are attached in `02_wave1_scoreboard.md`. Below are the verified headline outcomes:

### Track 2A — Real Frozen Qwen2.5-1.5B / 3B: RoPE Recompression vs Compact Re-Prefill (`PASS`)
- **Core mechanistic finding**: Pure RoPE delta-shifting (`recomp_contiguous_all`, `recomp_remote_pack_to_tail`, `recomp_head_adaptive`) **failed** to fix the 16K reader cliff (and degraded accuracy while slowing decode). This falsifies the hypothesis that decode RoPE distance alone caused the cliff; the dominant bottleneck is **prefill contextualization dilution**.
- **Breakthrough — `recomp_reprefill_selected`** (constant $O(K\cdot P + W)$ compact re-prefill of `[sink + voted top-K remote pages + local_window]`, zero mutation of original `PrefixState`):
  - **R6 Evicted 16K (`n=64` pairs, `oracle_page`)**:
    - Qwen2.5-1.5B: `56.25%` (`paired_both 31.25%`, `unrel 50.00%`, `dec 52.6 ms`) -> **`97.66%`** (`paired_both 95.31%`, `unrel 100.00%`, `compact=640`, `refill 57.3 ms`, `dec 37.1 ms`).
    - Qwen2.5-3B: `59.38%` (`paired_both 35.94%`, `unrel 54.69%`, `dec 59.0 ms`) -> **`100.00%`** (`paired_both 100.00%`, `reaffirm 100%`, `revise 100%`, `unrel 100%`, `refill 56.4 ms`, `dec 40.4 ms`).
  - **R6 Retained 16K (`n=64` pairs, `oracle_page`)**:
    - Qwen2.5-1.5B: `57.03%` -> **`97.66%`** (`paired_both 32.81% -> 95.31%`, `dec 28.5 -> 20.1 ms`).
    - Qwen2.5-3B: `60.16%` -> **`100.00%`** (`paired_both 39.06% -> 100.00%`, `dec 36.2 -> 25.9 ms`).
  - **LongMemEval-KU 16K (`n=78`, Qwen2.5-1.5B)**:
    - `snapkv`: `ans_substr` `57.69%` (`dec 68.8 ms`) -> `recomp_head_adaptive 52.56%` -> **`recomp_reprefill_selected 60.26%`** (`dec 41.1 ms`, `PageRec` dropped `94.1% -> 77.7%`).
    - `quest_hiertree`: `46.15%` (`dec 113.7 ms`) -> `recomp_head_adaptive 42.31%` -> **`recomp_reprefill_selected 58.97%`** (`+12.82 pp`, `dec 39.6 ms` = `2.87×` faster, `PageRec` dropped `99.4% -> 65.1%`).
  - **NoLiMa 16K (`n=100`, Qwen2.5-1.5B)**:
    - `snapkv`: `contains_ci` `1.00%` (`dec 94.6 ms`) -> **`7.00%`** (`dec 31.1 ms` = `3.04×` faster, `PageRec` `100.0% -> 90.0%`).
    - `quest_hiertree`: `5.00%` (`em 4.0%`, `dec 128.9 ms`) -> **`11.00%`** (`dec 30.5 ms` = `4.23×` faster, `PageRec` `100.0% -> 76.0%`).
- **Immediate follow-up running now**: Wave 1's default cross-head vote cap `2 * top_k = 32` pages caused the `PageRec` drop on KU/NoLiMa. We are launching a 4-job ablation testing `--reprefill-page-cap {64, 96}` on KU 16K and NoLiMa 16K right now.

### Track 2B — Split-K Triton FlashDecoding + CUDA-Graph Tree Routing + Async Pinned CPU Cold-Page Offload (`PASS`)
- Measured on **exclusive 12 GB RTX 3080 Ti (BF16)** across `16K–262K` (`K in {4, 8, 16}`), **ZERO OOMs** across all configs (including a PyTorch 2.5.1 CUDA graph timing compatibility fix):
  - **Qwen2.5-1.5B @ 262K**: `dense_sdpa 9.79 ms (7,186 MiB)` vs **`triton_sparse_gpu K=4: 0.75 ms`** (`13.11×` vs dense, `62.1×` vs eager `46.60 ms`; `route=0.32, attn=0.42`), `K=8: 0.91 ms (10.70×)`, `K=16: 1.26 ms (7.76×)`. **`offload_90 K=4: 6.98 ms`** (`1.40×` faster than dense!) at **`430.9 MiB` (`16.68×` VRAM reduction)**.
  - **Qwen2.5-3B @ 262K**: `dense_sdpa 12.64 ms (9,240 MiB)` vs **`triton_sparse_gpu K=4: 1.01 ms`** (`12.54×` vs dense, `98.4×` vs eager `99.35 ms`; `route=0.46, attn=0.53`), `K=8: 1.27 ms (9.92×)`, `K=16: 1.82 ms (6.90×)`. **`offload_90 K=4: 9.33 ms`** (`1.35×` faster than dense!) at **`554.4 MiB` (`16.67×` VRAM reduction)**.

### Track 3A — Continuous Radial PDE / Event-Clock Multi-Shell (`S=4, 8`) + *Aufhebung* Ring (`PASS`)
- Hardened `R2_Gate3_Stress` (symmetric `query_scope` across all 6 arms, `frobenius_project` before archive snapshot, over-capacity churn, continuous neural evidence & conflict triggers, 3 seeds). **All PDE arms achieved exact `MatchDrift = 0.0000`** vs `0.1570` on periodic-clock `cms_periodic_clock`:
  - `a4_single_shell`: 4K `80.37%` / 16K `67.15%` (`RetA 20.5%`, `StayB 67.1%`) / 32K `48.73%`
  - `cms_periodic_clock`: 4K `67.42%` / 16K `37.34%` / 32K `27.99%` (`MatchDrift 0.1570`)
  - `pde_4shell_no_aufhebung`: 16K `77.54%` (`RetA 52.9%`, `StayB 39.3%`, `d_collat -0.087`) / 32K `59.73%`
  - `pde_4shell_nosalience`: 16K `87.83%` / 32K `54.98%` (`Filler4->32K 0.7422`)
  - **`pde_4shell_aufhebung`**: 4K `98.89%` / 16K **`96.19%±0.29`** (`Global 96.3%`, `RetA 99.0%`, `StayB 98.3%`, `Unrel 90.9%`, `Rec=1.00/0.00`) / 32K **`76.95%±1.37`** (`+28.2 pp` vs single shell, `Filler 0.3915`)
  - **`pde_8shell_aufhebung`**: 4K `98.83%` / 16K **`96.42%±0.20`** / 32K **`79.52%±0.63`** (`+30.8 pp` vs single shell, `Filler 0.3353`)

### Track 3B-1 — Mixed-Curvature Continuum (`c -> 0+`) + Physical Portals (`PASS` with geometric nuance)
- **R3 16K (`n=3`)**: `t3b_mixed_curv` **`93.73%±1.17`** (`+5.85 pp` over frozen `m4_vanilla 87.88%`); `t3b_mixed_curv_portal` **`95.63%±0.70`**.
- **R4 (`n=3`)**: `t3b_mixed_curv` `25.04%` (4K) / `18.92%` (16K) vs **`t3b_mixed_curv_portal` `48.35%±9.28` (4K) / `35.03%±8.19` (16K)** — **`+23.3 pp / +16.1 pp`** purely from adding physical portals on top of mixed-curvature!
- **Geometric nuance**: `chart_weights_mean` collapsed `94%–99.6%` onto a single hyperbolic chart (`c ≈ 0.59–1.03`), so the win came from **learned continuous curvature + portal synergy**, not active Euclidean/hyperbolic dynamic mixing.

### Track 3B-2 — 4-Center MoE Meta + Learned Redacted `NeuralBloomSketch` + Decoupled Budget (`PARTIAL`)
- Clean internal ablation on R5 16K (`n=3`): `t3b_moe_only` (`HV_15=0.0000`, `Acc=2.81%`, `WorstFloor15=0.0098`) -> `t3b_moe_learned_bloom` (`HV_15=0.0216`, `Acc=41.86%`, `WorstFloor15=0.1283`) -> **`t3b_moe_decoupled_full`** (`HV_15=0.2375±0.0437`, `HV_7=HV_2=0.2025±0.0287`, `WorstFloor15=0.2461`, `Acc=44.99%±2.28`, `EffCenters=3.12`, `PairCos=0.0006`).
- **Shortfall**: Still below deterministic-sketch anchor `m5_hegel` (`HV_7=0.2565`, `Acc=69.8%`), and **`delta_H = HV_7 - HV_2 = 0.0000`** (7 preference vectors still collapse onto 2 effective Pareto modes).

### Track 1 — `M2-RC5` + `o_inner` + Pure Quotient Portals (`PARTIAL` / honest negative on M2 R3)
- **R1_es 16K (`n=3`)**: `t1_norc5_control 13.40%` -> `t1_rc5_only 30.92%` (`Priv 60.4%`) -> `t1_rc5_oinner 20.49%` (`Priv 22.6%`, `o_inner` hurt!) -> **`t1_full_asym_portal 52.20%±4.82`** (`Priv 77.8%`, `Hop 1.642`), beating both shams (`t1_sham 30.63%`, `t1_sham_wkeep 40.62%`), though `sham_wkeep` had higher `Sel` (`0.327` vs `0.204`) and `stop0=61.6% < 80%`.
- **R3 16K (`n=3`)**: Honest negative on M2 backbone without mixed curvature: `t1_full_asym_portal 72.09%` / `warm 74.82%` < `t1_rc5_only 80.52%` / `t1_sham 82.73%` / `t1_sham_wkeep 80.51%`.
- **R6 16K (`n=3`)**: Rescued frozen `m2_hegel` (`17.7%`) to `60.16%±25.90%` / `61.98%±22.44%`, but extreme seed variance and `effective_use_o_inner=False` (`mode_scope=route_only`).

### Honest Tier-L Open P1/P2 Caveats (disclosed in `02_wave1_scoreboard.md`)
1. `3A P1-1`: On the broader `R2_Gate3_Stress` benchmark, a rule-aware 1-bit-flag streaming predictor can still solve parts of the schedule even after symmetric `query_scope` and over-capacity churn; gains reflect controlled architectural differences across matched neural arms.
2. `T2 P1-6`: Qwen2's own FP32 `cos/sin` introduces `~1.1e-3` phase error vs FP64 at long positions (independent of Track 2's delta-rotation kernel).
3. `T2 P1-8`: Saved-route JSONs verify split/seed/token digests, not writer checkpoint hashes (Wave 1 evaluated live `oracle_page`, `snapkv`, and `quest_hiertree`).
4. `T1 P2`: `test_protected_files_zero_diff` rejects legitimate v4 additions post-merge; we verify boundaries with `git diff --name-only 744ff24 -- <protected_paths>`.

---

## 2. Wave 2 Currently Building in Parallel (3 Disjoint Codex Worktrees)

- **Track 4 (`hegelkv/v4/track4_quotient_fiber.py`) — Exact Quotient Class Contraction (`scatter_max` before beam) + Base/Affine Fiber Bundle**:
  - Eliminates `m4_quotient_glued (19.14%)` vertical slot displacement by contracting bounded mutual classes (`<= 3`) via exact `scatter_max` *before* top-B beam selection, guaranteeing distinct classes in the beam and routing to the winning member's physical children.
  - Adds zero-init low-rank tangent affine fiber `f_u = A z_u + t` (`r_fiber=8`) on top of learnable-curvature base coordinates.
  - 5 arms (`t4_glued_baseline`, `t4_contract_only`, `t4_contract_sham`, `t4_contract_fiber`, `t4_contract_fiber_portal`) on `R3 compact OOD` & `R4 native` (4K/16K).
- **Track 5 (`hegelkv/v4/track5_multihead_metric.py`) — Multi-Head Rank-r Dynamic Metric Tensor**:
  - Breaks the rank-1 simultaneous swap ceiling (`remapkv` Condition 10b `global_rule_incompatible_perm`, where Probe 0 starts at `loc_0` and Probe 1 starts at `loc_0 + rule_1 - rule_0`).
  - Bilinear action `G_t(q) = I + sum_h gamma_h P_Q^(h) M_t^(h) W_Q^(h)` applied to BOTH `q_raw` and `q_hat` with per-head Cholesky Gram vs diagonal support.
  - 5 arms (`t5_rank1_single_head`, `t5_multihead_add_h4`, `t5_metric_tensor_h4`, `t5_metric_tensor_h8`, `t5_metric_tensor_h4_diag`) across 9 `remapkv` conditions.
- **Track 6 (`hegelkv/v4/track6_m3_revival.py`) — `M3` Revival (Separated Cholesky Gram `f_sup` + Guarded Directional Innovation + Hard-Zero Deadzone + 4-Stage CUSUM)**:
  - Combines exact bitwise-zero rejected writes (frozen Gram/CUSUM) with counterfactual decision relevance and a hardened `M3_Condition7_Noise1000` stream (quoted/hypothetical/rejected, 1000:1 noise, spike vs 3-step sustained consensus, correlated keys) plus native `hegelkv R2` (4K/16K).
  - 5 arms (`t6_m3_legacy`, `t6_m3_no_deadzone`, `t6_m3_diag_gram`, `t6_m3_no_cusum`, `t6_m3_revived_full`).

---

## 3. Specific Questions for `6.3 Astra Pro` (Constructive Diagnosis & Wave 2 Upgrades)

1. **Diagnose the 3 Wave 1 puzzles**:
   - **(a) Re-prefill vs RoPE shift (`Track 2A`)**: Why did `recomp_reprefill_selected` jump `+40–41 pp` on R6 (to `97.66%–100%`) and `+12.8 pp` on Quest LongMemEval-KU while pure RoPE shifts failed? Beyond raising the 32-page vote cap, what *principled* query-aware page selection or **selective partial-layer re-prefill** (e.g., re-prefilling only layers `L >= L0` or caching layer-0/1 representations) could cut the `47–156 ms` refill cost and push `LongMemEval-KU` / `NoLiMa` much higher?
   - **(b) Curvature & portal synergy (`Track 1` vs `Track 3B-1`)**: Why did portals give **`+23.3 pp` (4K) / `+16.1 pp` (16K)** on `M4` R4 and hit `95.63%` on `M4` R3, yet *hurt* `M2` on R3 (`72.09% < 80.52%`)? And is single-chart collapse (`c ≈ 0.59–1.03` taking `94–99.6%`) a healthy discovery or should we regularize/gate chart diversity for heterogeneous benchmarks (like mixing tree `R3` and grid/flat `R4`)?
   - **(c) Breaking `delta_H = 0` on `R5` (`Track 3B-2`)**: Despite `EffCenters = 3.12` and `PairCos = 0.0006`, `HV_7 - HV_2` stayed `0.0000` and `Acc` stayed `44.99%` (vs `69.8%` deterministic sketch). What exact bottleneck caused the 2-mode collapse and the gap to the deterministic Bloom sketch, and what **2 concrete architectural/objective fixes** should we test in Wave 2/3?
2. **Wave 2 upgrade suggestions (Tracks 4, 5, 6)**: What subtle failure mode or sharper ablation should we fold into Track 4 (`scatter_max` + fiber bundle), Track 5 (bilinear multi-head metric tensor on Cond 10b), or Track 6 (`M3` separated-Gram CUSUM + deadzone) *before* launching the full Wave 2 GPU sweep?
3. **Unification blueprint (`Track 2A + 2B + 3A + 3B-1`)**: Given Wave 1's four decisive winners (`recomp_reprefill_selected`, `262K` Split-K Triton + CUDA-Graph + `16.7×` offload, PDE event-clock + *Aufhebung* ring, and mixed-curvature + portals), propose **>= 2 concrete ways** to compose them into a single coherent KV-cache architecture for **real long-context LLMs (`64K–256K`)**, plus the single highest-leverage Wave 3 experiment to prove the unified system beats every standalone component.
