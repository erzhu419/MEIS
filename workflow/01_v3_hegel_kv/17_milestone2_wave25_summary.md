# Milestone 2 — Wave-2.5 Full Empirical Summary & Wave-3.5 Questions

- **Repository**: `https://github.com/erzhu419/MEIS`
- **Branch**: `meis-v3-hegel-kv`
- **Code & Audit Commit SHA**: `8d6fe5fc80cae723c416ab0886bdba96c58fc96f` (docs `15_tierL_wave25_audit.md`, `16_wave25_full_scoreboard.md`, and this summary committed right on top)
- **Frozen Boundaries Verified**: `git diff 38f1fa8..8d6fe5f -- remapkv/` (empty); `git diff be880fa..8d6fe5f -- hegelkv/interface.py` (empty)
- **Independent Tier-L Audit**: `VERDICT: PASS_P0_ZERO` (`15_tierL_wave25_audit.md`, 440 CPU tests, 140 AMP smokes, 13-arm byte-bijection invariance, 2,400/2,400 compact arithmetic counterfactual replay)
- **Wave-2.5 Completion**: **94 / 96** main runs + **4 / 4** real frozen `Qwen2.5-1.5B-Instruct` `R6` runs (`wave25` scoreboard attached in `16_wave25_full_scoreboard.md`). The only 2 missing runs (`S_r2_native_m3_vanilla_s201/s202`) failed on `node007` during CUDA graph capture (`m3_vanilla.py:113 -> m1_hegel.py:60`) and are being rerun right now on `jtl110gpu`/`jtl110gpu2`/`jtl311linux`.

*(Pre-send decision: REUSE canonical thread `meis-v3-hegel-kv-gpt` (`6.3 Astra Pro` max) — direct Milestone-2 empirical follow-up to Turn 2's Wave-2.5 ruling on the same `meis-v3-hegel-kv` branch.)*

---

## 1. Executive Headline — Turn 2's Wave-2.5 Redesign Worked Massively

All numbers below are from `eval_split=dev`, `seeds 201/202` (`mean ± half-spread`), `eval_lens=[4096, 16384]`:

1. **`R3 compact` (16-tok identifiable, `top_pages=4`, 3-phase 1600st) — HUGE Compositional Revision Win**
   - `b0_flat`: **93.00% / 93.00%** (`cc = +0.862 / +0.862`, **`j_rt = 1019`**)
   - `b1_symtree`: 67.09% / 68.00% (`cc = +0.466 / +0.470`, `j_rt = 16`)
   - **`m4_hegel`**: **75.94±0.49% / 65.95±7.03%** (**+8.85pp > `b1_symtree`**, **+16.63pp > `m4_vanilla` 59.31%**, **+3.35pp > `m4_hegel_eucl` 72.59% at 4K**, `cc = +0.561 / +0.366`, **`ic_edge_single = 0.911 / 0.881`** [`AB=0.93, BE=0.78`, **`df_flip = 0.000`**!], `hop = 2.25`, **`j_rt = 28`**)
   - **`m2_hegel`**: **69.50±2.18% / 48.60±3.22%** (**+2.41pp > `b1_symtree`**, **+19.14pp > `m2_vanilla` 50.36%**, **+9.64pp > `edgesoff` 59.86%**, **+4.07pp > `nodelta` 65.43%** at 4K; `ic_edge_single = 0.868 / 0.821`, `rev = 88.9 / 0.0`, `δ_norm = 46.42`, **`j_rt = 24`**)
   - **`m6_unified` (`m2_hegel + m4_hegel`)**: **72.17±4.26% / 51.16±4.70%**, **highest hierarchical `causal_contrast` at 4K (`+0.587±0.012`)**, `ic_edge_single = 0.926 / 0.818`, `df_flip = 0.000`, `rev = 36.8 / 0.0`, `j_rt = 24`
2. **`R4 native` (3-level depth, `top_pages=1`, 1000st) — Hegel BEATS `b0_flat`!**
   - **`m4_hegel`**: **23.57±2.47% / 17.19±1.82%** (**+5.21pp / +3.65pp > `b0_flat` 18.36% / 13.54%**, **+10.16pp / +6.64pp > `b1_symtree`**, **+8.21pp / +4.69pp > `m4_vanilla`**), `p|pg = 100.0%`, **`j_rt = 28` vs `b0_flat 768` (27× smaller!)**.
   - `m4_hegel_eucl`: **24.09±1.69% / 17.71%** (geometry tie on R4).
3. **`R5 packed` (`{D,B}` vs `{B,O}`, `top_pages=2`, `r5_goal_loss`, 1200st) — 10.3× Pareto HV over Vanilla**
   - `b0_flat`: 52.93% / 50.91%, `HV = 0.1503 / 0.1646`, `j_rt = 1023`
   - `b1_symtree`: 42.32% / 24.02%, `HV = 0.0234 / 0.0126`, `j_rt = 17`
   - **`m5_hegel`**: **34.96% / 15.62%** (**+17.64pp / +6.44pp > `m5_vanilla` 17.32% / 9.18%**), **`HV 4K = 0.0763`** (**3.3× `b1_symtree`, 10.3× `m5_vanilla 0.0074`**), `floor 4K = 0.223` (vs `b0_flat 0.227`), `p|pg = 100.0%`, **`j_rt = 22`**. `fullinval` drops HV to `0.0459`; `noshare` ties at `0.0789` (see Q2).
4. **`R2 native` (400st, `top_pages=1`)**: All arms cluster at **40.6–42.1%** (`b0_flat 40.74/41.02%`, **`j_rt=5`**; `m1_hegel_rollback 42.07/41.95%` highest, `priv 57.0%`, `pg_hit 63.3%`).
5. **`R1 native` (800st, `top_pages=1`)**: `b0_flat 44.73/42.38%` (`j_rt=1022`) vs `m4_vanilla 39.45/22.85%`, `m4_hegel 32.52/15.04%` (`t_cyc=4716, t_hop=8401`).
6. **`Stage B` (original-format fidelity, 16 runs)**:
   - `r3_original_seven` (`top_pages=14`): `b0_flat 34.86/33.98%` (seed spread `±18.0%`), **`m2_hegel 23.05/23.73%`** (> `b1_symtree 21.22/20.41%`, `m4_hegel 18.39/15.20%`, `j_rt=24/224` vs `1019`).
   - `r5_original_four` (`top_pages=2`): `b0_flat 27.54/25.46%` (`HV=0.0049`), `m5_hegel 23.24/19.92%` (`+8.92/+9.18pp > m5_vanilla`, `HV=0.0`).
7. **`Stage R6` (real frozen `Qwen2.5-1.5B-Instruct`, `page=64, local_window=512, top_pages=1, 400st, bp=2, lr=1e-3`)**:
   - All 4 arms ran cleanly (`5.42 GB VRAM`, `768–1250s` on `jtl110gpu2`/`jtl311linux`), **`paired_route_acc = 0.0000`** across all 4 arms at 4K and 16K (`unrelated_ctrl = 0.031–0.063` at 4K, `0.000` at 16K). However, `m2_hegel` achieved the highest 16K `route_exact = 0.0365` (**10.4× `b0_flat 0.0035`**, `j_rt = 24` vs `246`, `hop = 1.12–2.30`).

---

## 2. Sharp Diagnostic Telemetry Behind the Wave-2.5 Gaps

From per-seed Wave-2.5 `result.json`s (exact numbers):

- **`m4_hegel` 4K -> 16K divergence (`r3_compact`)**:
  - **`s202`**: `75.5% -> 73.0%` (`cc +0.567 -> +0.533`, **`ic_e_s = 0.979`**, `hop 0.18 -> 0.77`, `depth_mean 4.05 -> 5.18`, `trunc_cycle 282 -> 1178`, `trunc_hops 0 -> 2480`).
  - **`s201`**: `76.4% -> 58.9%` (`cc +0.555 -> +0.200`, `ic_e_s = 0.783`, `hop 0.44 -> 3.73`, `depth_mean 4.11 -> 5.97`, **`trunc_cycle 672 -> 5728, trunc_hops 126 -> 10204`**).
  - Same signature on **`R1 native` `m4_hegel`**: `hop = 9.21, trunc_cycle = 4716, trunc_hops = 8401`.
- **`m2_hegel` & `m6_unified` 4K -> 16K drop (`r3_compact`)**:
  - **`m2_hegel s201`**: `71.7% -> 51.8%`, `slice 0: 92.4% -> 57.6%`, `slice 1: 34.8% -> 19.3%`, `cc: +0.513 -> +0.171`, `hop: 1.27 -> 2.85`, `trunc_cycle: 558 -> 1066`, **`trunc_err: 800 -> 2528`**, `trunc_rev_err: 1020 -> 948`, **`write_rate = 1.0`**, `lip_truncated = 67.5 / 63.75`, `postings_overflow = 1.06 / 1.02`.
  - **`m6_unified s201`**: `76.4% -> 55.9%`, `slice 0: 92.8% -> 69.6%`, `cc: +0.599 -> +0.320`, `hop: 2.18 -> 3.21`, `trunc_cycle: 2504 -> 3668`, `trunc_hops: 724 -> 1258`, `trunc_err = 0, lip_truncated = 0`, `write_rate = 0.036 -> 0.009`.
- **`m2_hegel_shufflegauge` 4K surprise (`74.15% > m2_hegel 69.50%`, yet 16K `45.93% < 48.60%` & `cc 0.151 < 0.194`)**:
  - **`shufflegauge s202`**: `78.7% -> 48.0%`, **`write_rate = 0.0455 -> 0.0116`**, `trunc_err = 288 -> 158`, `lip_truncated = 4.5`, `delta_transport_norm = 27.6 -> 30.9` (vs `m2_hegel s201`: `write_rate = 1.0`, `trunc_err = 800 -> 2528`, `delta_transport_norm = 52.8 -> 56.8`).
- **`m5_hegel` 4K -> 16K `pg_hit` drop (`r5_packed`)**:
  - **`s201`**: `37.2% -> 11.5%`, **`pg_hit_rate: 26.6% -> 6.25%`** while **`priv_given_pg_hit = 100.0%`** at both lengths (`type_acc: 78.1% -> 71.9%`, `depth_mean: 4.0 -> 5.0`, `HV: 0.0896 -> 0.0071`).
- **Tier-L Non-Blocking P1/P2 Notes (`15_tierL_wave25_audit.md`)**:
  - `executor.py:1351-1358,1456`: `joint_route_peak` logs post-dedup width (`22` vs true `24` on one M6 compact probe).
  - `r6_qwen_adapter.py:258-261`: obsolete `0.1 * cfg.beam` budget allowance (physical 1-page cap enforced).
  - `ic_edge_single` proves exact logical AB/BE permission sensitivity with `df_flip=0.000`, but alone cannot prove physical edge-traversal dependence.
  - `node007` CUDA graph capture error (`m3_vanilla.py:113 -> m1_hegel.py:60`).

---

## 3. Four High-Upside Questions for Wave-3.5 (Remaining ~4 Hours Before 08:00 CST)

We have ~4 hours left, 6 completely idle 8–12 GB GPUs (+ 4 partial `node007` GPUs), and ~52% free quota on both Pro Codex accounts (`zl701465`, `erzhu419-gmail`). We are running 3 parallel read-only Codex scouts locally in parallel with this review, and holding Stage `C` (33-run 3-seed OOD `r3_compact` confirmation) until we apply your high-upside Wave-3.5 fixes!

Please give **innovation-first, concrete, mathematical & experimental rulings** (not conservative hedging):

1. **Closing the 4K -> 16K Zero-Shot Scaling Gap (`M4`, `M2`, `M6`, `M5`)**:
   - Why does `m4_hegel s202` stay nearly flat (`75.5 -> 73.0%`, `hop=0.77`) while `s201` explodes (`hop=3.73, trunc_cycle=5728, trunc_hops=10204`), and `R1` explodes similarly (`hop=9.21`)? What **length-invariant** lateral-vs-vertical control / hop-budget / margin penalty should we apply so *every* seed stays in the `s202` basin?
   - What exact root fix closes `m2_hegel` / `m6_unified` `4K -> 16K` (`slice 0: 92.4 -> 57.6%`, `trunc_err: 800 -> 2528`, `hop: 1.27 -> 2.85`) and `m5_hegel` `depth 4 -> 5` `pg_hit` (`26.6 -> 6.25%`)?
2. **Sharp Interpretation & Causal Proof (`shufflegauge`, `noshare`, `eucl`, Physical Edge-Traversal)**:
   - How should we interpret `m2_hegel_shufflegauge` beating `m2_hegel` at 4K (`74.15%` vs `69.50%`) while losing at 16K (`45.93%` vs `48.60%`) and `cc` (`+0.151` vs `+0.194`)? Notice the `write_rate` jump (`0.0455` vs `1.0`) — should we add a clean `gauge` regularizer / diagnostic or re-anchor `m2_hegel`'s primary comparison?
   - How to make `m5_hegel_noshare` physically faithful (bypassing executor dedup only for that ablation) AND what lightweight **physical edge-traversal intervention** complements `ic_edge_single` for `M2`/`M4`/`M6`?
   - Is `m4_hegel` > `m4_hegel_eucl` (`+3.35pp` 4K R3, tie on R4) strong enough to test Poincaré vs Euclidean with tighter curvature/depth separation in Stage C?
3. **Unlocking Real Frozen `Qwen2.5-1.5B-Instruct` `R6` (`paired_route_acc = 0.0 -> >> 0`)**:
   - With `400st, bp=2, lr=1e-3, top_pages=1` all 4 arms hit `paired_route_acc=0.0`, while `m2_hegel` already led 16K `route_exact` (`0.0365` vs `0.0035`). What concrete changes (e.g., LayerNorm/RMSNorm on frozen streams, supervised routing curriculum `1K -> 4K`, higher LR/steps/batch, contrastive paired-margin loss, or `top_pages=2`) should we run in a **30–45 min Wave-3.5 R6-v2** on `jtl110gpu2` + `jtl311linux`?
4. **Final ~3-Hour Confirmation & Paper-Story Allocation (Before 08:00 CST)**:
   - Exact prioritized manifest for **Wave-3.5** (fixes + short verification) -> **Stage `C`** (3-seed OOD `r3_compact`, `seeds 301–303`) + **3-seed `r5_packed`** + **3-seed `r4_native`** + **`R6-v2`**.
   - Should we keep `R2` as-is (40.6–42.1% tight cluster; `m1_hegel_rollback` slight edge) or make one surgical R2 improvement?
   - Remember: please respond strictly in **English**. If helpful, concise drop-in patch specs or manifest JSON are welcome!
