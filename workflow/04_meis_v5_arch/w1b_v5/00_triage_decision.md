# MEIS v5 Week-1b-v5 — Turn-6 Triage Decision & Final Objective-Repair Contract

- **Date**: 2027-01-02
- **Reference Commit**: `86d70fdafc801e0cf0a3a2d59ae83738d7ce5f68` (`origin/meis-v5-hegel-attention`, code HEAD `2342f42`)
- **Turn-6 Review Source**: `workflow/04_meis_v5_arch/w1b_v4/03_web_turn6_reply.md` (`meis-v5-hegel-attn-gpt`, `6.3 Astra Pro` max)
- **Formal Ruling**: **`APPROVE_WEEK1B_V5_FINAL_OBJECTIVE_REPAIR <= 0.5 GPU-h — RETAIN_C4_K4 — HOLD_WEEK1C_EXECUTION_PENDING_V5 — HOLD_LEGACY_12_SLOT_RERUN — REGIME_M_HOLD — PAPER_OFF`**

## 1. Sharpened Turn-6 Diagnosis

Turn-6 mathematical analysis refined the pooling-vs-retraining paradox:
- **Average separation actually improved in v4**: recovering the temperature-independent mean similarity gap $z_t - \bar z_-$ from K1 margins gives `d1: 0.216 -> 0.318`, `d2: 0.245 -> 0.334`, `iso: 0.705 -> 0.765`, `M4: 0.749 -> 0.758`. Yet `d2 sing_top1` fell `96.09% -> 85.94%` (`-10.16 pp`).
- **Exact K4 gradient ambiguity**: Under `L_K = softplus(-m)`, a non-target prototype on the gold page can absorb most positive credit, and the gold key shares identical credit with its paired distractor. At tied logits and `tau=16`, K4 gives `1.414` absolute target gradient (half of K1's `2.828`!).
- **Three analysis corrections tracked in v5**:
  1. Report **both** pooled-partition (`128 * 6,435 = 823,680`) and family-mean (`128`) margin `p05/p25` quantiles.
  2. Rescore cached detached 16-element `z` vectors under **8 extra independently seeded priority permutations** (canonical adjacent grouping pairs key 0 with key 1 in `3,003/6,435 = 46.67%` partitions; registered grouping remains decisive for graduation).
  3. Treat `K8_max` as analytically predictable from singleton accuracy ($A_{K8,\max} = A_{\text{sing}} + (1 - A_{\text{sing}})\cdot 7/15$); `K8_lme` remains the independent diagnostic.

## 2. Locked Week-1b-v5 Objective & Contract

- **Arm & Horizon**: `c4_rtr` ONLY, fresh from init, `seed=501`, `updates=512`, `lr_total_updates=512`, charged canary `96`, `eval_steps=[64, 512]`, `dev_seed=202702`, `dev_families=128`.
- **Single Minimal Change** (strictly inside `stages["bucket"]`, reusing the SAME `E, u, z, t_canon` from the exhaustive scorer, FP32 `torch.autocast(..., enabled=False)`):
  - `page_directory_singleton_ce_scale = 16.0` (fixed)
  - `page_directory_singleton_ce_weight = sqrt(2.0) / 15.0` (`0.09428090415820634`)
  - `loss_exh = F.softplus(-margins.float()).mean()`
  - `loss_sing = F.cross_entropy((16.0 * z.float()).unsqueeze(0), torch.tensor([t_canon], device=z.device))`
  - `stages["bucket"] = loss_exh + (math.sqrt(2.0) / 15.0) * loss_sing`
  - At tied logits, singleton CE adds `sqrt(2)` target gradient, restoring K1's `2*sqrt(2) = 2.828` magnitude.
- **Preserved**: backbone, `_binding_vectors`, `rel_attn`, `role_specific_matching`, learned `NULL`, benchmarks, mixture, optimizer/schedule, outer loss weights, `teacher_route_k1`, natural header/payload budgets, `K=4` `logmeanexp`, learnable `tau` (`16 [1,64]`), unchanged v4 prototype priority.
- **Budget & Hardware**: `jtl110gpu` ONLY (`node007` excluded, `jtl110gpu2` untouched), **`<= 1,800.0 GPU-s` (`0.500 GPU-h`)** cumulative cap including `96u` canary, `96->512` resume, and combined v5/v4/v3 forensic probe. Peak VRAM `< 10.8 GiB`.
- **Repricing Formula**: `S_forecast = S_sched + 1.10 * (416 * t_75 + E_64) + 300.0 <= 1800.0` (historical v4 forecast `1,721.90 s`, `78.10 s` headroom).

## 3. Graduation Gates & Turn-6 Decision Tree (NO Automatic `w1b_v6`!)

- `P1–P7`: preserve all 7 passes.
- `V2-A`: sorted page acc `>= 90%` (`116/128`) on each of `d1, d2, isolated, M4`.
- `V2-B–E`: preserve existing thresholds.
- `V3-A`: `K=4` `exh_6435 >= 90%` separately on all 4 panels; random-layout `P3/P4/V2-A/B/C` pass; rank-stratified `isolated/M4 >= 90%`.
- `V3-B/C`: paired scope/dup-swap `>= 80%`, learned joint `>= 50%`, other-17 errors `<= 14`.
- `Physical M7`: `>= 90%` paired responsiveness.
- `Integrity`: `G0/G1` pass, FP32 equivalence `<= 1e-5`, zero unauthorized payload access.
- `Mechanistic recovery target`: `sing_top1 >= 95%` on both `d1` and `d2` (decisive compression gate remains `exh_6435 >= 90%`).
- **Decision tree**: All pass -> `UNLOCK_WEEK1C_MATCHED_CONFIRMATION`; singleton recovers but `exh < 90%` -> revisit compression frontier (NO `w1b_v6`); singleton weak -> investigate conditional address representation; `F2/F3` regress -> investigate shared representation interference.

## 4. Week-1c Contract Amendment

If Week-1b-v5 graduates, apply the **EXACT same singleton CE anchor** (`scale=16.0, weight=sqrt(2)/15`) to **both** `A8 (c4_rtr_K1)` and `A9 (c4_rtr_K4)` so K1 vs K4 isolates directory capacity rather than objective. Retain all other locked Week-1c rules (`10` arms × `3` seeds `[511, 512, 513]`, `eval` seed `202705`, `512` families, `10` target / `16` hard GPU-h cap, `HOLD_WEEK1C_EXECUTION_PENDING_V5`).
