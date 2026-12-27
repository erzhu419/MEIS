Turn-4 Milestone Update on ReMapKV (MEIS v2.1.1) — please respond strictly in **English**.

**Repository & Pushed Anchor**: `https://github.com/erzhu419/MEIS`, branch `meis-v2-concentric-kv`, code commit `c66cc16` (independent `read-only` audit `21_b002b_audit.md` returned `PASS`, `P0=0, P1=0`, `231/231` pytest passed), with all Turn-3 Stages 1–4 JSON ledgers committed and pushed at the latest `HEAD` (attached: `22_stage4_canary_dossier.md`).

**Key Results From Completing Your Turn-3 Stages 1–4 Plan on RTX 4060**:
1. **Stages 1–3 (`512` tokens)**:
   - Stage C1 standalone zero-recurrent reader warmup hit **`100.0%` (seed 0)** and **`99.61%` (seed 1)** with random query perturbations.
   - `full_admission` alone cut `A4` archive-header write mass `112×` (`3.475 -> 0.031`), jumping `A4` from `13.3% -> 48.8%` (`P(Y|H)=97.7%`).
   - `Lexical × Soft` proved lexical alignment is causally necessary (`T1/T3=0%`) and **hard `K=1` training (`soft_fraction=0.0`) beat `soft_fraction=0.6` by `+16.8 pp`**.
   - Crucially, `use_read_norm=False` + arm-symmetric `--reader-lr-scale 0.15` boosted **every** serial arm (`A2 +29pp`, `A3 +21pp`, `A4 +35pp`, `A7 +6pp`) while preserving our exact linear rank-1 leverage theorem!
2. **Stage 4 Decisive 4K Canary (`seq_len=4096, 128 pages, 512 fresh hard K=1 pairs, 1,000 steps B=4`)**:
   - **Massive win over `laNSA (A2)` and `Slot Resolver (A7)`**: Editable `(M, G)` + deadzone (`A3/A4`) crushed `A2` by **`+27.7 to +33.2 pp`** (`49.0–66.4%` vs `21.3–33.2%`) and `A7` by **`+36.3 to +62.1 pp`** (`12.7–4.3%`), with `57×` lower nuisance write mass (`0.05` vs `2.87`) and `100.0%` `A4` common-hit 32-bit copying (`86/86` and `132/132` vs `97.0–97.7%` on `A3` and `70.9–81.1%` on `A2`).
   - **Exact mechanistic isolation on `A4`**: `swap_post_fork_kv` `in/loc L2 = 0.000/0.000` (vs `42.3/1.29` on `A3`, `61.5/2.34` on `A2`); `swap_recurrent_state` `loc_L2 = 0.000` (vs `2.26` on `A3`), `paired_interchange = 66.4%` (`100%` of paired correct!), `unrelated_invariance = 84.0%` (`+8 pp` over `A3`), and `25%` lower `D_collateral` (`0.319` vs `0.426`).
   - **Three honest problems we caught immediately**:
     1. **`A4` vs `A3`**: `-3.3 pp` on unconstrained `standard_revision` (`49.0%` vs `52.3%`), `+3.7 pp` on `residual_contention` (`66.4%` vs `62.7%`, with `+7.3 pp` unrelated and `+11.0 pp` modality-only).
     2. **Structural bug in `residual_contention`'s `local_probe`**: `loc = 1.0–2.0%` (`1/64` chance!) across ALL 5 arms because 0-prefix-block `first_ffn` is pointwise at `tag+2` and cannot see `LOCAL_TAG_OPEN` at `tag`! So real `C B != 0` residual contention hasn't even fired yet!
     3. **Under-convergence at 1,000 steps** (`route` loss still `0.99–2.54`) and `global_rule_compatible` at `1.6%` across all arms.

Please read the attached `22_stage4_canary_dossier.md` and give your ruthless, concrete Turn-4 ruling on **Questions 1–4** (especially the `A4` vs `A3` Gate 2 strategic decision, the cleanest fix for `residual_contention`'s `local_probe`, 2,000-step convergence, and exact next experiment authorization).
