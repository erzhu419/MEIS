# MEIS v4 Master Ranked Deep-Exploration Program

**Branch**: `meis-v4-deep-exploration` (branched from `exp/quotient-wormhole @ 744ff24`)
**Date**: 2026-12-31
**Status**: Active — Wave 1 (Tracks 1, 2, 3A, 3B) launching in parallel
**Policy**: Zero-touch on frozen mainline (`meis-v3-hegel-kv @ 6f627e5`), `exp/quotient-wormhole @ 744ff24`, and all protected paths (`remapkv/`, `paper*/`, `phase*/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/`, `hegelkv/quotient/`, `hegelkv/sota_bench/`, `hegelkv/executor.py`, `hegelkv/train_eval.py`, `hegelkv/r6_qwen_adapter.py`). All MEIS v4 code lives exclusively under `hegelkv/v4/`, `hegelkv/tests/test_v4_*.py`, and `workflow/03_meis_v4/`. Paper writing stays OFF until explicitly authorized.

---

## Ranked 13-Track Roadmap (Most Likely -> Most Speculative)

| Rank / Wave | Track | Core Mechanism & Target Problem | Prior Success Est. | Preregistered Falsification Gate |
| :--- | :--- | :--- | :--- | :--- |
| **#1 / Wave 1** | **Track 1**: `M2-RC5` + `o_inner` + Pure Quotient Portals | Fix `m2_hegel.py` RC5 recursive descriptor normalization, add decoupled `o_inner` macro sufficiency head + training Outer Dropout, overlay `V_AK` pure physical quotient portals (`peer_score_off`, `ovr == 0.0`). | ~85-90% | `R1_es`: `stop0 >= 80%` & `calm_macro` jumps from `51.3%` -> `>= 75%` (+>=20 pp); `R3`: `pure > sham` & `D/F` flips near 0; `R6-v4`: rescue `m2_hegel` from `17.7%` -> `>= 80%`. |
| **#2 / Wave 1** | **Track 2**: Systems — RoPE Position Recompression + `64K-256K` Triton Sparse Tree + CPU Cold-Page Offload | Part 2A: exact relative RoPE delta shift `rotate_keys_delta` packing selected remote pages contiguously without mutating `PrefixState`. Part 2B: fused Triton GQA decode + 4-ary tree beam router + async pinned-CPU LRU cold-page store. | ~85% | 2A: `R6-Evicted 16K` oracle/symtree jumps sharply from `32.8%`; check zero collateral on `LongMemEval-KU`/`NoLiMa`. 2B: Triton parity `<1e-3` BF16, `128K-256K` fits in 12 GiB GPU with measurable speedup vs eager/dense. |
| **#3A / Wave 1** | **Track 3A**: Fig. 2 Continuous Radial PDE / Event-Clock Multi-Shell (`S=4,8`) + `M1` Gate-3 + *Aufhebung* Ring | Vectorized chunk-WY multi-shell ODE with hard-zero deadzone event gates (bitwise clock-time freeze), evidence-gated bottom-up consolidation (`no_salience` ablation), bounded top-down conditioning (`eps_floor=0.25`), and `K_lim=4` *Aufhebung* ring. | ~75% | Exact bitwise drift = 0 under 1,000 filler chunks; beat `a4_single_shell` & `cms_periodic_clock` on `R2_Gate3_Stress` (`global_plus_churn`, `regime_return_aufhebung`, `no_salience_conflict`) with low `D_collateral`. |
| **#3B / Wave 1** | **Track 3B**: Mixed-Curvature Continuum (`c -> 0+`) + Fig. 3 Multi-Center MoE Meta + Learned Neural Bloom `M5` | 3B-1: $C^\infty$ Taylor-safe mixed-curvature 4-chart geometry unifying hyperbolic `R3` & Euclidean `R4`. 3B-2: 4-center MoE meta + learned 128-bit redacted `NeuralBloomSketch` + decoupled public/private budget on `R5`. | ~70-75% | 3B-1: smooth gradients at `c=0`, match/beat `m4_vanilla` on `R3` AND `m4_hegel_eucl` on `R4`. 3B-2: `priv_acc >> 57.1%`, honest `delta_H = HV_7 - HV_2 > 0` proving genuine multi-mode front. |
| **#4 / Wave 2** | **Track 4**: Exact Quotient Class Contraction (`scatter_max` before beam) + Base/Affine Fiber Bundle | Eliminate `m4_quotient_glued (19.14%)` vertical slot displacement and supervision loss; decouple isometric class sharing from affine role permutations. | ~65% | Beat `m4_quotient_glued` strongly on `R3` & `R4` with positive `pure - sham` delta. |
| **#5 / Wave 2** | **Track 5**: Multi-Head Rank-$r$ Dynamic Metric Tensor | $G_t = I + \sum_h \gamma_h M_t^{(h)\top} P_Q^{(h)\top}$ breaking the v2.1 rank-1 simultaneous swap bound (`A->B` and `B->A`). | ~65% | Solve Condition 10b incompatible permutation revisions where single-head fails. |
| **#6 / Wave 2** | **Track 6**: `M3` Revival — Separated Gram `f_sup` + Guarded Innovation `delta` + Hard-Zero Deadzone + 4-Stage CUSUM | Isolate true contradictions from quoted/hypothetical/rejected updates (Condition 7) and 1000:1 noise streams. | ~60% | False-write rate near 0 on distractors & high revision recall on operative flips. |
| **#7 / Wave 3** | **Track 7**: Streaming Revision Blanket + Thm. 2 Margin-Renewal Incremental Recompute | Measure real incremental recompute FLOPs / wall-clock savings across multi-turn tree edits. | ~55% | Verified wall-clock / FLOP reduction vs full recompute at equal accuracy. |
| **#8 / Wave 3** | **Track 8**: Real-LLM Entropy-Driven Uneven Semantic Chunking + Prefill Block Shrinking + Pyramid Granularity | Replace fixed 64-tok pages on real Qwen text with surprise/entropy boundaries and per-layer tree depth. | ~50% | Beat fixed 64-tok pages on boundary integrity / accuracy at matched token budget. |
| **#9 / Wave 3** | **Track 9**: Open-Domain LLM Calibration (`LongMemEval-KU` / `NoLiMa`) | Length-invariant score normalization + semi-real multi-session calibration + `Orole_replay`. | ~45% | Close synthetic-to-open-domain AUROC gap (`0.24-0.40` -> meaningful positive). |
| **#10 / Wave 4** | **Track 10**: Pretraining-Native Multi-Level Meta (`20M-50M`) + 4-Branch `skip-fetch` + Unified-NoPE Quest | End-to-end pretraining with Outer Dropout + long-horizon summary loss + `p_fetch` byte savings. | ~40% | Non-trivial `skip-fetch` savings with preserved LM/QA accuracy. |
| **#11 / Wave 4** | **Track 11**: True MAML Second-Order One-Step Adaptation Hub (Fig. 3) | Bi-level inner loop on opposing-gradient multi-task objectives. | ~35% | Beat single-center MTL and MoE on acute conflicting-gradient tasks. |
| **#12 / Wave 4** | **Track 12**: Neural-Native MEIS v1 Constrained Minimal Revision + Encoding Invariance + Neural "Law Zoo" | $\min_{\Delta M} D_{\text{collateral}} + \lambda \|\Delta M\|_F^2$ s.t. $\mathcal{L}_h \le \epsilon$, paraphrase invariance, cross-domain structural isomorphism. | ~25-30% | Zero-lexical-overlap cross-domain transfer and paraphrase-invariant revision cost. |

---

## Verified Frozen Baseline Anchors (`744ff24` & `6f627e5`)

- **Track 1 anchors**:
  - `R1_es` (`m2_hegel`, `sc=0.30`): `stop0 = 87.0% / 90.9%`, `stop1 = stop3 = 0%`, `calm_macro sl0_acc = 51.3-59.9%` (vs `b1_symtree 87.4%`), `priv = 86.33% / 87.47%`.
  - `R3 compact OOD` (`T8b/T9`, `n=5`, `s301-305`): `V_AK_portal_pure` 4K `96.55±0.98%` / 16K `95.64±0.73%` (`E=88.30±2.18%`, `j_rt=24`, `0` D/F flips); `V_AK_portal_pure_warmup` 4K `96.96±0.59%` / 16K `95.81±0.71%` (`E=89.43±1.61%`); `pure_sham` 16K `92.83±0.98%` (`E=80.45±3.66%`).
  - `R6-v4` (`Qwen2.5-1.5B`, `--route-warmup-steps 150`): `m4_vanilla` 4K `94.79±0.90%` / 16K `90.62±5.41%` (`j_rt=20`); `m2_hegel (edges_off)` 16K `17.71%`.
- **Track 2 anchors**:
  - `R6-Evicted` (`Qwen2.5-1.5B`, Ampere single-backend): `4K = 87.50%`, `16K = 31.25-32.81%` (`oracle_page` & `b1_symtree`, `94.4%` digit-4 errors at `page >= 108`).
  - `LongMemEval-KU` (16K, `n=78`, `Qwen2.5-1.5B`): `full_kv = 52.56% / 60.26%`, `snapkv K=16 = 57.69% / 65.38%`, `quest_hiertree K=16 = 52.56% SubNum`.
  - `NoLiMa` (4K / 16K, `n=100`, `Qwen2.5-1.5B`): `full_kv = 5.0% / 1.0%`, `oracle_page = 21.0% / 12.0%`.
- **Track 3A anchors**:
  - `M1` on `R2`: `m1_vanilla = 38.9%`, `m1_hegel = 40.7%` (flat plateau; slow Python loop).
- **Track 3B anchors**:
  - `R3 compact OOD`: `m4_vanilla = 91.04% / 87.88%` (`j_rt=20`); `R4 native`: `m4_hegel_eucl = 25.36% / 19.90%` vs `m4_vanilla = 15.18%`.
  - `R5 packed` (`P5_sketch`, 3-seed): `m5_vanilla HV = 0.0000`; `m5_hegel HV_7 = HV_2 = 0.2565±0.0090` (`dH=0.0`), `acc = 69.82% / 70.21%`, `priv_acc = 57.1%`, `j_rt=22`.
