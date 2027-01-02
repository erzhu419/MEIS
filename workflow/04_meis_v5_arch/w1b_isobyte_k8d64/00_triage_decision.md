# MEIS v5 `W1B_ISOBYTE_K8D64` — Turn-7 Triage Decision & Locked Contract

- **Date**: 2027-01-02
- **Reference Commit**: `109c4bb2ee6d381d698f91e4006b8ad5b74a50c1` (`origin/meis-v5-hegel-attention`, code HEAD `72c747d`)
- **Turn-7 Review Source**: `workflow/04_meis_v5_arch/w1b_v5/03_web_turn7_reply.md` (`meis-v5-hegel-attn-gpt`, `6.3 Astra Pro` max)
- **Formal Ruling**: **`APPROVE_W1B_ISOBYTE_K8D64_ARCHITECTURE_CHECK — CAP_0.5_GPU_H — CLOSE_K4_OBJECTIVE_TUNING — HOLD_WEEK1C_EXECUTION_PENDING_ISOBYTE — HOLD_LEGACY_12_SLOT_RERUN — REGIME_M_HOLD — PAPER_OFF`**

## 1. Turn-7 Diagnosis & Motivation

Week-1b-v5's conditional error decomposition establishes that additive pair-sum pooling (`K=4 @ d=128`) is the dominant remaining bottleneck:
- **`f1_std_d1`**: `94.85%` of page errors occur even with the singleton top-1 key correct (`sing=97.66%`, `K4=86.18%`, `K8_lme t16=99.06%`, **`+12.89 pp`** same-checkpoint readout gain).
- **`f1_std_d2`**: `85.93%` of page errors occur even with the singleton top-1 key correct (`sing=92.97%`, `K4=83.12%`, `K8_lme t16=96.99%`, **`+13.91 pp`** same-checkpoint readout gain).
- Exact contrast loss: `K=4` uses `tau*(a+b)/sqrt(2)`, dropping the within-pair contrast term `log cosh(tau*(a-b)/2)` retained by `K=8` singleton `logmeanexp`.
- **Two archived Turn-7 qualifications**: (1) `fail|sing` used native `(K, tau)` so v3 measures K1 rather than K4; (2) 8-seed priority range reached `1.95 pp` on v4 d2 (`0.7910–0.8105`).
- **K4 objective tuning is permanently closed** for this development cycle.

## 2. Locked `W1B_ISOBYTE_K8D64` Experimental Contract

- **Arm & Horizon**: `c4_rtr` only, `seed=501`, fresh initialization (paired with original seed-501 `d_dir=128` init!), `updates=512`, `lr_total_updates=512`, charged canary `96`, `eval_steps=[64, 512]`, `dev_seed=202702`, `dev_families=128`.
- **Directory Change ONLY**:
  - `page_size=8`, `num_prototypes=8`, `address_dim=128`, **`page_directory_dim=64`**
  - `page_key: [512, 64]`, `q_bucket: [128, 64]` (nominal **`1,024 B/page` BF16**, **`512 MACs/page`** — exact iso-byte / iso-FLOP vs `K=4 @ d=128`, **zero pair-sum collisions**!)
  - **Paired init**: construct the original untrained seed-501 `K=8, d_dir=128` model (or `K=4, d_dir=128` model since `K` creates no parameters!), keep the **first 64 output rows** of `page_key.weight` and `q_bucket.weight`, preserve ALL other parameters bitwise identically, and restore the exact post-init RNG state!
  - **Vectorized exact K=8 supervision** (FP32, identical `L_exh + (sqrt(2)/15) * L_sing(scale=16.0)` inside `stages["bucket"]`):
    - `P = 0.5 * (S + 1.0)` (`[6435, 16]` FP32, cached non-persistently)
    - `x = tau * z.float()`, `shift = 0.5 * (x.max() + x.min())`, `w = torch.exp(x - shift)`
    - `left = P @ w`, `right = (1.0 - P) @ w`
    - `sign = 2.0 * P[:, t_canon] - 1.0`, `margin = sign * (left.log() - right.log())`
    - `loss_exh = F.softplus(-margin).mean()`
  - **Explicit architectural caveat**: With `K=8` and page size `8`, directory search scores every compressed public address (`O(N d_dir)` flat compressed-key scan), while hierarchical selection still bounds fine header inspection (`16` headers) and authorized payload access (`1` payload).
- **Systems**: `jtl110gpu:0` only (`node007` excluded, `jtl110gpu2` untouched), **`<= 1,800.0 GPU-s`** cumulative cap (`S_sched + 1.10*(416*t_75 + E_64) + 300.0 <= 1800.0`), peak VRAM `< 10.8 GiB`, no automatic retry.

## 3. Mandatory New Diagnostics

1. **Worst-layout certificate**: $C = p_t + \sum_{j=1}^{7} p^-_{(j)} - 0.5$ (`C > 0 <=> all 6,435 balanced partitions succeed`); report fraction `C > 0`, median, `p05`.
2. **Flat compressed-key control**: global top-8 from identical 16 singleton scores -> identical fine reader & 1 authorized payload vs page selection and singleton top-1.
3. **Actual BF16 stored-directory validation** (for BOTH `v5 K=4 @ d=128` and `K=8 @ d=64`, FP32 accumulation): routing flip count, `V2-A`/`V3-A` status, exact vector bytes, metadata bytes, construction time, and lookup latency.

## 4. Graduation Gates & Week-1c Amendment

- Preserve all existing Turn-6/Turn-7 gates: `P1–P7`, `V2-A` (`>= 116/128` sorted d1/d2/iso/M4), `V2-B–E`, `V3-A` (`exh_6435 >= 90%` all 4 panels; rand P3/P4/V2-A/B/C; strat iso/M4), `V3-B/C`, `Physical M7 >= 90%`, `Integrity` (`G0/G1=0.0`, FP32 equiv `<= 1e-5`), **BF16 stored-directory passes `V2-A` & `V3-A`**, `<= 1,800 GPU-s`, `< 10.8 GiB`.
- **Week-1c Amendment (if graduated)**: expand to **`11 arms × 3 seeds = 33 runs`** adding **`A10 (c4_rtr_K8_D64)`** alongside anchored `A8 (c4_rtr_K1_D128)` and `A9 (c4_rtr_K4_D128)` (primary compression comparison: `A10 vs A9`), keeping `10` target / `16` hard GPU-h cap (`HOLD_WEEK1C_EXECUTION_PENDING_ISOBYTE`).
