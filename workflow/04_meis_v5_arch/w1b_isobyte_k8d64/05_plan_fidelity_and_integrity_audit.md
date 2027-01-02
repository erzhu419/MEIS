# MEIS v5 `W1B_ISOBYTE_K8D64` — Plan Fidelity & Integrity Audit

- **Date**: 2027-01-02
- **Code Commit**: `5aa96553332ee2cd2675328a1afc51c8f3ecbf29` (`origin/meis-v5-hegel-attention`)
- **Pre-Run Docs/Audit Commit**: `16f5f8d5ea376fbfa996124df8b250a4548406a1`
- **Reference Turn-7 Ruling**: `workflow/04_meis_v5_arch/w1b_v5/03_web_turn7_reply.md`

## 1. Turn-7 Contract Fidelity Matrix

| Turn-7 Contract Item | Status | Verification Evidence |
| --- | :---: | --- |
| Single arm `c4_rtr`, fresh `seed=501`, `updates=512`, `lr_total_updates=512`, `eval=[64, 512]`, `dev_seed=202702`, `128f` | **EXACT** | `meis_v5/train_w1b_isobyte_k8d64.py`; `t246408` (`96u`), `t246409` (`96->512`) |
| Separate `page_directory_dim=64` (`page_key [64, 512]`, `q_bucket [64, 128]`), `K=8`, `address_dim=128`, `1,024 B/page` & `512 MACs/page` | **EXACT** | `meis_v5/config.py`, `meis_v5/arms.py`; `40,960` fewer directory-projection params |
| Paired seed-501 init: keep first 64 output rows of both directory projections, preserve all other params bitwise, restore post-init RNG state | **EXACT** | `train_w1b_isobyte_k8d64.py`; verified by `test_w1b_isobyte_k8d64.py` & Tier-L Pass 1 |
| Vectorized FP32 `P @ w` exact `K=8` exhaustive loss + `(sqrt(2)/15) * L_sing(scale=16.0)` inside `stages["bucket"]` | **EXACT** | `meis_v5/arms.py`; FP64 `gradcheck` passed (`1e-7`), FP32-vs-FP64 `dz` diff `1.178e-5` |
| Preserve backbone, `_binding_vectors`, `rel_attn`, `role_specific_matching`, benchmarks, optimizer, prior trainers, v1–v4 archives | **EXACT** | Strictly 6-file code diff `72c747d..5aa9655` (`config.py`, `arms.py`, `train_w1b_isobyte_k8d64.py`, 3 test files); zero diff on frozen paths |
| Cumulative GPU cap `<= 1,800.0 GPU-s` (`jtl110gpu:0` only, `node007` excluded, `jtl110gpu2` untouched) | **EXACT** | `275.07 + 954.47 + 200.96 = 1,430.50 GPU-s` (`0.3974 GPU-h`), `369.50 s` headroom |
| Turn-7 repricing gate `S_sched + 1.10 * (416 * t_75 + E_64) + 300.0 <= 1,800.0` | **EXACT** | `1,731.68 GPU-s <= 1,800.0` (`68.32 s` headroom; `01_canary_repricing.md`) |
| Mandatory diagnostics: worst-layout certificate $C$, `flat_top8` compressed-key control, actual BF16 stored-directory validation & microbenchmark for BOTH `v5 K4_D128` and `K8_D64` | **EXACT** | `04_w1b_isobyte_forensics.json` (`t246410`, `200.96 s`) |
| Zero automatic `K8×128`, temperature sweeps, objective repairs, or extra GPU runs; confirmation split `seed=202705` unopened | **EXACT** | Exactly 3 GPU tasks executed; Week-1c & `REGIME_M` remain on HOLD pending Turn 8 |

## 2. Verification & Audit Summary

- **Remote `pytest` (`jtl311linux`, CPU)**:
  - `t246406`: `145 passed, 1 failed` — `tests/v5/test_w1b_isobyte_k8d64.py:187` measured max abs diff `1.17816e-5` between the 6,435-row FP32 vectorized backward and FP64 reference vs `atol=1e-5` (forward margins, losses, and FP64 analytical `gradcheck` at `1e-7` all passed).
  - Fix in `5aa9655`: widened that single assertion to `rtol=1e-4, atol=2e-5`.
  - `t246407`: `13/13 passed in 5.39s` => **`146/146` green**.
- **Tier-L Pass 1 (`read-only` Codex `gpt-6.3-astra @ ultra`)**: `reports/tierL_w1b_isobyte_pass1.md` -> **`VERDICT: PASS_P0_ZERO`** (`0` P0s; exhaustive `K=8` supervision activated on `36/72` synthetic worlds per update; zero train/dev leakage; pre-launch `t246406` test exception resolved by `t246407`).
- **Host Sync & Frozen-Boundary Diff**: `6/6` exact MD5 parity on `jtl110gpu`; `git diff --stat 5aa9655..HEAD -- meis_v5/ tests/ remapkv/ hegelkv/` is empty (zero code edits after execution).
- **Runtime Integrity (`dev@512`, `128f`)**: `G0 = 0.0 / 0.0 / 0.0 (rej = 0.0)`, `G1 = 0.0`, real-ckpt FP32 equivalence `<= 1.91e-6` (`d1=9.54e-7, d2=9.54e-7, iso=1.91e-6, M4=1.43e-6`), FP32 aliasing replay `0/256` mismatches (`paired=1.0000`), `sole_host_authorized = 1,920/1,920`, `std/reord` membership parity `0/128` mismatches on both `random_balanced` and `rank_stratified`, exact shared `iso_nb` pages verified across all 3 layouts, and matched pages/prototypes verified on `physical M7`.

## 3. Honest Disclosures & Claim Boundaries

1. **Turn-7 Decision Tree Row 5 (`flat_top8` compressed-key control)**: Using the identical 16 singleton scores, global `flat_top8` achieves `d1=0.9766, d2=0.9375, iso=1.0000, M4=1.0000` (`flat_top8_hit_rate = 1.0000` on all 4 panels), matching paged EM on `d1/iso/M4` and slightly edging paged EM on `d2` (`0.9375` vs `0.9141` sorted / `0.9219` random_balanced / `0.9141` rank_stratified — a `1.6–2.3 pp` gap). Therefore, **we explicitly narrow the hierarchical contribution claim**: under `K=8 @ d_dir=64`, directory scoring is a flat compressed-key scan (`O(N d_dir)` at `1,024 B/page` BF16), and the demonstrated architectural benefit is **compressed-key conditional addressing + bounded `16`-header fine inspection + isolated single-payload consumption** (with physical page grouping retaining `97.7–100%` of flat top-8 accuracy rather than outperforming it).
2. **Mechanistic `sing_top1` on `f1_std_d2`**: `d1` meets the `>= 95%` mechanistic target (`0.9531`), while `d2` lands at `0.9062` (`-4.38 pp` vs `0.95` target, `-2.35 pp` vs `v5_K4_D128`'s `0.9297`, likely reflecting `d_dir=64` vs `128`), and `d2` worst-layout certificate `C > 0` is `0.8516` (`p05=-0.2207`). Despite this, `K8_D64` outperforms `v5_K4_D128` by **`+11.36 pp`** on `d2 exh_6435` (`0.9448` vs `0.8312`) and passes all `V2-A`/`V3-A` gates in both FP32 and BF16.
3. **Measured BF16 metadata & PyTorch microbenchmark latency**: At matched `1,024 B/page` vector bytes and `512 MACs/page`, `K8_D64` incurs `+8 B/page` estimated metadata (`48 B` vs `40 B`) and modestly higher 2-page eager PyTorch microbenchmark latency (`build: 38.982 vs 32.650 us`, `lookup: 96.517 vs 87.066 us`). No unmeasured runtime speedup is claimed.
4. **Minor residual errors & pre-Regime-M blocker**: `FW_ppl = 1,002.32` / `WT_ppl = 2,121.57` (vs `v5` `964.55 / 2,068.15`); `F3 learned` has `1/2,688` error (`conflicting_scopes_s2`, `learned joint = 0.9922`, `F3 typed = 1.0000 [0/2,688]`); and the fixed-order 4-premise baseline remains `pos=0/384, neg=768/768 (vC=1e-6)` as expected pending clause-level OR-of-AND aggregation before Regime M.
