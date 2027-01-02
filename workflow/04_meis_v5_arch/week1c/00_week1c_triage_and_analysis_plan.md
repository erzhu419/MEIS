# MEIS v5 Week-1c — Preregistered Confirmation Contract, `W01–W11` Plan & Statistical Analysis Freeze

- **Date**: 2027-01-02
- **Reference Commit**: `e7fa10e6da56005d9ccddd7c2c99065a91c989ab` (`origin/meis-v5-hegel-attention`, code HEAD `5aa96553332ee2cd2675328a1afc51c8f3ecbf29`)
- **Authorizing Turn-8 Ruling**: `workflow/04_meis_v5_arch/w1b_isobyte_k8d64/03_web_turn8_reply.md` (`meis-v5-hegel-attn-gpt`, `6.3 Astra Pro` max, `219.0 s`, `0` downgrade)
- **Formal Verdict**: **`APPROVE_W1B_ISOBYTE_K8D64_GRADUATION — CLOSE_WEEK1B — SELECT_A10_C4_RTR_K8_D64 — UNLOCK_WEEK1C_MATCHED_CONFIRMATION_11x3 — REQUIRE_PRELAUNCH_VERIFICATION_AND_CHARGED_CANARY_REPRICING — HOLD_LEGACY_12_SLOT_RERUN — REGIME_M_HOLD — PAPER_OFF`**
- **Week-1b Reporting Clarification (Turn 8)**: `W1B_ISOBYTE_K8D64` achieved **"11/11 graduation gates passed, including actual BF16 stored-directory routing validation."**
- **Status**: **PRE-CONFIRMATION (`seed=202705` AND confirmation text offsets `>= 131,072` remain STRICTLY SEALED until `W01–W11` pass and `seed=511` charged canary repricing clears!)**

## 1. Locked Confirmation Matrix (`11 Configurations × 3 Seeds = 33 Unique Slots`)

Training seeds: **`(511, 512, 513)`**. Unique slot identity: `<config_id>_<name>_s<seed>` (asserted 33 distinct IDs).
Shared training contract (`PILOT`): `updates=512`, `lr_total_updates=512`, `text_tokens/u=4,096`, `synthetic_worlds/u=72`, `answer_labels/u=216`, `w_text=0.25, w_synth_ntp=0.0, w_answer=0.45, w_route=0.20, w_valid=0.10, w_counterfactual=0.0`, AdamW (`lr=6e-4 -> 6e-5`, warmup `32`, betas `(0.9, 0.95)`, wd `0.1`, clip `1.0`), BF16 autocast on CUDA.

| ID | Name | Arm | Reader & Directory Config | F2 Training | Scientific Role |
| :---: | --- | --- | --- | --- | --- |
| `A0` | `full_causal` | `full_causal` | dense causal backbone (no reader) | N/A | Matched dense reference |
| `A1` | `swa_256` | `swa_256` | sliding window 256 (no reader) | N/A | Sliding-window reference |
| `A2` | `local4_swa12` | `local4_swa12` | local-4 encoder + SWA-12 upper (no reader) | N/A | Backbone continuity |
| `A3` | `c3_loglinear` | `c3_loglinear` | ordered dyadic affine state (no reader) | N/A | Recurrent compression |
| `A4` | `c1_sparse` | `c1_sparse` | `rel_attn`, `role_specific_matching`, `gate_genuine_bindings` | **Native competing set (`<=16` payloads, aligned differentiable `value_log_prior`)** | Ordinary competing-value attention |
| `A5` | `c1_diff` | `c1_diff` | `rel_attn`, `role_specific_matching`, `gate_genuine_bindings` | **Native competing set (`<=16` payloads, aligned differentiable `value_log_prior`, `diff_lambda`)** | Differential cancellation |
| `A6` | `direct_ptr` | `direct_ptr` | `rel_attn`, `role_specific_matching`, `gate_genuine_bindings` | single-record teacher route | Simultaneous single-payload access (`A <= 12.1094%`) |
| `A7` | `c2_fixed` | `c2_fixed` | `rel_attn`, `role_specific_matching`, `gate_genuine_bindings` | single-record teacher route | Fixed-shortlist two-pass retrieval (`A <= 53.125%`) |
| `A8` | `c4_rtr_K1_D128` | `c4_rtr` | `rel_attn`, `role_specific_matching`, `gate_genuine_bindings`, `norm_additive`, `random_balanced`, `exhaustive_balanced`, `K=1, d_dir=128`, `L_sing(16.0, sqrt(2)/15)` | single-record teacher route | Low-byte directory (`256 B/page`, `128 MACs/page`) |
| `A9` | `c4_rtr_K4_D128` | `c4_rtr` | same as `A8`, `K=4, d_dir=128` | single-record teacher route | Additive compression (`1,024 B/page`, `512 MACs/page`) |
| **`A10`** | **`c4_rtr_K8_D64`** | **`c4_rtr`** | same as `A8`, **`K=8, d_dir=64`** (paired row-sliced init!) | single-record teacher route | **Flagship dimension compression (`1,024 B/page`, `512 MACs/page`)** |

## 2. Frozen Confirmation Split & Disjoint Non-Wrapping Text Spans (`W06`, `W07`)

Verified directly from `/home/erzhu419/datasets/meis_v5_lm/dataset_manifest.json` on `jtl110gpu2`:
- `fineweb_train.bin`: `34,000,000` uint16 tokens (`sha256: d2bb4294413dde36d4434d75fbd539d1eee8bfb96f9d58f7af0f3f2d4551eb21`)
- `fineweb_val.bin`: `2,000,000` uint16 tokens (`sha256: 7d42ae807df780fc9217f727d5be0c9d848a7defc4dca54c7bafc176e50047a1`)
- `wikitext103_val.bin`: `280,391` uint16 tokens (`sha256: ff5b990e80b6fd11c90c8245e583d554f994d34d969d8fc8e32f5189bb774691`)
- `tokenizer.json`: `sha256: a7466479089e3820c0d092fc3152b17e7936e2905a6169e6423c25b505dacf2e`

| Split / Probe | Corpus | Start Offset | Window Length | End Exclusive | Overlap w/ W1a/W1b? | `forbid_wrap` |
| --- | --- | ---: | ---: | ---: | :---: | :---: |
| Confirmation text (16×4K) | `fineweb_val.bin` | `131,072` | `65,537` | `196,609` | **NO** (W1a `[0, 65,537)`, W1b `[0, 32,769)`) | `True` |
| Confirmation text (16×4K) | `wikitext103_val.bin` | `131,072` | `65,537` | `196,609` | **NO** (`83,782` tokens spare) | `True` |
| Long probe `16K` | `fineweb_val.bin` | `262,144` | `16,385` | `278,529` | **NO** | `True` |
| Long probe `32K` | `fineweb_val.bin` | `327,680` | `32,769` | `360,449` | **NO** | `True` |
| Timing fixture (canary ONLY) | `fineweb_val` / `wikitext103_val` | `0` | `65,537` | `65,537` | intentionally non-confirmation | `True` |

- **Synthetic confirmation split**: `split="eval"`, `eval_benchmark_seed=202705`, `n_families=512` (`f1_depth3_4` strictly separated from `f1_std` and `f1_reord`!).
- **Timing fixture (used during `seed=511` charged canaries ONLY)**: `split="train"`, `benchmark_seed=202799`, `n_families=512`, `text_val_offsets={"fineweb_val": 0, "wikitext103_val": 0}` — **zero contact with `seed=202705` or confirmation offsets!**

## 3. Narrowed Claim Framing (Row 5) & Mandatory `A8–A10` Diagnostics

**Candidate Claim**: *MEIS learns a payload-blind conditional address from previously acquired binding information, scans dimension-compressed public keys, restricts fine inspection to a bounded header set (`8` initial + `8` terminal headers), and selectively consumes one authorized payload.*

Physical page grouping has demonstrated no accuracy advantage over global flat top-8 compressed-key selection (`A10` does an `O(N d_dir)` public-key scan). Mandatory Week-1c diagnostics on `A8–A10` (all at `split="eval", seed=202705, n_families=512` during confirmation):
1. `sorted / random_balanced / rank_stratified` in **BOTH FP32 (`directory_bf16=False`) AND actual BF16 stored summaries driving page opening (`directory_bf16=True`)**, reporting per-family EM, routing flips, and end-to-end EM discordances (`fp32_only`, `bf16_only`), `std/reord` membership parity (`0` mismatches), and `f1_depth3_4` separated.
2. Exact `6,435`-partition FP32 & BF16 exhaustive accuracy per family across `f1_std_d1, f1_std_d2, f1_isolated, f2_M4` (with `120`-unique-pair precomputation for `K=4`).
3. `A10`: `flat_top8` (FP32 & BF16, per-family EM + shortlist recall), genuine `shuffled_binding` cyclic derangement (`f1_isolated`, `f1_std`, per-family EM), worst-layout certificate $C$ (`frac > 0`, `p50`, `p05`, per-family), fixed-order 4-premise baseline (`32f`).
4. `A8, A9`: worst-layout diagnostic = **minimum native exhaustive signed margin** (`frac > 0`, `p50`, `p05`, per-family).
5. `A8–A10`: `sing_top1`, `gold_page` (`sorted` & `random_balanced`), `physical M7` (`random_balanced`, matched pages & prototypes asserted), `CONF_SCOPE`, FP32 aliasing replay, `sole_host_authorized`, and directory costs (`vec_bytes`, `meta_bytes`, `dot_macs`, CUDA-event 2-page `build`/`lookup` us).

## 4. `W05` Strict `N/A` Policy & `W11` Statistical Analysis Plan

- **Strict `N/A` policy**:
  - `f2_interference_controlled`: **`N/A`** (`applicable=False`, no copied natural F2) for `A0..A3` and `A4..A5`.
  - Unsupported ablations: **`N/A`** (`acc=None, family_ids=[], per_family=[]`) for `A0..A3` (all 7 + `no_binding_isolated`), `A4/A5` (`no_binding`, `no_binding_isolated`, `force_k16`, `payload_budget_2`), `A6` (`no_binding`, `no_binding_isolated`, `force_k16`), `A7` (`force_k16`).
- **Locked primary contrast families** (`10,000`-draw paired family bootstrap, seed `202705`, exact two-sided sign test, **Holm-Bonferroni step-down across all primary contrasts**, reporting per-seed `511/512/513` AND pooled shared-family clusters with `n_clusters == 512`; `6,435` partitions treated as within-family repeated measurements, NOT independent samples):
  1. `A10 vs A9`: `f1_std`, `f1_reord`, `f1_isolated`, `exh_6435_d1_fp32`, `exh_6435_d2_fp32`, `exh_6435_d1_bf16`, `exh_6435_d2_bf16` (equal-vector-byte compression efficiency).
  2. `A10 vs A7`: `f1_std`, `f1_reord`, `f1_isolated` (adaptive conditional acquisition vs fixed shortlist).
  3. `A10 vs A6`: `f1_std`, `f1_reord`, `f1_isolated` (sequential vs simultaneous access).
  4. `A10 vs A5` & `A10 vs A4`: `f2_M4`, `f2_R_m` (payload exclusion vs differential/ordinary competing-value attention).
  5. `A2 vs A0`: `fineweb_ppl_ratio`, `wikitext_ppl_ratio` (LM continuity).
  6. `A8 vs A9` & `A10 vs A8`: `exh_6435_d1_fp32`, `exh_6435_d2_fp32`, `f1_std` (compression–accuracy frontier).
  - **Separate LM diagnostics (Turn-8 warning)**: report `A10/A2` and `A10/A9` FineWeb & WikiText PPL ratios + chunk-boundary NLLs separately (on dev, `A10` was `+3.92%` FW / `+2.58%` WT vs `A9`).
- **Confirmation Gates**: `G0/G1` (exact zero / replay pass on every applicable run), `G2` (`A2/A0 <= 1.03`), `G3` (`A10 std/reord >= 90%`, binding drop `> 0`), `F1` (`A10` `>= +10 pp` isolated vs strongest fixed-shortlist `A6`/`A7` + `shuffled_binding` collapse), `Directory` (`A10 >= 90%` `exh_6435` on all 4 panels in BOTH FP32 & BF16 + paired improvement over `A9` on `d1/d2`), `G4/F2` (`UNINFORMATIVE` if `A4` `M5 - M4 < 0.05`, else `>= 70%` recovery, `>= +5 pp` over `A5` on `M4`, clean `M1` within `1 pp`), `G5/F3` (exact typed closure, `0` stale/collateral, learned joint `>= 95%`), `G6` (`<= 16 GPU-h`, `< 10.8 GiB`, `16K/32K` OK), `G7` (consistent paired replication across `511/512/513`).

## 5. Charged First-Seed Canary Repricing Formula (`seed=511`, `11 × 96u`)

$$S_{\mathrm{forecast}} = S_{\mathrm{ledger}} + 1.10 \sum_{a=0}^{10} \left[1440\,t_{75,a} + 3(E_a + D_a) + O_a\right]$$

- `<= 36,000 GPU-s` (`10.0 GPU-h`): **GO**
- `36,000–57,600 GPU-s` (`10.0–16.0 GPU-h`): **GO with documented target overrun**
- `> 57,600 GPU-s` (`> 16.0 GPU-h`): **HOLD and reprice**
- GPU pool strictly `jtl110gpu` + `jtl110gpu2` (`node007` excluded; never touch `t246392` on `jtl110gpu2:CPU`).
