# MEIS v5 Week-1b-v2 — Plan Fidelity, Integrity & Failure-Disclosure Audit

- **Branch / Code HEAD**: `meis-v5-hegel-attention` @ `7c7e43aa58a45b119db84d940e439bf4fb7e97d4` (`origin/meis-v5-hegel-attention`)
- **Authorization**: Turn-3 ruling `workflow/04_meis_v5_arch/w1b_pilot/03_web_turn3_reply.md` (`APPROVE_WEEK1B_V2_MICRO_REPAIR — RETAIN_C4 — HOLD_12_SLOT_RERUN — REGIME_M_HOLD — PAPER_OFF`)
- **Scope**: Audits implementation fidelity against Turn-3 specifications, independent Tier-L verification, strict wall-clock budget compliance, frozen-path zero-diff boundaries, and honest disclosure of every failed gate and shortcut diagnostic.

## 1. Turn-3 Plan-vs-Reality Fidelity Matrix

| Turn-3 Requirement | Status | Concrete Evidence |
| --- | :---: | --- |
| Normalized additive kernel page directory (`tau=16`, `[1,64]`, no extra `1/sqrt(d)`, square `q_bucket`, shared differentiable `_score_pages`, FP32 under BF16) | **EXACT** | `meis_v5/arms.py:251–299, 489–518, 560–569`; `q_bucket` fixed to `nn.Linear(d, d, bias=False)` pre-audit; `test_week1b_v2.py` asserts exact `16/sqrt(8)` margin & hit/miss gradients. |
| 1-layer shared intra-header Transformer (`d=128, 4H, FFN=256, SiLU, Pre-LN, dropout=0`, retain `hdr_pos`/`hdr_norm`, padding mask) | **EXACT** | `meis_v5/arms.py:232–270`; verified identical across `c4_rtr` and `direct_ptr`. |
| Genuine-binding gate in Pass 1 (train+eval, preserves F3 relational inspection & terminal ranking) | **EXACT** | `meis_v5/arms.py:458–475, 528`; probe confirms `gb_active=0.0` on `F2 M1/M2/M4`, `1.0` on `F1`, `insp_total=12.02 (10–14)` on `F2 M4`. |
| Freeze `_binding_vectors`, data mix, loss weights, base-240, `k=1` teacher route, original learned-`NULL` policy | **EXACT** | `_binding_vectors` zero diff (`git diff meis_v5/arms.py`); `train_week1b_v2.py` imports `build_update_samples`, `PILOT`, `_update` verbatim from `train_week1b.py`. |
| Arms / horizons / eval steps: `c4_rtr 512u [64,512]`, `direct_ptr 512u [64,512]`, conditional `full_causal 1024u [64,512,1024]` | **EXACT** | All 3 arms passed exact Turn-3 repricing (`3,237.81 GPU-s <= 3,600 s`) and ran to completion. |
| Cumulative cap `<= 1.0000 GPU-h` (`3,600.0 GPU-s`) incl. canary, resume, evals, and diagnostics | **EXACT** | Strict `scheduleurm` wall clock across all 7 jobs = **`2,849.55 GPU-s (0.7915 GPU-h)`** (`750.45 s` headroom). |
| Mandatory diagnostics (`force_gold_page_only`, final-link/path-mean/symbolic, random re-partition, full F3 error decomposition, sole-host-authorized) | **EXACT** | All executed & archived in `04_w1b_v2_forensics.json` (`t246374`); depth-1 `sum == final_link` assertion passed. |
| Minor note: Tier-L Pass 1 P1 (canary `.opt.pt` save-write time) & P2 (`full_causal` `s1_selected_null_count`) | **DISCLOSED** | Covered externally using strict `scheduleurm` wall clock (`+7.98 s` captured); `s1_false_null_rate` correctly uses decoded abstention. |
| Static complexity note: `_resolve` rebuilds `page_summaries` per invocation | **PROTOTYPE NOTE** | Representation is `O(Nd/B)`; Regime M serving must cache summaries at ingestion. |

## 2. Independent Audit, Test & Runtime Receipts

- **Tier-L Pass 1 (`read-only` Codex `gpt-6.3-astra @ ultra`)**: `workflow/04_meis_v5_arch/w1b_v2/reports/tierL_w1b_v2_pass1.md` -> **`VERDICT: PASS_P0_ZERO`** (`0` P0, `1` P1, `1` P2).
- **Pytest (`jtl311linux`, `t246363`, `-W error -p no:anyio tests/v5/`)**: **`97 passed in 52.14s`** (`87` legacy + `10` new `test_week1b_v2.py`).
- **Causality / Replay / Telemetry**: `G0 PASS` (`c4_rtr rej_diff = 0.0`) & `G1 PASS` (`max_abs_diff = 0.0`) on all `7/7` scheduled dev evaluations; `100%` valid `GPU-` UUIDs (`56–68°C`); peak VRAM `5,580 MiB (5.45 GiB < 10.8 GiB)`.
- **Zero-Diff Boundary Check**: `remapkv/`, `hegelkv/`, `paper*/`, `phase*/`, `workflow/04_meis_v5_arch/w1_regime_s/`, `workflow/04_meis_v5_arch/w1b_pilot/results/`, `meis_v5/train_week1b.py`, and `meis_v5/*.py` (during Turn-4 forensic/doc step) = **0 diff**.

## 3. Honest Failure & Shortcut Disclosures (NOT Concealed)

1. **Sorted-partition shortcut exposed by `random_repartition_probe` (CRITICAL)**: On `c4_rtr`, random 8+8 balanced re-partitioning collapses `f1_isolated` bucket accuracy **`1.000 -> 0.570`** (`margin 9.589 -> 2.113`) and `f2_M4` **`0.938 -> 0.617`** (`margin 5.973 -> 1.884`). Thus `P4=PASS` and `V2-C` (`M4=0.938`) depended strongly on training's fixed integer-sorted page partition (`low-8 vs high-8`), **NOT** general set-membership routing.
2. **`P3` & `V2-A` FAIL on `f1_std`**: `c4_rtr` `bkt = 0.531 (d1/d2)`, `p_gold = 0.503 / 0.512`, `mrg = 0.493 / 0.481`. Batched `step_512` `std = reord = 0.305` vs single-sample probe `d1 = 0.344, d2 = 0.359` (due to 64/64 mix + BF16 rounding across borderline `mrg ≈ 0.49` pages). Meanwhile `V2-B` PASSED (`force_gold_page_only`: `d1 = 0.742, d2 = 0.672 >= 0.60`), and existing `sum` outperformed `final_link` (`0.570`) and `path_mean` (`0.523`) on `d2`.
3. **`V2-D` & `V2-E` FAIL (`F3 learned aliasing` & `conflicting_scopes`)**:
   - Even with 1-layer intra-header self-attention, `vC` remains blind between `aliasing_s1` and `s2`: `c4_rtr` `0.5171 vs 0.5158`, `direct_ptr` `0.4175 vs 0.4201` (`pair_alias = 0.047 / 0.023`; `typed s1_fnull = 0.102 / 0.258`). Note `full_causal@1024` is ALSO blind on aliasing (`0.496`, `pair = 0.008`).
   - **`conflicting_scopes`** is the #1 non-aliasing error across **ALL 3 arms** (`c4_rtr: 125 [s1=0.867, s2=0.148]`, `direct_ptr: 127 [s1=0.859, s2=0.133]`, `full_causal@1024: 144 [s1=0.469, s2=0.406]`). Root cause in `f3_atms_revision.py:139`: record `C` contains `node_id["C"]` **twice** (`[scope, C, C, ...]`) while `X` contains it **once** (`[other_scope, C, X, ...]`), so the reader favors `C` over `X` even when `query_scope == other_scope`.
4. **`V2-C` marginal FAIL**: `c4_rtr M4 = 0.938` (`>= 0.90`) vs `direct_ptr = 1.000` (`6.2 pp` gap vs `<= 5.0 pp` bar).
5. **Multi-value OOD ablations**: `force_k16 = 0.000` and `payload_budget_2 = 0.086 (c4) / 0.180 (dp)` remain disclosed OOD negative controls under `k=1` teacher routing (M7 permutation symmetry).
6. **Prior Week-1b baseline preserved**: `full_causal P1@512 = FAIL (0.008)` remains archived separately from the amended `full_causal@1024` sensitivity (`M1 = 1.000`).

## 4. Operational Status

- `HOLD_12_SLOT_RERUN` · `REGIME_M_HOLD` · `PAPER_OFF`.
