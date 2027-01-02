# MEIS v5 Week-1b-v4 — Plan Fidelity & Integrity Audit

- **Date**: 2027-01-02
- **Code Commit**: `2342f4212daa05e1d73f0429af65f47d1f0b836d` (`origin/meis-v5-hegel-attention`)
- **Pre-Run Docs/Audit Commit**: `526c57b863659e3fc183ba3621c577b3d80c3388`
- **Reference Turn-5 Ruling**: `workflow/04_meis_v5_arch/w1b_v3/03_web_turn5_reply.md`

## 1. Turn-5 Contract Fidelity Matrix

| Contract Item | Status | Evidence |
| --- | :---: | --- |
| Single arm `c4_rtr` only, `seed=501`, `512u`, `lr_total=512`, `eval=[64,512]` | **EXACT** | `train_week1b_v4.py:ARMS=("c4_rtr",)`; `t246395` (`96u`), `t246396` (`96->512`) |
| `K=4` balanced sub-page prototypes, FP32 `logmeanexp`, `tau_init=16 [1,64]` | **EXACT** | `meis_v5/arms.py`; final `tau=14.950115`; real-ckpt FP32 diff `<= 1.91e-6` |
| Exact indexed `I in N^{6435 x 2 x 4 x 2}` scalar gather, non-persistent | **EXACT** | `_BALANCED_PROTO_INDEX` outside `state_dict()`; verified by `test_week1b_v4.py` |
| Separate `page_layout` from `ablation`; `random_balanced + no_binding` exact pages | **EXACT** | `arms.py`, `eval_regime_s.py`; asserted in `forensic_w1b_v4_probe.py` (`iso=1.000 vs nb=0.109`) |
| Stable `record_id`-hashed memberships across `std`/`reord` & M7 twins | **EXACT** | `0/128` page & proto mismatches on `random_balanced` & `rank_stratified`; M7 `matched_pages_and_protos_verified=True` |
| Pre-training read-only v3 `K=1/2/4/8` rescore | **EXACT** | `t246393` (`18.19 s`); `00_v3_rescore_prototypes.json` (`k1_diff <= 1.91e-6`) |
| Preserve `_binding_vectors`, `benchmarks/*`, prior trainers, v1–v4 archives | **EXACT** | `git diff --exit-code` clean; strictly 6-file code commit `2342f42` |
| Cumulative cap `<= 1,800.0 GPU-s` (`jtl110gpu` only, `node007` excluded) | **EXACT** | `1,391.35 GPU-s` (`0.3865 GPU-h`), `408.65 s` under cap |
| Repricing gate `S_sched + 1.10*(416*t_75 + E_64) + 300 <= 1800` | **EXACT** | `1,740.09 GPU-s <= 1,800.0` (`01_canary_repricing.md`) |
| Fixed-order 4-premise diagnostic (3 partitions × 6 two-rev × 2 orders) | **EXACT** | Included in `04_w1b_v4_forensics.json` (`32` families: `pos=0/384, neg=768/768`) |
| No automatic `K=8` escalation | **EXACT** | Zero `K=8` training jobs run; Week-1c & `REGIME_M` remain on HOLD |
| Week-1c 10-arm × 3-seed confirmation kept on HOLD | **EXACT** | `HOLD_EXECUTION_PENDING_TURN6` |

## 2. Automated Verification & Audits

- **Remote `pytest` (`jtl311linux`, `t246394`)**: `pytest -W error -p no:anyio tests/v5/` -> **`125 passed in 60.01s`** (`113` regression + `12` new v4 tests covering FP32 equivalence for `(8,4)`, `(4,2)`, `(4,4)`, analytical/FD gradients, partial-page masking, stable `std`/`reord` & M7 parity, separated `page_layout`/`ablation`, zero leakage, 3-tuple variant parity, tiny CPU resume).
- **Tier-L Pass 1 (`read-only` Codex `gpt-6.3-astra @ ultra`)**: `reports/tierL_w1b_v4_pass1.md` -> **`VERDICT: PASS_P0_ZERO`** (`0` P0, `1` P1 noting separate commits for workflow vs 6-file code — honored by commits `2342f42` and `526c57b`; `2` P2s — fixed `genuine_binding_active` denominator gating in `forensic_w1b_v4_probe.py` before running `t246397`, leaving zero-step `--eval-every 0` note untouched as `[64,512]` is unaffected).
- **MD5 Parity**: Verified `6/6` exact MD5 match across `.meis_v5_wt`, `jtl311linux`, and `jtl110gpu` before live GPU runs.
- **Runtime Mechanism Activation & Zero Leakage**:
  - `K=4` exhaustive supervision active on `36` worlds/update (`dir_grad_norm = 0.00947` at `u=96`, `0.02632` at `u=512`, `tau: 16.0 -> 14.950`).
  - `G0` causality & rejected-payload isolation: `0.0 / 0.0 / 0.0`; `G1` replay: `0.0`.
  - Real-checkpoint FP32 scoring equivalence (`_exhaustive_margins` vs explicit `_build_page_summaries`/`_score_pages`): `d1=1.19e-6`, `d2=9.54e-7`, `iso=9.54e-7`, `M4=1.91e-6` (all `< 1e-5`).
  - FP32 row-level aliasing replay: `0/256` single-vs-batched mismatches (`paired=1.000`).

## 3. Honest Disclosures

1. **`V2-A` and `V3-A` partial fail on `f1_std_d1` and `f1_std_d2`**: `exh_6435` reached `0.8270 / 0.8044` (below the `>= 0.90` gate), and sorted `bkt_acc` reached `0.805 / 0.758`. Both remain strictly reported as `PARTIAL FAIL` with zero automatic `K=8` escalation.
2. **Pooling-vs-retraining paradox**: Zero-retraining rescoring of v3 (`K=1` weights) with `K=4` `logmeanexp` scored **`0.8751 / 0.8504`**, **higher** than v4 trained end-to-end with `K=4` `logmeanexp` (`0.8270 / 0.8044`, `-4.81 / -4.60 pp`). Meanwhile v4 pushed `d2 sing_top1` down from `0.9609 -> 0.8594` (`-10.16 pp`) and dropped v4's rescored `K=1` accuracy (`0.7381 / 0.7290` vs v3 `0.7839 / 0.7698`), even though mean `K=4` margin *rose* (`0.973/1.094 -> 1.544/1.542`).
3. **One zero-GPU-s scheduler launch retry**: `t246391` (submitted via MCP `submit_task`, which lacks `--skip-launch-staging`) failed immediately during local-cwd staging before launching on `jtl110gpu` (`0 GPU-s`). Resubmitted cleanly via `scheduler.py submit --skip-launch-staging` as `t246393`. Zero retries occurred on training or probing.
4. **Fixed-order 4-premise negative transfer persists** (`pos=0/384`, `neg=768/768`, `vC=1e-6`), as expected with the frozen F3 architecture deferred to pre-Regime-M.
