# MEIS v5 Week-1b-v5 — Plan Fidelity & Integrity Audit

- **Date**: 2027-01-02
- **Code Commit**: `72c747d2bc59ff2bb3b10e3f504db1383bd471fe` (`origin/meis-v5-hegel-attention`)
- **Pre-Run Docs/Audit Commit**: `ea447644f5149cd76644787067bc4dc67f05f47d`
- **Reference Turn-6 Ruling**: `workflow/04_meis_v5_arch/w1b_v4/03_web_turn6_reply.md`

## 1. Turn-6 Contract Fidelity Matrix

| Contract Item | Status | Evidence |
| --- | :---: | --- |
| Single arm `c4_rtr`, fresh from init, `seed=501`, `512u`, `lr_total=512`, `eval=[64,512]` | **EXACT** | `train_week1b_v5.py`; `t246403` (`96u`), `t246404` (`96->512`) |
| `L_bucket = L_exh_K4 + (sqrt(2)/15) * L_sing(scale=16.0)` inside `stages["bucket"]` | **EXACT** | `meis_v5/arms.py`; FP32 locked; zero extra stage key |
| Reuse same `E, u, z, t_canon`; keep natural `conditional.detach()` separate | **EXACT** | `_exhaustive_margins_and_scores`; verified by Tier-L & `test_week1b_v5.py` |
| Preserve backbone, `_binding_vectors`, `rel_attn`, `role_specific_matching`, benchmarks, optimizer, v1–v4 archives | **EXACT** | Strictly 6-file code commit `72c747d`; zero diff on frozen paths |
| Cumulative cap `<= 1,800.0 GPU-s` (`jtl110gpu` only, `node007` excluded) | **EXACT** | `1,477.62 GPU-s` (`0.4104 GPU-h`), `322.38 s` under cap |
| Repricing gate `S_sched + 1.10*(416*t_75 + E_64) + 300 <= 1800` | **EXACT** | `1,714.93 GPU-s <= 1,800.0` (`01_canary_repricing.md`) |
| All 8 Turn-6 matched diagnostics across `v3/v4/v5` (pooled vs fam-mean `p05/p25`, `tau=16`, 8 extra priority seeds) | **EXACT** | `04_w1b_v5_forensics.json` (`t246405`, `218.30 s`) |
| Zero automatic `w1b_v6` or `K=8` training | **EXACT** | Zero extra GPU runs; Week-1c & `REGIME_M` remain on HOLD |

## 2. Verification & Audit Summary

- **Remote `pytest` (`jtl311linux`, `t246399`)**: `pytest -W error -p no:anyio tests/v5/` -> **`133 passed in 62.53s`** (`125` regressions + `8` new v5 tests).
- **Tier-L Pass 1 (`read-only` Codex `gpt-6.3-astra @ ultra`)**: `reports/tierL_w1b_v5_pass1.md` -> **`VERDICT: PASS_P0_ZERO`** (`0` P0; anchor active on `36/72` synthetic worlds/update = `18,432` activations over `512u`; 1 non-blocking progress-format observation).
- **MD5 Parity**: `6/6` exact MD5 match across `.meis_v5_wt`, `jtl311linux`, and `jtl110gpu`.
- **Runtime Integrity**: `G0 = 0.0 (rej = 0.0)`, `G1 = 0.0`, real-ckpt FP32 equivalence `<= 1.43e-6`, FP32 aliasing replay `0/256`, `sole_auth = 1,920/1,920`, `std/reord` membership parity `0/128` mismatches, M7 matched pages & `K=4` prototypes verified.

## 3. Honest Disclosures

1. **`V2-A` and `V3-A` remain `PARTIAL FAIL` on `f1_std_d1` and `f1_std_d2`**: `sorted bkt = 0.875 (112/128) / 0.891 (114/128)` (just 2–4 families shy of `116/128 = 90%`), `exh_6435 = 0.8618 / 0.8312` (`8p` means `0.8635 / 0.8279`).
2. **Doubled distractor dispersion `sd(z_-)` is the smoking gun**: Both `K=4` runs (`v4`, `v5`) doubled `sd(z_-)` relative to `v3` (`d1: 0.0661 -> 0.1213 -> 0.1389`; `d2: 0.0796 -> 0.1341 -> 0.1592`), keeping `SNR = avg_gap / sd` flat/lower (`d1: 3.27 -> 2.62 -> 2.99`; `d2: 3.08 -> 2.49 -> 2.68`) and leaving `13.4%–15.6%` residual pair-sum collision failure even when singleton top-1 is right!
3. **One learned `conflicting_scopes` error (`1/2,688`)**: `F3 learned joint = 0.992` (vs `1.000` in v4, `0.992` in v3); `F3 typed = 1.000 (0/2,688)`.
4. **Fixed-order 4-premise baseline remains `pos=0/384, neg=768/768 (vC=0.0)`**, deferred to pre-Regime-M as scheduled.
