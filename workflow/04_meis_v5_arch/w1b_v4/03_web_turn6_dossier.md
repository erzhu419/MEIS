# MEIS v5 — Turn 6 Delta Dossier (`Week-1b-v4` `c4_rtr` `K=4` Directory Pilot)

- **Repository**: https://github.com/erzhu419/MEIS
- **Branch**: `meis-v5-hegel-attention`
- **Code Commit**: `2342f4212daa05e1d73f0429af65f47d1f0b836d` (`125/125` pytest, Tier-L Pass 1 `PASS_P0_ZERO`)
- **Attachments**: `03_web_turn6_dossier.md`, `02_w1b_v4_scoreboard.md`, `05_plan_fidelity_and_integrity_audit.md` (raw JSONs committed at `workflow/04_meis_v5_arch/w1b_v4/00_v3_rescore_prototypes.json` and `04_w1b_v4_forensics.json`)
- **Cumulative Budget**: **`1,391.35 GPU-s` (`0.3865 GPU-h`) <= `1,800.0 GPU-s`** (`408.65 s` under cap; `jtl110gpu:0` only; `node007` excluded; `jtl110gpu2` untouched)

## 1. Executive Delta: What `K=4` Solved vs What Remained Open

Week-1b-v4 delivered every single Turn-5 requirement cleanly and achieved our strongest overall `c4_rtr` checkpoint yet — **including a PERFECT `1.000` on BOTH `F3 typed` and `F3 learned` (`0/2,688` errors each), `M1–M6 = 1.000 / M7 = 0.984`, `physical M7 = 0.961`, and `F1 iso = 1.000 vs nb = 0.109` (`random_balanced`, exact shared pages verified)** — while surfacing a **crucial scientific discovery (pooling-vs-retraining paradox)** on dynamic `f1_std_d1/d2`:

1. **Cleared cleanly (`PASS`)**:
   - `P1–P7`: `7/7 TRUE`; `G0 = 0.0 (rej = 0.0)`, `G1 = 0.0`, real-ckpt FP32 equivalence `<= 1.91e-6`, `0/256` FP32 aliasing mismatches, `sole_auth = 1,920/1,920`.
   - `F1 std/reord`: `0.672 -> 0.773` (**`+10.1 pp`**; `random_balanced = 0.789`, `0/128` `std`/`reord` page & prototype mismatches).
   - `F1 isolated` vs `no_binding` (exact shared pages verified across ALL 3 layouts): `sorted 1.000 vs 0.125`, **`random_balanced 1.000 vs 0.109 (+89.1 pp)`**, `rank_stratified 1.000 vs 0.133`.
   - `F2 e2e`: **`M1–M6 = 1.000`, `M7 = 0.984`** (`0.0 pp` vs `ctrl`); **`physical-matched M7 = 0.961`** (`within = 0.984 [61/62]`, `cross = 0.939 [62/66]`, `within_proto = 1.000 [9/9]`).
   - `F3 typed & learned`: **BOTH `joint = 1.000`, `bal = 1.000`, `0/2,688` errors**; `CONF_SCOPE` `standard / dup_id_swap / fixed_record_switch` = **`1.000 / 1.000 / 1.000`**.
   - `f1_isolated` & `f2_M4` `K=4` `exh_6435`: **`0.9990` / `0.9961`** (`sing_top1 = 1.000 / 1.000`, `rank_stratified = 1.000 / 1.000`).
   - Fixed-order 4-premise baseline (`32f × 3p × 6r × 2o`): `pos = 0/384 (0.000)`, `neg = 768/768 (1.000)`, `vC = 1e-6`, confirming compositional shortcut independently of premise ordering.

2. **Partial Fail (`V2-A d1/d2` & `V3-A d1/d2` `< 0.90`; NO auto `K=8` escalation)**:
   - `f1_std_d1`: `exh_6435 = 0.8270`, `sorted bkt = 0.805`, `rand bkt = 0.844`, `strat bkt = 0.812`.
   - `f1_std_d2`: `exh_6435 = 0.8044`, `sorted bkt = 0.758`, `rand bkt = 0.711`, `strat bkt = 0.734`.

## 2. Core Discovery: The Pooling-vs-Retraining Paradox

| Panel | v3 `K=1` (`exh_6435`) | **v3 Rescored `K=4` (zero retrain)** | **v4 Trained `K=4`** | v3 `sing_top1` | v4 `sing_top1` | v3 `K=1` margin | v4 `K=4` margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `f1_std_d1` | `0.7839` | **`0.8751`** (`+9.12 pp`) | `0.8270` (`-4.81 pp` vs resc!) | `0.9531` | `0.9375` | `+1.104` | `+1.544` (`p05=+0.667`) |
| `f1_std_d2` | `0.7698` | **`0.8504`** (`+8.06 pp`) | `0.8044` (`-4.60 pp` vs resc!) | **`0.9609`** | **`0.8594` (`-10.16 pp`!)** | `+1.252` | `+1.542` (`p05=+0.657`) |
| `f1_isolated` | `0.9861` | `1.0000` | `0.9990` | `1.0000` | `1.0000` | `+3.599` | `+5.448` (`p05=+4.275`) |
| `f2_M4` | `0.9807` | `0.9996` | `0.9961` | `1.0000` | `1.0000` | `+3.828` | `+5.315` (`p05=+3.916`) |

**Our hypothesis for this paradox**:
1. **Non-uniform distractor suppression under `K=4` `logmeanexp` softplus**: With `K=1`, the gradient pushes the gold key up against *every* distractor key uniformly (`+1/-1`), producing sharp singleton geometry (`d1/d2 sing_top1 = 0.953/0.961`). With `K=4` `logmeanexp`, the softmax puts almost all negative gradient on whichever opposing prototype pair currently scores highest, raising the **mean** `K=4` margin (`0.973/1.094 -> 1.544/1.542`) while leaving secondary distractors poorly separated — directly explaining why **v4's rescored `K=1` dropped (`0.738/0.729 < v3 0.784/0.770`)** and **`d2 sing_top1` plunged `-10.16 pp` (`0.961 -> 0.859`)**, even though `v4`'s `gold_page` EM stayed `0.992/0.961` (so the binding + fine reader are fine; ONLY the `q_bucket/page_key` embedding alignment degraded!).
2. **Dynamic 112-key `f1_std` vs static 16-key `f1_isolated` / direct `f2_M4`**: Mean `K=4` margin on `f1_std_d1/d2` (`+1.544/+1.542`) is **3.5× smaller** than on `f1_isolated` (`+5.448`) and `f2_M4` (`+5.315`), indicating that a linear `q_bucket(q2 + binding(v_b))` projection has less slack when passing dynamic binding vectors across 112 randomized addresses (vs 16 fixed addresses in `f1_isolated` and direct query key matching in `f2_M4`).

*(Note: Without retraining, `K=8_lme` / `K=8_max` already hit **`0.9557/0.9577`** and **`0.9750/0.9792`** on v3, and **`0.9553/0.9284`** on v4 — showing the bottleneck is genuinely addressable by directory representation/objective rather than backbone or binding!)*

## 3. Three Focused Questions for Turn 6

1. **Paradox diagnosis**: Do you agree with our pooling-vs-retraining diagnosis (`logmeanexp` non-uniform distractor suppression hurting singleton separation + `3.5×` smaller margin on dynamic 112-key `f1_std` vs `f1_isolated`/`f2_M4`), or do you see another confounder (e.g., `K=4` gradient scale `1/sqrt(2)` vs `1/sqrt(8)`, `tau` trajectory `16 -> 14.95`, or `t_75` slower step changing optimization dynamics)?
2. **Next step ruling (choose one explicit path)**:
   - **(a) Unlock Week-1c 10-arm × 3-seed confirmation now** (keeping `c4_rtr_K1` and `c4_rtr_K4`, optionally adding a lightweight 16-way singleton InfoNCE/CE anchor `L_sing` to `K=4` so confirmation tests the exact repaired flagship with matched `K=1` control);
   - **(b) Run one final `<= 0.5 GPU-h` `c4_rtr`-only objective-repair pilot (`w1b_v5`)** keeping `K=4` (`1,024 B/page`, `2×` compression) and adding ONLY a uniform distractor-suppressing anchor (e.g., 16-way singleton CE `L_sing` or `0.5 * L_exh(K=1) + 0.5 * L_exh(K=4)`, optionally checking `q_bucket` with a shared `MLP` or higher `tau`) to prove `K=4` clears `exh_6435 >= 90%` on all 4 panels before spending `10–16 GPU-h` on Week-1c;
   - **(c) Re-examine the directory compression target** (e.g., `K=4` with hybrid loss vs `K=8` singleton MaxSim vs 2-level hierarchy).
3. **Formal verdict line**: Please issue a clear ruling covering Week-1c execution status (`HOLD_EXECUTION_PENDING_...` or `UNLOCK_WEEK1C`), `HOLD_LEGACY_12_SLOT_RERUN`, `REGIME_M_HOLD`, `PAPER_OFF`, and (if selecting **(b)**) the exact minimal spec, repricing formula, and graduation gates, plus any edits to the locked Week-1c contract.
