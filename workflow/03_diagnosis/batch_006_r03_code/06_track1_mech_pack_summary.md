# Path A Track 1 — Complete Post-Confirmation Mechanism Pack Summary (`M1`, `M2`, `M3`, `M4`)

**Date**: 2026-12-28  
**Code Commit**: `8b4e7ee985c0cb4253339e28de6325a4b6c4e7c9` (Tier-L Codex read-only audit `02_codex_tierL_audit.md`: **`PASS — P0: 0 | P1: 0 | P2: 0`**; frozen `phase2_benchmark.py` unchanged)  
**Total Runs**: `15` new training shards (`M4`: 6, `M1`: 6, `M3`: 3; `0/15` Triton fallbacks) + **`80/80`** read-only replays of saved official 5-seed confirmation checkpoints (`M2`).

---

## Executive Takeaway (All 4 Turn-7 Attribution Threats Resolved)

| Experiment | Turn-7 Question | Result | Scientific Disposition |
|---|---|---|---|
| **`M4` (`C1B, η=0`)** | Does local supervision `η=1` cause the `A4−A3` jump, or does `C1B` calibration itself? | **16K `C1B η=0`**: `A4 92.72%` vs `A3 83.22%` (**`+9.51 pp [+5.55, +13.46]`**, DiD vs `η=1` = `-0.63 pp [-10.53, +9.26]`); **4K `B4`**: `+5.88 pp [+2.26, +9.49]` (DiD `-1.53 pp`). Turning `η=1` on explodes `A3` nuisance mass `3.9×–10.6×` (`0.248→0.965` @ 16K) while `A4` stays `0.07–0.08`. | **Calibration geometry drives the gain (even at `η=0`)** — directly predicts transfer to frozen pretrained LLMs in Regime 2 without synthetic local-probe loss. |
| **`M1` (`A2-DZ`)** | Does matching ReMapKV's deadzone gate $\beta_t^{DZ}$ close $\ge 75\%$ of the `A4−A2` gap? | **4K**: `A2 85.19% → A2-DZ 87.22%` (`+2.03 pp`, closes **`22.1%`**; `A4 − A2-DZ = +7.16 pp [+4.64, +9.69]`). **16K**: `A2 78.01% → A2-DZ 79.02%` (`+1.01 pp`, closes **`7.2%`**; `A4 − A2-DZ = +12.96 pp [-1.27, +27.18]`). | **Deadzone alone closes only `7.2%–22.1%` (`<< 75%`)**; majority of `A4−A2` gain arises from editable exact-no-op/radial state + dedicated query side-channel. |
| **`M2` (5-Seed Margins)** | Does `A4`'s advantage appear primarily in the lower tail of $m_{\text{other}}$ across all 80 confirmation checkpoints? | **16K `η=1` (`10,240` pairs/arm)**: `A4` $m_{\text{other}}$ `q05 = +1.24`, `q01 = -1.04`, `neg = 2.06%` vs `A3` (`q05 = -0.19`, `q01 = -2.85`, `neg = 5.52%`), `A2` (`-0.66 / -3.57 / 7.83%`), `A7` (`-0.58 / -5.61 / 6.53%`); control $m_{\text{ctrl}}$ `neg = 5.67%` vs `10.44% / 19.70% / 15.24%`; $m_{\text{stale}}$ `q05 = +10.32` vs `+7.59 / +6.02 / +4.06`; zeroing correction collapses $m_{\text{stale}} \to 0.00$ and $m_{\text{other}} \to -1.26$ (`A3` base drops to `-1.94`, showing residual stream degradation). | **100% confirms Turn-7 blind prediction** across all 4 confirmation panels (`80/80` checkpoints); `A4` protects both lower-tail distractor margins AND base reader cleanliness. |
| **`M3` (`CVA-clean`)** | Does true per-example pre-residual $F_Q(x_i+v_b)-F_Q(x_i)$ rescue `A3`? | **4K `η=1`**: `A3 CVA-clean = 48.42%` (`[71.97, 63.72, 9.57]`, `-41.62 pp` vs baseline `A3 = 90.04%`, though higher than broken averaged CVA `23.06%`). | **Closes auxiliary-alignment confound**: even true per-example clean-context $L_{VA}$ destabilizes residual `A3`. |

---

## Archived Ledgers (`remapkv/runs/phase2_gate2/turn7_mech_pack/`)
- `M4_c1b_eta0_lr0.15_16384_3seed.json` (`seeds 11–13`, exact 3/3 Turn-5 16K readers `95826c769355`, `036846fe298c`, `d9d195bdbabe`, `0` fallbacks)
- `M1_A2_DZ_4096_3seed.json` & `M1_A2_DZ_16384_3seed.json` (`seeds 11–13`, `0` fallbacks; note 4K `seed 13` uses canonical RTX 3080 Ti reader `d9d195bdbabe` while Turn-5 4K pilot `seed 13` used RTX 4060 reader `4a9ae354810f`; 16K matches 3/3 exact readers!)
- `M3_CVA_clean_4096_3seed.json` (`seeds 11–13`, `0` fallbacks)
- `M2_confirm_margins/{jtl110gpu,jtl110gpu2,jtl311linux}/margins_*.json` (`80/80` official confirmation checkpoints, `seeds 21–25`, 4K + 16K, `standard_revision` + `residual_contention`, `A2/A3/A4/A7`; per-example `.npz` kept locally alongside)
