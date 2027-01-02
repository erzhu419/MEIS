# MEIS v5 — Turn 7 Delta Dossier (`Week-1b-v5` Final Objective-Repair Pilot)

- **Repository**: https://github.com/erzhu419/MEIS
- **Branch**: `meis-v5-hegel-attention`
- **Code Commit**: `72c747d2bc59ff2bb3b10e3f504db1383bd471fe` (`133/133` pytest, Tier-L Pass 1 `PASS_P0_ZERO`)
- **Attachments**: `03_web_turn7_dossier.md`, `02_w1b_v5_scoreboard.md`, `05_plan_fidelity_and_integrity_audit.md` (raw JSON committed at `workflow/04_meis_v5_arch/w1b_v5/04_w1b_v5_forensics.json`)
- **Cumulative Budget**: **`1,477.62 GPU-s` (`0.4104 GPU-h`) <= `1,800.0 GPU-s`** (`322.38 s` under cap; `jtl110gpu:0` only; `node007` excluded; `jtl110gpu2` untouched)

## 1. Executive Result: Turn-6 Decision Tree Row 2 Confirmed With Precision

Your singleton CE anchor (`scale=16.0, weight=sqrt(2)/15` inside `stages["bucket"]`) **did EXACTLY what your math predicted**:
- `u=96` `dir_grad_norm` jumped `4.6×` (`0.00947 -> 0.04368`), matching v3 `K=1` (`0.0412`).
- **`F1 std / reord` (sorted)** jumped **`+11.0 pp` vs v4 and `+21.1 pp` vs v3**: **`0.672 (v3) -> 0.773 (v4) -> 0.883 (v5)`** (`bkt = 0.875 [112/128] / 0.891 [114/128]`, `rank_stratified = 0.859`, `random_balanced = 0.805`).
- **`FW_ppl = 964.55`** (`-22.0` vs v4), **`WT_ppl = 2,068.15`** (`-28.4` vs v4); **`F1 iso = 1.000` vs `nb = 0.117 / 0.117 / 0.070`** across all 3 exact-matched layouts; **`F2 M1–M6 = 1.000, M7 = 0.977`**, **`physical M7 = 0.969` (`within_page = 1.000 [62/62]`)**; **`F3 typed = 1.000 (0/2,688)`, `F3 learned = 0.992 (1/2,688)`**; `G0/G1 = 0.0`, FP32 equiv `<= 1.43e-6`, `0/256` aliasing mismatches, `sole_auth = 1,920/1,920`.
- **Singleton recovery**:
  - `f1_std_d1`: **`sing_top1 = 0.9766`** (**`>= 95%` target MET!**, `id_margin p05 = +0.029`, `K8_lme t16 = 0.9906`!).
  - `f1_std_d2`: **`sing_top1 = 0.9297`** (`+7.03 pp` vs v4 `0.8594`, `K8_lme t16 = 0.9699`!).
- **AND YET `K=4` `exh_6435` STILL missed `>= 90%`**: `d1 = 0.8618` (`t16=0.8616`, `8p=0.8635`), `d2 = 0.8312` (`t16=0.8308`, `8p=0.8279`) — **still ~1.5–2.0 pp below v3's zero-retrain `K=4` rescore (`0.8769 / 0.8516` at `tau=16`)**.

## 2. The Smoking Gun: `K=4` Doubles Distractor Dispersion `sd(z_-)` Alongside `avg_gap`

| Panel | Model | `sing` | `avg_gap` $z_t-\bar z_-$ | **`sd(z_-)`** | **`SNR = gap/sd`** | `t16` `p05 (pool/fam)` | `fail\|sing` | `t16 K4 exh` | **`t16 K8_lme`** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `f1_std_d1` | `v3` (`K=1`) | `0.9531` | `0.2160` | **`0.0661`** | **`3.27`** | `-0.455 / +0.455` | `0.2113` | `0.8769` | `0.9587` |
| `f1_std_d1` | `v4` (`K=4`) | `0.9375` | `0.3184` | **`0.1213`** | **`2.62`** | `-1.185 / +0.711` | `0.1617` | `0.8275` | `0.9577` |
| `f1_std_d1` | **`v5`** (`K=4+L_s`) | **`0.9766`** | **`0.4148`** | **`0.1389`** | **`2.99`** | `-1.177 / +1.210` | **`0.1343`** | **`0.8616`** | **`0.9906`** |
| `f1_std_d2` | `v3` (`K=1`) | `0.9609` | `0.2450` | **`0.0796`** | **`3.08`** | `-0.678 / +0.493` | `0.2268` | `0.8516` | `0.9627` |
| `f1_std_d2` | `v4` (`K=4`) | `0.8594` | `0.3341` | **`0.1341`** | **`2.49`** | `-1.512 / +0.707` | `0.1692` | `0.8042` | `0.9286` |
| `f1_std_d2` | **`v5`** (`K=4+L_s`) | **`0.9297`** | **`0.4272`** | **`0.1592`** | **`2.68`** | `-1.592 / +1.046` | **`0.1560`** | **`0.8308`** | **`0.9699`** |
| `f1_isolated` | `v5` | `1.0000` | `0.7930` | `0.1666` | **`4.76`** | `+1.747 / +4.174` | `0.0064` | `0.9936` | `1.0000` |
| `f2_M4` | `v5` | `1.0000` | `0.7659` | `0.1324` | **`5.78`** | `+2.611 / +4.471` | `0.0010` | `0.9990` | `1.0000` |

**Two decisive empirical conclusions (zero `w1b_v6` objective tuning!)**:
1. **Why `K=4` hits a ceiling around `~83–88%` on dynamic 112-key routing**: Both `K=4` models (`v4`, `v5`) doubled `avg_gap` **AND simultaneously doubled `sd(z_-)`** (`0.066->0.139`, `0.080->0.159`), keeping `SNR = gap / sd` flat/lower (`2.68–2.99` vs `3.08–3.27` in `v3`), leaving pooled-partition `p05 = -1.18 / -1.59` and `13.4%–15.6%` residual pair-sum collision errors even when singleton top-1 is correct! Extra 8-seed priority variance is `< 1.8 pp`, proving this is NOT a priority-seed artifact.
2. **Exact `2×` compression alternative with ZERO pair-sum collisions**: At the **exact same `1,024 B/page` BF16 storage and `512 MACs/page` scoring bandwidth** as `K=4 @ d=128`, storing **8 individual compressed address vectors at `d_dir = 64` (`K=8 @ d_dir=64`)** completely eliminates companion-pairing interference (`pair_size = 1`, zero `z_t + c - a - b` collisions)! Note `K=8 @ d=128` (`v5` rescored) already achieves **`0.9906` (`d1`) / `0.9699` (`d2`) / `1.0000` (`iso`) / `1.0000` (`M4`)** under `LME`.

## 3. Three Focused Questions for Turn 7

1. **Compression-frontier interpretation**: Do you agree that `SNR = gap/sd` (`3.0 / 2.7` on dynamic `f1_std` vs `4.8 / 5.8` on `iso / M4`) + `K8_lme = 99.1% / 97.0%` cleanly closes objective tuning on additive pair-sum (`K=4 @ d=128`) and reframes the real question as **additive pooling vs dimension compression at equal bytes (`1,024 B/page`)**?
2. **Next-step ruling (choose one clean path — ZERO `w1b_v6` objective tuning!)**:
   - **(a) Iso-Byte Architecture Check (`<= 0.5 GPU-h` `c4_rtr`-only)**: Test **`K=8 @ d_dir=64`** (`1,024 B/page`, `512 MACs/page` — exact iso-byte / iso-FLOP alternative to `K=4 @ d=128`, zero pair-sum collisions, identical `L_exh + L_sing` objective, faster than `K=4` because `8` singletons need no pair gather!) before unlocking Week-1c;
   - **(b) Unlock Week-1c 10-arm × 3-seed confirmation NOW** with anchored `A8 (c4_rtr_K1)` and `A9 (c4_rtr_K4)` (recording the empirically mapped compression-accuracy frontier `K=1 -> K=4 -> K=8_lme`);
   - **(c) Alternative compression structure** (e.g., 2-level hierarchy or `K=8 @ d=128` full-address directory).
3. **Formal verdict line** covering Week-1c status, `HOLD_LEGACY_12_SLOT_RERUN`, `REGIME_M_HOLD`, `PAPER_OFF`, and (if choosing **(a)**) exact contract, repricing formula, and graduation gates (including whether Week-1c compares `K=1 @ d=128` vs `K=4 @ d=128` vs `K=8 @ d=64`, or replaces `A9` cleanly).
