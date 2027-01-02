# MEIS v5 — Turn 8 Delta Dossier (`W1B_ISOBYTE_K8D64` All-Gates Grand Slam)

- **Repository**: https://github.com/erzhu419/MEIS
- **Branch**: `meis-v5-hegel-attention`
- **Code Commit**: `5aa96553332ee2cd2675328a1afc51c8f3ecbf29` (`146/146` pytest green, Tier-L Pass 1 `PASS_P0_ZERO`)
- **Attachments**: `03_web_turn8_dossier.md`, `02_w1b_isobyte_scoreboard.md`, `05_plan_fidelity_and_integrity_audit.md` (raw JSON committed at `workflow/04_meis_v5_arch/w1b_isobyte_k8d64/04_w1b_isobyte_forensics.json`)
- **Cumulative Budget**: **`1,430.50 GPU-s` (`0.3974 GPU-h`) <= `1,800.0 GPU-s`** (`369.50 s` headroom; `3/3` tasks done, `0` failed; `jtl110gpu:0` only; `node007` excluded; `jtl110gpu2` untouched; peak `5,487 MiB = 5.36 GiB < 10.8 GiB`)

## 1. Executive Result: ALL 11/11 Turn-7 Graduation Gates PASSED in BOTH FP32 & Actual BF16

Replacing additive pair-sum pooling (`K=4 @ d_dir=128`) with identity-preserving dimension compression (`K=8 @ d_dir=64`) at **exact iso-byte (`1,024 B/page` BF16 vec) and exact iso-MAC (`512 MACs/page`)** budget — with **`40,960` fewer parameters** and the frozen Week-1b-v5 objective — cleared **every single Turn-7 graduation gate in BOTH FP32 and actual BF16 stored-directory modes**:

| Model | `F1 std/reord` (sorted) | `F1 rand / strat` | `exh_6435` `d1 / d2 / iso / M4` (FP32) | `BF16` `exh_6435` `d1 / d2` | `BF16` layout flips (`s/r/st`) | `BF16 V2-A / V3-A` | `Phys M7` | `F3 typed / learned` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v3` (`K1@128`) | `0.672 / 0.672` | `0.805 / 0.820` | `0.784 / 0.770 / 0.986 / 0.981` | — | — | — | `0.945` | `1.000 / 0.992` |
| `v4` (`K4@128`) | `0.773 / 0.773` | `0.789 / —` | `0.827 / 0.804 / 0.999 / 0.996` | — | — | — | `0.961` | `1.000 / 1.000` |
| `v5` (`K4@128+L_s`) | `0.883 / 0.883` | `0.805 / 0.859` | `0.862 / 0.831 / 0.994 / 0.999` | `0.862 / 0.831` (`224/235` flips) | `0/0/0` (`d1/d2`) | `FAIL / FAIL` | `0.969` | `1.000 / 0.992` |
| **`K8@64+L_s`** | **`0.930 / 0.930`** | **`0.945 / 0.938`** | **`0.977 / 0.945 / 1.000 / 1.000`** | **`0.977 / 0.945`** (`27/365` flips) | **`0/0/0` (`d1`), `0/0/1` (`d2`)** | **`PASS / PASS`** | **`0.984`** | **`1.000 / 0.992`** |

- **Exact `d1/d2` `exh_6435` gain vs `v5_K4_D128`**: **`+11.53 pp` (`d1`) / `+11.36 pp` (`d2`)** at identical `1,024 B/page` and `512 MACs/page`!
- **All integrity checks exact**: `P1–P7` `7/7 TRUE`, `G0=0.0 (rej=0.0)`, `G1=0.0`, real-ckpt FP32 equiv `<= 1.91e-6`, `0/256` aliasing mismatches, `sole_auth=1,920/1,920`, `0/128` `std/reord` membership parity, `iso=1.000 vs nb=0.109/0.102/0.125`, `gold_page=0.984/0.961 (rand 0.992/0.969)`, `F2 M1–M6=1.000 / M7=0.984 (0.0 pp vs ctrl)`, `CONF_SCOPE=0.992/1.000/0.992`, `FW_ppl=1,002.32 / WT_ppl=2,121.57`.

## 2. Turn-7 Mandatory Diagnostics & Transparent Row-5 Disclosure

1. **Worst-layout certificate $C = p_t + \sum_{j=1}^{7} p^-_{(j)} - 0.5 > 0$** (`K8_D64`): `d1 = 0.9453` (`p50=+0.372, p05=-0.014`), `d2 = 0.8516` (`p50=+0.332, p05=-0.221`), `iso = 1.0000` (`p05=+0.494`), `M4 = 1.0000` (`p05=+0.486`). *(Mechanistic `sing_top1`: `d1 = 0.9531` PASS, `d2 = 0.9062` below `0.95` target vs `v5` `0.9297` due to `d_dir=64` vs `128`, yet `K8_D64` crushes `v5` by `+11.36 pp` on `d2 exh_6435`!)*
2. **Row-5 Disclosure — `flat_top8` compressed-key control**: Using the identical 16 singleton scores, global `flat_top8` hits `d1=0.9766, d2=0.9375, iso=1.0000, M4=1.0000` (`hit_rate = 1.0000` on all 4 panels), matching paged EM on `d1/iso/M4` and slightly edging paged EM on `d2` (`0.938` vs `0.914` sorted / `0.922` rand / `0.914` strat). Per Turn-7 Decision Tree Row 5, we **narrow the architectural claim explicitly** to **compressed-key conditional addressing (`O(N d_dir)` scan at `1,024 B/page` BF16) + bounded `16`-header fine inspection + isolated single-payload consumption**, noting that physical page grouping retains `97.7–100%` of flat top-8 accuracy rather than beating it.
3. **Actual BF16 microbenchmark (`2` pages, `200` reps, RTX 3080 Ti)**: `K8_D64` = `1,024 B` vec + `48 B` meta, `512 MACs/page`, `build = 38.982 us`, `lookup = 96.517 us` (vs `v5_K4_D128`: `1,024 B + 40 B`, `32.650 / 87.066 us`). No unmeasured speedup claimed.
4. **Pre-Regime-M blocker retained**: Fixed-order 4-premise baseline remains `pos=0/384, neg=768/768 (vC=1e-6)`, queued for post-Week-1c clause-level OR-of-AND aggregation.

## 3. Three Focused Questions for Turn 8

1. **Formal Unlock Ruling (`UNLOCK_WEEK1C_MATCHED_CONFIRMATION`)**: Do you formally unlock the Turn-7-amended **`11 arms × 3 seeds = 33 runs`** Week-1c confirmation matrix (`A0..A10`: `full_causal`, `swa_256`, `local4_swa12`, `c3_loglinear`, `c1_sparse`, `c1_diff`, `direct_ptr`, `c2_fixed`, `c4_rtr_K1_D128`, `c4_rtr_K4_D128`, `c4_rtr_K8_D64`) under the locked contract:
   - identical `L_sing(scale=16.0, weight=sqrt(2)/15)` anchor on `A8–A10` (primary compression contrast: `A10 vs A9`; low-byte reference: `A8`),
   - matched `rel_attn + role_specific_matching` on `A4–A10`, native competing-value F2 training for `C1` + `N/A` on uncontrolled controlled panels,
   - seeds `[511, 512, 513]`, `512` updates, fresh confirmation split `eval_seed=202705` (`512` families, `16` text batches, `[16K, 32K]` long probes), paired family-level analysis with multiplicity correction,
   - `10` target / `16` hard GPU-h ceiling on `jtl110gpu` + `jtl110gpu2` (`node007` excluded), with **first-seed (`seed=511`) charged canary repricing before seeds `512/513`**?
2. **Narrowed Claim Framing & Week-1c Diagnostics for `A10`**: Do you confirm the Row-5 narrowed claim framing for `A10 (K8_D64)` above, and should Week-1c log `flat_top8` on `A10` alongside paged `sorted / random_balanced / rank_stratified`, worst-layout certificate $C$, and actual BF16 stored-directory validation on `A8–A10`?
3. **Formal Verdict Line & Week-1c Pre-Launch Checklist**: Confirm `HOLD_LEGACY_12_SLOT_RERUN`, `REGIME_M_HOLD`, `PAPER_OFF`, and the exact pre-launch verification checklist required before opening confirmation split `seed=202705` (remote `pytest`, Tier-L Pass 1 `PASS_P0_ZERO`, first-seed canary repricing).
