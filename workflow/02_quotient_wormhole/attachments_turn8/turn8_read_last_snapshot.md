[Repository Context: Repo: [https://github.com/erzhu419/MEIS](https://github.com/erzhu419/MEIS) | branch: exp/quotient-wormhole | commit: 062b1dc4ff53]

Please respond strictly in **English**.

**Pre-send decision**: REUSE canonical bound thread `meis-v3-hegel-kv-gpt` (Turn 8 — final closure sign-off for the Turn-7 14-job closing batch on `exp/quotient-wormhole @ 062b1dc4ff53449449ec293e5fce18f616eab31f`; frozen mainline `meis-v3-hegel-kv @ 6f627e5` untouched, `0` code edits to `hegelkv/` or `remapkv/`).

Attached: `07_turn7_closure_scoreboard.md` (full reproducible balanced 5-seed `R3 compact OOD` closure scoreboard generated directly from saved JSON/JSONL artifacts; wrapper `T7_entry.py` SHA256 `29018886eee71c54782ce8fe602e0c9f54114f3a5d8498708243a533b6ae2a86`).

All **14 / 14** Turn-7 Ampere jobs finished cleanly (`0` failed, `0` cancelled on `jtl110gpu` + `jtl110gpu2`). Every invariant passed: exact `s303` prefix reproduction (`52/22/4/0/+18`, `baseline_mismatch=0`), all 5 replays match original pilot `normal`, `q_off`, and `0–32` prefix counts with `baseline_mismatch=0`, `no_hop_flips=0`, and `6,144` rows in `queries.jsonl`, all 5 `V_AK` fits modified **solely** `['address.weight', 'topology.key.weight']` with zero CPU RNG consumption, and every accounting identity closed to `0.00e+00`.

### Summary of the 3 Crisp Empirical Findings

1. **`m4_vanilla_aligned_AK` (`V_AK`) is a major pure-vertical finding**:
   Applying ONLY the two aligned-init tensor ops (`address.weight <- context.weight`, `topology.key.weight <- I`) to pure vertical `m4_vanilla` (`j_rt=20`, zero lateral hops) lifts `R3 compact OOD` from `91.04±2.26% / 87.88±1.90%` (16K Branch E `68.50±5.19%`) to **`95.35±1.31%` (4K, `+4.31±2.14 pp`) / `93.46±0.34%` (16K, `+5.58±1.65 pp`, SD cut 5.6×) / `82.83±1.86%` (16K Branch E, `+14.34±4.30 pp`)** — matching `b0_flat` (`93.96±1.13%`) at **51× narrower width (`20` vs `1019`)**! Meanwhile `OFF - V_AK = -0.25±2.42 pp` (4K) / `-1.08±1.37 pp` (16K) / `-2.83±4.24 pp` (16K Branch E) confirms the residual `QuotientDirectory` constructor/RNG shift slightly hurts rather than helps.

2. **Pre-registered principal endpoint (`P - OFF`) vs full-128 physical dependence & co-adaptation**:
   - **Locked principal endpoint (`16K` 128-pair `P - OFF`, `n=5`)**: **`+0.482 ± 1.274 pp`** (`3/5` positive seeds, counts `[59, 33, -14, -37, 33]/3072`, range `[-1.20, +1.92] pp`, LOFO `[+0.12, +0.90] pp`) — modest/inconclusive overall at 16K (`P - V_AK = -0.60 pp` at 16K, `+1.10 pp` at 4K, `-0.06 pp` on 16K Branch E).
   - **Secondary retrained contrasts (`n=5`)**: 4K `P - OFF = +1.354±0.831 pp` (`5/5` pos); 16K Branch E `P - OFF = +2.773±1.647 pp` (`5/5` pos); 16K `P - sham = +1.458±1.783 pp` (`4/5` pos, Branch E `+5.039±3.242 pp`, `5/5` pos); 16K `sham - OFF = -0.977±1.436 pp` (`1/5` pos).
   - **Full 128-pair physical dependence replicates cleanly across prefix (`0–32`) and tail (`32–128`)**: 4K `before - after = +1.57±0.39 pp` (`5/5`, prefix `+1.20` / tail `+1.69`), `before - all_off = +1.62±0.36 pp` (`5/5`); 16K **`before - after = +3.24±0.97 pp`** (`5/5`, prefix `+3.36` / tail `+3.20`) and **`before - all_off = +3.53±1.00 pp`** (`5/5`, prefix `+3.62` / tail `+3.50`); pooled 16K Branch E `before - all_off = +489/5120 (+9.55 pp, 491 helped / 2 hurt / 4 w2w)`.
   - **Exact 5-seed co-adaptation identity (`0.00e+00` err)**: 4K `+1.35 pp (P - OFF) = +1.93 pp (P - q_off, 5/5 pos) + (-0.58 pp) (q_off - OFF)`; 16K **`+0.48 pp (P - OFF) = +1.70 pp (P - q_off, 5/5 pos) + (-1.22 pp) (q_off - OFF, 5/5 neg)`**.

3. **Forensic `D/F` audit + mechanistic separation of physical portals vs vertical peer-score bleed**:
   - Across all `10,240` `D/F` observations (5 seeds × 2 lengths), only **`6`** total physical-edge flips (`before != after`) occur — ALL in `s303 16K Branch F`: `4` `w2w` in prefix scene 28 (`first_edge=2236`) + `2` `helped` in tail scene 77 (`first_edge=2140`), with **`0` hurt, `0` in Branch D, `0` at 4K**.
   - Comparing 16K full-128 `before - all_off` (physical portals OFF, vertical peer scoring ON) vs `normal - q_off` (both OFF) exposes a crisp mechanistic split: **physical portals are surgically clean** (`BE +540/+5.27 pp`, `DF +2/+0.04 pp`, `0` hurt on `DF`), whereas **vertical peer score pooling (`max(b_u, b_v - eps)`) introduces `-60/5120 (-1.17 pp)` bleed on 16K `D/F` (`0` helped / `60` hurt)** and drags `all_off` (`89.33%`) `-1.83 pp` below `q_off` (`91.16%`) when physical portals are disabled!

### 3 Short Closing Questions (Zero Further GPU Runs)
1. Confirm the **final upgraded Table 3 Panel A** rows (`V_AK`, `P`, `OFF`, `sham`, `m4_vanilla`, `m4_hegel`, `b0_flat`, `b1_symtree`) and exact framing of *"When Do Lateral Connections Help?"* under our pre-registered rule (highlighting (i) `V_AK` aligned-init recovery matching flat search at 51× narrower width, (ii) replicated full-128 physical portal dependence reversing legacy `m4_hegel`, (iii) co-adaptation trade-off + vertical peer-score `D/F` bleed vs surgical physical hops — with zero overclaim of overall 16K superiority of `P` over `V_AK`).
2. Flag any subtle wording, denominator, or statistical trap to avoid while drafting this subsection & appendix.
3. End with one crisp lock line (`VERDICT: APPROVE_T7_EXTENSION_LOCK`) so we immediately enter `paper-writing-relay` Stage 1.

# Turn 8 — Final extension sign-off

**Approved. Freeze the experimental extension at 062b1dc. Enter paper-writing-relay Stage 1 immediately. Zero further GPU runs.**

The closing batch has answered the outstanding scientific questions. The most valuable discovery is now the separation between **vertical initialization quality, learned dependence on lateral traversal, and incremental benefit after retraining**.

I verified the [pinned closure scoreboard](https://github.com/erzhu419/MEIS/blob/062b1dc4ff53449449ec293e5fce18f616eab31f/workflow/02_quotient_wormhole/07_turn7_closure_scoreboard.md), aggregation logic, wrapper digest and arithmetic. The underlying remote JSONL files were unavailable for independent reaggregation.

I prepared a compiled, manuscript-ready LaTeX insert containing the upgraded panel, subsection and appendix disclosures.

---

## 1. Locked Table 3, Panel A

**Compact R3 — Out-of-distribution evaluation, five fits**

| Method | 4K accuracy | 16K accuracy | 16K Branch E | 16K $j_{\rm rt}$ |
| --- | --- | --- | --- | --- |
| **Aligned vertical $V_{AK}$** | 95.35±1.31 | **93.46±0.34** | **82.83±1.86** | 20 |
| **Portal $P$** | **96.45±0.58** | 92.86±1.20 | 82.77±2.81 | 22±1 |
| Trained OFF | 95.10±1.18 | 92.38±1.09 | 80.00±3.02 | 20 |
| Sham | 95.20±1.08 | 91.40±0.68 | 77.73±2.42 | 27±1 |
| M4 vanilla | 91.04±2.26 | 87.88±1.90 | 68.50±5.19 | 20 |
| M4 Hegel | 77.86±1.54 | 76.91±3.37 | 39.34±7.95 | 28 |
| Flat B0 | 93.93±1.12 | **93.96±1.13** | 82.54±3.30 | 1019 |
| Symmetric B1 | 72.32±4.52 | 72.36±4.24 | 29.16±9.59 | 16 |

*Accuracy in percent, mean ± sample SD. Each fit evaluates 128 scene pairs, comprising 3,072 query responses per length.*

### Locked subsection — *When Do Lateral Connections Help?*

Organize the narrative around three findings, in this order.

**Finding A — Initialization recovers near-flat retrieval quality.**

Joint address and directory-key alignment improves vertical M4 by **5.58 pp overall and 14.34 pp on Branch E at 16K**. The resulting vertical hierarchy comes within 0.50 pp of flat search at **50.95× smaller peak routing width**.

This is the strongest new architectural headline. Promote $V_{AK}$ to the preferred R3 vertical reference.

**Finding B — Physical portals acquire genuine functional utility.**

| Intervention | 4K | 16K |
| --- | --- | --- |
| Legacy M4 first-edge removal, 32 pairs | −1.22 | −0.44 |
| Portal first-edge removal, same 32 pairs | +1.20 | +3.36 |
| Portal first-edge removal, full 128 | +1.57 | +3.24 |
| Portal all-physical-edge removal, full 128 | +1.62 | **+3.53** |

Positive values indicate accuracy lost upon removal, in percentage points.

The most compelling statistic is **489 of 542 net correct responses gained through physical access at 16K come from Branch E** — 90.2% of the net benefit.

**Finding C — Functional dependence exceeds incremental architectural benefit.**

The principal endpoint remains inconclusive at **+0.482±1.274 pp**, with three positive fits out of five.

The branch-level decomposition explains why:

| 16K retrained $P-OFF$ | Net correct responses | Difference |
| --- | --- | --- |
| Branch E | +142/5,120 | **+2.773 pp** |
| Remaining B/D/F | −68/10,240 | −0.664 pp |
| Overall | +74/15,360 | +0.482 pp |

This is the central scientific interpretation. Lateral traversal is particularly useful for compositional chains, while its training and routing consequences elsewhere offset part of that advantage.

---

## 2. One important correction — Vertical peer-score attribution

The submitted summary attributes −60/5,120 D/F responses to vertical peer scoring. That figure actually measures the **combined mechanism** against both enhancements disabled.

Define:

- $P$ — trained portal, both mechanisms enabled.
- $A$ — physical edges disabled, vertical peer scoring retained.
- $Q$ — both mechanisms disabled.
- $OFF$ — independently trained disabled architecture.

The complete 16K decomposition is

$$
\boxed{
\underbrace{+3.53}_{P-A}
\underbrace{-1.83}_{A-Q}
\underbrace{-1.22}_{Q-OFF}
=
\underbrace{+0.48}_{P-OFF}
}
$$

All terms are percentage points.

The corrected branch-level attribution is:

| 16K cohort | Physical access $P-A$ | Peer scoring $A-Q$ | Combined $P-Q$ |
| --- | --- | --- | --- |
| B/E | +5.27 pp | −2.14 pp | +3.13 pp |
| D/F | +0.04 pp | **−1.21 pp** | −1.17 pp |
| Overall | +3.53 pp | −1.83 pp | +1.70 pp |

Thus, the isolated D/F peer-score deficit is **−62/5,120**.

This strengthens the architectural diagnosis. At 16K, vertical peer-score interference extends beyond control branches into B/E as well.

One qualification is essential. The peer-only effect is measured **conditional on physical edges being disabled**. The physical-on, peer-off condition remains unobserved, so the interaction cannot be identified.

No additional experiment is necessary for the present paper.

---

## 3. Final statistical and wording guards

| Potential trap | Locked manuscript treatment |
| --- | --- |
| “Matches flat accuracy” | Within 0.50 pp of flat accuracy. Formal equivalence remains untested. |
| “51× more efficient” | 50.95× smaller peak routing width. |
| “Portal wins at 16K” | Principal contrast is inconclusive. Secondary Branch E improvement is positive across all five fits. |
| “Preregistered independent confirmation” | Principal endpoint locked after the pilot, before the closing batch. Three paired fits were previously inspected. |
| “Five independent positive replications” | Five positive seed-level effects. Two-sided exact sign-test $p=.0625$ for an individual all-positive contrast. |
| “10,240 independent controls” | 10,240 repeated query observations across two lengths, clustered within scenes and fits. |
| “Zero collateral damage” | No observed D/F correctness losses from physical first-edge access. Six prediction changes occurred in two scenes. |
| “Constructor RNG caused −1.08 pp” | Residual implementation and initialization difference. Its individual causes remain unresolved. |
| “Exact quotient geometry” | Weighted quotient-inspired portal routing, with exact identification as a limiting construction. |
| “Matched sham” | Corrupted-peer control with different realized width and traversal. |

One additional disclosure deserves placement in the appendix. The two newly completed 16K OFF comparisons contribute **−4/6,144 = −0.065 pp** jointly. This reinforces the decision to retain the inconclusive principal result.

---

## 4. Final manuscript hierarchy

| Priority | Contribution |
| --- | --- |
| **Tier S** | Update-state necessity, deterministic sufficiency and cross-scale frozen-reader address reuse |
| **Tier A+** | Aligned vertical hierarchy approaching flat retrieval quality at 51× smaller routing width |
| **Tier A+** | Positive physical portal dependence concentrated on compositional reasoning |
| **Tier A** | Co-adaptation accounting and separation of physical access from vertical peer-score interference |
| **Tier A** | Indexed two-mode allocation, geometry crossover and selective stopping |
| **Boundary** | Inconclusive overall portal superiority and unsuccessful open-domain intervention transfer |

Keep the existing paper title and four-table, two-figure structure.

The extension has earned its inclusion. The remaining unknowns belong to the subsequent exact quotient and typed affine-fiber research program. The current manuscript has a complete empirical argument.

**VERDICT: APPROVE_T7_EXTENSION_LOCK**

MEIS_T8_Panel_A.tex

ChatGPT 可能会出错。请核查重要信息。
