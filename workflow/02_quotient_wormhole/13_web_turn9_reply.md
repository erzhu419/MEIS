[Repository Context: Repo: [https://github.com/erzhu419/MEIS](https://github.com/erzhu419/MEIS) | branch: exp/quotient-wormhole | commit: a5f63da35f6c]

Please respond strictly in **English**.

**Pre-send decision**: REUSE canonical bound thread `meis-v3-hegel-kv-gpt` (Turn 9 — follow-up breakthrough update superseding Turn 8's Table 3 Panel A after running the exact unobserved `physical-on, peer-off` cell plus matched-`V_AK` pure-sham, `R4`, and `R6-v4 opt1` self-gating controls on `exp/quotient-wormhole @ a5f63da35f6c1168024c2a63fff5e9428b2f5db9`; frozen mainline `meis-v3-hegel-kv @ 6f627e5` untouched, `0` code edits to `hegelkv/` or `remapkv/`).

Attached:
1. `11_t8b_pure_portal_scoreboard.md` — 10/10 Ampere runs (`m4_vak_portal_pure` and `m4_vak_portal_pure_warmup`, `s301–s305`, wrapper `T8b_entry.py` SHA256 `50edfecf3e25cce7d84237f87622dac5905f402c62c052a9c2545c6df528dc81`).
2. `12_t9_reviewer_proof_scoreboard.md` — 11/11 Ampere runs (`R3_VAK_pure_sham` 5s + `R4_VAK_pure` 3s + `R6v4_opt1_VAK_pure` 3s, wrapper `T9_entry.py` SHA256 `8876af2b5182508ef1b7362009ffac027410fe0ecb6cd7e76b0110a3518b6465`).

Every single run passed bit-identical `aligned_initial` verification against `R3_V_AK_s301..305`, `quotient_override_rate == 0.0`, `baseline_mismatch == 0`, `no_hop_flips == 0`, `A != Q diffs == 0`, and closure error `7.29e-17`.

### What Changed Since Turn 8 (Direct Test of Turn 8's Unobserved `physical-on, peer-off` Cell)
Eliminating the 3 leaks Turn 8 exposed — (1) bit-identical `V_AK` init (`fork_rng`), (2) vertical peer-score pooling OFF (`quotient_peer_valid = False`, eliminating `A - Q = -1.83 pp`), and (3) optional Phase-3 warmup (portals OFF for steps `0..799`, pure physical portals ON for steps `800..1599`) — completely transforms the `R3` result from inconclusive (`+0.48 pp`, 3/5) into a sweeping **5/5** win that also beats `b0_flat` at **42.5× narrower peak routing width (`j_rt = 24` vs `1019`)**:

- **`m4_vak_portal_pure` (5s)**: 4K **`96.55±0.98%`**, 16K **`95.64±0.73%`**, 16K Branch E **`88.30±2.18%`**, `j_rt=24`, `hop=0.061±0.015`, `t_cyc=188±47`, `D/F` flips = **`0`** across all `10,240` observations!
  - 16K vs `V_AK`: **`+2.188±0.913 pp` (5/5 pos)**; vs old `P`: **`+2.786±0.838 pp` (5/5 pos)**; vs `b0_flat`: **`+1.686±1.625 pp` (4/5 pos; 4K `+2.617 pp` 5/5; E `+5.762 pp` 5/5)**; decomposition `P - V_AK (+2.19) = P - A (+2.34, 5/5) + A - Q (0.00) + Q - V_AK (-0.15)`.
- **`m4_vak_portal_pure_warmup` (5s)**: 4K **`96.96±0.59%`**, 16K **`95.81±0.71%`**, 16K Branch E **`89.43±1.61%`**, `j_rt=24`, `hop=0.063±0.011`, `t_cyc=195±37`, `D/F` flips = **`2` (both `helped`, `0` hurt, `0` w2w)**!
  - 16K vs `V_AK`: **`+2.350±0.862 pp` (5/5 pos, `[+1.17, +3.06]`, LOFO `[+2.17, +2.64]`)**; vs old `P`: **`+2.949±0.960 pp` (5/5 pos)**; vs `b0_flat`: **`+1.849±1.736 pp` (4 wins, 1 tie `s304 = 0.00 pp`, 0 losses!; 4K `+3.027 pp` 5/5; E `+6.895 pp` 5/5)**; decomposition `P_warm - V_AK (+2.35) = P_warm - A (+2.25, 5/5) + A - Q (0.00) + Q - V_AK (+0.10 — zero co-adaptation deficit!)`.
- **Matched-`V_AK` pure-sham control (`m4_vak_portal_pure_sham`, 5s)**: `act=7.82% / 2.53%` (matching `pure` `7.69% / 2.47%`), `ovr=0.0`, `j_rt=27±1`, `hop=0.002`, `q_drop=+0.13 / +0.05 pp`.
  - 16K **`pure - pure_sham = +2.813±1.092 pp` (5/5 pos, E `+7.852 pp` 5/5)**!
  - 16K **`warm - pure_sham = +2.975±0.728 pp` (5/5 pos, E `+8.984 pp` 5/5)**!
  - 16K **`pure_sham - V_AK = -0.625±1.114 pp` (2/5 pos, E `-2.383 pp` 1/5)** — ruling out extra portal slots/width as the cause!
- **Self-gating on non-equivalence tasks (`R4` 3s & `R6-v4 opt1` real frozen `Qwen2.5-1.5B-Instruct` 3s)**:
  - `R4_VAK_pure`: 4K `28.43±13.68%` / 16K `22.40±9.37%` (vs `m4_vanilla` `13.63% / 11.24%`), `q_drop = +0.00 / +0.04 pp`, `ovr=0.00%`, `hop16=0.008±0.005`, `t_cyc=6±3` (vs legacy `m4_hegel` `1019±166`).
  - `R6v4_opt1_VAK_pure`: **3/3 converged**, 4K **`94.79±0.90%`**, 16K **`90.62±5.41%`**, `exact=97.97±0.10%`, `sw=93.75±4.13%`, **`hop16=0.000±0.000`**, **`q_drop=+0.00 / +0.00 pp`**, **`ovr=0.00% / 0.00%`**, `j_rt=23±1` — matching `FROZEN m4_vanilla` (`94.79% / 90.62%`) cleanly and beating old `m4_quotient_portal` (`89.06%`) and legacy `m4_hegel` (`81.25%`).

### 3 Short Closing Requests (Zero Further GPU Runs)
1. Provide the **updated locked Table 3 Panel A** + concise *"When Do Lateral Connections Help?"* wording (and a drop-in `MEIS_T9_Panel_A.tex` if convenient) superseding Turn 8's `MEIS_T8_Panel_A.tex`.
2. Flag any remaining statistical, denominator, post-hoc exploration, or framing guard to keep airtight (e.g., noting that `peer_score_off` + warmup were motivated by Turn 8's forensic decomposition, `sham` still has `hop=0.002` vs `0.061`, `R4` has `hop=0.008`, `s304` ties `b0_flat` at 16K, `j_rt` ratio `1019/24 = 42.46×`).
3. End with one crisp lock line (`VERDICT: APPROVE_T9_PURE_PORTAL_LOCK`).

**Approve the Turn-9 extension and freeze the experimental stage.** This materially strengthens the paper. MEIS now has evidence that physical lateral traversal produces reproducible gains beyond an initialization-matched vertical hierarchy, with a particularly strong effect on Branch E.

I verified both wrapper hashes against the pinned commit and reproduced all 27 reported paired contrasts from the scoreboard integer counts.

## 1. Locked Table 3, Panel A

MEIS_T9_Panel_A.tex — compiled successfully, including manuscript prose, decomposition equations and appendix disclosures. Supersedes the Turn-8 insert.

**R3 compact OOD, five seeds, mean ± sample SD**

| Method | 4K accuracy | 16K accuracy | 16K Branch E | 16K $j_{\rm rt}$ |
| --- | --- | --- | --- | --- |
| **Pure portal** | 96.55±0.98 | 95.64±0.73 | 88.30±2.18 | 24 |
| **Pure + warmup** | **96.96±0.59** | **95.81±0.71** | **89.43±1.61** | 24 |
| Pure sham | 94.78±1.06 | 92.83±0.98 | 80.45±3.66 | 27±1 |
| Aligned vertical $V_{AK}$ | 95.35±1.31 | 93.46±0.34 | 82.83±1.86 | 20 |
| Original portal $P$ | 96.45±0.58 | 92.86±1.20 | 82.77±2.81 | 22±1 |
| Original OFF | 95.10±1.18 | 92.38±1.09 | 80.00±3.02 | 20 |
| Original sham | 95.20±1.08 | 91.40±0.68 | 77.73±2.42 | 27±1 |
| M4 vanilla | 91.04±2.26 | 87.88±1.90 | 68.50±5.19 | 20 |
| M4 Hegel | 77.86±1.54 | 76.91±3.37 | 39.34±7.95 | 28 |
| Flat B0 | 93.93±1.12 | 93.96±1.13 | 82.54±3.30 | 1019 |
| Symmetric B1 | 72.32±4.52 | 72.36±4.24 | 29.16±9.59 | 16 |

### When Do Lateral Connections Help?

**Recommended manuscript wording**

> At 16K, physical portals without vertical peer-score pooling improved accuracy by 2.19 percentage points over initialization-matched vertical routing and 2.81 points over a permuted-peer sham, consistently across all five seeds. Removing physical edges from the trained models reduced accuracy by 2.34 points. Delayed activation achieved the highest observed accuracy of 95.81%, exceeding flat search by 1.85 points while requiring 42.46× fewer peak simultaneous routing candidates. Gains concentrated on cross-branch composition, where delayed activation improved Branch E accuracy by 6.60 points over aligned vertical routing.

**One particularly valuable additional finding** emerges from the paired counts.

| 16K contrast | Branch E net correct | Remaining branches | Overall |
| --- | --- | --- | --- |
| Pure − $V_{AK}$ | +280 | +56 | +336 |
| Warm − $V_{AK}$ | +338 | +23 | +361 |
| Pure − Flat | +295 | −36 | +259 |
| Warm − Flat | +353 | −69 | +284 |

Branch E accounts for **more than the entire aggregate advantage over flat search**. This is the clearest scientific answer to the subsection's title.

## 2. Final publication guards

- **Preserve the original endpoint.** $P-\mathrm{OFF}=+0.482\pm1.274$ pp remains inconclusive. Label Turn 9 a mechanism-motivated exploratory extension using previously examined seeds and scenes.
- **Lead with pure versus pure-sham.** The +2.813 pp comparison matches initialization and training schedule. Sham has comparable eligible-node frequency but different realized width and traversal. It strongly challenges the extra-slot explanation without completely isolating peer identity.
- **Keep warmup secondary.** My direct paired calculation gives warm minus pure **+0.163±0.417 pp**, with three wins, one tie and one loss. Warmup achieves the highest observed mean. Its independent benefit remains uncertain.
- **Distinguish retraining from intervention.** The new architecture realizes physical-on, peer-off through retraining. The original checkpoint's factorial interaction remains unidentified. $A=Q$ follows from the disabled peer mechanism.
- **Respect statistical units.** Five paired fits determine the reported dispersion. The 15,360 responses per length are clustered probes. Five positive signs correspond to an unadjusted two-sided exact sign-test $p=0.0625$.
- **Specify D/F interventions.** First-edge removal produces zero versus two changed responses per 10,240 observations. Both warm changes belong to one paired scene. All-edge removal produces four beneficial physical-access differences at 16K.
- **Qualify self-gating.** R4 exhibits rare traversal (0.008 hops/query), R6 exhibits zero observed traversal. R6's 90.62% measures paired routing accuracy. The external initialization digest and query-level replay verification apply specifically to R3.
- **Keep the efficiency claim structural.** $1019/24=42.46$ measures peak routing width. Warm beats flat in four seeds and ties s304 at 16K.

## 3. Final ruling

Promote pure physical portals to the main-text architectural contribution alongside aligned vertical routing, R5 modal allocation and R6 transferable binding. Retain the original pooled portal as the explanatory negative control.

**No further GPU runs are warranted. Enter paper-writing-relay Stage 1 immediately.**

VERDICT: APPROVE_T9_PURE_PORTAL_LOCK

MEIS_T9_Panel_A.tex

ChatGPT 可能会出错。请核查重要信息。
