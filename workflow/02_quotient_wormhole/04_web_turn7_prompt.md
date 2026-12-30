Please respond strictly in **English**.

**Pre-send decision**: REUSE canonical bound thread `meis-v3-hegel-kv-gpt` (Turn 7) — direct architectural continuation and post-Turn-6 breakthrough test on `exp/quotient-wormhole` (`https://github.com/erzhu419/MEIS`), leaving frozen mainline `meis-v3-hegel-kv @ 6f627e5` completely untouched (`0 diff`).

Attached files:
1. `04_web_turn7_quotient_dossier.md` — complete self-contained dossier covering: (a) git provenance & Tier-L forensic audit + `69/69` CUDA pytest verification, (b) the user's exact geometric insight (`d = 0` equivalence-relation gluing vs `y = x + 1` function transport pipes in a continuous Poincaré disk), (c) all 5 code-verified root causes of why legacy `m4_hegel`/`m2_hegel` underperformed, (d) the complete Route-B Quotient-Space (`Type I`, implemented) & Fiber-Bundle (`Type II`, proposed) blueprint + `m2_hegel` normalization + two-stage warmup, and (e) full **27-run controlled Ampere results** (`R3`, `R4`, `R6-v4 opt1`) with exact 3-way confound decomposition (`shared-basis init` vs `sham` vs `true d=0 equivalence portal`).
2. `03_pilot_scoreboard.md` — exact auto-generated scoreboard with per-seed `R3` tables, `physical_edge_drop`, `quotient_drop`, `R4`, and real frozen Qwen `R6-v4 opt1` results.

Headline finding to stress-test honestly (no sugar-coating, no over-conservatism):
- `m4_quotient_portal` achieved **5/5 positive `quotient_drop`** (`+1.93±1.02%` 4K / `+1.70±0.73%` 16K) and **5/5 positive `physical_edge_drop`** (`+1.20±0.68%` 4K / `+3.36±1.32%` 16K, `no_hop_flips=0`, only `4` `df_flips` total solely on `s303 16K`, `t_cyc` cut ~5×) on `R3 compact OOD`, hitting **`96.45%` (4K) / `92.86%` (16K)** at `j_rt=22` (`46×` narrower than `b0_flat`'s `1019`), and cleanly self-gated to `hop=0.000, t_cyc=0` on `R4` and real frozen `Qwen2.5-1.5B-Instruct` `R6-v4 opt1` (`94.79% / 89.06%`, `3/3` converged).
- Critically, paired 3-seed controls ALSO exposed that `self.lateral=True` shared-basis init (`address.weight = context.weight`) explains `+4.99 / +5.25 pp` of the raw lift over `m4_vanilla` on `R3` (and ~2× on `R4`), while the pure `d=0` equivalence-portal delta on top of identical init + active rate is `+1.48 / +2.18 pp` vs `portal_sham` (`16K Branch E +6.54 pp`) and `+1.44 / +0.85 pp` vs `portal_OFF` (`16K Branch E +3.22 pp`).

Please answer the **3 focused questions in Section 6** of `04_web_turn7_quotient_dossier.md`:
1. **Paper Strategy**: Fold `m4_quotient_portal` (+ honest 3-way confound decomposition) into the current MEIS v3 paper vs keep `6f627e5` frozen and draft now?
2. **Minimal Closing Experiments** (if folding in): Exact smallest Ampere batch strictly required for top-venue rigor (including inspecting the `portal` vs `portal_OFF` `all_off_acc` nuance, `s303 16K`'s 4 `df_flips`, `m4_vanilla` shared-init control, and whether RC5 `m2_hegel` key normalization is worth testing now).
3. **Geometric / Methodological Critique & `>= 2` Next-Step Paths**: Stress-test Type I Quotient (`B_c^d / ~`) vs Type II Fiber-Bundle separation and our `m4_quotient_glued` failure analysis, and end with one crisp verdict line (`VERDICT: ...`).
