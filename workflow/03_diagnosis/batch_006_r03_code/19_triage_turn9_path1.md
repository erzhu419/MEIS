# Neon Triage Decision — Turn-9 `6.3 Astra Pro` Ruling (`19_web_turn9_diagnosis.md`)

- **Reviewed Reply**: `workflow/03_diagnosis/batch_006_r03_code/19_web_turn9_diagnosis.md` (`329.5s`, `model_label="6.3 Astra Pro"`, `model_downgrade_suspected=false`, zero attachments).
- **Verdict**: **ACCEPTED — Execute Stage 0A v5.2 (all 5 audit repairs + expanded P0-A symmetric templates + `v5.2_evicted` dual-prefill causal protocol + smooth magnitude-matched gate + longitudinal telemetry) -> run Turn-9 §7.1 2×2 factorial (`E0..E3` + `C0` evicted integrity control, `seed 78`, 4K, 250 steps, 64 balanced dev pairs).**

## Key Triage Points Verified Against Local Code
1. **Track 1 & Conditional Gate 2**: Officially preserved (`PASS`), Track 1 manuscript corrections (`fa27cda`) accepted cleanly.
2. **Stage 0A v5.1 Attribution Refined**:
   - Accept Turn-9's exact clarifications: (a) `C2`/`C3` zero admissions on monitored content regions exclude sink/init blocks and lack step-by-step trajectory proof, so we add longitudinal telemetry at steps `{0,1,5,10,25,50,100,250}` covering `sink`, `init_binding`, `archive`, `directive`, `filler`; (b) `C1` is functionally interchangeable with `M_mean` on accuracy (`67.19% == 67.19%`) rather than strictly constant (`cross/within = 25.6×`); (c) common-future writer features (`M_w^end = F_common(M_w^+)`) cleanly separate retention from causal post-directive filler reinjection.
3. **v5.2 Repairs Folded In Before Running Path-1**:
   - `P0-A` (3 lexical shortcuts: `"and"`, `"active"/"valid"`, `"now"` position): Replace `F3a` with structurally symmetric two-clause templates using split-disjoint 1-token approval/rejection verb pairs (`Update for Project {e}: {V1} is {verb1} now. {V2} is {verb2} now.`), independently randomizing mention order and clause order (`50/50` balanced), plus randomized `init_span` entity order (`50/50`) and comprehensive punctuation-stripped / anonymized-mention shortcut regression tests.
   - `P1-1`: Remove forced opposite-half archive placement; balance marginally across archive positions and test combined prior-half heuristic `<= 55%`.
   - `P1-2`: Fixed 32-pair training-set `mean_state` (`train(0..31)` on final checkpoint).
   - `P1-3` & `P1-4`: Dedicated screening/evicted-feasibility gate evaluator (separate from pilot gate), trained `evidence_removed_exact` on all arms including `C0`, explicit oracle competence gating, and fail-closed `C3` `request_parity_by_arm` enforcement.
4. **Exact Causal Evicted Protocol (`v5.2_evicted`) + Smooth Gate (`sigmoid(l - log 5)`)**:
   - Keep `remapkv/core.py` and `remapkv/phase2_benchmark.py` **byte-identical** (zero edits outside the 4 Stage 0A files!).
   - Implement `--directive-kv {retained,evicted}` and `--writer-gate {hard,smooth}` cleanly in `remapkv/regime2/`.
   - Fast exact dual-prefill for `evicted`: prefill `X_safe = [A, I, F_1, N, F_2]` ONCE (bitwise-identical KV across worlds, `directive_page` excluded before ranking/routing loss/attention, RoPE positions preserved); prefill writer `[A_redacted, I, F_1]` shared prefix + 64-token `U_C`/`U_R` branch + bitwise-identical neutral `F_2` writer features from `[A_redacted, I, F_1, N, F_2]`.
   - Implement all 7 Turn-9 §5.2 anti-cheating assertions + Turn-9 §5.3 fixed-state archive redaction & fresh-payload rebinding interventions + Turn-9 §3 `C0` paired loss floor check (`>= 0.129965`).
5. **Hold List Unchanged**: Path 2 (un-evicted `top_k=1`/16K), 24-shard pilot, Stage 0B, 3B scaling, and Gate 3 (`A6`) remain on HOLD until the `E0..E3` feasibility factorial completes.
