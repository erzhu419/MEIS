Please respond strictly in **English**.

**Turn-9 Milestone Review — Regime 2 Stage 0A v5.1 (Turn-8 Option A 4-Arm 4K Screening Diagnosis & Strategic Fork)**

- **Repository / Branch / Pushed HEAD**: `https://github.com/erzhu419/MEIS` · branch `meis-v2-concentric-kv` · pushed HEAD `d60f5e7b340acdc0a1b119d552165a0a1a35a0ed` (code commit `852b7a8`, Track 1 manuscript corrections committed in `fa27cda`, official 64-pair 4K verify JSON, all 4 screening JSONs, and read-only audit/triage reports all pushed to GitHub).
- **Attached Files**:
  1. `19_optionA_screen_diagnosis_turn9.md` — full Stage 0A v5.1 build/audit summary, rendered `seed 77` 4K `dev` pair-0 excerpt, complete 4-arm 4K screening table (`C0..C3`, 250 steps, `B=4`, `lr=1e-3`, `preserve=0.25`, `seed 77`, 64 balanced dev pairs) scored against every Turn-8 §6.3 kill-switch and §3.2 state-dependence diagnostic, and 3 concrete strategic paths.
  2. `18_codex_regime2_v5_1_audit.md` — independent read-only Codex `gpt-6.3-astra @ ultra` audit of `8c433e1..852b7a8` (mechanical/math/routing/diagnostic checks PASS; `P0-1` `"and"` lexical cue + `P1-1..4` transparently logged as screen-only exemptions and mandatory v5.2 prerequisites).

### Headline Result & Smoking-Gun Telemetry
- **Preservation & late-layer routing worked**: `unrelated` accuracy jumped from `9%–33%` (v4.1) to `92.2%/93.8%` (`C0`), `90.6%/89.1%` (`C2`), and `87.5%/87.5%` (`C3`), while headline `both_worlds_exact` jumped from `3.1%` (frozen) to `64.1%–70.3%` (`> composition_oracle = 59.4%` dev / `67.2%` test).
- **ALL 3 stateful arms FAILED every Turn-8 §6.3 dynamic state-use kill-switch**, with two smoking-gun causes directly measured by §3.2 telemetry:
  1. **`C2 (remapkv_hybrid)` & `C3 (remapkv_hybrid_attn)` — Permanent `deadzone_gate(tau=0.4)` Extinction**: `writer_admission_mean_{archive,directive,filler} = 0.0000000`, `mean_M_frob = 0.998 / 1.000` (only constant sink Block 0 wrote!), `within_pair_delta_M = 0.0`, `cross_history_delta_M = 0.0`, `paired_swap_pred_flips = 0/128`, `mean_state_delta = 0.00 pp`, and `C3 (M=0)` actually rose to `73.44%` (`D_dyn = -3.125 pp`).
  2. **`C1 (remapkv` pure-state) — Constant-`M` (`M = M_mean`) Equilibrium Despite Open Writer & `73.2%` Retention**: writer stayed open (`arch=0.697, dir=0.700, fill=0.406`, `||M||_F = 4.154`) and retained `73.2%` of post-directive `||ΔM||_F` to query time (`0.01059 -> 0.00753`, falsifying filler erasure!), YET `within_pair_delta_M_rel = 0.181%`, `mean_state_both_worlds_exact = 67.19% == 67.19%` (`mean_state_delta = 0.00 pp`), `cross_donor = 67.19%`, `D_cf = -1.56 pp`, `paired_swap_pred_flips = 2/128 (1.56%)`, `donor_redirects = 0/128`.
- **Structural Mechanism**: Confirming Turn-8 §5.A1, un-evicted 28-layer × 2-KV-group × `top_k=4` sparse KV attention (224 lookups/token) lets a static Q-LoRA adapter solve remote directives via 2-hop multi-layer sparse routing (`loss -> 0.002–0.007`), giving gradient descent zero incentive to compress counterfactual directives into recurrent state `M`.

### What We Need From You in Turn-9
1. **Audit our mechanistic attribution**: verify against pushed `d60f5e7` whether any subtle bug or alternative explanation was missed.
2. **Issue an explicit GO / STOP ruling across the 3 concrete paths in Section 3**:
   - **Path 1**: True information-barrier / **KV-evicted ephemeral update regime** (online sparse attention can only attend to immutable static archive KV + prior `init_page` + local window, while evicted update directives live ONLY in `M`, with Turn-8 §5.A1 causal filler-KV control) + deadzone-free (`tau=0` / smooth gate) `PrefixWriter` 15-min falsification probe first.
   - **Path 2**: Keep un-evicted KV, fix deadzone extinction, and push tighter `top_k=1` / `16K` / writer resolution.
   - **Path 3**: Invoke Turn-8 §6.4 **honest stop-loss** on frozen-1.5B pretrained transfer now (optionally preserving 1 clean v5.2 negative-transfer confirmation) and pivot remaining compute toward Gate 3 (`A6` two-shell concentric ReMapKV on native Phase II) or manuscript preparation.
3. **Exact Next-Step Spec & Kill-Switches**: Give exact protocol, anti-cheating guards, and whether v5.2 audit repairs (`P0-1`, `P1-1..4`) should precede or follow any Path-1 falsification probe.
