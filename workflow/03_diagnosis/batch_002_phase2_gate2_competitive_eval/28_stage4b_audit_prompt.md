# Tier-L Fast Read-Only Audit — Stage 4B Harness & Step 1 Calibration

You are an independent **read-only** forensic auditor (`gpt-6.3-astra @ ultra`, fresh clean session) verifying the Stage 4B diff since commit `26a097c` (`remapkv/phase2_models.py`, `remapkv/phase2_experiment.py`, `remapkv/stage4b_canary.py`, `remapkv/tests/test_phase2.py`).

**Language Requirement**: Write your entire report strictly in **English**.
**Sandbox**: `read-only` (do NOT modify any file).

## Required Verification Checks
1. **Diff Scope & Anti-Drift**: Verify ONLY whitelisted files (`phase2_models.py`, `phase2_experiment.py`, `stage4b_canary.py`, `tests/test_phase2.py`, regenerated 4K smoke JSONs, `workflow/`) changed; `phase2_benchmark.py`, Batch 001 (`9/9`), and frozen MEIS v1 (`741/741`) untouched.
2. **Cross-Regime RNG Confound Fix (`phase2_models.py`)**: Verify `self.local_head` is initialized strictly LAST in `Phase2Model.__init__`, so `local_probe=True` vs `local_probe=False` gives byte-identical non-`local_head` weights across all 6 arms.
3. **Stage C1B Joint Reader Calibration (`phase2_models.py`, `phase2_experiment.py`)**:
   - Verify `StandaloneCopyReader(local_probe=True)` has ZERO recurrent parameters, trains ONLY on independent non-recurrent copying + random-lag local suffixes (disjoint validation seed from training), transfers identical shared whitelist SHA-256 across all 5 arms (`A0, A2, A3, A4, A7`), and preserves exact `0.0` payload-swap routing invariance.
   - Verify Stage C1B evaluation uses fresh held-out 4K `residual_contention` episodes with `perturbation_scale=1.0`.
4. **Matched $\eta \in \{0, 1\}$ Causality & `D_local_swap` (`phase2_experiment.py`, `stage4b_canary.py`)**:
   - Verify `matched_eta0` and `matched_eta1` in `remapkv/stage4b_canary.py` use **100% byte-identical initial weights AND byte-identical tagged episodes**, differing ONLY in `local_loss_weight` ($\eta = 0$ vs. $\eta = 1$).
   - Verify `local_loss_weight=0.0` produces exact `0.0` gradient on `local_head`.
   - Verify `_interchange()` computes `local_kl_swap` ($D_{\text{KL}}(p_{\text{local}}^{\text{host}} \parallel p_{\text{local}}^{\text{swap}})$), `local_flip_rate`, and `local_accuracy_post_swap` accurately on post-fusion `local_logits`.
   - Verify `stage4b_canary.py` uses: fresh 2,000-step cosine schedule (NOT resumed!), disjoint data seeds (`training`, `dev_panel` 512 pairs at steps `500, 1000, 1500, 1750, 2000`, `final_eval` 1,024 pairs, `stress` 64 pairs), exact interaction formula `I = (Y_{A4,1} - Y_{arm,1}) - (Y_{A4,0} - Y_{arm,0})`, per-pair boolean outcomes, plateau screening, and incremental JSON saving.
   - Check `stage4b_canary.py` for any runtime/VRAM crash risk at 4K `B=4` (`2,000` steps across `A0, A2, A3, A4, A7`, e.g., CUDA Graph teardown or checkpointed dev-panel evaluation inside training!).
5. **Run `/usr/bin/python3 -m pytest remapkv/tests/ -q`** and report exact pass/fail/skip counts.

## Output Format
Crisp Markdown report with:
- **Verdict**: `PASS` or `FAIL`, `P0 = <N> · P1 = <M>`, `authorize_stage4b_2000step_4k_canary: true | false`.
- Compact evidence table with `file:line`. Do NOT invent P2 pedantry as P0/P1 blockers.
