# Neon Triage Decision — ChatGPT Web 6.3 Astra Pro Turn-4 Ruling (`24_web_turn4_diagnosis.md`)

- **Decision Authority**: Gemini Neon (Antigravity Hub)
- **Web Review Verified**: `24_web_turn4_diagnosis.md` (`model_label: "6.3 Astra Pro"`, `effort: max`, `model_downgrade_suspected: false`, `refusal_suspected: false`, verified pushed `HEAD = 26a097c`).
- **Overall Disposition**: **ACCEPT Turn-4 `CONDITIONAL GO` for Stage 4B** (Step 1: standalone local+remote reader calibration on unchanged 2-block benchmark; Step 2: matched 2,000-step 4K canary across `A0/A2/A3/A4/A7` with causally identified $\eta \in \{0, 1\}$ interaction + original `standard_revision`, 1,024 fresh pairs, checkpointed dev panel at 500/1000/1500/1750/2000). Hold 3-seed pilot & Gate 2 confirmation pending Stage 4B results.

## Verified Item-by-Item Triage

1. **New P0 — Cross-Regime RNG & Initialization Confound**: **ACCEPTED & FIXED**.
   - Verified `phase2_models.py:638-652` initialized `self.local_head` before `self.blocks`/`self.first_ffn`/`self.memory`, advancing PyTorch RNG when `local_probe=True`. Fix: move `self.local_head` initialization to the end of `Phase2Model.__init__` AND run matched Stage 4B $\eta \in \{0, 1\}$ on byte-identical models (both with `local_head` present) and byte-identical tagged episodes, varying ONLY $\eta$ in $\mathcal{L}(\eta) = \mathcal{L}_{\text{original}} + \eta \mathcal{L}_{\text{local}}$.
2. **Local-Probe Learnability (Not Structural Impossibility)**: **ACCEPTED**.
   - Confirmed `6.3 Astra Pro`'s constructive RoPE counterexample ($s(t) = 4\sin(0.1t) + 10\sin(\omega t) - 5\cos(\omega t)$ recovers `1,024/1,024` local labels with `num_local_prefix_blocks = 0` on unchanged `phase2_benchmark.py`) and confirmed `Fix 2B` (`num_local_prefix_blocks=2`) would leak `36–77` forks via 381–508 receptive field.
   - Retain 2-block `num_local_prefix_blocks = 0` and unchanged `phase2_benchmark.py`. Implement Stage C1B joint standalone calibration (`StandaloneCopyReader` calibrating remote 4-byte copy `>= 99.5%` AND local-tag RoPE probe `>= 90.0%` in both worlds on independent tagged suffixes, ZERO recurrent weights, shared SHA-256 whitelist loaded across all arms and both $\eta \in \{0, 1\}$). Fall back to disjoint local-value vocab ONLY if Stage C1B fails `< 90%`.
3. **Post-Fusion Local Interference Metric (`D_local_swap` & `local_flip_rate`)**: **ACCEPTED**.
   - Add `local_kl_swap` ($D_{\text{KL}}(p_{\text{local}}^{\text{host}} \parallel p_{\text{local}}^{\text{swap}})$), `local_flip_rate`, and `local_accuracy_post_swap` to `_interchange()` in `phase2_experiment.py`, plus per-pair outcomes in Stage 4B ledgers.
4. **Fresh 2,000-Step Cosine Schedule + Dev-Panel Plateau Check + Frozen Global-Rule Recipe**: **ACCEPTED**.
   - Run fresh 2,000-step cosine schedule (`B=4`, `full_admission=True`, `use_read_norm=False`, `reader_lr_scale=0.15`, hard `K=1`, `lambda=(1,2,1)`), evaluating an independent 512-pair dev panel at steps `500, 1000, 1500, 1750, 2000` and `1,024` fresh final pairs. Do NOT add naive `RULE_OPEN` alignment; report `global_rule_*` honestly.
5. **Scientific-Integrity Corrections Logged**:
   - Corrected nuisance write ratio `A2/A4` (sum of archive + filler + rejected from unrounded Stage 4 ledgers): `48.5×` (`standard_revision`) and `8.0×` (`residual_contention`); note future `A2 + deadzone` ablation if selective admission becomes primary contribution.
   - Downgraded vacuous `swap_post_fork_kv` (`active_fraction = 0`) and identical-query `swap_recurrent_state` claims to structural validation only; focus causal evaluation on active post-fusion `D_local_swap` and $\eta \in \{0, 1\}$ interaction $I = (Y_{A4,1}-Y_{A3,1}) - (Y_{A4,0}-Y_{A3,0})$.
   - Note: `57.0%` 512-token follow-up came from `task-500` (`diag_fair_slow_reader.sh`); Stage 4B will archive all new ledgers inside `remapkv/runs/phase2_gate2/turn4_stage4b/`.
