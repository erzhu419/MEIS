# Neon Triage — Turn-10 Senior Area Chair Ruling (`25_web_turn10_diagnosis.md`)

- **Date / Commit Audited by Turn-10**: `5e671b1` (`origin/meis-v2-concentric-kv`)
- **Web Reviewer Telemetry**: `meis-v2-review-gpt` (`6.3 Astra Pro` max, `347.8s`, `22,381` chars, `model_downgrade_suspected=false`, `refusal_suspected=false`)
- **Unanimous Stop-Loss Verdict**: **RATIFIED (`STOP` on frozen `Qwen2.5-1.5B-Instruct` post-hoc low-rank query adaptation; zero additional GPU budget)**
- **Recommended Next Phase (Pending User Sign-Off)**: **Option 1 — `code_stage_complete` → `paper-writing-relay`**

---

## 1. Local Code & Ledger Verification of Every Turn-10 Finding

Every technical and numerical finding raised by `6.3 Astra Pro` in Turn-10 was independently checked against local source files and raw JSON ledgers:

| Turn-10 Finding | Local Verification Result | Action |
|---|---|---|
| **1. `W_K` dimension error** (`stage0a_runner.py` L104–112: `hidden_size=1536`, `num_attention_heads=12`, `num_key_value_heads=2`, `head_dim=128` → $W_{K,\ell}:\mathbb{R}^{1536}\to\mathbb{R}^{256}$, NOT $\mathbb{R}^{1536}$) | **VERIFIED TRUE** | **ADOPT**: Withdraw 1,536-dim key-identity claim. |
| **2. Rank-2 counterexample** ($q_i=k_i=(\cos\theta_i,\sin\theta_i)\implies S_{ij}=\cos(\theta_i-\theta_j)$, $\operatorname{rank}(S)\le 2$ with unique diagonal max) | **VERIFIED TRUE** | **ADOPT**: Withdraw "full-rank lexical necessity" theorem claim entirely; replace with *"out-of-distribution binding transfer failure under the evaluated training budget and compound split shift"*. |
| **3. Exact functional sensitivity upper bound** ($\operatorname{Acc}_{\text{paired}} \le F/(2N)$ under exact eviction) | **VERIFIED TRUE** against raw JSONs (`E2`: `F=2/128 → ≤1.56%`, actual `0%`; `E3`: `F=0/128 → ≤0%`, actual `0%`; `E3_BLOCK8`: `F=8/128 → ≤6.25%`, actual `1.56%`; passing threshold `26/64` requires `F≥52/128`) | **ADOPT**: Feature prominently in the manuscript negative-transfer section alongside fixed-input `projected_delta_q_diff_frob` (`E2=1.11e-5`, `E3=6.15e-6`, `E3_BLOCK8=1.99e-4`). |
| **4. `B2_overfit_4p` scope qualification** (1 writer block $M_1=\alpha_1 v_1 k_1^\top$, $\operatorname{rank}(M_1)\le 1$; bypasses CUDA Graph `>=16` block replay path and long-horizon retention) | **VERIFIED TRUE** (`rope_adapter.py` CUDA Graph capture threshold; separate 623-test suite covers replay parity) | **ADOPT**: Delete "Zero Bugs — Proved"; state *"tiny-panel steering realizability demonstrated under oracle localization; recurrent replay parity verified separately via unit tests"*. |
| **5. `BLOCK=8` clause-mixing qualification** (`_PAGE_INSET=2` places both competing vault names inside page-relative `[8,16)` and splits first verb at pos 7 from its vault at pos 8–9) | **VERIFIED TRUE** (`stage0a_benchmark.py` L387–413) | **ADOPT**: Disclose cleanly in the appendix without spending additional GPU budget. |
| **6. Exact loss & shrinkage ledger corrections** | **VERIFIED TRUE** against raw JSONs:<br>- `E3` longitudinal `dev(0)` shrinkage: `67.9×` (`1.723e-3 → 2.536e-5`; 64-pair panel mean `3.024e-5`)<br>- `B8` longitudinal `dev(0)` shrinkage: `14.7×` (`1.37e-2 → 9.33e-4`; 64-pair panel mean `5.244e-4`)<br>- `B8` `last_train_loss = 0.6143` (vs `0.5732` final logging-window mean)<br>- `A1` `losses` includes step-50 `0.1720` (slightly below $\log(2)/4=0.1733$); use *"near the state-blind reference loss"*<br>- Standalone `B8` `screen_gate = INCOMPLETE` (missing other factorial cells), whereas merged `s78` factorial is `STOP` | **ADOPT ALL**: Lock exact corrected numbers in `ROADMAP.md` and future manuscript tables. |
| **7. Joint co-training necessity & retained-KV / evicted-KV framing** | **VERIFIED TRUE** (Regime 1 and Regime 2 differ in backbone, task, distribution, supervision, and information access; retained `E0/E1` shows aggregate constant-state sufficiency without verifying exact 2-hop mediation; eviction is a bundled information-access intervention) | **ADOPT ALL**: Frame joint co-training strictly as a *research hypothesis* motivated by the contrast, never a proven necessity; keep v4.1/v5.1/v5.2.1/v5.2.2 as chronological development screens (never pooled). |
| **8. Reproducibility archive for the 4 bespoke diagnostic controls** | **VERIFIED TRUE & IMMEDIATELY RESOLVED**: Both exact runner scripts (`turn9_controls.py` and `ctrl_b2_overfit4p.py`) existed verbatim in local conversation scratch and are now archived in `remapkv/runs/regime2_stage0a/turn9_rescue_v5_2_2_4k_s79/scripts/` | **RESOLVED (ZERO GPU SPEND)**: 100% reproducible provenance preserved on GitHub. |

---

## 2. Locked Release State (Pending User Sign-Off on Next Phase)

- **Native Phase II (`remapkv/phase2_benchmark.py` & sealed 120-shard 5-seed ledger)**:
  - Primary endpoint (`residual_contention`, 3,000 fixed steps, 5 seeds): **`GATE2_CONFIRMED_PASS` (Conditional-Scope Quality Route Only)** — `4K A4 94.22% vs A3 89.20% (+5.02 pp [+2.96, +7.08])`, `16K A4 92.55% vs A3 85.20% (+7.35 pp [+5.50, +9.21])`, `0.0000%` local flip across `20,480` directional swaps, `M2` lower-tail nonpositive distractor margin `-3.457 pp [-4.705, -2.209]`.
  - Unconditional endpoint (`standard_revision`): **`GATE2_CONFIRMED_STOP`** (transparently disclosed).
  - Efficiency claims: **EXCLUDED** (Quality Route only).
  - Separate 4,500-step 3-seed convergence sensitivity (`96.74%`): reported strictly separately from confirmatory 5-seed range.
- **Regime 2 Post-Hoc Frozen-1.5B Transfer (`Qwen2.5-1.5B-Instruct`, Stage 0A v4.1–v5.2.2)**:
  - **`STOP` RATIFIED** (zero further GPU spend; Stage 0B closed for current interface; 3B scaling, unfrozen-$W_K$ bridge, Gate 3 `A6`, and additional multi-seed hygiene all `HOLD / NOT_REQUIRED`).
  - Framed as a ~1-page bounded **Negative-Transfer Boundary** section (detailed diagnostics in Appendix), anchored by the exact $\operatorname{Acc}_{\text{paired}} \le F/(2N)$ bound and projected query displacement telemetry.
- **Mandatory User Decision Gate (`research-relay-workflow` §0.5.4)**:
  - Pause now and present the 1-page Chinese post-mortem & strategic fork to the user to confirm:
    - **Option 1 (Recommended — Unanimous `Neon + 6.3 Astra Pro`)**: Formalize `code_stage_complete` and transition directly to **`paper-writing-relay`** to draft the full ReMapKV manuscript (*"ReMapKV: Selective Address Revision over Immutable Evidence under Residual Contention"*).
    - **Option 2a**: Run a bounded unfrozen-$W_K$ / small-LM co-training causal bridge first (higher engineering cost & risk; held by SAC).
    - **Option 2b**: Pause manuscript work to build a Gate 3 (`A6` two-shell concentric) compositional benchmark first (held by SAC).
    - **Option 3**: Stop / archive here without launching manuscript drafting yet.
