# Turn-6 Neon Triage & Pre-Confirmation Decision Record — ReMapKV (MEIS v2.1.1)

**Date**: 2026-12-27
**Pushed HEAD**: `534f19cdfea78f80d54723f393537bdb5232516c` (90-run pilot/ablation archive at `055ad3cf3c543d80626abd1010dfaa94244d666e`)
**Tier-1 Audit**: `01_codex_forensic_audit.md` (`gpt-6.3-astra @ ultra`, `read-only`) — `P0 = 0`; both minor P1s (`P1-01` `C=1` grad-enabled guard + A3/A4/swap tests; `P1-02` rejecting `--confirm --placement pool`) closed and verified on `534f19c`.
**Tier-2 Review**: `07_web_turn6_diagnosis.md` (`6.3 Astra Pro` max on canonical tab `meis-v2-review-gpt`, `387.2s`, `model_downgrade_suspected = false`) — **VERDICT: `GO` — authorize the full 120-shard, 5-seed confirmation at 3,000 steps; keep Gate 3 and Regime 2 on `HOLD`.**

---

## 1. Neon Triage of Turn-6 Rulings (Dual-Model Alignment)

| Turn-6 Item | Disposition | Rationale & Concrete Execution Plan |
|---|---|---|
| **Full 120-shard 5-seed confirmation (`seeds 21–25`, 4K & 16K, `standard_revision` + `residual_contention η=1`, all 6 arms `A0..A7`, `3,000` steps, `B=4`, `2,048` eval pairs, `1,024` dev pairs, `256` stress pairs)** | **ACCEPT — LAUNCH IMMEDIATELY** | Both Tier-1 Codex (`P0=0`) and Tier-2 `6.3 Astra Pro` max (`GO`) independently verified all 184,320 pilot outcomes and authorized the exact locked protocol without code modifications. |
| **Preserve locked Gate 2 contract (no moving goalposts; keep separate verdicts for `standard` and `contention`; do NOT claim 4K ceiling excuse)** | **ACCEPT** | `gate2()` code stays untouched (`534f19c`). Report exact 5-seed paired means, Student-$t$ 95% CIs, relative paired-error reduction (secondary), and exact `gate2()` verdicts for both regimes. |
| **Exclusive single-job GPU execution + GPU UUID/host/occupancy telemetry** | **ACCEPT** | Pin confirmation seeds strictly per-host across homogeneous RTX 3080 Ti nodes (`jtl110gpu2`, `jtl110gpu`, placing 3 seeds on whichever host has cleanest 2-GPU availability and 2 seeds on the other) with high VRAM reservation so no two MEIS jobs co-run on the same GPU; verify live `nvidia-smi` occupancy + record GPU UUID/process snapshot in confirmation logs without touching `phase2_experiment.py`. |
| **Separate 4,500-step 16K convergence sensitivity on pilot `seed 12` (`A2, A3, A4, A7`, `C1B, η=1`)** | **ACCEPT — RUN SEPARATELY (NON-BLOCKING)** | Excluded from confirmation eligibility; uses identical verified `seed 12` C1B reader cache with explicit `--dev-checkpoints 500,1000,1500,2000,2500,2750,3000,3500,4000,4250,4500`. Can run cleanly on `jtl311linux` (`2× RTX 2080`, currently 100% idle!) in ~25 min in parallel with 5-seed confirmation on the 4× RTX 3080 Ti nodes! |
| **Defer `A2-DZ` (`A2` with matched deadzone), `m_stale`/`m_other` margin decomposition, and clean-context CVA until post-confirmation** | **ACCEPT** | Avoids delaying definitive confirmation; zero modification to confirmation code. |
| **Keep Gate 3 (two-shell `A6`) and Regime 2 (pretrained adapter) on `HOLD`** | **ACCEPT** | Unhold strictly per the Turn-6 Gate 2 decision matrix. |

---

## 2. Pre-Registered Hypotheses Sealed Before Inspecting Any Seed 21–25 Outcome

1. **Primary Original Endpoint (`standard_revision`, `C1, η=0`)**: Evaluate `A4` vs eligible serial arms `A2, A3, A7` at `L=4096` and `L=16384` under locked `gate2()` (`>= +5 pp`, 95% LCB `> 0`, `UnDeg <= 2 pp`, same route at both lengths).
2. **Pre-Registered Conditional Endpoint (`residual_contention`, `C1B, η=1`)**: Test whether dedicated recurrent query transport (`A4`) outperforms `A2, A3, A7` when integrating editable memory with a jointly calibrated contextual reader (`contention_valid`: `min_{a,s,w} A_local >= 0.90`, `<= 1 pp` local deficit, `<= 2 pp` unrelated degradation, matched resource budget) at both `L=4096` and `L=16384`.
3. **Zero Seed Replacement**: All 5 pre-registered seeds (`21, 22, 23, 24, 25`) are fixed in advance and all calibration/training outcomes will be retained unconditionally.
