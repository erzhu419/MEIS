# Tier-L Pass 1 — Week-1c forensic audit

**Confirmation is blocked.** I found five P0 issues involving confirmation isolation and scientific result integrity.

Reviewed the working tree against `e7fa10e`, including the four untracked diagnostic, aggregation and test files. All source paths below are relative to `meis_v5/` unless specified otherwise.

## P0 — Blocking

1. **Timing canaries expose sealed confirmation text.** `train_week1c.py:181–194` passes confirmation long-probe offsets even during `--eval-timing-fixture`. `eval_regime_s.py:615–618,728–734` feeds FineWeb `[262144,278529)` and `[327680,360449)` through the model. Tiny tests skip these probes. Timing also permits oversized `--text-batches` that enter the reserved LM span.

2. **Partial checkpoints can open seed 202705.** `week1c_diagnostics.py:51–56,622–637` accepts a genuine 96-update checkpoint with `--split eval` without checking its training progress. `train_week1c.py:164–165,176–179` also permits partial tiny confirmation and shortened equal horizons such as `96/96`.

3. **Incorrect confirmation denominators are accepted.** `week1c_diagnostics.py:44,49–56,95–97` permits real 128-family confirmation diagnostics. `aggregate_week1c.py:61–74,147–150,186–206,371–387` ignores diagnostic manifest parity and silently intersects families. Directory contrasts can consequently use 128 clusters, while shuffled-binding collapse compares 512-family natural EM against 128-family shuffled EM.

4. **Legacy evaluation can contaminate confirmation.** `eval_regime_s.py:22,657–661,719–720,788–799` can evaluate a Week-1c checkpoint using seed `202601`, offset zero and copied unsupported controls, then write the canonical slot result. `aggregate_week1c.py:49–54,137–150` accepts that output. Mixed benchmark seeds across training replicates can also inflate pooled cluster counts.

5. **F1 can pass without shuffled-binding evidence.** `aggregate_week1c.py:371–376` explicitly accepts absent diagnostics and treats `drop=None` as satisfying the collapse requirement. A missing mandatory intervention must leave the gate incomplete.

## P1 — Major

- **W01 diagnostic identity.** `week1c_diagnostics.py:45,638–651` omits `slot_id` and checkpoint step, leaving naming entirely to the caller. `aggregate_week1c.py:43–53` expects a slot-specific filename.
- **W07 missing long-span manifests.** `eval_regime_s.py:78–81,611–624,728–734` hashes ordinary LM windows only. Neither long probe emits its required span SHA-256.
- **Canary cost underestimation.** `train_week1c.py:181–185` and `week1c_diagnostics.py:91–97,577–585` omit deep-composition workload, excluding 512 evaluation rows per arm and 3,072 diagnostic forwards per C4 run.
- **G4 contract drift.** `aggregate_week1c.py:403–411,442` imposes perfect M6/M7 accuracy on G4, exceeding the frozen Turn-8 and analysis-plan criteria.
- **G6 incomplete accounting.** `aggregate_week1c.py:283–298,341–347,451` permits a budget PASS without the external ledger. The fallback omits separate diagnostic allocations and failed jobs.

## P2 — Reporting and verification

- `eval_regime_s.py:379–381` reports the 12.1094% simultaneous-access ceiling for A7, whose registered fixed-shortlist ceiling is 53.125%.
- `eval_regime_s.py:592–606,724–727` retains a separate 32-draw capacity sweep with derived seeds and no split or family-count propagation.
- `aggregate_week1c.py:385–389` reports G7 replication using only isolated gains and exhaustive improvements. Other primary contrast families can remain missing.

## Verified correct

| Item | Source-level result |
|---|---|
| W01 | Exactly 33 unique slots. Training, resume, checkpoints, results and timing filenames preserve identity. `config.py:284–302`, `train_week1c.py:203–215,239–249,294–299` |
| W02 | Shared backbone hashing, identical A8/A9 initialization, A10 first-64-row slicing and RNG restoration are wired correctly. `train_week1c.py:42–71` |
| W03 | Matched reader configuration and distinct access policies are preserved. `config.py:317–335`, `arms.py:674–726,789–807,874–901` |
| W04 | **32 prior activations/update**, including 20 multi-value worlds and 220 payloads. Differentiable aligned priors and A5 differential gradients have intact computation paths. `train_week1c.py:96–122,253–257`, `arms.py:169–188,890–893,1348–1368,1410–1419` |
| W05 | Strict runner N/A mapping and aggregation are correct. `eval_regime_s.py:689–698,716–718,769–770`, `aggregate_week1c.py:77–98` |
| W06 | Standard, reordered and depth-3/4 panels are separated. No hardcoded development seed or development generator selection. `eval_regime_s.py:327–356,672`, `week1c_diagnostics.py:60–97` |
| W07 | All four configured confirmation spans fit their stated corpora without overlap or wrapping. `config.py:304–305`, `data_mix.py:114–147` |
| W08 | Actual BF16 storage drives page opening and EM. K1/K4/K8 formulas agree algebraically with the naive reference. **Every consumed diagnostic metric key matches its producer.** `arms.py:529–573,843–873`, `week1c_diagnostics.py:149–195,273–282,354–376,608–612`, `aggregate_week1c.py:101–123,164–167,502–519` |
| W11 | All 25 locked contrasts, shared-family clustering on matched inputs, partition-aware discordances, exact sign tests, Holm correction, weak-gap UNINFORMATIVE handling and separate LM ratios are implemented correctly. `aggregate_week1c.py:23–38,176–280,392–400` |
| Frozen boundaries | Zero tracked or untracked changes in every specified frozen path against `e7fa10e`. |

**Verification limitation.** This was a read-only source audit. No files were modified, jobs submitted, tests executed or confirmation samples generated. CUDA BF16 gradient values and numerical-reference tolerances remain runtime-unverified.

VERDICT: P0_FOUND