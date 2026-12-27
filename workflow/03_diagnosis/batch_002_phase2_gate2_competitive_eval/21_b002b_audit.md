# Batch 002B — Independent Read-Only Audit

**Verdict — PASS**

**P0 = 0 · P1 = 0**

`authorize_stages_1_to_4_canary: true`

Baseline `8db60d0` · No repository files modified during this audit.

## Verification evidence

| Check | Result | Evidence |
|---|---|---|
| Diff scope | **PASS** | Exactly six tracked files changed, all whitelisted. Benchmark unchanged. Batch 001 **9/9** and frozen MEIS v1 **741/741** Git blob hashes matched. `workflow/ROADMAP.md:47` |
| Architectural parity | **PASS** | Full-width admission on A3/A4. Per-head RMSNorm on all five recurrent arms. Both ablation toggles preserved. `phase2_models.py:78–126,249–253,293–294` |
| A3/A4 identity | **PASS** | Independently verified byte-identical paired-seed state dictionaries and identical resource profiles at 4K and 16K, with and without local probes. `test_phase2.py:449–478` |
| FLOP accounting | **PASS** | Context projection charged once, shared statistics and output projections charged per head. Verified additional 24,576 FLOPs against legacy admission. `phase2_models.py:818–825` |
| Standalone reader | **PASS** | Zero recurrent parameters. Exact six-module whitelist, validated checkpoint hashes and randomized query perturbations. `phase2_models.py:533–622`, `phase2_experiment.py:801–848` |
| Lexical zero-leakage | **PASS** | Only raw tokens, query positions, page count, QKV projections and addresses accessed. Removing label fields produced exactly identical losses. `phase2_experiment.py:55–100` |
| Lexical fairness | **PASS** | All four serial arms receive both losses with identical weighting. Independent 4K probes confirmed gradients on valid and rejected bindings. Fixed-shape masked `topk` covers all 228 maximum mentions. `phase2_experiment.py:65–99,192–213` |
| Stratified events | **PASS** | Clamped denominators and equal weighting of nonempty groups. Empty-group gradients finite. `phase2_experiment.py:38–52`, `test_phase2.py:823–850` |
| Routing schedule | **PASS** | Exact warmup cutoff, separate CUDA Graph buckets, hard K=1 scored inference and explicit rejection of soft evaluation. `phase2_experiment.py:193–234,380–405`, `phase2_models.py:453–481` |
| Gate 2 route consistency | **PASS** | Independently exercised all 16 route combinations. Both switching directions return `GATE2_CONFIRMED_STOP` with complete latency evidence. `phase2_experiment.py:688–718` |
| Local non-inferiority | **PASS** | Both routes enforce the 1.0 pp boundary against every eligible competitor. Missing evidence yields HOLD. `phase2_experiment.py:624–627,656–670` |
| Conditional copying | **PASS** | Pooled joint successes divided by pooled paired page hits. Zero hits safely return `None`. `phase2_experiment.py:362–376,544–566` |
| Prior compatibility | **PASS*** | All seven new protocol fields compared, including lexical alignment. Warmup provenance and per-seed hashes checked. `phase2_experiment.py:1182–1213,1285–1291` |

## Independent numerical verification

| Arm | Trainable parameters | Difference vs. A2 |
|---|---:|---:|
| A2 | 540,973 | — |
| A3 | 556,578 | +2.885% |
| A4 | 556,578 | +2.885% |
| A7 | 556,965 | +2.956% |

All parameter budgets satisfied.

**Standalone reader verification** — Seed 0, 240 training steps, perturbation scale 1.0, CPU.

- Held-out four-byte exact accuracy **256/256 (100%)**.
- Identical shared checkpoint transferred to all six arms.
- Maximum 4K payload-swap address and routing-logit changes **exactly `0.0`** across all six arms.
- Payload logits changed in every arm.

Both regenerated 4K smoke ledgers independently reproduced their complete stored Gate 2 reports, including `HOLD`.

## Non-blocking observations

- **Legacy prior compatibility.** Missing architecture flags default to `True`. A synthetic legacy confirmation using actual pre-change resource profiles was accepted alongside the new architecture. This deliberate compatibility fallback should be tightened before formal confirmation. No legacy confirmation ledger is present, and Stages 1–4 do not consume one.
- The separate `short_binding` diagnostic retains all-soft training and hard validation. Competitive Path C correctly follows the scheduled cutoff. `phase2_experiment.py:910–917,983,1134–1135`
- Five untracked files outside `workflow/` predate the baseline commit by modification time. None enters the audited diff.

## Regression suite

Executed `/usr/bin/python3 -m pytest remapkv/tests/ -q` with read-only repository mounts and isolated temporary storage.

| Passed | Failed | Skipped | Warnings | Duration |
|---:|---:|---:|---:|---:|
| **231** | **0** | **0** | 2 | 350.99 s |

CUDA Graph equivalence and 4K soft/hard capture tests executed successfully. Both warnings were non-fatal PyTorch runtime advisories.

**Final disposition — Authorize Stages 1–4.** Use explicit `--reader-warmup` for the warm-start Path C experiments. Retain HOLD on the full three-seed pilot pending canary results.