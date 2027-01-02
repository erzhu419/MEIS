VERDICT: FAIL_P0_OPEN

**Two P0 findings remain open** at `meis-v5-hegel-attention @ 3b8b583`. The production structured-memory path permits payload bypass, and the primary adaptive-addressing comparison does not enforce equal header inspections.

## Findings

All source paths below are relative to `meis_v5/`, except explicitly identified tests.

| ID | Severity | File:Line | Evidence | Minimal Fix |
|---|---|---|---|---|
| L1-01 | **P0** | `benchmarks/__init__.py:61–85`, `contracts.py:69`, `arms.py:365–375,488,525–529` | Standard F1, F2 and F3 serialize protected payloads into the query's attention segment. F2's 144 record tokens fit entirely inside SWA-256. Rejected values can influence routing and answer logits through the backbone, bypassing quarantine. Even fully revoked F3 histories remain visible. G0 probes only isolated F1 (`eval_regime_s.py:383–387`). | Redact protected payloads from the structured query stream while preserving public headers and intermediate links. Test substitutions in both serialized and external records on generated F2/F3 samples. |
| L1-02 | **P0** | `benchmarks/f1_binding.py:51–67,111–117,141–163`, `arms.py:251–276,290–326,374` | Actual hard shortlist counts for C4/C2/direct are **12/12/8** on standard F1 and **9/16/16** on isolated F1. All directory keys and validity scores are computed before pruning. The configured limits do not establish equal physical inspections. | Supply sufficient matched candidates, enforce the inspection budget at access, and verify actual counts on generated benchmarks. |
| L1-03 | P1 | `benchmarks/__init__.py:37–40`, `eval_regime_s.py:364`, `aggregate_regime_s.py:92–115` | Seeds 501 and 502 produce different worlds with identical family IDs. Aggregation averages unrelated outcomes before bootstrap and sign testing. | Fix the held-out generation seed across training seeds, or distinguish independently generated worlds in cluster IDs. |
| L1-04 | P1 | `data_mix.py:64–76`, `backbone.py:163–175`, `eval_regime_s.py:76–85` | G2 bins NLL using document-relative positions, while the encoder physically chunks at fixed sequence offsets. Off-grid document starts therefore misclassify encoder boundaries. The fixture in `tests/v5/test_benchmarks_and_anti_shortcut.py:253–267` demonstrates this case. | Measure physical chunk offsets for G2. Retain document-relative positions separately if useful. |
| L1-05 | P1 | `benchmarks/f2_interference.py:95–103,124–134`, `eval_regime_s.py:220–245` | Retrieval-controlled F2 has zero production evaluations. Its flag only changes metadata. The evaluator runs exclusively end-to-end conditions. | Execute and report the controlled panel separately, with guaranteed authorized evidence access. |
| L1-06 | P1 | `train_regime_s.py:29–33,339–352` | Extending a completed training horizon changes cosine scheduling. A 96-update checkpoint reaches `6e-5` at step 96, whereas an uninterrupted 512-update run uses approximately `5.77e-4` there. The resume test checks only warmup steps. | Preserve the planned cosine horizon independently of early stopping, or restrict exact-resume claims to unchanged horizons. |
| L1-07 | P1 | `train_regime_s.py:279–280,375–376`, `aggregate_regime_s.py:267–281,312–325` | Canary results occupy registered slots and participate in primary gates. G6 prices a 96-update canary as 96 updates instead of forecasting the planned 512-update workload. | Exclude diagnostic results from primary graduation gates and forecast using the registered training budget. |

## Mandatory audit checklist

| # | Audit item | Result | Verification |
|---|---|---|---|
| 1 | Frozen boundary integrity | **PASS** | Zero changes to every frozen path from branch point `375f9d7` through `3b8b583`. No tracked working-tree modifications. |
| 2 | Backbone and attention memory | **PASS** | Exactly **59,785,728** unique parameters. Local masks are bounded by `64×64`, SWA masks by `64×320`. Full causal resets use per-document causal SDPA. `backbone.py:47–75,84–104,119–175`. |
| 3 | G0 causality, isolation and C1-D | **FAIL** | Isolated F1 correctly resets both stacks. C1-D shares the exact mask across both branches (`arms.py:168–173`). Production structured inputs bypass those guarantees through L1-01. |
| 4 | G1 physical raw-ID replay | **PASS** | Selected spans are reconstructed from raw IDs through the local encoder. Text replay retains directory keys for routing and reconstructs selected values independently. `backbone.py:189–195`, `arms.py:222–237,451–456,511–518`. |
| 5 | C4 adaptivity and equal budgets | **FAIL** | All three arms have exactly **61,112,832** parameters and matching payload limits. C2 containment and C4 fresh addressing are correct. Learned selection does not consult oracle labels. Header inspection parity fails under L1-02. |
| 6 | C3-S ordered algebra and capacity | **PASS** | Correct chronological affine composition, forced structured isolation, no raw cross-attention, and exactly `8×2×32×32 = 16,384` FP32 state bits per stream boundary. `arms.py:20–76,95–132,472–475,488`. |
| 7 | Benchmark integrity and real-data isolation | **PASS** | No F1 CHECK tokens. Balanced 128-cell construction with reversed ID edges, exact `31/256` isolated ceiling, disjoint split identifiers and token alphabets. Typed F3 receives graph-derived eligibility, learned F3 receives no graph and an all-true mask. FineWeb BPE fits training documents exclusively. No silent dummy fallback. `f1_binding.py:26–44,71–108,128–166`, `f3_atms_revision.py:166–181`, `stage_lm_data.py:29–38,116–128,146–166,229–242`. |
| 8 | Trainer, evaluator and aggregator | **FAIL** | Loss denominators, counterfactual guard, AdamW warmup/cosine, same-horizon atomic resume, optimizer cleanup, causal greedy exact match and Holm adjustment are correct. L1-03 through L1-07 affect evaluation and accounting. |

## Limitations

This was a read-only source audit. No files were modified and no compute jobs were launched. The attention allocation bounds are verified structurally. Actual 12 GB GPU peak memory and numerical replay tolerances remain unmeasured. GPU-hour arithmetic correctly sums training time plus configured overhead, with the default four hours representing a reserved allowance.

**Recommendation:** Repair L1-01 and L1-02 before launching the primary comparison. Resolve the statistical and accounting findings before interpreting graduation gates.