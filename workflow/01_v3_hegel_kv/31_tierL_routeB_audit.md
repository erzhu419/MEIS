# Tier-L Forensic Audit — Route B

**Result: FAIL — 2 P0 findings, 5 P1 findings, 3 P2 findings.**

All five files were inspected against the relevant frozen interfaces. No files were edited. CPU verification included 5,120 synthetic episodes, numerical counterexamples, and all seven tests' assertions. Physical SM75 execution remains unverified.

## P0 — Blocking findings

### P0-1. `val_noop_exact_rate` measures the wrong gate

**Evidence:** `train_eval_kvbind_nl.py:251–270`, `kvbind_nl.py:273–275,299–300,398–400`

Validation computes the no-op rate from maximum **unit** probability. Deployment activates from maximum **eligible page** probability. Writable units outside the eligible remote region can therefore produce false validation failures.

A controlled CPU counterexample reproduced the discrepancy.

| Measurement | Result |
|---|---:|
| Maximum unit stale probability | 0.9997 |
| Maximum page stale probability | 0.0000 |
| Selected threshold | 0.5 |
| Actual no-op across all three arms | True |
| Reported `val_noop_exact_rate` | 0.0 |
| Correct rate | 1.0 |

In the default tiny-tokenizer validation cohort, 46/52 non-update episodes contained an unpaged writable unit preceding another writable unit.

**Fix:** Compute the rate using eligible page maxima. Separately verify zero deltas, empty exclusions and stock-slate identity before claiming exact no-op behavior.

### P0-2. `val_stale_fp_rate` excludes most negative units

**Evidence:** `train_eval_kvbind_nl.py:220–237,251–255,274–277,318–323`

The denominator includes only non-update episodes and explicitly designated hard negatives. It excludes ordinary non-stale units in update episodes, including historical-query negatives.

Using the standard false-positive-rate definition over the same writable population as AUROC and F1, the default tiny validation cohort contains:

| Population | Units |
|---|---:|
| Writable negative labels | 5,099 |
| Negatives included in reported FPR | 1,751 |
| Negatives omitted | 3,348 |

A controlled router example produced reported FPR **0%** versus actual FPR **66.67%**.

This quantity directly influences threshold tie-breaking and checkpoint selection.

**Fix:** Use `~labels` after writable filtering for global FPR. Report the existing conditional measurement separately as `val_hard_negative_fp_rate`.

## P1 — Important risks

| Finding | Evidence | Required correction |
|---|---|---|
| **P1-1. Missing McNemar test** | `train_eval_kvbind_nl.py:406–425`, `diag_qwen3b_ceiling.py:225–231` | Fix/Loss/Net counts are correct, but no significance statistic is calculated. Reuse the exact two-sided implementation in `aggregate_t5_matrix.py:53–56`. |
| **P1-2. Historical oracle collapses versions** | `diag_qwen3b_ceiling.py:130–165,258–275` | `initial` and `previous` use identical blocking. With three evidence sessions, neither identifies its intended historical session. Recover chronology from evaluator-only evidence spans and reserve appropriate pages. |
| **P1-3. Current-only ablation reports an ineffective role prediction** | `kvbind_nl.py:285–290,316–319,444`, `train_eval_kvbind_nl.py:258,274–277,360–375` | Routing forces current, while checkpoint scoring and reported roles use unrestricted diagnostic logits. Separate effective routing roles from auxiliary classification accuracy and ensure comparable checkpoint-selection criteria. |
| **P1-4. Default validation retrieval metric can be vacuous** | `synth_nl_gen.py:362–380,427–443`, `train_eval_kvbind_nl.py:259–277,514–516,526` | All 512 tiny validation examples had only 3–14 eligible pages. Recall@16 therefore cannot discriminate rankings. Increase history lengths or report retrieval quality separately where eligible pages exceed K. |
| **P1-5. Incomplete numerical safeguards** | `kvbind_nl.py:155–159`, `diag_qwen3b_ceiling.py:207–217,234–239,462–464` | CPU BF16 autocast fails at the exclusive triangular solve. Injected NaN logits silently produced EOS in full-KV, Quest and forced-page generation. Protect the solve with disabled autocast and FP32 operands, and check finite logits across every reader arm. |

The historical oracle defect was reproduced with eligible pages 1–21, earlier evidence `{1,2}`, latest evidence `{3}`, and monotonically increasing importance. Current, previous and initial all selected pages 21–6, omitting every evidence page.

## P2 — Coverage and implementation notes

1. **Missing previous-memory audit output.** `kvbind_nl.py:223–243,284` maintains the third memory but omits `M_prev` from returned snapshots. `test_kvbind_nl.py:200–226` consequently checks only live and initial memories. Expose and test the lagged shell.

2. **Tree implementation differs from frozen B1.** `kvbind_nl.py:367–387,414–420` performs hierarchical score aggregation followed by exhaustive leaf top-K. Frozen `baselines.py:11–13` specifies beam pruning. Document the distinction before attributing B1 efficiency properties to `B_Tree`.

3. **Oracle short-pool semantics differ.** `diag_qwen3b_ceiling.py:162–165` refills from blocked pages to preserve K. Frozen `replay_engine.py:75–80` reduces the `Oold` budget. Preserve the original baseline semantics or explicitly distinguish the two interventions.

## Verified checklist

### Frozen boundaries — PASS

At HEAD `3e3ecbc`:

- `git status -s` reported only untracked paths, including the five audited files.
- `git diff --stat 6b63f81 -- remapkv/ hegelkv/interface.py hegelkv/__init__.py hegelkv/modules/` returned empty.
- `git diff --stat HEAD -- hegelkv/sota_bench/ hegelkv/tests/` returned empty.

**Zero tracked-file modifications detected.**

### Dataset integrity — PASS with qualification

Independent enumeration of the actual case-folded literals in `synth_nl_gen.py:62–214` produced:

| Pool | Train | Val | Test | Pairwise overlap |
|---|---:|---:|---:|---:|
| Domains | 8 | 4 | 4 | 0 |
| Subjects | 16 | 8 | 8 | 0 |
| Slots | 16 | 8 | 8 | 0 |
| Values | 80 | 40 | 40 | 0 |
| Template strings | 52 | 49 | 49 | 0 |

- The requested 50/15/10/15/10 role mixture is implemented in shuffled blocks of twenty. Current questions include multiple implicit formulations (`synth_nl_gen.py:128–136,158–166,188–196,220–222`).
- No forbidden sentinel appeared. Across 5,120 generated episodes, none of 13,339 hard-negative units were incorrectly labeled stale or overwrite.
- Half-open spans and eligible-page overlap weights matched independently counted token ranges. ChatML rendering follows the frozen packer (`synth_nl_gen.py:257–301,379–422`, `datasets.py:186–201,256–263`).

No benchmark ingestion or copied benchmark-specific content was identified. Absolute corpus-wide textual non-overlap remains unverified because the audit scope excluded scanning external datasets.

### Causality, gradients and routing — PASS with noted limitations

- Frozen `mode_w_chunk_wy` and `signed_norm` are imported directly (`kvbind_nl.py:17,190–194`).
- Strict lower-triangular exclusive reads and positive temporal gaps are correct (`kvbind_nl.py:149–160,246–263`).
- Independent future-perturbation probes confirmed invariant write gates, all three memory shells, overwrite logits and supersession prefixes at every tested cut.
- All three variants passed backward checks. FP32 routing with BF16 feature inputs, padded units and empty eligible targets remained finite.
- Stale attenuation and boost signs are correct. The inactive branch produces exactly zero deltas, empty exclusions, `activated=False` and `noop=True` (`kvbind_nl.py:390–421`).
- Partial groups, sparse eligible sets, empty pools and short budgets passed additional uniqueness and budget probes.

### Training isolation and statistics — PARTIAL PASS

Synthetic caching and training have no benchmark data dependency. Only synthetic train and validation shards participate in fitting and checkpoint selection (`train_eval_kvbind_nl.py:112–158,281–329`).

Learned routing receives public features and stock importance exclusively. Evaluator evidence enters later through oracle processing (`train_eval_kvbind_nl.py:62–91,350–402`).

AUROC matched an independent pairwise reference across 1,000 randomized tied-score trials. F1, paired counts and progress increments are correct. The two P0 metrics and missing McNemar test remain outstanding.

### Efficiency and 3B ceiling — STATIC PASS, GPU UNVERIFIED

| Check | Result | Evidence |
|---|---|---|
| Gradient checkpointing defaults off | PASS | `kvbind_nl.py:166–172`, `train_eval_kvbind_nl.py:522` |
| Backbone truncation before device transfer | PASS | `kvbind_nl.py:41–46`, `r6_qwen_adapter.py:157–165` |
| Single-row frozen encoding | PASS | `kvbind_nl.py:119–134`, `diag_qwen3b_ceiling.py:341–351` |
| SM75 bounded attention | PASS by inspection | `kvbind_nl.py:53–63,119–123`, `sparse_qwen.py:246–285` |
| Dynamic late layers and heads | PASS | `diag_qwen3b_ceiling.py:42–43,168–182,549–553` |
| Indexed CUDA allocator guard | PASS | `diag_qwen3b_ceiling.py:534–541` |
| Separate writer/reader lifetimes | PASS | `diag_qwen3b_ceiling.py:390–448,547–548` |
| Prefix release and peak accounting | PASS | `diag_qwen3b_ceiling.py:560–595` |
| Both R6 token digests enforced | PASS | `diag_qwen3b_ceiling.py:300–332,570` |
| Evaluator-oracle flag | PASS | `diag_qwen3b_ceiling.py:262–284` |

The ceiling diagnostic avoids `run_shared_prefix_item`. Independent 36-layer, 16-head CPU checks including excluded pages matched stock KV within `2.69e-7` and single-shot logits within `2.39e-7`.

The indexed-device bug is resolved. The 10.2 GiB allocator limit does not establish a total-process VRAM guarantee. Actual BF16 execution and 16K peak memory on `node007` could not be verified without an accessible GPU.

## Test coverage

**All seven tests contain substantive assertions.** Six executed unchanged on CPU. The seventh passed with in-memory weight transport replacing its filesystem checkpoint round trip to honor the read-only requirement.

The largest missing regression cases are validation metric denominators, unit-versus-page activation, historical oracle chronology, previous-memory snapshots, McNemar output and physical SM75 peak memory.

**Release recommendation:** Correct both P0 validation metrics and rerun synthetic checkpoint selection before accepting Route-B results. No production or frozen files were changed during this audit.

VERDICT: FAIL_P0_2