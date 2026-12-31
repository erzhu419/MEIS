# 1. Verdict

**`FAIL_P0_OPEN` — Two confirmed P0 blockers.**

Wave 4 Pass 1 of 3, audited at `3214209` against the dispatch and Turn 11 ruling.

- **184/184 Wave 4 tests passed.**
- Both P0 findings were reproduced through executable production code paths.
- No unauthorized protected-code modifications were found.
- The audit was read-only. No repository files were modified.

Verification included the pinned Qwen2 tokenizer, a real BGE checkpoint, CPU Qwen smoke runs, generated benchmark episodes, and archived W3 GPU traces. Full-scale pretrained Qwen GPU execution was not performed.

# 2. Checklist

Paths below are relative to `hegelkv/v4/w4/` unless otherwise specified. `aggregate_wave4.py` resides under `workflow/03_meis_v4/w4/`.

| # | Audit item | Status | Exact evidence |
|---|---|---|---|
| 1 | Runtime correctness, numerical safety, denominators, unsupported rows | **FAIL** | `run_path_b.py:395–402`, `aggregate_wave4.py:267–275,391–394,433–437` — duplicated pair denominator. |
| 2 | Selector isolation, prompt spoilers and evaluation leakage | **PASS** | `run_path_a.py:211–245,262–267,375–388,398–406`, `run_path_b.py:239–269,326–344`, `run_path_c.py:466–475,508–514`, `perf.py:168–179`. |
| 3 | Halo visibility and physical retrieval credit | **PASS** | `semantic.py:173–205,225–232`, `run_path_a.py:412–427,466–469`, `tests/v4/w4/test_w4_semantic_path_a.py:310–324`. |
| 4 | R6 payload blindness and digit-4 exclusion | **FAIL** | `contracts.py:219–228`, `run_path_b.py:174–187,227–231`, `postings.py:281–287` — literal digit `4` contributes to B1 scoring. |
| 5 | Equal-total-slack placebos and paired geometry integrity | **PASS** | `contracts.py:191–196,299–319`, `layout.py:47–64`, `run_path_c.py:306–349,364`, `aggregate_wave4.py:181–195`. |
| 6 | W3 IDF parity and genuinely sparse storage | **NOTE** | `postings.py:193–218,237–247,276–288`, `hegelkv/v4/w3/scout.py:49–63,210–216`. Exact CPU parity verified. Historical GPU replay discrepancy documented below. |
| 7 | Serving isolation, p95 suppression, cross-worker schema | **PASS** | `run_path_c.py:76–96,600–613,714–725`, `perf.py:22–35`, `aggregate_wave4.py:546–554,571–574,645–702`. |
| 8 | T6 frozen gates and writes | **PASS** | `t6_read_probe.py:85–102,105–131`, `tests/v4/w4/test_w4_t6_probe.py:114–136`. |
| 9 | Protected mainline, quotient and W3 integrity | **PASS** | `git diff --stat 744ff24` and protected-path diff against `2c5d2fd`. The only modification to an existing file against `744ff24` is `workflow/ROADMAP.md:109–127`. |

# 3. Findings

## P0 — Real-runtime blockers

### P0-01 — Both-world exact accuracy has a doubled raw denominator

**Evidence**

- `hegelkv/v4/w4/run_path_b.py:395–402`
- `workflow/03_meis_v4/w4/aggregate_wave4.py:93–97,267–275,391–394,433–437,877–885`
- Dispatch, `MEIS_v4_Wave4_dispatch.md:12,31`

The runner computes one joint answer outcome per pair and attaches it to both world rows. The cohort reducer subsequently counts those repeated outcomes as independent observations.

The gate reducer already contains the correct pair-level reduction.

**Reproduced failure**

A genuine W3 R6 retained 16K episode, seed 511, B3, K=1, passed through the runner and aggregate reducer.

| Experiment | Cohort output | Gate output | Correct denominator |
|---|---:|---:|---:|
| One pair | 0/2 | 0/1 | 1 |
| Two pairs | 0/4 | 0/2 | 2 |
| Planned 128-pair panel | —/256 | —/128 | 128 |

The percentage remains unchanged for complete pairs. The published raw numerator and denominator are doubled, violating the explicit scientific denominator requirement.

**Minimal surgical fix**

In `aggregate_wave4.py:267–275`, reduce `both_world_exact` through the existing `both_worlds(valid)` helper before computing its rate and raw count. Preserve world-level denominators for the other metrics. Treat incomplete pairs as unavailable.

Add a runner-to-reducer regression test that asserts identical pair counts in the cohort and gate outputs.

### P0-02 — Masked IDF B1 retains the literal digit-4 scoring feature

**Evidence**

- `remapkv/regime2/stage0a_benchmark.py:117`
- `hegelkv/v4/w4/fixture_r6_load.py:203–207`
- `hegelkv/v4/w4/contracts.py:219–228`
- `hegelkv/v4/w4/run_path_b.py:174–187,227–231`
- `hegelkv/v4/w4/postings.py:281–287`
- `tests/v4/w4/test_w4_contracts.py:111–114`
- Turn 11, `12_web_turn11_reply.md:249–265,585–600`

The standard R6 query retains the phrase `active 4-digit code?` after wrapper removal. B1 encodes that query directly. The IDF normalizer includes every distinct query term, including terms absent from the masked archive.

**Reproduced failure**

Using the pinned Qwen2 tokenizer on W3 R6 retained, seed 511, 16K, pair 0, both worlds.

| Measurement | Actual B1 | Remove only digit `4` |
|---|---:|---:|
| Query token ID 19 present | Yes | No |
| Archive document frequency of ID 19 | 0 | 0 |
| Leading page | 143 | 143 |
| Leading score | 0.16430397 | 0.18229882 |
| Top-16 pages changed | — | 0 |

The digit demonstrably changes the numerical retrieval score. The same masked ranking also supplies the K=16 filler pages.

All three payload permutations preserved the tested B1 and B3 selections. No raw payload leakage into `PublicCausalBindingIndex` was observed. This finding is P0 under the audit's explicit prohibition of **any digit-4 feature entering B1**.

**Minimal surgical fix**

Remove the literal numeric feature from the B1-specific retrieval query before tokenization at `run_path_b.py:181`. Apply the same sanitized ranking to K=16 filling. Preserve the original W3 B0 query and reader inputs.

Add a regression test that inspects the actual B1 scoring terms and normalized scores using the standard R6 question.

## P1 — Important non-blocking issues

### P1-01 — Historical W3 GPU survivor parity is not guaranteed

`postings.py:237–247,276–288`, `run_path_c.py:478–482,515–516,542–549`, `hegelkv/v4/w3/scout.py:49–63`.

The sparse scorer matched the regenerated W3 CPU reference exactly across the tested benchmark panels. No hidden dense page-vector allocation was found.

A separate replay uncovered a real historical discrepancy at seed 401, 262144 tokens, pair 14, world 1. Both prefix and question hashes matched.

| Route | Differing selected page |
|---|---:|
| W3 archived `raw_archive` | 342 |
| W3 archived `retrieved_text_contiguous_prefill` | 2016 |
| W3 archived `warm_hybrid` | 2016 |
| Regenerated W3 CPU | 342 |
| W4 serving `idf_D` | 342 |

Archived evidence is in `workflow/03_meis_v4/w3/results_confirm/t7_34_serving_1p5b_r6_retained_idf/result.json:1`, rows 375–377.

The archived W3 arms themselves disagree at a near-tied FP32 cutoff. Since the dispatch permits once-regenerated manifests and the deterministic W3 CPU reference agrees exactly, this does not establish a W4 algorithmic parity P0.

**Recommendation:** Freeze one canonical W3 route per prompt and validate both ranked and physical page IDs before serving timing. Explicitly distinguish historical replay from deterministic regeneration.

### P1-02 — NoLiMa bootstrap uses the wrong clustering unit

`contracts.py:352,374,457`, `aggregate_wave4.py:207–214,330,334,537,611`.

The panel constructor canonicalizes experiment families by removing `Inv`. The reducer bootstraps raw experiment IDs.

The actual inventory contains ten experiment IDs belonging to five families, documented in `workflow/03_meis_v4/w4/00_nolima_inventory.json:9–119`.

This can overstate statistical independence. Canonicalize the bootstrap cluster IDs while preserving original experiment IDs for item matching.

### P1-03 — The frozen retrieval finalist is not carried consistently into confirmation and serving

`run_path_a.py:49–58,566–576`, `aggregate_wave4.py:249–254,306–356,721–725`, `run_path_c.py:246–251,511–514`.

Several legitimate development winners cannot follow a complete confirmation path.

- A3 BM25 is excluded from the promotion reducer.
- A4 no-halo and A6 lack corresponding runnable shuffled arms.
- Losing KU screening candidates can generate missing-confirmation checks.
- Serving hard-codes `A4_bge`.
- `tests/v4/w4/test_w4_aggregate.py:49–75` explicitly permits a ten-item confirmation to pass.

Persist the frozen finalist and its configuration, require the locked confirmation panel, and use that same selector in serving.

### P1-04 — B2 random-record null has an unmatched record budget

`run_path_b.py:206–214,222–232`, Turn 11 `12_web_turn11_reply.md:296–302,591–600`.

B2 samples 16 record pages whenever available. B3 and B4 also consume directive and nonrecord filler slots.

Verified with the pinned Qwen2 tokenizer, seed 511, 16K, pair 0.

| Panel | B2 records | B3 records | B4 records |
|---|---:|---:|---:|
| W3 retained | 16 | 14 | 14 |
| Held-out wording | 16 | 2 | 2 |

Condition the null on the actual selected record count, preserving the remaining nonrecord selection budget.

### P1-05 — Serving promotion applies the native baseline beyond its supported range

`aggregate_wave4.py:231–239,595–615,631–642`, `hegelkv/v4/w3/runtime.py:490–495`.

The reducer compares all ordinary serving candidates against native Full KV. Native execution is unsupported beyond the model's position limit.

Consequently, legitimate 64K and 262K comparisons can leave the overall serving gate incomplete. The dispatch specifies IDF+D and sink-heavy-hitter comparisons at those lengths.

Restrict cold-system promotion to the designated 16K comparisons and report long-context contrasts separately.

### P1-06 — KU oldest-first packing differs from the W3 reference

`contracts.py:484–488,566`, `hegelkv/v4/w3/run_t7.py:305–306`, `tests/v4/w4/test_w4_contracts.py:355–359`.

W4 deducts 128 tokens from every bounded chronological archive. W3 makes that deduction only at 32768.

| Requested length | W3 archive budget | W4 archive budget |
|---|---:|---:|
| 16K | 16384 | 16256 |
| 64K | 65536 | 65408 |

The existing parity test compensates for the discrepancy by passing different budgets.

Restore the original W3 budget for the continuity arm or explicitly designate the reduced-budget policy as a separate comparison.

### P1-07 — Held-out wording provides limited evidence of transfer

`fixture_r6_load.py:189–196`, `state.py:58–65`.

All four held-out directive formulations are explicitly recognized by the linker's regular expressions. This establishes coverage of predefined grammar extensions. It provides limited evidence of generalization to unseen wording.

Freeze an independently authored wording panel after freezing the parser. No prohibited runtime metadata access was established here.

### P1-08 — T6 output can overwrite a prior run

`t6_read_probe.py:246–250`, dispatch `MEIS_v4_Wave4_dispatch.md:7`.

T6 uses `write_text`, allowing a repeated output path to replace an existing result. The other Wave 4 runners use exclusive creation.

Use `open("x")` for T6 output and record a unique run identifier.

## P2 — Minor notes

- `workflow/ROADMAP.md:109–127` is a documentation change outside the three Wave 4 implementation directories. No protected implementation changes were detected.
- No hypothetical artifact-forgery scenarios or formatting issues have been elevated to blockers.

---

**Pass 1 disposition — `FAIL_P0_OPEN`.** Resolve P0-01 and P0-02 before scientific acceptance. Both have localized fixes and independently reproducible regression criteria.