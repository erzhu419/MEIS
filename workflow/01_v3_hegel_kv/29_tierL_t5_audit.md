# Tier-L Forensic Audit — MEIS v3 Task-2

**Decision: NO-GO. Four P0 findings, six P1 findings, and one P2 finding.**

The final-token replay implementation is structurally correct. The principal blockers concern temporal question extraction, causal indexing, evidence measurement, and statistical attribution.

## 1. Audit scope and frozen boundaries

- **HEAD** `082c148faa6a7dd83a2687fb13ea78bdfd22ef05`, matching the pinned relay and matrix.
- All six requested files inspected in full, covering 3,405 source lines.
- `sparse_qwen.py` diff inspected separately, with 169 insertions and 18 deletions.
- Both requested frozen-boundary commands returned **empty diffs with exit status 0**.
- Source hashes remained unchanged throughout verification.

I performed read-only source inspection and isolated, in-memory checks of the text-processing and statistical functions. No files were edited. No CUDA, pytest, or Qwen execution occurred.

## 2. P0 findings

### P0-1 — LongMemEval timestamp wrapper contaminates temporal classification

**Evidence:** `open_domain_policy.py:107–123,205–219`; `datasets.py:256–263`; `test_t5_open_domain.py:54–57,239–247`; `MEIS_T5_Relay.md:177–179`.

The header-removal regex contains:

```python
r"(?im)^\s*Question(?:\s*\(as of [^)]+\))?\s*:\s*"
```

The `[^)]+` expression stops at the weekday's closing parenthesis. LongMemEval uses timestamps containing parenthesized weekdays, as demonstrated by the [official dataset preview](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned).

I reproduced the failure using the exact source functions and a synthetic character tokenizer.

| Question date | Header removed | Classified role |
|---|---|---|
| `2026-04-01` | Yes | `current` |
| `2023/04/10 (Mon) 23:07` | No | `previous` |

Both cases used the identical question, “What is my rent now?”

The trailing instruction is removed correctly. However, the retained leading `as of 2023` matches the previous-role branch before the current-role branch.

**Impact:** Incorrect question embeddings, disabled current-role suppression, reversed context allocation, and corrupted mechanism slices. The existing tests use simplified dates and miss this failure.

### P0-2 — Future markers can retroactively change earlier writes

**Evidence:** `open_domain_policy.py:155–202,394–426`; `test_t5_open_domain.py:141–158`; `MEIS_T5_Relay.md:178–179`.

The parser chooses its segmentation mode by inspecting markers throughout the complete document.

```python
markers = list(_MARKER.finditer(text))
if any(not m[1] or m[1].lower() == "user" for m in markers):
```

I reproduced this counterexample with the extracted source functions.

| History | Earlier rent assertion retained |
|---|---|
| `My rent is $100.\n\nNote: I moved.` | Yes |
| `My rent is $100.\n\nUser: I moved.` | No |

Changing only a future marker deletes an earlier writable assertion.

The IDF counter itself advances incrementally. Its input units nevertheless depend on future text, violating the required causal-write invariant.

This is a demonstrated counterexample for mixed-format histories. Its incidence in the frozen benchmark cohort remains unverified.

### P0-3 — Initial and previous evidence metrics credit incorrect versions

**Evidence:** `datasets.py:245–253`; `replay_engine.py:38–65,207–213`; `aggregate_t5_matrix.py:191–214,358–367`; `MEIS_T5_Relay.md:250`.

The frozen loader unions every nonlatest evidence version into `earlier_evidence_pages`. Both downstream implementations then map `initial` and `previous` to that same union.

Consider three versions A → B → C. A request for the initial value requires A.

If a head attends exclusively to B with mass 0.8 and assigns zero mass to A and C, the implementation reports:

- Initial-role evidence mass of 0.8.
- Initial-role attention margin of +0.8.
- Positive initial-role evidence recall.

The actual requested-version mass is zero.

Independent role labels cannot recover the lost version information. These measurements also feed the stop-loss analysis.

**Impact:** Incorrect role-conditioned mechanism metrics whenever multiple distinguishable historical versions exist.

### P0-4 — Temporal attribution can pass without independent labels or sufficient measured pairs

**Evidence:** `aggregate_t5_matrix.py:111–116,314–349,455–477,604–617`; `MEIS_T5_Relay.md:191,252,264`.

Two defects affect the same attribution gate.

1. `--roles-json` is optional. Without it, the detector grades its own role assignments and can still receive `temporal_attribution=True`.
2. `_read_gain()` discards undefined paired margins, while the power check counts every activated question.

I exercised `_decision()` with synthetic inputs satisfying the other numerical thresholds.

| Activated current items | Defined paired margins | Attribution | Underpowered |
|---:|---:|---|---|
| 9 | 9 | False | True |
| 10 | 10 | True | False |
| 10 | 1 | **True** | **False** |

All three cases used detector-derived roles without an independent role file.

The final case demonstrates a false-positive mechanism certification. A provisional-label disclosure does not prevent the positive gate.

## 3. P1 and P2 findings

| ID | Finding | File:line evidence |
|---|---|---|
| **P1-1** | **Temporal version selection is incomplete.** A globally highest-scoring older pair can supersede a more recent valid revision. Dated questions map to `previous` without resolving session dates. Unresolved matching pronouns can also authorize suppression. | `open_domain_policy.py:190–198,212–213,334–364,426–448,485–496,538–548`; Relay `189–191` |
| **P1-2** | **Mixed-page and local-support telemetry is incomplete.** Earlier shared pages disappear before span clipping. KU clipping uses evidence-session intervals, and local support is represented by page counts without measured lost attention mass. The session approximation is disclosed. | `replay_engine.py:38–65,369–379`; `aggregate_t5_matrix.py:633–639`; Relay `250–252` |
| **P1-3** | **Evaluator isolation falls short of literal relay requirements.** Evidence masks are constructed before generation and passed into the same-process attention implementation. No path from those masks into ranking, activation, logits, or V multiplication was found. | `replay_engine.py:347–364,392–407`; `sparse_qwen.py:350–372`; Relay `252,288` |
| **P1-4** | **Prefix hashing omits independently allocated Quest tree bounds and captured unit summaries.** Such state could change without affecting the digest. No actual mutation was identified. | `sparse_qwen.py:65–74,87–109,157–185,628–641`; `test_t5_open_domain.py:112–120` |
| **P1-5** | **Failed R6 reports can survive aggregation.** The runner writes failed reports before raising. The aggregator verifies consistency of mismatch lists without requiring empty code mismatches or successful R6 reports. Its public validity gate can remain true. | `run_t5_matrix.py:385–394,443–450`; `aggregate_t5_matrix.py:428–452,459–472,653–657` |
| **P1-6** | **Oold has an explicit short-archive failure.** It raises when excluding earlier pages leaves fewer than the original effective K. Historical KU metadata gives minimum residual pools of 60 and 188 pages, so the archived cohorts have adequate capacity. | `replay_engine.py:73–78,366`; `test_t5_open_domain.py:287–306`; `lme_oracle_ceiling_v2_8k.json:6112–6115`; `lme_oracle_ceiling_v2_16k.json:6417–6420` |
| **P2-1** | **Changed-slate reporting needs a reference label.** QD changes are measured against S's static slate. Consequently, an inactive QD identical to Q can still report changed slates. The underlying reference follows the implementation brief. | `replay_engine.py:166–169,367–368,405–407`; `aggregate_t5_matrix.py:242–243,642–651` |

## 4. Verified implementation properties

### Annotation blindness and routing

| Requirement | Result | Evidence |
|---|---|---|
| Forbidden annotation fields absent from policy | **PASS** | `open_domain_policy.py:17–69,394–496`; full-file identifier inspection |
| No benchmark entity or answer lexicons | **PASS** | `open_domain_policy.py:223–259,307–331` |
| Incremental IDF arithmetic | **PASS**, subject to P0-2 | `open_domain_policy.py:367–375,400–409,426,473–482` |
| Oracle-specific routing separated from policy | **PASS** | `replay_engine.py:68–113,397–398` |
| Evaluation masks cannot trigger deployable replay | **PASS** | `replay_engine.py:244–255,355–364,386–407` |
| Exact native ranking on inactivity | **PASS** | `open_domain_policy.py:499–514,525–530,610–616`; `replay_engine.py:384–391,422–428` |
| RX preserves pair, activation, gate and budget | **PASS** | `open_domain_policy.py:538–548,617–626` |
| RC symmetric initial allocation and zero attenuation | **PASS** | `open_domain_policy.py:547,591–603,620–622` |
| QD restricted to reachable decode leaves | **PASS** | `sparse_qwen.py:91–121,437–440,453–481`; `open_domain_policy.py:629–645`; `replay_engine.py:124–148` |

RC redistributes unused neighbor capacity when one side lacks eligible neighbors. QD constructs context sets from public unit metadata without rescoring pruned archive KV.

Onear and Orand always replay their own evaluator-only interventions, as explicitly required by `MEIS_T5_Relay.md:219` and `MEIS_T5_matrix.json:56–58`. Oold retains the dense prompt.

### Final-prompt replay and RoPE

**Result: PASS by source inspection.**

| Invariant | Evidence |
|---|---|
| Exactly one final KV row removed from every layer | `replay_engine.py:224–229` |
| Replay receives only `question[-1:]` | `replay_engine.py:259–265` |
| Absolute position equals prefix length + question length − 1 | `sparse_qwen.py:529–545,570–580`; `replay_engine.py:259–265` |
| RoPE applied using the supplied absolute coordinates | `sparse_qwen.py:547–558,643–652` |
| Replay uses `d=0` | `replay_engine.py:403–407` |
| Replayed argmax becomes the first generated token | `replay_engine.py:268,281–292` |
| Aligned probe consumes S's first token in a separate cache | `replay_engine.py:271–279` |
| KV concatenation cannot mutate the shared prompt views | `sparse_qwen.py:453–459` |
| All deployable arms share one unexcluded prefix | `replay_engine.py:335–346` |
| A and D inherit S's exact first-token logits | `replay_engine.py:263–270`; `aggregate_t5_matrix.py:133–143` |

No double append, earlier-token truncation, position shift, or aligned-probe trajectory contamination was identified.

### Exact budgets

**Result: PASS for the locked matrix, subject to P1-6.**

- Static shape, uniqueness and eligibility checks occur at `open_domain_policy.py:506–514`.
- Witness deduplication, neighbor reservation and exact backfill occur at `open_domain_policy.py:570–607`.
- Quest validates every recorded dynamic selection at `replay_engine.py:116–158`.
- Aggregation independently checks each active layer, 12 heads, cardinality and eligibility at `aggregate_t5_matrix.py:93–110`.

## 5. FP32 telemetry and memory safety

**Result: Core arithmetic passes. Measurement semantics have the limitations above.**

- `sparse_qwen.py:327–350` combines sink, local, online and selected remote scores before a single FP32 softmax.
- `sparse_qwen.py:351–366` computes remote and evidence masses before multiplication by V at lines `367–371`.
- `replay_engine.py:161–206` reduces layers 20–27 and heads 0–11 to item-level means, including per-head comparison minima and mass-conservation checks.
- `aggregate_t5_matrix.py:111–116,222–228,254–276` validates 96-head events and performs statistics at question level.
- `sparse_qwen.py:240–279` preserves the SM75 chunked causal prefill path.
- `sparse_qwen.py:203–215,474–489,607–641` retains bounded pooled summaries and final-event reductions. No persistent full-history hidden-state or attention-history tensor was identified in the new capture path.

The runner enforces BF16 and a memory allocator cap at `run_t5_matrix.py:459–479`. Actual 16K peak memory and hardware-specific numerical behavior remain unverified.

## 6. R6 parity and deterministic state control

### `r6_parity` — PASS by source inspection

`run_t5_matrix.py:260–312` constructs one `PrefixState` per world and passes it to Oracle and all three B1 checkpoints.

The implementation verifies:

- Effective forced-page equality after eligibility filtering.
- Identical reader prompts and unchanged prefix digests.
- First-logit differences, generated token-ID differences, extracted codes and exact scores.
- The paired generation discrepancy bound.
- Empty `code_score_mismatch_worlds` on matched routes.

Evidence: `run_t5_matrix.py:229–257,279–294,369–388,438–450`.

Each generation constructs a fresh `_Online` cache at `sparse_qwen.py:709–720`.

The runner enforces the intended parity condition. Actual parity results have not been established by this audit.

### `r6_state_control` — PASS by source inspection

The public parser matches the frozen test generator.

| Property | Evidence |
|---|---|
| Registry, vault directory and operative notice grammar | `run_t5_matrix.py:165–189`; `stage0a_benchmark.py:88–93,117–139,419–425` |
| Payload rows skipped before decoding | `run_t5_matrix.py:206–226` |
| No gold-page or private-answer access in dictionary routing | `run_t5_matrix.py:172–203,206–226` |
| Dictionary state serialization and explicit parse accounting | `run_t5_matrix.py:191–203,445–447` |
| Neutral and swapped interventions | `run_t5_matrix.py:315–352,390–394` |
| Redaction guard and control tests | `test_t5_open_domain.py:345–382` |

The byte charge measures compact serialized dictionary storage. Parse operations are explicitly defined as regex scans plus parsed records, with lookups recorded separately. These are reproducible logical cost measures.

## 7. Aggregator statistics and frozen gates

| Check | Result | Evidence |
|---|---|---|
| Exact conditional two-sided McNemar | **PASS** | `aggregate_t5_matrix.py:33–36,254–268` |
| 10,000 paired question bootstrap repetitions | **PASS** | `aggregate_t5_matrix.py:30,39–56,269–273` |
| Seed 41028 | **PASS** | `aggregate_t5_matrix.py:30,41` |
| Complete shard, arm and index coverage | **PASS** | `aggregate_t5_matrix.py:119–188` |
| Numeric NaN/Inf rejection | **PASS** | `aggregate_t5_matrix.py:59–67` |
| Common 75-question cohort | **PASS** | `aggregate_t5_matrix.py:183–187,482–483` |
| Primary 16K and ordered 8K thresholds | **PASS** | `aggregate_t5_matrix.py:328–345` |
| Alternative quality and NoLiMa safety | **PASS** | `aggregate_t5_matrix.py:293–304,333–335` |
| Temporal attribution | **FAIL — P0-4** | `aggregate_t5_matrix.py:336–349` |
| Role-conditioned stop-loss measurements | **FAIL — P0-3** | `aggregate_t5_matrix.py:358–379` |

Independent arithmetic verification covered all 5,151 possible discordance splits with 0–100 discordant items. Every McNemar result matched the exact probability-order binomial calculation.

The seeded bootstrap matched the companion `MEIS_T5_recheck.py:16–25` percentile convention. Synthetic `NaN`, positive infinity, negative infinity and overflowing numeric JSON inputs were rejected.

The manifest independently resolves to **34 arm-length cells, 353 item prefixes, and 2,836 generations**, with complete modulo-four shard assignments, matching `MEIS_T5_matrix.json:664–671`.

## 8. Release recommendation

Block the locked experimental wave until all four P0 findings are resolved and regression-tested. Prioritize the production timestamp parser because it directly changes the deployed routing treatment.

The existing nine tests provide useful coverage of replay, budgets, annotation permutation, and redaction. They do not establish production-format temporal parsing, mixed-format causal invariance, multiversion evidence correctness, or independent attribution-gate validity.

VERDICT: FAIL_P0_4