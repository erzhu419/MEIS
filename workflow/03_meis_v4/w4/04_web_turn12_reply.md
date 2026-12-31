03_web_turn12_wave4_dossier.md文档02_wave4_final_scoreboard.md文档

[Repository Context: Repo: [https://github.com/erzhu419/MEIS](https://github.com/erzhu419/MEIS) | branch: meis-v4-deep-exploration | commit: 1921135938ded9cfe2b64ea655dbd03a2107c58b | verified: https://github.com/erzhu419/MEIS/commit/1921135938ded9cfe2b64ea655dbd03a2107c58b]

Turn 12 update for MEIS v4 (branch `meis-v4-deep-exploration`, pushed HEAD `1921135`, continuing our canonical `meis-v3-hegel-kv-gpt` thread right after Turn 11). Complete Wave 4.1 + 4.2 execution is DONE (73/73 run JSONs, 33,292 ok rows + 512 expected 64K physical C/Y unsupported_pos_limit rows, 0 unexpected issues, 0 NaN/Inf, 7/7 isolated Path C bundles verified single gpu_uuid, 0 diff vs 744ff24 on protected boundary, node007 excluded). Please read both attached Markdown files carefully: (1) `03_web_turn12_wave4_dossier.md` and (2) `02_wave4_final_scoreboard.md`. Answer all 4 questions in Section 3 boldly, mechanistically, and honestly — including explicit module keep/prune/default rulings and a concrete, strictly falsifiable Wave 5 design (exact arms, gates, and budget excluding node007). Keep paper writing OFF. Respond strictly in English.

# MEIS v4 — Turn 12 research ruling

**Approve one final, focused Wave 5. Graduate B3 public binding into the flagship core. Make sparse associative retrieval the primary remaining research direction. Retire suffix replay, learned gap scheduling, early-layer MaxSim and T6. Keep paper writing OFF.**

I read both attachments, processed all 1,784 lines of the detailed scoreboard, and inspected the decision-critical implementations at [commit 1921135](https://github.com/erzhu419/MEIS/commit/1921135938ded9cfe2b64ea655dbd03a2107c58b).

My assessment is that Wave 4 has uncovered something scientifically more interesting than the original retrieval-speed objective.

> **Once the correct memory address has been resolved, presenting additional evidence can substantially impair the reader. The optimal reconstruction budget depends on the certainty of the resolved address.**

This should become the central organizing hypothesis for Wave 5.

## Engineering deliverables

- MEIS_v4_Wave5_dispatch.md — complete implementation protocol, experimental arms, mathematical operators, independent confirmation design, ten-worker ownership and GPU allocation.
- MEIS_v4_W5_readback.py — CPU-only scoreboard and raw-trace diagnostic. I tested the scoreboard mode against your actual attachment and the raw-trace join against synthetic positive and negative test cases. The individual Wave 4 result JSONs were unavailable at the corresponding committed results path, so their exact cross-arm intersections remain unverified.

---

# Q1. Final module rulings

## 1.1 Lock the architecture

**MEIS-Reconstruct should become a dual-path archival memory system with resolution-dependent reconstruction.**

Ambiguous, revoked and unauthorized structured bindings require explicit handling. They must never silently resolve to the first available record.

### Final decision matrix

| Module | Ruling | Reason |
| --- | --- | --- |
| Raw authorized token archive | **LOCK** | Enables reconstruction beyond the native context limit |
| B3_public_binding, K=1 | **GRADUATE — flagship core** | Near-perfect structured memory resolution |
| A3_bm25 | **DEFAULT lexical router** | Strongest simple long-history KU implementation |
| A7_assoc_expand | **GRADUATE as associative branch** | Strongest lightweight candidate for indirect evidence |
| A2_idf | **KEEP as inexpensive reference** | Excellent ingestion efficiency and strong fixed-pack behavior |
| A4_bge | **KEEP as optional dense challenger** | Valuable complementary proposal coverage |
| A4_bge_nohalo | **KEEP for diagnosis** | Strong 64K candidate-generation result |
| A5_bm25_bge_rrf | **PRUNE current implementation** | Unconditional ranking fusion introduces interference |
| A6_8lex_8bge | **PAUSE** | Hard allocation lacks query-dependent justification |
| A9_shortlist_maxsim | **RETIRE** | Matched query shuffle produces essentially identical retrieval |
| D | **DEFAULT generic serving layout** | Simplest bounded layout, competitive measured performance |
| Gsafe | **KEEP — B3 default and reference** | Validated B3 configuration and bounded geometry |
| C, Y, X64, Y64 | Diagnostic only | Remaining value is mechanistic |
| suffix_18 | **RETIRE** | Failed both quality and amortized latency |
| local_block_layer2_adapt | **RETIRE from mainline** | Insufficient quality and unfavorable scaling |
| T6 | **PERMANENTLY CLOSE** | Both write-strength and read-address interventions failed |

The geometry decision is deliberately asymmetric. Retain the tested Gsafe configuration for B3. Use D for new generic deployment experiments, with a frozen paired comparison against Gsafe.

There is insufficient evidence for universal D superiority.

---

## 1.2 B3 has delivered a stronger finding than the 41/41 gate PASS

I aggregated the six retained standard and density cells that contain both K=1 and K=16 results.

| Retained condition | B3 K=1 both-world | B3 K=16 both-world | K=16 active + directive |
| --- | --- | --- | --- |
| Standard 16K/32 | **128/128** | 59/128 | 256/256 |
| Standard 64K/32 | **127/128** | 61/128 | 256/256 |
| Load 64K/32 | **64/64** | 39/64 | 128/128 |
| Load 64K/128 | **64/64** | 48/64 | 128/128 |
| Load 262K/128 | **64/64** | 49/64 | 128/128 |
| Load 262K/512 | **64/64** | 52/64 | 128/128 |
| **Descriptive total** | **511/512** | **308/512** | **1,024/1,024** |

That is:

- **99.80% versus 60.16%** both-world accuracy.
- **39.65 pp deterioration** after expanding the evidence budget.
- Perfect delivery of the active record and directive under K=16.
- Only **15 of 237 incorrect K=16 world predictions** copied the designated stale answer.

These totals are descriptive across repeated benchmark conditions. They should not be treated as one independently sampled 512-pair population.

Nevertheless, the direction is exceptionally consistent.

### The mechanistic interpretation

Wave 3 established that missing contextualization can prevent a frozen reader from recovering the correct information.

Wave 4 establishes that **excess contextualization can also impair recovery after successful address resolution.**

These observations motivate an optimization objective of the form

$$
S^*(q)=
\arg\max_{S\subseteq\mathcal A}
\left[
P_\theta(\text{correct}\mid q,S)
-\lambda C(S)
\right].
$$

Crucially, the first term need not increase monotonically with $|S|$.

This is where the original MEIS philosophy becomes particularly valuable. A memory system should determine when its address is sufficiently resolved to stop gathering evidence.

### Two boundaries on B3's graduation

The [public binding parser](https://github.com/erzhu419/MEIS/blob/1921135938ded9cfe2b64ea655dbd03a2107c58b/hegelkv/v4/w4/state.py#L46-L72) explicitly recognizes the four [held-out fixture constructions](https://github.com/erzhu419/MEIS/blob/1921135938ded9cfe2b64ea655dbd03a2107c58b/hegelkv/v4/w4/fixture_r6_load.py#L189-L196).

Therefore:

- The wording results demonstrate robust resolution within the supported grammar.
- The 512-record experiment establishes record-density scalability. The fixture still contains only two project entities.

B3 earns flagship status as a **payload-blind, schema-aware causal memory resolver**. General natural-language update extraction remains a separate research problem.

The previous Turn 11 payload concern is now resolved empirically as well. Your [real-Qwen 16K trace join](https://github.com/erzhu419/MEIS/blob/1921135938ded9cfe2b64ea655dbd03a2107c58b/workflow/03_meis_v4/w4/00_r6_trace_join_3b_16k.json) confirms all 32 original IDF routes changed under payload permutation, with selection probabilities of 98.85% versus 15.38% for records containing versus lacking digit 4.

B3 eliminates that dependence while retaining correct addressing.

---

## 1.3 A3 versus A7 versus BGE

The KU results support a relatively clear allocation.

| KU policy, 1.5B | A2 IDF | A3 BM25 | A7 expansion |
| --- | --- | --- | --- |
| Fixed 16K | 42/78 | 42/78 | 41/78 |
| Newest 16K | 22/78 | **25/78** | 24/78 |
| Newest 64K | 30/78 | **43/78** | **43/78** |
| Full authorized history | 24/78 | **36/78** | 34/78 |

A7's newest-64K gain over A2 consists of **13 fixes and zero regressions**. Its full-history gain consists of 13 fixes and three regressions.

There is also a useful nuance. A3 obtains 43/78 on newest-64K with 71/78 latest-evidence touches, yet falls to 36/78 on full history despite 72/78 latest-evidence touches.

This independently reinforces the B3 observation that evidence presentation and competition matter after retrieval succeeds.

The full-history policy processes variable-length histories under the 262K archive budget. It should be distinguished from a fixed 262,144-token benchmark.

### Serving choice

I would promote A3 as the general lexical branch, with A7 activated under insufficient lexical support.

However, A3 changes content filtering and prompt-wrapper handling relative to A2. Add one content-matched IDF control before attributing the entire improvement to BM25's term-frequency normalization.

---

## 1.4 Serving and donor decisions

The cleanest demonstrated systems result is currently KU.

| 1.5B KU 16K | Full KV | IDF + D |
| --- | --- | --- |
| Answer accuracy | 41/78 | **44/78** |
| Cold TTFT | 897.0 ms | **123.7 ms** |
| Cold TTFT p95 | 906.7 ms | **131.2 ms** |
| Cold 32-token latency | 1372.9 ms | **624.6 ms** |
| Peak VRAM | 4240 MiB | **3101 MiB** |
| Packed KV | 444.5 MiB | **43.8 MiB** |

That establishes a meaningful measured efficiency frontier.

NoLiMa's semantic serving branch achieves 3.54× TTFT improvement but only **1.46×** cold 32-token improvement, narrowly missing the original 1.5× threshold. Preserve the original FAIL.

For suffix_18, the full-context donor takes 837.8 ms at $Q=8$, against 768.8 ms fresh. The segmented donor takes 1202.3 ms. Both reduce item accuracy.

**Retire both.** The controlled replay acceleration was real, but it failed to translate into the integrated operating regime.

---

# Q2. The single highest-leverage Wave 5 experiment

## 2.1 Build adaptive sparse retrieval with genuinely new associative proposals

An important implementation finding changes the proposed experiment.

**A7 already combines A3-style original-query BM25 with expansion-only BM25 through reciprocal rank fusion.**

See [expansion.py, lines 177–195](https://github.com/erzhu419/MEIS/blob/1921135938ded9cfe2b64ea655dbd03a2107c58b/hegelkv/v4/w4/expansion.py#L177-L195).

Fusing the final A7 ranking with A3 again would double-count the original lexical evidence.

More importantly, the existing candidate lists impose hard upper bounds.

### Oracle ceilings derived from your scoreboard

| NoLiMa panel | Best possible switch between current A3/A7 top-16 lists | Perfect reranking of A7's 64 proposals | Upper bound on A3∪A7 64-proposal hits |
| --- | --- | --- | --- |
| 1.5B 16K confirmation | **37%** | **51%** | 73% |
| 3B 16K confirmation | **35%** | **50%** | 72% |
| 1.5B 64K stress | **28%** | **30%** | 32% |

The union ceilings assume completely disjoint hits. Actual ceilings can be lower.

**A confidence gate alone cannot achieve the requested 60% target. New candidate support is mandatory.**

That is the decisive architectural conclusion for Wave 5.

## 2.2 Proposed operator — Archive-conditioned associative expansion

The current implementation takes the top 256 next-token candidates before applying the archive filter and retains up to 12 informative cues. It uses the calculated log-lifts for cue selection, then discards their magnitudes during BM25 scoring.

See [expansion.py, lines 31–70](https://github.com/erzhu419/MEIS/blob/1921135938ded9cfe2b64ea655dbd03a2107c58b/hegelkv/v4/w4/expansion.py#L31-L70).

I recommend three surgical changes.

### Upgrade A — Preserve association strength

For each frozen probe $j$, compute

$$
u(t)=\max_j
\sqrt{\frac{p_j(t\mid q)}
{\max_v p_j(v\mid q)}}
\left[
\log\frac{p_j(t\mid q)}{p_j(t\mid\varnothing)}
\right]_{0}^{8}.
$$

Apply the archive vocabulary mask before final truncation.

Keep 24 positive novel terms, merge spelling/token-boundary variants, and exclude original lexical terms.

Build the associative score through weighted postings:

$$
E_1(p,q)=
\sum_{t\in T(q)}
\frac{u(t)}{\max_v u(v)}
\operatorname{BM25}_t(p).
$$

This preserves the information already computed by the frozen model and avoids elevating extremely improbable tokens solely through large likelihood ratios.

### Upgrade B — One bounded second associative step

For each of the two existing prompts, take the best two first-token associations **before archive filtering**.

These four prefix tokens may represent latent intermediates absent from the archive.

Run one additional batched continuation:

$$
q\rightarrow z_i\rightarrow t_{ij}.
$$

Score each continuation against a neutral prompt conditioned on the same prefix. Admit up to four informative terms per prefix. Weight the second-hop terms by the geometric mean of the normalized first-hop and second-hop association strengths.

Merge with $E_1$, cap at 32 terms, and call the result $E_2$.

No third pass. No generated answer feedback. No extra archive encoder.

This is my highest-upside architectural recommendation.

### Upgrade C — Calibrate lexical support through co-location

A simple maximum-IDF gate can be dominated by one rare but irrelevant token.

Instead, calculate whether the observed concentration of query terms on a page exceeds an accidental-overlap reference.

For each of 31 trials, independently rotate each query term's posting contributions across eligible page coordinates, preserving the term's frequency distribution.

$$
p_L=
\frac{
1+\sum_{b=1}^{31}
\mathbf 1[\max_p L_b(p)\geq\max_p L(p)]
}{32}.
$$

Declare strong lexical support when:

- At least two distinct content words co-occur on the leading lexical page.
- $p_L\leq 2/32$.

Treat this as a routing heuristic whose effectiveness must be tested.

The primary policy becomes

$$
s(p)=
\begin{cases}
L(p),&\text{strong lexical evidence},\\[2mm]
\widehat E_2(p)+0.15\widehat L(p),
&\text{weak lexical evidence}.
\end{cases}
$$

Here hats denote maximum-normalized positive scores, with empty channels contributing zero.

Strong lexical queries bypass expansion completely.

## 2.3 One confirmed implementation issue in the old fusion

There is an inexpensive, important repair.

[postings.py:103–104](https://github.com/erzhu419/MEIS/blob/1921135938ded9cfe2b64ea655dbd03a2107c58b/hegelkv/v4/w4/postings.py#L103-L104) returns every eligible page, including zero-score pages, with ties broken by physical page ID.

The [dense fusion implementation](https://github.com/erzhu419/MEIS/blob/1921135938ded9cfe2b64ea655dbd03a2107c58b/hegelkv/v4/w4/semantic.py#L50-L73) receives page IDs without their lexical scores.

Consequently, A5 can assign reciprocal-rank credit to arbitrary zero-BM25 pages. A6 can reserve lexical slots for unsupported pages.

A7's own score-aware RRF avoids positive credit for zero-score terms.

**Fix this before testing another fusion policy.** Pass positively supported rankings into fusion. Account for any neutral budget padding separately.

Also repair the shuffled controls:

- Derange expansion logits before filtering against the recipient archive.
- Match the count and document-frequency distribution of negative-control cues.
- Compare no-halo against no-halo shuffle.
- Compare split allocation against split-allocation shuffle.

The current A8 deranges expansions after source-archive filtering, which can artificially weaken the negative control. The current A6 hit@64 also inherits A5's proposal pool.

These details affect interpretation of the mechanisms, while leaving the reported raw accuracy outcomes intact.

---

# Q3. Why the halo reversed, and why retrieval and answer accuracy disagree

## 3.1 The strongest halo explanation is a combination of boundary effects and distractor competition

| NoLiMa | BGE halo | BGE no halo | Difference |
| --- | --- | --- | --- |
| 16K development hit@16 | 54% | 53% | +1 pp |
| 16K placement confirmation hit@16 | 42% | 29% | +13 pp |
| 64K stress hit@16 | 16% | 23% | −7 pp |
| 64K stress hit@64 | 41% | 52% | −11 pp |

I see three plausible mechanisms.

**Boundary rescue.** A halo can recover semantics when the relevant phrase spans two pages.

**Wrong-page attribution.** The halo can reveal evidence belonging to an adjacent page, but the retrieval score is assigned to the central page. The reader may never receive the actual evidence.

**Long-context competition.** A 96-token semantic window dilutes the distinctive content of its central 64 tokens. With approximately four times as many competing pages, the relevant page can fall further down the extreme-score ranking.

There is an unusually informative numerical clue in the scoreboard. The mean random-hit probability is 0.080049 on the 16K confirmation panel and 0.0158168 at 64K. Under the approximate eligible-page counts, these are consistent with a meaningful fraction of two-page needles at 16K and predominantly single-page needles at 64K.

The [panel implementation](https://github.com/erzhu419/MEIS/blob/1921135938ded9cfe2b64ea655dbd03a2107c58b/hegelkv/v4/w4/contracts.py#L415-L470) also uses different sampling procedures for fresh confirmation and stress.

Therefore the existing crossover cannot identify a pure length effect.

### Exact inexpensive falsifier

Use 100 matched base instances and cross:

- Length 16K/64K.
- Needle centered/boundary-split.
- Halo 0/16.
- Genuine/shuffled query.

Preserve the question, needle, book, surrounding ±96 tokens and page alignment when extending the archive.

Record gold-page rank, neighbor-only capture, complete physical coverage and adjacent duplicates.

If halo introduces at least 5 pp additional neighbor-only misses, implement center-aware rescoring. If its advantage concentrates on split needles, restrict halo use to boundary repair.

Otherwise retire halo adaptation.

## 3.2 SnapKV's high retrieval recall exposes a reader bottleneck

A direct comparison on the matched 1.5B confirmation panel is revealing.

| Selector | Hit@16 | Complete physical evidence | Correct answers | Minimum complete-but-wrong |
| --- | --- | --- | --- | --- |
| SnapKV | 74 | 63 | 8 | **55** |
| Quest-HierTree | 66 | 59 | 10 | **49** |
| A4 BGE | 42 | 36 | 5 | **31** |
| A7 expansion | 35 | 26 | 6 | **20** |

The last column is a rigorous lower bound calculated from the marginal counts.

Even if every correct SnapKV answer came from the fully covered subset, at least 55 of its 63 fully covered questions remained incorrect.

This is a serious reader limitation or presentation-interference problem.

One correction to the comparison in the question: SnapKV's 8/100 was measured with 1.5B. A7's 10/100 was measured with 3B. The matched 1.5B comparison is 8/100 versus 6/100.

The available results support A7's promise. They do not establish an answer-quality victory over SnapKV at matched reader scale.

### Decisive reader intervention

For 100 matched questions, cross each frozen route manifest with both Qwen readers.

Then evaluate:

1. Original selected evidence.
2. Forced complete evidence replacing the lowest-ranked distractors at unchanged K.
3. Forced evidence plus neutral filler at unchanged K.
4. Forced evidence alone.

Report

$$
P(\text{answer}\mid\text{full evidence}),
\qquad
P(\text{answer}\mid\text{incomplete evidence})
$$

and compare selectors over their common fully covered subset.

The current [reader scoring code](https://github.com/erzhu419/MEIS/blob/1921135938ded9cfe2b64ea655dbd03a2107c58b/hegelkv/v4/w4/run_path_a.py#L398-L432) already records the relevant conditional metrics in individual traces.

A striking result would be B3's minimal-presentation effect replicating on open-domain evidence.

## 3.3 Ranking the three proposed upgrades

| Rank | Candidate | Ruling |
| --- | --- | --- |
| 1 | Bounded two-step associative expansion | **GO — primary innovation** |
| 2 | Calibrated lexical co-location gate | **GO — integrate into primary** |
| 3 | Dense plus expansion fusion without original lexical votes on weak queries | Conditional challenger |
| 4 | Maximum-IDF-only gate | Ablation |
| 5 | Unbounded iterative expansion | Reject for Wave 5 |

A dense rescue branch is justified only when its actual measured union with the proposed sparse expansion retrieves materially different evidence.

---

# Q4. One final Wave 5 execution plan

## 4.1 Track 9A — Adaptive sparse retrieval

### Exact arms

| Arm | Intervention |
| --- | --- |
| S0 | Original A2 IDF |
| S1 | Content-matched IDF |
| S2 | A3 BM25 |
| S3 | Original A7 |
| S4 | Original expansion-only |
| S5 | Weighted one-step expansion + calibrated gate |
| **S6** | **Weighted two-step expansion + calibrated gate** |
| S7 | S6 with maximum-IDF-only gate |
| S8 | S6 with recipient-matched shuffled associations |
| S9 | S6 without lexical contribution on weak queries |
| D0 | BGE halo/no-halo with matched controls |
| D1 | Conditional dense + E2 fusion |

Freeze **S6** as the prospective primary candidate.

### Exact graduation gates

| Endpoint | Required result |
| --- | --- |
| Fresh NoLiMa 16K hit@64 | ≥150/200 |
| Hit@16 | **≥120/200** |
| Full physical coverage | ≥100/200 |
| contains_ci | ≥20/200 |
| Hit improvement over S8 | ≥10 pp |
| Hit improvement over original A7 | ≥5 pp |
| Family consistency | Positive in ≥4/5 base families |
| KU newest 16K, newest 64K, full history | Strict net improvement over A2 on each |
| KU versus A3 | At most two net losses per policy |
| KU F1 collateral versus A2 | ≤0.01 |
| 16K median ingestion | ≤160 ms |
| Batch-one routing | ≤33 ms |
| Extra dense page index | **0 bytes** |

Require improvement on fixed-pack 16K too before claiming superiority under both 16K protocols. Keep this continuity endpoint distinct from the new chronological packing policy.

**Stop rule:** If S6 obtains less than 60% candidate recall@64 on the combined existing 16K development panels, terminate its expensive generation sweep. No subsequent reranker confined to that pool can recover the target on those panels.

Activate D1 only when measured E2+BGE proposal union reaches at least 75% and BGE contributes at least 10 pp of unique additional support. D1 occupies a separate resource category.

---

## 4.2 Track 9B — Integrated B3 serving and minimal reconstruction

This is the highest-probability Wave 5 victory.

### A critical latency correction

The reported B3 route time is extremely small. Its current ingestion time is substantial.

| B3 K=1 | Median ingestion | Median routing |
| --- | --- | --- |
| Standard 16K/32 | **127.94 ms** | ~0.12 ms |
| Standard 64K/32 | **519.90 ms** | ~0.12 ms |
| Load 262K/512 | **1992.68 ms** | 0.115 ms |

At 16K the current scanner leaves only 52 ms for every other cold operation under the requested 180 ms target.

At 262K, ingestion alone needs an 11.1× improvement even with a hypothetical zero-cost reader.

The [current scanner](https://github.com/erzhu419/MEIS/blob/1921135938ded9cfe2b64ea655dbd03a2107c58b/hegelkv/v4/w4/state.py#L95-L120) performs page normalization and individual token decoding through Python.

### Implement FastPublicBindingIndex

- Cache tokenizer-ID to masked lexical-piece mappings.
- Scan complete visible runs with bounded cross-page carry.
- Build a direct (entity, role) hash index.
- Maintain current and initial bindings plus the information necessary for revocation.
- Resolve the unique permitted address without rescanning archive headings.
- Preserve original physical token offsets for reconstruction.
- Require exact parity against the existing parser on every existing fixture.

Integrate this inside the isolated Path C session's [preparation, routing and reader construction](https://github.com/erzhu419/MEIS/blob/1921135938ded9cfe2b64ea655dbd03a2107c58b/hegelkv/v4/w4/run_path_c.py#L430-L525).

### Quality matrix

| Dataset | Pairs | Primary arms |
| --- | --- | --- |
| Retained 16K/32 | 128 | Full, masked IDF, B3-Gsafe, B3-D, B3-K16, shuffled |
| Retained 64K/32 | 128 | Same supported arms |
| Retained 262K/512 | 64 | Same supported arms |
| Evicted 16K/64K/262K | 64 each | Captured, erased, swapped |
| Multi-project stress | 16 archives | 32 scored queries per archive |

For multi-project stress vary the number of entities independently of the vault inventory.

The existing [shared-archive benchmark](https://github.com/erzhu419/MEIS/blob/1921135938ded9cfe2b64ea655dbd03a2107c58b/hegelkv/v4/w4/run_path_c.py#L616-L667) uses unscored direct-record or continuation questions. Wave 5 should use scored project-resolution questions, including current and historical intent.

### Minimal reconstruction falsifier

On 64 retained pairs per selected length, compare:

| Arm | Presented evidence |
| --- | --- |
| M1 | Correct linked payload only |
| M2 | Payload + directive |
| M3 | M2 + 14 neutral pages |
| M4 | M2 + 14 competing records |
| M5 | Same as M4 with competing digit payloads masked |

Keep the K=16 physical coordinates, page order, question and positional layout identical across M3–M5.

This separates:

- Directive interference.
- Pure context-length effects.
- Distractor competition.
- Competition specifically between answer-like payloads.

Predeclare a ≥5 pp paired effect threshold, positive lower confidence bound, and Holm-adjusted directional evidence across the four planned comparisons.

### Serving graduation

- 100% correct linking on supported positive fixtures.
- ≥99% world exact accuracy.
- ≥98% both-world exact accuracy per positive condition.
- ≤1% stale copying.
- Zero payload-dependent route changes.
- Zero unauthorized resolutions.
- **16K cold TTFT p50 <180 ms**, p95 <220 ms.
- ≥3× cold TTFT and ≥1.5× cold 32-token speedup against native Full KV.
- 64K and 262K warm TTFT p50 <180 ms.
- Independently test the same cold target at both longer lengths.

Charge tokenization, binding capture, index construction and transfer. A warm-only pass establishes a repeated-query result.

---

## 4.3 Track 9C — Genuine unseen-domain retrieval transfer

**This is the remaining major scientific requirement.**

The original NoLiMa benchmark contains five needle groups, their inverted variants and 58 question–needle pairs. Additional placements improve precision within that distribution, while contributing limited semantic diversity. [arxiv.org](https://arxiv.org/pdf/2502.05167?utm_source=chatgpt.com)

Even five positive independent family-level signs yield a minimum two-sided exact sign-test probability of $2/32=0.0625$.

The 60% NoLiMa gate should remain an engineering threshold.

### Recommended external benchmark — BRIGHT

Use the seven StackExchange subsets of BRIGHT. The original benchmark specifies 749 queries across these domains, with large independent document pools. Its public release provides separate query, document and relevance fields suitable for retrieval-only evaluation. [arxiv.org](https://arxiv.org/pdf/2407.12883?utm_source=chatgpt.com)

Run:

- Ordinary document-level BM25.
- S2 page-level BM25.
- S3 original A7.
- S6 frozen adaptive expansion.
- S8 matched shuffled expansion.

Use original questions, full per-domain document collections, opaque document IDs and evaluator-only relevance judgments. Split documents independently into 64-token windows and aggregate their best page scores back to document rankings.

No test-domain tuning or supplied reasoning traces.

**Graduate external transfer only if:**

- Macro-domain nDCG@10 improves by ≥0.02 over S2 on a 0–1 scale.
- The paired within-domain question-bootstrap lower bound is positive.
- At least five of seven domains improve.
- Macro nDCG@10 loses no more than 0.01 against original A7 or document BM25.

That result would establish substantially stronger retrieval transfer evidence. End-to-end public long-context generation remains a separate endpoint.

---

# 5. Exact GPU budget and execution order

I recommend a **20 GPU-hour allocation within a four-hour reservation after implementation readiness**.

| GPU | Assignment | Budget |
| --- | --- | --- |
| 3080 Ti A0 | B3 isolated serving and causal controls | 4 GPU-h |
| 3080 Ti A1 | Sparse retrieval confirmation and 3B reader crossover | 4 GPU-h |
| 3080 Ti A2 | Density, multi-project and minimal-presentation experiments | 4 GPU-h |
| 3080 Ti A3 | KU policies, sparse serving and external query scoring | 4 GPU-h |
| RTX 2080 T0 | FP16 preliminary halo and shuffle diagnostics | 2 GPU-h |
| RTX 2080 T1 | Expansion parity and external-pipeline smoke tests | 2 GPU-h |
| **Total** |  | **20 GPU-h** |

Use only jtl110gpu, jtl110gpu2 and jtl311linux. Explicitly exclude node007.

Maintain one task per GPU and independent resource families. All decision-critical measurements run on BF16 Ampere. Use CPU resources for the BRIGHT posting construction and raw-trace joins.

These are planning ceilings. Calibrate throughput using a separate 16-prompt development pilot, then reserve 25% overhead. Drop D1 and optional diagnostics first if the projected schedule exceeds the allocation.

## Parallel execution order

1. **CPU first:** calculate actual candidate unions, conditional answer rates, payload invariance and scanner parity.
2. **Retrieval screen:** test S0–S9 without reader generation.
3. **Parallel primary execution:** launch B3 serving, minimal reconstruction and the eligible sparse finalist.
4. **Frozen confirmation:** evaluate the new NoLiMa placements, KU policies and BRIGHT.
5. **Independent audit:** verify manifests, paired denominators, hashes, byte accounting, model precision and failed gates.

No further architecture search on the confirmation panels.

---

# 6. Research arc readiness

My judgment is that **MEIS v4 is ready for a final focused closure wave**.

| Scientific claim | Current readiness |
| --- | --- |
| Causal reconstruction repairs remote memory representations | **Established within tested interventions** |
| Payload-blind public binding resolves structured updates | **Established within supported grammar** |
| Record-density scalability through 512 records | **Established** |
| Bounded archival reconstruction through 262K | **Established** |
| KU cold-serving efficiency | **Established on tested configuration** |
| Minimal reconstruction after successful addressing | **Strong new finding, mechanism requires isolation** |
| General indirect semantic retrieval | **Underpowered** |
| Sub-180 ms integrated B3 serving | **Unverified** |
| Universal geometry advantage | **Retired** |
| Stateful interpretation of unrestricted natural-language updates | **Outside current demonstrated scope** |

The most exciting remaining possibility is a unified result in which the system learns or determines **when to stop retrieving**.

B3 represents the fully resolved regime. A3 represents the lexical-evidence regime. A7 represents the latent-association regime. Reconstruction provides the common reader interface.

If Wave 5 validates those regimes, the resulting architecture will be considerably more coherent than a collection of independently successful KV compression modules.

If sparse associative transfer fails, close that branch honestly and retain the structured binding and reconstruction results. I would not authorize another broad exploratory wave merely to eliminate every negative boundary.

**VERDICT: APPROVE_FINAL_WAVE5 — GRADUATE_B3_K1, DEFAULT_SPARSE_BM25, BUILD_ADAPTIVE_TWO_STEP_ASSOCIATION, TEST_MINIMAL_RECONSTRUCTION, RETIRE_SUFFIX18_A9_T6, REQUIRE_EXTERNAL_TRANSFER, PAPER_OFF.**

MEIS_v4_Wave5_dispatch.mdMEIS_v4_W5_readback.py

ChatGPT 可能会出错。请核查重要信息。
