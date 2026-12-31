# MEIS v4 | Wave 5 closure protocol

Engineering design only. Paper OFF. This document proposes a locked experiment, with no claim that its targets have been reached. Base commit 1921135938ded9cfe2b64ea655dbd03a2107c58b. Add only new Wave 5 implementation, workflow and test files. Compare the protected boundary to 744ff24. Do not change Wave 4 reducers, artifacts, reader or answer metrics.

## 0. Decision and evaluation contract

One public dispatch rule. A declared structured record stream with a unique authorized link receives exactly one remote payload page. Ambiguous, revoked, missing, conflicting or unauthorized resolutions cannot silently choose the first entry. Return a typed abstention, or an explicitly authorized redacted fallback if policy permits. Count all failures and fallback costs. Ordinary text uses the content BM25 index, with a query-only expansion channel. A modality declaration may come from the archive schema. No suite names, split metadata, gold values, offsets, directive locations, item identifiers or label-derived gates enter the selector.

Use 64-token pages, a 64-token sink and a page-aligned local tail of at least 512 tokens, globally deduplicate physical reads and sort them chronologically. Primary scientific contrasts use Gsafe throughout to match the measured W4 reader. The deployment default for generic packing is D. Replay D on the locked winner and references with identical page IDs and prompt hashes. Retain the validated Gsafe path for B3. No learned geometry policy. Compare within geometry, never across unpaired settings. Freeze seed 601 for development and 611 for confirmation, with W4 data treated as development. Pin model and tokenizer, BGE if used, benchmark revisions, eligible masks, initial archive cut, model precision and budget before opening the new panel. New R6 questions use the fresh seed, beyond seed 511.

## 1. CPU stage and owners

- Owner 1, contracts.py and checks.py. Validate visibility, hashes, group identities, no duplicated retrieval, no hidden page addresses, archive version and detached post-run scoring. Use the accompanying MEIS_v4_W5_readback.py on the scoreboard, then on each same-panel NoLiMa Path A result JSON group separately. It measures actual unions, reader conditional counts and paired differences when the raw files exist. A union hit is a selection upper bound. It is unavailable to the deployed policy.
- Owner 2, postings.py. Preserve A2 and A3 exactly. Add content-only IDF with identical wrapper masks and token normalization to A3. Emit only positive-scoring lexical hits to fusion. Any budget padding is a separate neutral list from eligible pages, using a seeded public permutation independent of evidence. Give no score credit to padding. Report top-16 before padding and physical recall after padding. For W4 comparability retain a fixed 16-page reading budget for unstructured archives, with the unchanged lexical controls. Only B3 uses adaptive K in the primary comparison.
- Owners 3 and 4, expand.py and gate.py. Implement the fixed operator below. Cache only frozen null logits keyed by model, tokenizer, instruction and precision. No per-item null fitting. Charge one-time model initialization separately and report null-cache bytes.
- Owner 5, panels.py. Implement nested page-aligned NoLiMa probes, archived placements exclusion, full authorized KU trace, independent BRIGHT import. No benchmark-specific routing code.
- Owners 6 and 7, binding.py and serving.py. Implement fast scanning, route parity, isolated sessions and matched cold timings. Owner 8, intervention.py. Implement presentation controls. Owner 9, reduce.py. Score pairs and clusters, conditional answer rates, budget and failures. Preserve an independent owner 10 for audit and read-only adversarial tests.

## 2. The primary sparse candidate

The existing A7 already runs original and expansion-only BM25 with RRF. Never feed its combined ranks back as an independent view of A3.

L uses content-only A3 scores. Let c1 be the number of distinct normalized non-stopword query words supported within the top lexical page, counting subword fragments once. Test lexical concentration by generating 31 independent cyclic shifts of each word's posting contributions across eligible pages, preserving each term's histogram but breaking co-location. Derive offsets from a fixed seed and public normalized word and trial index. Use p = (1 + count of shifted maxima at least as large as the real maximum)/32. This is a routing heuristic. Declare strong lexical support only for c1 >= 2 and p <= 2/32. Implement the null on sparse hit lists and charge it. With no positive lexical scores the branch is empty.

Use W4's two association prompts and neutral counterparts. For each probe let p and p0 denote frozen next-token probabilities. Score each candidate t by

    u(t) = max_over_probes sqrt(p(t) / max_v p(v)) * clip(log p(t) - log p0(t), 0, 8).

Aggregate maximum over token variants, filter prompt wrappers, non-content and digits, and remove original query terms. Score all eligible archive vocabulary IDs before truncation, with leading-space and case variants resolved to posting IDs. Use the top 24 positive novel cues. On the external corpus, use inverted postings and a sparse touched-page accumulator instead of per-query full-index Python sorts. Multiply each term's BM25 contribution by u(t) divided by the maximum retained u. Call this E1. Retain full term diagnostics and both prompt-specific null logits. No generated cues go into the reader.

For weak lexical support, select the two highest positive novel first tokens per prompt before the archive filter, allowing a mediator absent from the archive. Batch exactly four continuations, using matched neutral prompts conditioned on the same first token. Recompute the lift for the next token. Keep up to four informative second terms per prefix. Permit a two-token phrase only if consecutive within a visible run. Give each new term the geometric mean of normalized first and second lifts. Merge by max with E1 and cap at 32 terms. Call this E2. No reader-answer feedback and no third pass.

Strong lexical support takes the A3-only fast path. Weak support takes E2 with a small lexical contribution. If E2 is empty, fall back to positive L. Where both contribute, rank by

    score(page) = E2(page) / max(E2) + 0.15 * L(page) / max(L)

with empty channels contributing zero. In both cases retrieve the best 64, then select 16. Stable ties use page order. A numeric-only literal query is retained by the existing public lexical fallback where the schema permits. The structured R6 path remains payload-invariant.

### Locked arms

| Arm | Intervention |
|---|---|
| S0 | Original A2 IDF |
| S1 | Wrapper and content-matched IDF |
| S2 | A3 BM25 |
| S3 | Original A7 combined ranking |
| S4 | Original A7 expansion-only, positive terms only |
| S5 | L and E1 with the lexical co-location gate |
| S6 | L and E2 with the same gate, primary candidate |
| S7 | S6 with only a max-IDF lexical gate, strong if at least one positive matched word has df/N <= 0.01 |
| S8 | S6 null, use deranged other-query expansion logits before archive filtering. Reapply filters on the receiving archive, preserving original L and the gate. Also report same-count and df-bin matched random cue sensitivity |
| S9 | S6 with no lexical channel on weak support and no change to the strong branch |
| D0 | A4 with halo 16 and no halo, each with its own matched shuffle |
| D1 | Optional, strong takes L, weak takes only E2 and BGE (no lexical votes), rank by equal RRF at 60 over positive E2 and the best 64 dense pages, fixed halo 0 |

Record real support sizes, fraction taking each branch, top-64 proposal union and incremental hits, lexical tie frequency, cue novelty and cue evidence by stage. The evaluation harness may compute cue matches after routes freeze. Match each control's operator, including halo and budget. For S8 preserve the gate action for the recipient and use a deterministic derangement across semantic families in the evaluator. If count matching cannot be achieved, report shortage, never drop an item. Do not claim D1 is sparse. A query-time gate saves no persistent BGE indexing cost.

### Funnel and decisions

1. Development, 1.5B BF16, Gsafe. Use all W4 NoLiMa development and placement panels, stress and all 78 KU items for diagnostics. Run all S arms without generation first. S6 is fixed. If S6 pool@64 <60% on the two combined 16K panels, the 60% target cannot be reached on that pool. Stop its large generation sweep. If pool >=60% but hit@16 <45%, mark ranking failure. Permit D1 only if the measured E2 plus no-halo BGE pool union has >=75% hits and >=10 pp new support over E2 among all items. Keep D1 a separate cost tier and freeze eligibility before the independent set.
2. Fresh 16K NoLiMa placement panel, 200 distinct placements absent from all prior panels, balanced over five base families, inversion, depth and books. Same candidate set across arms. Fill only via a predeclared unused depth grid if necessary. Label explicitly as placement replication. S0, S2, S3, S5, S6, S8, D0, SnapKV and Quest-HierTree on 1.5B. Cross S3, S6, A4 halo and SnapKV with 3B on the same first 100 balanced prompts, matching tokenizer IDs or retying routes by exact common source spans. Do not compare SnapKV on one reader with expansion on another as a selector contrast.
3. NoLiMa sparse graduation requires all of hit@64 >=150/200, hit@16 >=120/200, physical full coverage >=100/200, contains_ci >=20/200, >=10 pp hit advantage over S8, >=5 pp over S3, with positive hit lift over S3 in at least 4/5 base families. Compare against SnapKV descriptively, with paired uncertainty. S6 vs S5 must gain >=5 pp pool or final hit and lose no more than 1 pp answer accuracy for the second step to earn its own deployment cost. If it fails this marginal test, the second step has no deployment approval. No automatic relabeling of a successful ablation as the confirmatory winner.
4. KU, same 78 IDs. Use fixed 16K, newest-complete chronological 16K and 64K, and full authorized history. Record actual length quantiles and hard cap. Compare S0/S1/S2/S3/S6 on all policies. Fixed 16K is a continuity check. Require strict net Substr improvement vs S0 on each target policy (newest 16K, newest 64K, full), no worse than S2 by more than two questions on any, no F1 loss >0.01 vs S0, and positive 95% lower bound on the equally weighted within-question average across target policies. Require at least +1/78 on fixed 16K as well to claim superiority under both 16K protocols. More than two net losses vs S0 on fixed-pack blocks default deployment. Give complete, partial and absent evidence counts, plus SubNum, latest touch and full applicable evidence.
5. Median 16K ingest <=160 ms and batch-one query route <=33 ms on one Ampere, including expansion and gate. No dense page vectors or extra encoder for S6. Record quantiles for weak and strong queries separately. If S6 only wins at expensive routing cost, keep as a quality arm. No further searches on the new panel.

## 3. Minimal presentation and true serving

Use frozen Qwen2.5-3B-Instruct BF16 and the same Path C first-token callback, reserving online positions. Keep natural-EOS scoring separate. Add B3 at session preparation before IDF, resolve unique role, version and heading on query, require one eligible physical record, gather the original reader IDs, reconstruct Gsafe. Log effective K, link status, state, raw, host, packed KV, transfer and cache bytes, phase times and version invalidation. Build a batched public scanner with token-to-offset mapping and a cached token-to-masked-piece lookup, retaining cross-page carry and cutting at visibility gaps. Require parity to the original parser on every positive fixture and exact state, route and read invariance under three code permutations. Compare generated answers against rebound payloads. Check timestamps, quotes, revocations and digit splits. Fast code must not access gold or directive positions.

Quality on fresh independent matched pairs. Retained 16K/32 and 64K/32 each use 128 pairs. Retained 262144/512 uses 64 pairs. Fixed primary is B3 K1 Gsafe. Compare B3 K1 D, K16 original B3, masked IDF K16, shuffled binding K1. Native Full KV for supported 16K. At 16K and 64K replay erased and swapped controls on 64 matched live evicted pairs each. At 262K add 64 evicted pairs at 512 records with the same controls. Only approved typed state about the removed notice may persist. Test absence of revoked raw information in unapproved storage. Charge capture even in evicted serving.

For the first 64 retained pairs at 16K and 262K, add K2 (resolved payload plus directive) and three matched K16 interventions. Keep K16 physical coordinates, prompt, page order, sink, tail, resolved record and directive fixed. Fill the other 14 slots with neutral equal-length text, competing authorized records, or the same competing records with digit payloads masked. Freeze all selection before the post-selection intervention. Compare neutral vs K2, competing vs neutral, competing vs masked, K2 vs K1. Use paired both-world exact as primary and world exact as secondary. Classify errors as designated stale, other displayed code, unseen code or malformed. For the 16K diagnostic, predeclare directions K1 over K2, K2 over neutral K16, neutral over competing K16, masked over competing K16. Credit the direction only at >=5 pp, a positive paired 95% lower bound and Holm-adjusted two-sided exact McNemar p<0.05 across these four pair-level contrasts. Treat 262K as directional replication. Label intervention direction and report all outcomes.

Run live shared archives at 64K and 262K, 8 archives each, 32 distinct scored current and initial questions per archive at Q=1, 8 and 32. Hold vault count fixed within length and vary active project count 32 to 128 at 64K and 32 to 512 at 262K. Half the archives at each cardinality. Use independent verified live and initial records. Include an additional 128-query role ambiguity, duplicate heading, missing or revoked negative panel. Require zero unauthorized resolves, >=98% exact on the supported multi-project queries and report abstentions. Direct vault questions cannot substitute for project resolution.

True cold measurements start before raw text tokenization. Warm measurements start only after archive and typed state exist. No hidden donor, capture, offset scan or index precomputation in cold. Also publish pretokenized timings separately. Fresh subprocess per arm, exclusive single UUID per comparison bundle, 5 warmups, 32 locked prompts by 3 repetitions, pooled request p50 and p95. For 16K require true cold p50 <180 ms, p95 <220 ms, >=3x TTFT and >=1.5x cold 32-token speedup vs Full. At 64K and 262K evaluate the same <180 ms cold goal separately and require <180 ms warm p50. A warm-only pass cannot support a cold claim. Abort the cold speed campaign for any length whose tokenization-plus-archive floor alone reaches 180 ms on the locked median panel, but still report actual complete baseline timing and finish quality. Require 100% link, zero payload-dependent B3 routes, >=99% world exact, >=98% both worlds per live positive cell, <=1% stale, 0 stateless both-world and <=5% swapped live exact. Use counts per length and exact binomial intervals. No assertion that 64 perfect pairs establish population 99%.

## 4. Mechanistic and external checks

Halo test, retrieval only. Select 100 balanced base cases. Cross 16K/64K nested extension by multiples of 64, centered/boundary-split needle, halo 0/16 and corresponding same-halo shuffled queries. Match query, needle, book, local +/-96 tokens, normalized location and eligible page offsets within each length pair. Log gold rank, best neighbor rank, neighbor-only capture, duplicate adjacent hits, number of gold pages, full coverage and retained-pool rank. Compare a query's center scores before and after adding distractors. A transfer of >=5 pp of center misses to immediate neighbor-only hits specifically under halo supports wrong-page attribution. A benefit only for split needles supports cross-boundary context. Otherwise keep causal explanation open.

On 100 matched 16K questions reuse route manifests for 1.5B and 3B. Report conditional answers in complete/incomplete strata and in the common complete intersection. Replace the lowest-ranked non-evidence pages with required needle pages at fixed K on missed cases as an evaluator-only intervention. Add forced needle-only and same-budget forced evidence plus neutral filler. Log changes at fixed condition. A >=5 pp advantage of isolated evidence over equal-support competing context supports presentation interference. If forced complete evidence alone remains poor, classify reader limitation for that panel.

External transfer uses BRIGHT StackExchange short documents, seven domains, full original query collections and domain corpora. Pin the dataset revision and realized counts. Original queries only, opaque document IDs, no reasoning or gold metadata. Break documents separately into 64-token windows, rank documents by maximum page score, break ties by fixed opaque ID and use the supplied exclusions. Score only after retrieval with short-document gold IDs. Build CPU indexes once per domain. Use S2, S3, S6, S8 and ordinary document BM25, keeping page and document baselines separate. The primary contrast is S6 vs S2, macro-domain nDCG@10 on a 0–1 scale. Require >=0.02 advantage, paired within-domain question bootstrap lower bound >0, at least 5/7 positive domains, no more than 0.01 macro loss vs S3 or ordinary document BM25. Report Hit@16 and low-literal-overlap quartile as secondary. This is retrieval transfer only. No test-set examples, online tuning or scored retries.

Use 10,000 paired bootstrap resamples with seed 611. Cluster R6 by pair, shared requests by archive, KU by question across cuts, NoLiMa by base family with book sensitivity and leave-one-family-out, and external evaluation by question within each fixed domain. Report failure counts and support denominators. Family bootstrap on five groups is descriptive. New claims require the corresponding independent endpoint. Retain prior modules when a gate fails. Close after one locked run.

## 5. Budget

Four-hour reservation ceiling after coding, 20 GPU-hours allocated. Allow only jtl110gpu, jtl110gpu2 and jtl311linux. Deny node007. Each GPU gets one task at a time and a unique resource family. Model pilot uses separate development inputs. Estimate from prompt counts times measured request cost plus 25% overhead, substituting measured ingestion and index buildup as appropriate. This is a planning budget, not a throughput measurement.

| Slot | Scope | GPU-hours |
|---|---|---:|
| 3080 Ti A0 | 3B B3 isolated service, fresh quality, latency and state controls | 4 |
| 3080 Ti A1 | 1.5B open retrieval and matched 3B reader crossover | 4 |
| 3080 Ti A2 | 3B long binding, K interventions, history and cardinality | 4 |
| 3080 Ti A3 | KU, cold sparse serving and frozen external query scoring | 4 |
| RTX 2080 T0 | FP16 preliminary halo and shuffle screen | 2 |
| RTX 2080 T1 | FP16 probe parity and external pipeline smoke | 2 |

Use BF16 Ampere for every decision result. CPU handles raw joins and external postings. Budget for BRIGHT CPU preprocessing separately, streaming one domain at a time. In case of overruns drop D1, the optional dense arm, and extra diagnostics before any locked primary. If a primary cannot finish, mark it incomplete. Do not selectively truncate, swap hardware within comparisons or lower a threshold.
