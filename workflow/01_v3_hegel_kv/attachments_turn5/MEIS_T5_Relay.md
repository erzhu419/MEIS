# What Must a KV Router Remember? Separating Update State, Search Width, and Answer Quality

**MEIS v3 · Turn 5 · Manuscript and experiment handoff**

The review is pinned to [082c148](https://github.com/erzhu419/MEIS/tree/082c148faa6a7dd83a2687fb13ea78bdfd22ef05). Begin the paper now. Resolve the paired-reader discrepancy below before asserting oracle agreement. Run Task 2 as a separate extension with fixed read budgets and a frozen analysis plan.

## 1 · Proposed abstract

A memory system answering questions about changing facts must preserve the update, find the relevant evidence and enable a reader to use it. We study these operations separately with a supervised associative writer, hierarchical page selection and a frozen Qwen2.5-1.5B-Instruct reader. On 64 held-out pairs of controlled binding problems, a four-way tree selected both target pages in 100% and 97.92% of pairs at 4K and 16K. With the update retained, the reader recovered both codes in 89.06% and 36.46% of pairs, compared with 14.06% and 4.69% using the full cache. When the reader lost the update, the writer still supported 87.50% and 31.77% paired generation. At 16K the tree reduced peak routing width from 246 to 16 candidates. Separate experiments reveal that two allocation modes recover the measured three-goal hypervolume, logical redirection can coexist with costly physical detours, and selective stopping trades evidence access for accuracy. In evidence-preserving LongMemEval histories, paired interventions show that removing earlier evidence can help or hurt. We use this distinction to design a temporal routing test that preserves the original prefix.

The final sentence is a protocol statement. Replace it with actual transfer results only if the extension completes. Keep synthetic task supervision and external zero-training evidence in separate sentences. Use the [original Quest](https://arxiv.org/abs/2406.10774) and [SnapKV](https://arxiv.org/abs/2404.14469) references for provenance. Identify the local page-level implementations and the new Quest-HierTree variant.

## 2 · Evidence hierarchy and the four tables

**Tier S.** The action of preserving a public update is separable from searching for the evidence page. A simple vertical tree with the common trained writer is the strongest end-to-end system in this suite. A 16K routing success of 97.92% coexists with much lower generation. This is real frozen-model generation on a synthetic task with task supervision. The no-notice condition identifies the information needed to answer the paired problem.

**Tier A.** Indexed typed allocation, the vertical Poincaré hierarchy on R3, the Euclidean contrast on R4, and selective stopping each establish different behaviors. Physical traversal has a signed intervention result. Treat the KU and NoLiMa comparisons as public benchmark diagnostics for competing methods and task-specific oracle interventions.

**Boundaries.** No universal bridge benefit, geometry ordering, continuous preference control, end-to-end acceleration or general long-context superiority follows. M6 lost its three-seed lead within the lateral family. The public harness has not evaluated a transferred MEIS writer. Keep native donor and churn failures visible. 

### Table 1 · Can the reader answer both worlds?

Use one panel for Retained and one for Evicted, with identical row order. The compact combined rendering below contains the main cells. All paired scores are percentages. The three MEIS fits see the same 64 fixed test pairs for each length in this suite. External baselines and the oracle each have one evaluation per configuration. Show the route column once, since the same writer routes both interventions. Width here is the 16K per-pair peak averaged across pairs for MEIS.

| System | Paired route 4K / 16K | Retained generation 4K / 16K | Evicted generation 4K / 16K | MEIS width |
|:---|---:|---:|---:|---:|
| Supervised writer + B1 | 100.00 / 97.92 | **89.06 / 36.46** | **87.50 / 31.77** | 16 |
| Writer + M4 vanilla | 99.48 / 96.88 | 88.54 / 33.33 | 86.98 / 31.25 | 20 |
| Writer + M4 Hegel | 96.88 / 90.62 | 85.94 / 33.33 | 84.38 / 30.73 | 28 |
| Writer + flat | 97.92 / 94.27 | 86.98 / 32.29 | 85.42 / 30.21 | 246 |
| Oracle-Page | supplied | 89.06 / 32.81 | 87.50 / 31.25 | — |
| Full KV | — | 14.06 / 4.69 | 0 / 0 | — |
| Quest-Decode, K=8 | — | 6.25 / 0 | 0 / 0 | — |
| SnapKV, K=8 | — | 4.69 / 0 | 0 / 0 | — |
| Quest-Flat, K=8 | — | 3.12 / 0 | 0 / 0 | — |
| Quest-HierTree, K=8 | — | 3.12 / 0 | 0 / 0 | — |
| Mean-Key, K=8 | — | 1.56 / 0 | 0 / 0 | — |
| StreamingLLM | — | retrieve archived retained rows | 0 / 0 | — |

**Caption.** Each answer is scored by the [first isolated four-digit code](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/sota_bench/metrics.py#L27-L65). Paired success requires both distinct answers. R6 uses raw completion, 12 generated tokens maximum. MEIS passes at most one remote page to the frozen reader plus the common sink and local tail. The public benchmarks use ChatML. Show mean generation, stale-copy and unrelated controls in the supplement with the full K={1,4,8} sweep. StreamingLLM retained scores were omitted in the supplied table. Include them from the archive or move that entire row to the supplement.

**What the eviction test proves.** The [writer sees public notices with payloads redacted](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/r6_qwen_adapter.py#L229-L260). The [evicted reader](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/sota_bench/datasets.py#L153-L178) receives a common prefix and a common question. For distinct targets \(y_0\ne y_1\), identical deterministic prediction \(f(x)\) makes \(\mathbf 1[f(x)=y_0]\mathbf 1[f(x)=y_1]=0\). This holds even for a query-adaptive algorithm without preserved world-specific state. For two otherwise known alternatives, at least one distinguishing bit must survive for perfect deterministic paired recovery. This lower bound does not imply that a particular memory architecture is necessary. Describe the comparator as “full surviving KV” in Evicted. Retained is the principal empirical comparison, with asymmetric training and writer costs disclosed.

**State-matched control.** Parse the public initial registry and the operative notice in stream order. Maintain a small entity → current vault address map, join it to the redacted vault → page directory, then pay for one reader page. Use the same writer visibility and time cuts, never a gold page or payload value. Charge bytes and parsing work. Include a neutral notice (no paired signal expected) and a swapped-notice check (the selected address should follow the swapped update). A strong deterministic lookup would delimit the learning result to reliable binding on structured inputs. A separately trained simple last-binding baseline addresses supervision parity.

**Critical reader parity check.** On an identical deterministic reader with identical input and effective forced pages, the paired success indicators of MEIS and Oracle coincide whenever both page choices are correct. Therefore

\[
|G_M-G_O|\le 1-R_M.
\]

For 16K Retained B1 the gap is 3.65 pp and the miss allowance is 2.08 pp. Rounded counts imply 70/192 MEIS paired successes versus 63/192 repeated oracle successes and just four paired route misses. At least three fit–pair outcomes require a difference outside the routing errors under that model. At 4K Evicted, B1 has perfect routing and mean generation still differs from the oracle by 0.52 pp. These observations do not diagnose the cause.

1. Join existing predictions by condition, length, pair and world. Verify targets, reported forced pages, exclusions, selected page and tokens. The companion recheck script includes this mode.
2. Replay Oracle and B1 with the same loaded model, prefix object, tokenizer, dtype, device, SDPA path, positions, d=0, token limits and EOS handling. Use a new online cache each time. Compare the prompt, forced pages after filtering, first logits, token sequences and extracted code wherever pages agree. Include all worlds, then restrict to matched routes for diagnosis.
3. Require zero code disagreements on matched deterministic inputs before attributing residuals to selection. Verify the entire generated ID sequence as a stricter determinism diagnostic. [SM75 and Ampere prefill differ](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/sota_bench/sparse_qwen.py#L176-L215). Separate device-stratified reference scores if needed. Oracle-Page supplies one evidence choice, not a universal quality ceiling. Report end-to-end time including [the separate routing pass](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/sota_bench/run_sota_eval.py#L154-L178) before making a latency claim.

**Cohorts.** At 16K, B1 scored 88.02% in the initial warmup study, 98.96% in the seed-indexed checkpoint evaluation and 97.92% on the fixed generation suite. The latter two are different evaluation streams. [Checkpoint sampling](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/r6_qwen_adapter.py#L824-L831) depends on the fit seed. [Suite A generation jobs from the Wave B manifest](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/workflow/01_v3_hegel_kv/build_sota_waveB.py#L14-L29) leave the evaluation seed at 1. Report 12 successful checkpoints across four chosen arms, three fits each. The original M4 Hegel warmup rescue is one fit. Warmup sensitivity is established. Gradient poisoning and M2 pooling remain hypotheses. A precise isolation needs the warmup × edges × interior-normalization controls. One-factor claims about M2 are premature because the 2.60% versus 17.71% comparison changes warmup and edges together. On DEV, the intervention also lowered the flat mean from 91.15% to 84.90% at 16K. The [external aggregator](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/workflow/01_v3_hegel_kv/aggregate_sota_bench.py#L8-L20) uses population SD, while scoreboard 22 uses sample SD. Recompute a common convention from individual runs before combining error bars.


### Table 2 · Which narrow search works, and when?

All figures are 16K means. Display per-cell seed counts. Add 4K in supplementary matched panels.

| System | R3 OOD accuracy / CC | R3 n | R4 TEST accuracy | R4 n | R3 route / envelope |
|:---|---:|---:|---:|---:|---:|
| Flat | 93.96 / .888 | 5 | 14.01 | 5 | 1019 / 1019 |
| B1 | 72.36 / .545 | 5 | 10.47 | 5 | 16 / 128 |
| M4 vanilla | **87.88 / .806** | 5 | 15.18 | 5 | 20 / 128 |
| M4 Hegel | 76.91 / .602 | 5 | 10.96 | 5 | 28 / 128 |
| M4 Euclidean | 73.19 / .543 | 3 | **19.90** | 5 | 28 / 128 |
| M2 vanilla | 64.39 / .445 | 5 | 11.94 | 3 | 16 / 128 |
| M2 Hegel | 70.39 / .591 | 5 | 6.81 | 3 | 24 / 128 |
| M6 | 63.98 / .436 | 5 | — | — | 24 / 128 |

M4 vanilla leads B1 by 15.52 points on R3 and trails flat by 6.08. Its route peak is 50.95× narrower than flat and its overall width envelope is 7.96× narrower. The R4 Euclidean arm gains 5.89 points over flat, 8.94 over curved M4 Hegel and 4.72 over vanilla. Of the 5.89 points, approximately 5.29 come from public queries. At 16K the Euclidean arm averages zero hops to displayed precision. Use the matched curved/Euclidean comparison within the Hegel scaffold to discuss geometry. R3 Euclidean only has three runs, so use the original three matched seeds there. The cross-task reversal is descriptive.

**Replication detail.** Using rounded means and \((5m_5-3m_3)/2\), R4 Euclidean minus flat on the two added seeds is about −0.05 pp at 16K and −0.80 pp at 4K. The Euclidean versus curved advantage remains about +5.82 pp at 16K. R3 vanilla versus B1 remains about +19.95 pp. M6 averages about 38.03% on the two added 16K seeds. Recover exact seed rows for final reporting.

### Table 3 · Intervention and allocation tests

**A. R3 at 16K.** Use independent columns for retraining, logical permission changes and physical suppression. CC is the task contrast, redirect is conditional on a correct host with a changed target, and physical drop equals before minus after.

| Arm | Accuracy | CC | Redirect | First-edge drop, pp |
|:---|---:|---:|---:|---:|
| M2 Hegel | 70.39 | .591 | .9431 | −1.80 |
| Edges off | 73.79 | .591 | — | — |
| No delta | 60.79 | .437 | .8531 | −0.31 |
| Shuffled gauge | 64.83 | .518 | .9008 | +0.78 |
| M4 Hegel | 76.91 | .602 | .9386 | −0.44 |
| M6 | 63.98 | .436 | .8421 | +0.21 |

M2 beats no-delta and shuffled-gauge in mean accuracy, while edges-off wins by 3.40 pp at equal CC. Removing M2’s first physical edge improves accuracy by 1.80 pp on average. Include the prefix denominator, eligible changed counts, joint changed accuracy, paid-page changes and matched all-off control. The five-seed results supersede the earlier all-ablation and M6 physical-harm conclusions.

**B. R5 indexed allocation at 16K, three fits.**

| Arm | Accuracy | HV | Best worst-goal floor | Route peak |
|:---|---:|---:|---:|---:|
| Flat | 68.10 | .0430 | .043 | 1023 |
| B1 | 67.94 | .0417 | .042 | 17 |
| M5 vanilla | 13.50 | .0000 | .000 | 21 |
| M5 Hegel | **70.21** | **.2565** | .257 | 22 |
| Full invalidation | 67.84 | .1953 | .195 | 22 |
| No sharing | 55.46 | .2188 | .219 | 22 |
| M6 | 47.27 | .1541 | **.307** | 24 |

The full M5 configuration gains .0612 HV over full invalidation and .0377 over no-sharing. HV is 5.97× flat. Private accuracy falls from 100% to 57.14% and public accuracy rises from 52.15% to 76.75%. Its two-setting wrapper recovers HV and floor to displayed precision, with ΔU5=.0016 / .0000. Two settings suffice for the measured aggregate coverage. Neither identical per-example purchases nor exactly two internal states follow. Retain no-index HV .0061 versus flat .0302 at 16K. State the 256-entry public sketch, tied three-role address and two-purchase constraint. Use 46.5× for the routing peak and 7.99× for the joint width envelope (1,023 to 128).

**C. Early stopping, 16K, three fits.**

| Arm | Calm stop / dense stop | Calm depth | Calm / dense accuracy | Private acc | Overall | Reads / nodes |
|:---|---:|---:|---:|---:|---:|---:|
| B1, disabled | 0 / 0 | 5.00 | 87.43 / 2.41 | 87.86 | 66.39 | 144 / 68 |
| M2 no stop | 0 / 0 | 7.21 | 58.33 / 19.60 | 83.82 | 61.39 | 144 / 100.1 |
| M2 Hegel, sc=.30 | 90.9 / 18.0 | 5.06 | 51.30 / 18.49 | 87.47 | 61.18 | 139.6 / 101.7 |

M2 alone among three stop-enabled arms selected summary stops. No private stops were observed. Relative to M2 no-stop, calm depth falls 29.8%, token reads fall 3.06% and node visits rise 1.6%. The calm accuracy column covers the entire slice. A summary stop pays a terminal cost, reads no leaf and can follow multiple levels of descent. Public/span eligibility is [training supervision](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/train_eval.py#L89-L99). Positive stop cost also [extends the sketch bonus to STOP](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/executor.py#L1342-L1349). Avoid attributing the effect solely to a loss term or to learned semantic exception detection. Report both stop-enabled vanilla rows and stop-conditional accuracy in the supplement.

### Table 4 · What transfers to public text?

Use two panels with all public rows marked zero-training, supervised transfer, exploratory oracle or out-of-fold. Public numbers here use the repository’s frozen scoring functions. The [upstream LongMemEval protocol](https://github.com/xiaowu0162/LongMemEval#testing-your-system) uses different QA scoring. NoLiMa is a balanced 100-item local evaluation. Report the 4K local/sink needle cases separately from remote recall.

| KU method | 8K SubNum / F1, n=75 | 16K SubNum / F1, n=78 |
|:---|---:|---:|
| Full KV | 56.00 / .206 | 60.26 / .237 |
| SnapKV 16 | 58.67 / .209 | **65.38** / .237 |
| Quest-Flat 16 | 60.00 / .222 | 50.00 / .220 |
| Quest-HierTree 16 | **61.33** / .225 | 52.56 / .210 |
| Mean-Key 16 | 58.67 / .209 | 56.41 / .239 |
| Oracle earlier removal from full | 65.33 / .216 | 60.26 / .245 |
| Oracle both marked spans, d=0 | 62.67 / .246 | 58.97 / .320 |
| Oracle latest span, d=2 | 57.33 / .238 | 44.87 / .228 |
| Oracle latest session, d=2 | 60.00 / .242 | 60.26 / .312 |

Preserve Substr, paired fixes and losses, raw question counts, spans in pages and per-head diagnostics in the accompanying artifact. Quest-HierTree versus Quest-Flat at 16K yields +2, 0 and +2 correct answers at K=4,8,16. The 8K K=16 lead over flat is one answer at 157 versus 117 evaluated nodes. The [beam search work metric](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/sota_bench/sparse_qwen.py#L381-L386) is mean nodes per head-query. Keep it separate from the MEIS peak. A beam over valid upper bounds need not find the exact flat top K.

| NoLiMa, containment (%) | 4K | 16K |
|:---|---:|---:|
| Full KV | 5 | 1 |
| SnapKV K=16 | 5 | 1 |
| Quest-Flat K=8 / 16 | 10 / 5 | 3 / 6 |
| Quest-HierTree K=16 | 5 | 5 |
| Oracle-Page K=1 | 21 | 12 |

The NoLiMa oracle shows useful evidence isolation with a low absolute success rate. It does not currently show learned MEIS transfer. Check template incidence of gold-bearing query substitutions before making a leakage claim. Native R1 at 16K remains weak for the hierarchy (M4 vanilla 19.14% vs flat 40.72%). R2 stays a DEV boundary with leading arms near 41%. Place both in a short boundary paragraph and preserve full rows in the supplement.

### Two figures

1. **Where update information survives.** Show the public notice → learned writer → hierarchical one-page choice → frozen reader. Draw the separate reader-prefix path and show where Retained and Evicted differ. Plot the fixed-suite B1 route and generation results against Full KV, with the no-state impossibility explicitly labeled. Only add an oracle-equivalence annotation after parity replay.
2. **Which evidence is worth reading?** Use four panels with absolute values. Show R3 and R4 geometry ordering, the two-setting R5 comparison, the ES depth/accuracy tradeoff and KU paired fixes/losses. If Task 2 succeeds, promote the matched K=16 result to the KU panel and keep the oracle interventions as context.


## 3 · Task 2 decision

**Rank D first, A second, B third for the first deployment and C as a labeled reference.** Start B in parallel once the public-only interface is frozen. A isolates stale suppression. D tests the higher-upside hypothesis that preserving the right previous state and its context matters as much as selecting the current fact. All parameters and thresholds below are proposed engineering choices, not fitted results.

### The paired analysis that changes the design

I joined the four committed KU prediction files by question ID, checked answer and prefix metadata, and reran paired comparisons. Each row below changes from the left evidence condition to the right, with dense early layers held fixed. Exact two-sided paired tests and percentile bootstrap intervals are exploratory. They were chosen after reviewing the existing data.

| Contrast | n | Fix / loss | ΔSubNum | ΔF1 [95% question bootstrap] | Fixes with different first token |
|:---|---:|---:|---:|---:|---:|
| 8K latest span → session, d=2 | 75 | 6 / 4 | +2.67 pp | +.0035 [−.0395, .0453] | 3 / 6 |
| 16K latest span → session, d=2 | 78 | 15 / 3 | +15.38 pp | +.0841 [.0238, .1453] | 12 / 15 |
| 16K latest span → both spans, d=0 | 78 | 15 / 2 | +16.67 pp | +.0755 [.0062, .1453] | 14 / 15 |
| 16K latest span → both, union ≤16 pages | 70 | 14 / 2 | +17.14 pp | +.0801 [.0067, .1590] | 13 / 14 |

The third row has exploratory two-sided exact p=.00235. The fourth row is budget-feasible but used different numbers of pages in the two arms. At 16K the latest session requires 27–76 pages, median 46. It exceeds K=16 on all 78 examples. Both spans have median four pages, with eight cases above 16. Compare the two possible context sources directly. Both spans fix seven session-only misses and lose eight session-only hits. Neither dominates. On the same 75 question IDs that fit 8K, the 16K session-versus-span gain remains +14/−3. The stored KU files contain null commit metadata. Their Git blobs are pinned at 082c148. Keep the content hashes in the record.

The full 8K prefill intervention of +8/−1 gives an exploratory exact p=.0391. SnapKV +5/−1 gives p=.2188. Those baseline discordances are supplied by the team. The four oracle JSONs do not include the unmodified comparator rows. Prefill exclusion changes downstream states, positions seen by attention and candidate statistics. A positive effect identifies a useful intervention on a specific packed input, not an achievable lower bound for a decode-only gate. Use paired matched controls below.

### Public-only inference contract

The [current packer](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/sota_bench/datasets.py#L204-L263) consults `answer_session_ids` and `has_answer` to preserve both evidence sessions, fills distractors relative to the latest evidence session and skips three non-fitting 8K items. The fixed-input study can establish **annotation-blind inference on evidence-preserving packs**. The same packs cannot establish annotation-independent context construction.

- Publish exactly the same prefix and online token IDs, ChatML instructions, tokenizer, positions, tail and sink as the old run. The scoring code stays frozen. Construct the entire item list before sharding. Use 75/78 and 78/78 items, plus the 75 shared IDs for length sensitivity.
- Isolate a router input with only public token IDs, public date and turn boundaries parsed from rendered text, raw question tokens, prefix-only representations, eligible page map and numeric budgets. The caller retains all IDs, source labels, annotations, evidence flags, answer keys, session provenance, future text and output scores in an evaluator-only structure. Never supply the original dataset item to the policy. All worlds and documents start with independent state.
- Build the index incrementally. At time t only completed turns at or before t can write. Query-time relevance may use the whole available history and prompt. Extract temporal intent from the actual question alone. The wrapper requests the most up-to-date answer twice, including for historical questions. Do not change that wrapper. For NoLiMa use the same public-text parser with paragraph boundaries as fallback, no dataset switch.
- Ban position relative to the packing cut, session completeness flags, number of preserved turns and evidence-specific session IDs as features. Use public chronology only for order and eligibility. For each prefix fixed in bytes, permute labels, IDs and annotations outside inference. Assert identical representations, slates, scores and generated IDs. Perturb a future turn and assert earlier write states do not change. This test must happen after packing. Hash prefix KV, positions, fixed tokens, bounds and eligible IDs before and after each method. Equal hashes certify immutability for that run, not absence of all possible leakage.
- For a stronger validation, use a second deterministic chronological or fixed-stride history pack, specified without annotations. Score all 78, including missing-evidence cases, disclose coverage after inference. Freeze the entire Task 2 design before running. The present cohort informed design, so no-target-training is accurate for D/A and synthetic-only transfer is accurate for B. Reserve unseen-data confirmation for a fresh cohort. Keep C out of those rows.

### Shared zero-training detector for A and D

A working first implementation needs a way to distinguish two contradictory values of one attribute from two merely related statements.

1. Parse the rendered turns into user assertions and contextual assistant turns. Split long assertions at sentence boundaries into ≤64-token units. Keep document offsets. Use paragraphs when no explicit dialogue roles exist. Index every available unit for context but allow only explicit user assertions, or affirmative first-person assertions in unstructured prose, to write changes. Reject questions, quotes, negated hypothetical updates and ambiguous multi-entity slots as overwrite candidates.
2. Pool FP32 summaries at [history prefill](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/sota_bench/sparse_qwen.py#L486-L510) after blocks 12 and 20 (indices 11 and 19). Use mean of the last up to eight content states per unit, layer-normalize, then unit-normalize. Keep the two vectors separately. Avoid raw post-RoPE key centroids across positions. Capture question vectors on its true content tokens before any gate, using the unchanged base path. A pure decode-only branch can use the original online prompt features. Host writers never see the question. Record the number of extra vectors, compute and time. Avoid a full history pass per candidate.
3. Create normalized public slot terms by masking typed numerical, time, currency and proper-name value spans, removing update verbs and retaining owner, predicate and unit terms. Generate at most four preceding distinct-session neighbors per unit with shared slot terms or shared entities. In a small initial implementation compare all earlier unit centroids in tiled blocks of 64, then keep four. Account for the scan separately from K. Use no answer lexicon.
4. For a reproducible starting score, let \(C(i,j)\) be the mean of two rescaled cosine similarities \((1+\cos)/2\). Let \(J(i,j)\) be IDF-weighted Jaccard on non-value slot terms, using only the visible history to compute IDF. Let \(r_i=.6C(q,i)+.4J(q,i)\), and \(s_{ij}=.55C(i,j)+.45J(i,j)\). Freeze the public text parser and regexes on independently created fixtures before any target scores. Require distinct ordered sessions, at least one nontrivial shared slot term, same referent, \(s_{ij}\ge .65\) and \(\min(r_i,r_j)\ge .35\). Compare the best and second best eligible antecedent *slot* scores. Require a .05 margin over a competing slot, ignoring duplicates of the same slot. For each slot keep the latest reliable version and its immediately preceding distinct value, along with a link to the first version. Choose the highest \(s_{ij}\min(r_i,r_j)\) pair. Restrict the first run to one pair per question.
5. Bundle activation requires a related pair. Suppression additionally requires a differing, comparable value of the same type and evidence of replacement, such as a public correction, a transition or an explicit current-state statement about a single-valued field. Complementary facts, unresolved references and duplicate assertions get zero suppression. Define \(g=\operatorname{clip}[(s_{ij}-.65)/.25,0,1]\operatorname{clip}[(\min r-.35)/.25,0,1]\) multiplied by that replacement indicator. Write no gradients and fit no target parameters.
6. Version the query parser with four states. “Originally/first” selects the initial version. “Previously/immediately before/as of date” selects the predecessor or the appropriate dated version. Change, difference, before-and-after and count-over-time require both or all relevant versions. Explicit current intent may prefer the latest. Uncertain intent remains symmetric. Resolve comparison intent before single-version cues. For unknown as-of dates abstain from suppression. Keep a separately assigned, answer-blind evaluation slice to avoid grading the detector with its own output.

### A · Strict decode-only soft suppression

Use the existing [Snap page importance](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/sota_bench/sparse_qwen.py#L225-L245) before top K, per layer and query head. Keep all history and online prompt KV identical. Let \(b_{\ell hp}=\log(\epsilon+I_{\ell hp})\) for eligible pages. Let \(w_{ip}\) be the fraction of tokens of the matched assertion on page p, normalized by the maximum fraction over that assertion's pages. For current intent apply

\[
b'_{\ell hp}=b_{\ell hp}-(\log 4)\,g\,w_{\text{old},p}.
\]

The strongest penalty divides importance by four. Mixed required/deprecated pages are protected. Historical, comparative and ambiguous intents receive no attenuation in A. Re-rank and backfill to exactly 16 unique eligible remote pages or all eligible pages if fewer. Require an exact identity path when the correction is zero, including top-K tie behavior. A soft score penalty followed by hard top K can remove a page. Log membership changes. Do not change attention logits, token values or the budget in this branch.

A is the cheapest causal isolator. Its weakness is structural. The [Snap prompt is dense](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/sota_bench/sparse_qwen.py#L349-L379) and its first token is emitted from the [last prompt logit](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/sota_bench/sparse_qwen.py#L559-L569). Therefore A cannot change the first generated token. Assert exact first-token equality for A and decode-only D against stock SnapKV. The observed first-token changes motivate a separate readout arm. They do not establish that each fix requires a different first token.


### D · Two-version context bundles and final-prompt replay

This is the lead candidate. Preserve a prior version as a potential premise. Route a small context bundle around the chosen anchors instead of purchasing an entire session.

**Page allocation.** Retain a 16-page budget per active head and layer. Within the two candidate spans, nominate one witness page per version using the strongest per-head importance. For initial or previous intent use the appropriate version and its comparison partner. Duplicate or shared pages cost once. A related but uncertain pair is treated symmetrically. Reserve at most four neighboring pages in the same session, prioritizing adjacent turns and ±1 then ±2 pages, breaking ties by raw head rank. Allocate 3:1 to current versus earlier context for clear current intent, reverse for historical, 2:2 for comparison or uncertainty. RC always uses 2:2. Fill all remaining slots, at least ten, from the native per-head ranking. Use A's bounded penalty only for extra earlier pages when justified. Keep already selected pages, protect both witness pages, and eliminate duplicates before backfilling. Do not force an inaccessible remote page if the witness is already in the sink or tail. When no related pair passes, return the original policy exactly.

**Matched readout.** D changes the static decode slate only. RD applies the same slate plus a replay of the final prompt token. Keep the history prefill byte-identical. The replay branch changes the online question readout at exactly one position. Report it separately from decode-only methods.

1. Run the unchanged dense Snap question once. Save base logits, each layer's online KV, the original static page lists and the pre-top-K importance. Capture all features for the common activation decision before answer generation. Never inspect sampled answer tokens or use oracle scores to trigger replay.
2. On activation create a fresh [online cache](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/sota_bench/sparse_qwen.py#L288-L328) per arm, seed every layer with the prompt KV excluding its final row and copy the requested static pages. Do not append to the full old question cache. Reset telemetry, keep original absolute positions, and replay the last prompt token once through [the normal forward path](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/sota_bench/sparse_qwen.py#L514-L526). Then emit the first answer token and continue ordinary greedy decoding for the remaining token budget. On inactivity reuse the baseline result and report the no-op.
3. Compare R0 (replay with native pages), RC (symmetric context), RD (temporal context), RX (old/new time order reversed, same trigger and candidates). Apply the same frozen activation bit to all four. Compare RD against both S and R0. Compare RD against RC and RX for temporal attribution. Use the original top-K path for no-change cases. A dense identity replay checks positions and cache length, with logged numerical tolerance and token mismatches. An unchanged sparse replay can differ from stock dense-first SnapKV.
4. Quest-HierTree portability check QD. Keep the original prompt, d=2 and beam 32. At depth zero of [beam selection](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/sota_bench/sparse_qwen.py#L80-L112) use the D bundle among reachable leaves only, restricted to decode calls. Use the base ranking or a logit-scale calibrated penalty using headwise IQR. Do not silently scan the remote archive for missed leaves. Report the fraction of anchors pruned before leaf selection. Parent-level rescoring is a separate follow-up.

**Oracle-only diagnostics.** Maintain a separate evaluator function with no reusable policy parameters. Oold with the stock dense prompt removes only annotated earlier-exclusive pages at decode selection and backfills to K. Onear and Orand use d=0 on replay and force the same up-to-eight anchors and fill to exactly 16 in a common sparse final-token replay. They always replay. Take up to four pages per marked version by unmodified Snap rank, then use extra marked pages to reach eight if available. Onear fills nearest chronological within-session neighbors, then native pages. Orand draws uniformly from other eligible pages without replacement using the locked seed, shared across paired reductions. Log incidental evidence and refill. Report budget, d and online stage. These controls bound specific hypotheses, never enter the learned or zero-training leaderboard.

### B · Synthetic-language transfer with versioned associative writes

Use frozen Qwen turn features and the same readout, cache cuts and budgets. Train only the small writer, gate and routing projections. Keep W16 as a local option for within-turn binding. A whole natural-language update may span multiple turns. Pool a completed assertion before writing.

For a normalized slot key \(k_t\), public address embedding \(v_t\) and gate \(a_t\in[0,1]\), apply

\[
M_t=M_{t-1}+a_t(v_t-M_{t-1}k_t)k_t^\top .
\]

Use separate gates for accepted current changes and first binding. A first-binding shell is insufficient for “previous” after three updates. Retain the immediately preceding address in a bounded per-slot version list before a valid replacement. Keep timestamps and a pointer to the initial version. If constrained to two matrices, the predecessor is a pointer in the visible version index. Account for it explicitly. For comparisons route from both version scores separately. Mixing the query into one vector can lose one endpoint. Use the [FP32 WY implementation](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/r6_kvbind_hier.py#L24-L43) when all gates in a block are computable before the block update. Preserve strict serial dependencies for history-dependent decisions and test against a sequential reference.

**First engineering pass.** Use 64-dimensional normalized keys, projected frozen features and B1 with normalized interiors. Start with 8,192 generated training episodes and 1,024 independently authored synthetic validation episodes, with 0–4 updates per slot, non-updates, paraphrases, stale quotations, renames, changed units, same-entity different attributes, reaffirmations and related distractors. Balance current, previous, initial and comparative requests. Split entities, templates and fact families before generation. Keep public benchmark examples, traces, questions and annotated values out of generator prompts, code and selection. Freeze the generator and the checkpoint-selection policy before evaluation. A separate custodian can check exact or near duplication and return only pass/fail. Train on cached features from short multi-session stories, concatenate distractors causally, and log whether features were contextualized jointly. Do not assume short independent feature concatenation equals long prefill.

Use the first 150 of 800 optimizer steps for evidence-page and temporal-role losses. Add joint route loss and matched counterfactual stale-margin loss thereafter. Use multi-positive coverage for both-version questions. Select using only synthetic validation across lengths and slots. Test the same fixed policy on KU 8K/16K and NoLiMa 4K/16K, with three predeclared fits if the synthetic gate passes. First ablations are current-only and previous-link removal. Add M4 vanilla after B1. This is synthetic-trained zero-target-label transfer, distinct from training-free A/D. Outcome-aware generator design cannot establish a pristine held-out public result.

### C · Labeled reference

Treat C as a supervised diagnostic. Use a ≤32-feature public input with a 32→64→32→3 MLP (4,291 parameters including biases), trained only on training-fold evidence labels and independently annotated temporal roles. Obtain page-set targets and time-appropriate version labels separately. For ambiguous cases label both as relevant. Never equate “earlier” with “wrong” by default. Avoid Q IDs, packing flags, evidence distances, raw answer text or features derived from benchmark outputs. Use immutable five-fold connected groups linking repeated questions, both lengths and all overlapping evidence conversations or duplicate families. Audit shared distractor sessions and merge or exclude overlaps for a conversation-disjoint claim. Report group sizes. If groups cannot support five folds, reduce folds and state the limitation. Fit transforms and calibration inside the training fold with a fixed validation rule. Score each question once out of fold per length, aggregate by question, and disclose target-label use. Keep NoLiMa outside all fitting. C cannot rescue a failed zero-training claim.

## 4 · Measurements, thresholds and GPU plan

### Replace union recall

The [current external loop](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/sota_bench/run_sota_eval.py#L199-L225) passes a union built [over layers, heads and time](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/sota_bench/sparse_qwen.py#L321-L328). It loses both concentration and timing. Retain it only for backward compatibility.

For each item i, late layer \(\ell=20,\ldots,27\), head \(h=0,\ldots,11\), and a fixed read event t, let \(P_u\) be the unique remote slate, \(K_u=|P_u|\), \(E_N,E_O\) the disjoint eligible marked page sets, and \(u=(i,\ell,h,t)\). Keep the original scorer unchanged. Compute separately for each event and item, then average items.

- **Slate quality.** For a nonempty target set E compute hit \(\mathbf1[P_u\cap E\ne\varnothing]\), recall \(|P_u\cap E|/|E|\), and precision \(|P_u\cap E|/K_u\) for nonempty slates. Empty slates score zero precision by convention. Also log capacity-normalized recall using denominator \(\min(K_u,|E|)\) when positive. Report same-head dual coverage \(\mathbf1[P_u\cap E_N\ne\varnothing\land P_u\cap E_O\ne\varnothing]\).
- **Actual read.** In [the FP32 attention reduction](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/sota_bench/sparse_qwen.py#L271-L285), record token mass after softmax, before multiplication by values. For each evidence set accumulate \(m_u(E)=\sum_{j\in E}\alpha_{uj}\) over its eligible tokens, with local, sink and online tokens left in the normalizer. Record both masses and total remote mass. Mixed pages should also have a token-span version. For a latest request use \(m_u(E_N)-m_u(E_O)\), reverse for previous, use the true requested version for initial or dated requests, and report \(\min(m_u(E_N),m_u(E_O))\) for comparison. Include separate role-conditioned raw margins and count undefined cases.
- **Times.** Use final prompt logit \(t_0\) and first generated-token input \(t_1\). Snap's stock \(t_0\) is dense, so report actual dense mass and separately label planned static pages. At \(t_1\) use the natural trajectory plus a diagnostic replay with the same first token from S for causal alignment. Never force the reference answer. Mark EOS cases without a natural second read. Keep fixed-prompt replay and free generation metrics separate.
- **Audit.** Join annotations after generation. Macro-average the 96 slots within each item. Never count them as independent examples. Log the harmonic mean of earlier and later recalls (zero when both vanish), changed-slate fraction, trigger and no-op counts, head diversity, selected-token union, support mass lost to local windows, response length, token recall, F1, abstention, Substr, SubNum and exact paired fix/regressions. For NoLiMa distinguish remote-eligible, local and mixed needles. Use answer-blind role annotation, including an ambiguous category, and report slice counts. Report a negative control with zero activations as identity, not demonstrated semantic selectivity.


### Lock before launching

The following margins are proposed decision rules for development. None are retrospective declarations of significance.

| Decision | Predeclared rule |
|:---|:---|
| Validity | Zero inference reads of annotations, duplicate or ineligible selections, prefix mutations and cross-item state carryover. Replay zero-gate path matches the corresponding baseline. No stale-page suppression inside prefill. Reproduce controls on the same device as treatment. |
| Primary, 16K | RD minus S on SubNum ≥4 net fixes out of 78. Against archived 51/78 this means ≥55/78 or 70.51%. Require ΔF1 ≥−.010. |
| Replication, 8K | RD minus S ≥4 net fixes out of 75 and ≥1 more hit than Q, ΔF1 ≥−.010. Archived references imply ≥48/75 or 64%. |
| Temporal attribution | At 16K RD adds ≥2 net correct over each of R0, RC and RX plus ≥.020 absolute mean current-role attention mass margin gain versus R0 at replayed \(t_0\). Report activation rate. If fewer than 10 current activated questions, label mechanism underpowered. Require no net loss on historical/comparison combined and show their individual results. |
| Alternative quality result | Without a SubNum win, allow a 16K answer-quality result only for ΔF1 ≥.030 with positive paired bootstrap lower bound, nonnegative SubNum at both lengths and no negative-control harm. Report answer lengths, token recall, and Substr. This is a separate endpoint. |
| NoLiMa | For “zero observed collateral”, require zero lost previously correct S items at each length and no aggregate loss, including remote-only reporting. Log gate activation, changed slates and token changes even if correctness ties. Report the exact count of originally correct controls. A single loss blocks the zero-collateral label. |
| Statistical wording | Report paired wins and losses, exact two-sided McNemar for the primary 16K comparison, 10,000 paired question bootstraps for F1, seed 41028. Treat 8K as ordered replication, adjust additional inferential tests with Holm or label them descriptive. A four-answer net gain can still be inconclusive. Previously viewed data make this exploratory until independently replicated. |

**Stop-loss.** After the locked wave, if no 16K accuracy or quality gate passes, stop optimizing on these 78 labels. Use the traces to locate the remaining bottleneck. If Oold helps only at 8K, stop the global suppression claim. If Onear beats Orand by ≥4 net at 16K while D fails to improve required-evidence recall by ≥.05 absolute or dual coverage by ≥.05, address detection and routing with B. If the equal-budget oracle and RD both improve relevant evidence use (≥.05 absolute capacity-normalized recall or ≥.02 relevant mass) but each gains ≤1 net and <.015 F1 over S, call the current readout a plausible bottleneck. A poor oracle can also mean the intervention, annotations or metric are inadequate. If R0 alone wins, attribute the gain to changing readout timing. If RC ties RD, favor grounding over overwrite. If both-version responses regress, keep historical evidence protected.

A frozen 3B check is optional **after** the last case. Reuse the same predetermined questions and saved physical page lists, align tokenization and positions, use identical prompt text, and include S, RD and a K-matched oracle. When head or layer counts differ, first define a common forced list per item and replay it on both readers. Report that transfer experiment separately. Use one device, batch 1, bounded prefill and measured memory. A 7B BF16 model exceeds 12 GB in weights alone. Use a separately labeled quantized or sharded experiment only if the 3B comparison changes the interpretation. Do not delay the core paper.

### GPU execution

One process per GPU and a single shared history prefill per item. Each paired block stays on one physical backend. The companion JSON is a design manifest for the new runner, not a launch command. It defines 34 arm-length cells, 353 item prefixes, and at most 2,836 item-arm generations, excluding R6 and smoke checks. No remote jobs were submitted.

| Lanes | Preferred devices | Runs |
|:---|:---|:---|
| 0–3 | Four Ampere cards on jtl110gpu and jtl110gpu2 | Split ordered KU items by index modulo four. Each shard runs both lengths and S, A, D, R0, RC, RD, RX, Q, QD, Oold, Onear and Orand. |
| 4–7 | Four available GPUs on jtl311linux and node007 | Shard NoLiMa by index modulo four. Each shard runs 4K and 16K with S, A, D, R0 and RD. Keep the exact 100 cases, seed 1 and 24 generated tokens. |
| 8 | Remaining compatible device | R6 parity replay with one consistent backend, then paired notice controls. Include a same-host replay on any second backend implicated by mismatches. |
| 9 | Remaining device | Invariance and memory smoke tests, then deterministic address-map control. Keep target labels out of the design loop. |

Use the schedule as logical lanes if physical availability differs. KU uses 32 generated tokens. All planned public runs use page 64, tail 512, one sink page, K=16 per head, observation window 32 and greedy BF16 under the working harness. Use d=0 for Snap sparse decode and d=2 for Q. Do not silently substitute FP16. Preserve [the bounded SM75 path](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/sota_bench/sparse_qwen.py#L176-L215), avoid attention-history materialization, aggregate per-page masses on device, and benchmark end-to-end memory at the longest length before scaling. Target ≤90% of actual available VRAM. The archived v2 runs took about 308/429 seconds for four conditions at 8K/16K. Their maximum allocated memory was around 4.4 GiB or less. Use four matched item blocks for a fresh timing estimate. Report wall time including any extra write, query encoding, scoring, replay and dispatch work.

For the cheapest first answer run S, A, D, R0, RC, RD on KU and S, A, D, R0, RD on NoLiMa. The first pass has 22 arm-length cells and at most 1,918 item-arm generations. The remaining 12 cells establish directional and budget attribution. Avoid target feedback between stages. B and C stay separate. A mechanism result needs all its controls.

**Implementation boundaries.** Add a separate public-feature adapter, a per-item routing policy and a trace reducer under `hegelkv/sota_bench/`. Preserve the default execution path and scoring functions. Use fresh output directories, save code SHA, model revision, device and kernel path, prompt and prefix digests, commit-specific flags and page counts, per-item generation and compact trace sidecars. Keep oracle IDs in an evaluator-only process. No edits are required to `remapkv/`, `hegelkv/interface.py`, `hegelkv/__init__.py` or `hegelkv/modules/`. The four KU JSONs were checked locally. The 202-run aggregate consists of 190 evaluation reports and 12 checkpoint reports. Their underlying GPU predictions were not provided for independent parity verification.

## 5 · Reproduction

Run the CPU-only companion script from the MEIS root to regenerate the paired KU analysis. It reads the archive at [8K v1](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/workflow/01_v3_hegel_kv/lme_oracle_ceiling_8k.json), [8K v2](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/workflow/01_v3_hegel_kv/lme_oracle_ceiling_v2_8k.json), [16K v1](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/workflow/01_v3_hegel_kv/lme_oracle_ceiling_16k.json) and [16K v2](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/workflow/01_v3_hegel_kv/lme_oracle_ceiling_v2_16k.json). The optional R6 mode joins existing JSONL predictions. It flags disagreement and cannot prove GPU or prefix identity by itself.

```bash
python MEIS_T5_recheck.py workflow/01_v3_hegel_kv > ku_paired.json
python MEIS_T5_recheck.py --r6-only --r6-dir hegelkv/runs/sota_bench --arm b1_symtree > r6_parity.json
```

