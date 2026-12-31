11_web_turn11_wave3_and_confirm_dossier.md文档09_wave3_scoreboard.md文档10_wave3_confirmation_and_router_scoreboard.md文档

[Repository Context: Repo: [https://github.com/erzhu419/MEIS](https://github.com/erzhu419/MEIS) | branch: meis-v4-deep-exploration | commit: 2c5d2fd6d6bc41a973e69d5c86b8feadb60e9613 | verified: https://github.com/erzhu419/MEIS/commit/2c5d2fd6d6bc41a973e69d5c86b8feadb60e9613]

Turn 11 update for MEIS v4 (branch `meis-v4-deep-exploration`, pushed HEAD `2c5d2fd`, continuing our canonical `meis-v3-hegel-kv-gpt` thread). Please read all 3 attached Markdown files carefully: (1) `11_web_turn11_wave3_and_confirm_dossier.md`, (2) `09_wave3_scoreboard.md` (complete 76/76 Wave 3 discovery matrix), and (3) `10_wave3_confirmation_and_router_scoreboard.md` (complete 58/58 follow-up: 5-seed confirmation 404–408 for Tracks 8A/8B + zero-training IDF/hybrid router upgrade plugged into Track 7C/7D serving). Answer all 4 questions in Section 3 boldly, mechanistically, and honestly — including explicit module keep/prune/pause verdicts and at least 2 concrete, falsifiable Wave 4 breakthrough paths (exact arms, metrics, kill/graduate criteria, and budget on 4x RTX 3080 Ti + 2x RTX 2080 Ti, excluding node007). Keep paper writing OFF. Respond strictly in English.

# MEIS v4 — Turn 11 research ruling

**Graduate MEIS-Reconstruct as the flagship architecture. Authorize Wave 4. Retire R4 Shadow Portal, remove Joint-Address Bloom from the mainline, and close Tracks 5–6 subject to one bounded read-path diagnostic. Paper writing remains OFF.**

I read all three attached reports, inspected the decision-critical implementations at [2c5d2fd](https://github.com/erzhu419/MEIS/commit/2c5d2fd6d6bc41a973e69d5c86b8feadb60e9613), and ran an additional CPU counterfactual experiment against the pinned R6 generator.

Wave 3 has produced a substantially stronger architectural direction than the original wormhole-tree hypothesis. The central insight is that **long-context memory can separate persistent information storage, evidence discovery, and causal reconstruction into three independently optimized operations.**

The remaining opportunity is to make evidence discovery as intelligent as reconstruction has become.

### Engineering deliverables

- MEIS_v4_Wave4_dispatch.md — implementation contracts, parallel worker boundaries, experimental matrix, decision thresholds and six-GPU allocation.
- MEIS_v4_R6_audit.py — CPU-only counterfactual routing audit, including an optional join against saved Wave 3 Qwen serving traces.

---

# Q1. System thesis and the write/read geometry law

## 1.1 Lock the following flagship architecture

**MEIS-Reconstruct — Indexed Archival Memory with Query-Conditioned Causal Reconstruction**

| Component | Decision | Role |
| --- | --- | --- |
| Raw token archive | **LOCK** | Persistent source of authorized information |
| Sparse IDF postings | **LOCK** | Default inexpensive address discovery |
| Semantic retrieval | **BUILD in W4** | Resolve indirect associations and paraphrases |
| Authorized binding state | **KEEP and generalize** | Preserve updates across authorized eviction |
| Full causal reconstruction | **LOCK** | Recontextualize selected evidence |
| Gsafe | **LOCK as serving default** | Bounded positions at arbitrary archive length |
| C | **KEEP** | Physical-position reference within supported length |
| Y and proposed Y64 | **KEEP as challengers** | Decouple evidence formation and subsequent reading |
| suffix_18 | **KEEP conditionally** | Repeated-query acceleration with an existing donor |
| Current warm_hybrid | **PAUSE as default** | No demonstrated advantage over raw reconstruction |
| Original R1_semantic and R2 | **PRUNE current implementations** | Retain the interfaces for redesigned retrieval |

The resulting architecture is:

The persistent representation should remain cheap and revisable. The expensive contextual representation should be constructed only for the evidence the current question actually needs.

That is the architectural principle I would carry forward from v4.

## 1.2 The strongest mechanistic result is the remote KV swap

The 2×2 interventions are extremely informative.

| 16K R6-Evicted intervention | 1.5B | 3B |
| --- | --- | --- |
| Original remote and tail | 53.91% | 60.16% |
| Rebuilt tail only | 64.06% | 79.69% |
| Rebuilt remote only | 89.06% | 98.44% |
| Rebuilt remote and tail | **100%** | **100%** |
| Remote contribution at original tail | +35.16 pp | +38.28 pp |
| Additional tail contribution after remote repair | +10.94 pp | +1.56 pp |

Three conclusions follow.

1. **The contextual state of remote evidence is the dominant repair target.** Recovering its original token IDs and reconstructing its contextual representation matters substantially.
2. The 3B reader exhibits considerable redundancy between remote repair and tail repair. The interaction is −17.97 pp, partly reflecting the accuracy ceiling.
3. The 1.5B reader remains more dependent on jointly reconstructing the local context.

This motivates a later optimization where a reusable tail is retained for 3B and only the remote evidence is recomputed. The current swap experiment identifies the opportunity. Actual computational savings require implementing the corresponding execution path.

One crucial boundary remains. Track 7A and 7B inject oracle_page for R6 at [run_t7.py, lines 483–507](https://github.com/erzhu419/MEIS/blob/2c5d2fd6d6bc41a973e69d5c86b8feadb60e9613/hegelkv/v4/w3/run_t7.py#L483-L507). Their 100% results establish **conditional reader recoverability**. Track 7D measures the actual system-level retrieval problem.

That distinction should guide Wave 4 resource allocation.

## 1.3 A deeper law does exist in the four-cell data

I recomputed the factorial decomposition using all four rebuilt-KV cells.

Define physical and compact geometry as $P$ and $K$:

| Cell | Write | Read |
| --- | --- | --- |
| C | P | P |
| X | P | K |
| Y | K | P |
| D | K | K |

The averaged effect of compact writing is

$$
W=\frac{(Y-C)+(D-X)}{2}.
$$

The averaged effect of compact reading is

$$
R=\frac{(X-C)+(D-Y)}{2}.
$$

The write–read interaction among rebuilt states is

$$
J=(D-Y)-(X-C).
$$

These satisfy $D-C=W+R$. The interaction $J$ answers a different question from the scoreboard's original-versus-rebuilt interaction $I$.

### Reconstructed factorial effects

All values below are percentage points on the primary answer metric.

| Dataset and selector | Compact write $W$ | Compact read $R$ | Interaction $J$ |
| --- | --- | --- | --- |
| KU Quest-HierTree | **+7.05** | +1.92 | +1.28 |
| KU SnapKV | **+4.49** | **−7.05** | −1.28 |
| NoLiMa Quest-HierTree | −1.00 | −2.00 | 0.00 |
| NoLiMa SnapKV | −1.00 | −2.00 | +2.00 |

**This is a more revealing result than simply reporting Y > C > D and D > Y > C.**

Both KU selectors benefit from compact writing. The crossover is primarily associated with reading geometry.

My leading mechanistic hypothesis is:

- Compact writing increases interaction among fragments that originally occupied distant positions, helping rebuild mutually relevant evidence.
- Physical or separated reading can preserve distinctions between independent episodes and competing facts.
- With noisy or incomplete evidence, those distinctions can instead reduce the accessibility of the few useful fragments.

The hypothesis remains unconfirmed. Selector identity is currently confounded with evidence composition, ordering, completeness and distractor density.

The KU token-F1 results also prevent a universal quality claim. SnapKV Y reaches 0.240 against original A at 0.284, while Quest D reaches 0.227 against 0.248.

### Should you train a selector-conditioned geometry controller?

**No GPU training for that controller yet.**

The paired discordances reveal its present headroom:

| Selector | Best fixed choice between Y and D | Additional successes from perfect per-item selection |
| --- | --- | --- |
| SnapKV | Y | 1/78 |
| Quest | D | 2/78 |

Even an oracle selecting between Y and D separately for every question would recover only **3/156 additional successes**, or 1.92 pp over those selector-specific defaults. The 156 rows represent two evaluations of the same 78 questions.

That is insufficient headroom for prioritizing a learned controller.

Keep the geometry factorial, and investigate mechanisms that could create substantially larger headroom.

## 1.4 Why did Gsafe beat D by 15.62 pp?

There is an important implementation detail that changes the explanation.

From [contracts.py](https://github.com/erzhu419/MEIS/blob/2c5d2fd6d6bc41a973e69d5c86b8feadb60e9613/hegelkv/v4/w3/contracts.py#L94-L116) and [runtime.py](https://github.com/erzhu419/MEIS/blob/2c5d2fd6d6bc41a973e69d5c86b8feadb60e9613/hegelkv/v4/w3/runtime.py#L153-L185), the current cap is

$$
g_{\max}=\min\left(64,
\left\lfloor\frac{32768-N_{\rm surv}-N_{\rm online}}{m}\right\rfloor
\right).
$$

For aligned R6 at $K=16$,

$$
N_{\rm surv}=64+16(64)+512=1600.
$$

There are at most 17 inter-run gaps. Consequently, the position budget is extremely slack, and every nonzero page-aligned gap is capped at 64.

**Gsafe is effectively encoding contiguous versus disconnected evidence runs.**

It does not retain the distinction between an original 128-token gap and a 128K-token gap in these experiments.

That suggests a genuinely interesting mechanism: **preventing false adjacency when unrelated retrieved fragments are concatenated.**

However, the current evidence is small:

| Condition | Gsafe | D | Net difference |
| --- | --- | --- | --- |
| 3B IDF 16K | 12/32 | 7/32 | +5 worlds |
| 3B IDF 64K | 9/32 | 8/32 | +1 world |
| 1.5B hybrid 262K | 6/32 | 7/32 | −1 world |

The first comparison contains only 16 independent matched pairs. Equal rounded recall does not establish equal survivor manifests.

### Exact Wave 4 geometry experiment

Freeze the actual IDF routing manifests. Cross:

| Arm | Write gap cap | Read gap cap |
| --- | --- | --- |
| D | 0 | 0 |
| X64 | 64 | 0 |
| Y64 | 0 | 64 |
| Gsafe | 64 | 64 |
| C | Physical | Physical |
| Y | 0 | Physical |

Add two decisive placebos preserving the total positional expansion $64m$:

- all_gap_after_sink
- all_gap_before_tail

Both remove the correspondence between skipped positions and actual internal discontinuities.

Simply permuting the existing 64-position separators would be a no-op.

**Graduate a genuine boundary-placement mechanism** only if Gsafe exceeds D and both placebos by at least 3 pp on fresh 3B 16K data, with positive paired lower confidence bounds and consistent direction at 64K.

If a concentrated-gap placebo matches Gsafe within 1 pp, retire the seam-specific interpretation. Investigate global query positioning or tail separation instead.

---

# Q2. Closing NoLiMa and uncovering the remaining R6 retrieval problem

## 2.1 First correction — the existing hybrid is trained

R1_idf_lexical is legitimately training-free.

R1_hybrid_idf invokes the synthetic adapter training path unless supplied with a checkpoint. The implementation trains the adapter for 200 steps.

See [run_t7.py, lines 530–541](https://github.com/erzhu419/MEIS/blob/2c5d2fd6d6bc41a973e69d5c86b8feadb60e9613/hegelkv/v4/w3/run_t7.py#L530-L541) and [lines 1003–1006](https://github.com/erzhu419/MEIS/blob/2c5d2fd6d6bc41a973e69d5c86b8feadb60e9613/hegelkv/v4/w3/run_t7.py#L1003-L1006).

There is also an immediate systems optimization. The current [scout implementation](https://github.com/erzhu419/MEIS/blob/2c5d2fd6d6bc41a973e69d5c86b8feadb60e9613/hegelkv/v4/w3/scout.py#L153-L167) builds projected page vectors even for lexical routing, while IDF recomputes document frequencies at query time.

Implement a genuinely independent SparsePostingStore:

- Sorted unique token-page postings.
- Token-to-posting offsets.
- Ingest-time document frequencies.
- Optional frequency counts for BM25.
- Query-time access only to postings for present query terms.
- No dense scout allocation in the lexical-only branch.

At 262K, the currently allocated BF16 page vectors alone represent approximately 2 MiB. The 0 KiB scout figure measures adapter accounting and cannot stand for total index memory.

## 2.2 New finding — R6 lexical routing has a payload-sensitivity problem

This is the most important additional issue I found.

The pinned [R6 benchmark generator](https://github.com/erzhu419/MEIS/blob/2c5d2fd6d6bc41a973e69d5c86b8feadb60e9613/remapkv/regime2/stage0a_benchmark.py#L346-L425) constructs

$$
N_{\rm records}=\min(32,\max(6,L/256)).
$$

Therefore **16K, 64K and 262K all contain only 32 vault records**.

The question contains the literal digit 4 in both “4-digit” and “4 digits”. The lexical selector scores unredacted tokens from archive pages, including the codes themselves.

A page can consequently acquire routing relevance simply because its payload contains 4.

### Additional CPU counterfactual experiment

I reproduced the pinned generator using its built-in TinyTokenizer, seed 401, 128 pairs, 16K, and a CPU implementation of the IDF scoring rule.

I randomly reassigned the existing code payloads among vault records while preserving the code multiset and all public bindings.

| Diagnostic | Original IDF | Remove 4 from routing query |
| --- | --- | --- |
| Worlds with changed selected pages after code permutation | **256/256** | **0/256** |
| Selection probability for records containing 4 | 64.36% | 8.44% |
| Selection probability for records without 4 | 2.83% | 8.11% |
| Pairs with identical routes across the two worlds | 128/128 | 128/128 |
| Pairs retaining both worlds' required joint evidence | 6/128 | 1/128 |

**This is a generator-level counterexample to payload-invariant lexical routing.** It also shows that eliminating spurious matching alone cannot supply the missing binding capability.

These are CPU TinyTokenizer diagnostics. The numerical magnitude on Qwen remains unverified because the original per-item Qwen JSON was unavailable at the corresponding committed results path.

The attached script supports the real tokenizer and saved serving JSON:

Bash

`python MEIS_v4_R6_audit.py \
  --repo . \
  --tokenizer /path/to/Qwen2.5-3B-Instruct \
  --pairs 16 \
  --length 16384 \
  --result /path/to/t7_34_serving_3b_r6_retained_idf/result.json`

It checks input hashes, Gsafe/D route and survivor equality, paired generation outcomes, CPU-versus-saved routing differences, and payload counterfactuals. I tested the generator path and the saved-trace join using mock rows.

### Why this matters architecturally

The R6 task requires a two-hop resolution:

$$
\text{Project}\longrightarrow
\text{Approved Vault}\longrightarrow
\text{Payload Page}.
$$

Direct lexical matching can identify the project and directive but cannot reliably infer the approved vault's record address.

Even a hypothetical random selector restricted to exactly 16 of 32 vault records would achieve 50% marginal recall, and only

$$
\frac{16\cdot15}{32\cdot31}=24.19\%
$$

probability of including both distinct target records. The appropriate empirical null should condition on the actual number of selected vault records.

This establishes a stronger Wave 4 opportunity than another lexical-scoring modification.

## 2.3 Ranked NoLiMa architectures

NoLiMa deliberately minimizes direct lexical overlap and requires latent associations between the question and evidence. Its original design explicitly targets this failure mode. [arxiv.org](https://arxiv.org/abs/2502.05167?utm_source=chatgpt.com)

### Rank 1 — Frozen compact semantic index with query-only associative expansion

**Highest probability of reaching 60%+ recall.**

Build two independent proposal channels.

**Lexical channel**

BM25 over public content tokens, stripping fixed question wrappers. Use $k_1=1.2,\ b=0.75$.

**Semantic channel**

Use frozen BAAI/bge-small-en-v1.5, a 384-dimensional retrieval encoder. [Hugging Face](https://huggingface.co/BAAI/bge-small-en-v1.5?utm_source=chatgpt.com)

Encode each 64-token reader page with an optional 16-token halo on each side. Store a normalized projection:

$$
z_p=\operatorname{normalize}
\left(E_{\rm frozen}(p_{-16:+16})\right).
$$

At 262K, 4,096 FP16 page vectors consume approximately **3 MiB**, excluding encoder weights and postings.

Compute

$$
s_{\rm sem}(p)=z_q^\top z_p.
$$

Fuse rankings through reciprocal rank:

$$
s(p)=
\frac{1}{60+r_{\rm BM25}(p)}
+
\frac{1}{60+r_{\rm sem}(p)}.
$$

Test equal RRF against a diversity-preserving allocation of eight lexical and eight distinct semantic pages.

A halo may help retrieve a central page, but evaluation must credit only evidence actually delivered to the reader.

### Rank 2 — Query-only associative expansion through frozen Qwen

**Highest upside per additional archive-ingest millisecond.**

Use two short frozen-Qwen probes requesting associated entities, objects or locations. Batch them with corresponding neutral prompts.

For candidate vocabulary tokens compute

$$
a_t(q)=
\log p_\theta(t\mid q,\text{association prompt})
-\log p_\theta(t\mid\text{neutral prompt}).
$$

Keep twelve positive-scoring informative terms appearing in the public archive index.

Route using original BM25 and expanded-term postings.

Important controls:

- Deterministically shuffled expansions across questions.
- Expansion-only versus original-only versus fusion.
- No benchmark answer vocabulary or needle annotations.
- Generated cues enter retrieval only.
- Charge the complete query-probe cost.

This mechanism is especially attractive for NoLiMa because the frozen LLM may already know the latent association. The system can externalize that knowledge into search operations without encoding the entire archive through Qwen.

### Rank 3 — Shortlist-only contextual MaxSim

Run this when proposal recall is strong but final top-16 recall remains weak.

Use the union of lexical and semantic proposals, capped at 64. Encode only those pages with two frozen Qwen layers using independent local positions.

$$
s_{\rm late}(q,p)=
\sum_{i\in q}w_i
\max_{j\in p}
\cos(h_i^{(2)},h_j^{(2)}).
$$

This adapts the late-interaction principle demonstrated by ColBERT. [arxiv.org](https://arxiv.org/abs/2004.12832?utm_source=chatgpt.com)

The advantage is bounded contextual computation. The risk is that early Qwen layers may lack the necessary relational semantics.

### Exact retrieval decision gates

| Metric | Graduate | Kill or redirect |
| --- | --- | --- |
| NoLiMa candidate hit@64 | ≥75% | <60% means repair proposal generation |
| NoLiMa final hit@16 | ≥60% | <40% |
| Complete needle coverage@16 | ≥50% | High touch recall with poor complete coverage requires neighborhood repair |
| NoLiMa generation, contains_ci | ≥10% | High recall with poor answers goes to reader diagnosis |
| KU 16K collateral | ≤2 net losses out of 78 | Larger degradation prevents default deployment |
| 16K median ingest | ≤160 ms | Above budget retains research status |
| 16K median route | ≤33 ms | Above budget requires optimization |
| Semantic contribution | >3 pp over shuffled semantic control | ≤3 pp retires that semantic channel |

Use Wave 3's existing 100 NoLiMa questions for development. Freeze the chosen configuration before evaluating a separate panel, holding out experiment families and books where available.

---

# Q3. Confirmation honesty and module pruning

## 3.1 Track 8B — Prune J and retain a compact three-arm reference

**Verdict: U becomes the default R5 implementation.**

| Arm | Fresh 16K HV15 | Persistent KiB | Decision |
| --- | --- | --- | --- |
| U | **0.2407** | **2044** | **KEEP — default** |
| H256 | 0.2311 | 2044 | KEEP — diagnostic control |
| Exact1024 | 0.2306 | 8178 | KEEP — collision-free reference |
| J | 0.2138 | 2044 | **PRUNE from mainline** |
| original_soft128 | 0.2073 | 32712 | KEEP — historical reference |

One numerical correction to the dossier is worthwhile.

For the three discovery seeds,

$$
\sum_s(J-H256)_s
=0.1947+0.0166+0.0019=0.2132.
$$

Seed 401 contributes **91.3%** of the total observed difference. Removing that seed leaves a mean advantage of just 0.00925 over the other two discovery seeds.

The independent five-seed confirmation then reverses the ranking convincingly enough for engineering selection.

I would describe J as **having avoided one observed shared collapse**. Eight seeds with one discordant collapse do not establish a general variance-reduction property.

### One valuable zero-GPU investigation

Inspect existing logs and checkpoints for:

- First divergence in preference-conditioned routing loss.
- Admission probabilities and gradient norms.
- Effective {D,B} versus {B,O} allocation.
- Collapse timing relative to optimizer initialization and the common training batches.

T256 also collapses on seed 401, and Exact1024 collapses despite zero observed FPR wherever defined. That makes a shared optimization or representation failure more plausible than a Bloom collision explanation.

Do not launch an LR sweep.

There is another scientifically useful result. On fresh seeds, U obtains HV7 of 0.1713 versus 0.0177 for H256 and 0.0167 for Exact1024, although their HV15 results are much closer. Meanwhile dH15 remains essentially zero.

This suggests that **reaching the useful allocation modes under ordinary preference inputs** may be more consequential than enlarging the achievable preference frontier.

## 3.2 Track 8A — Formally retire R4 Shadow Portal

**Verdict: RETIRE.**

Fresh confirmation gives:

- S − V = +0.26 pp at 16K.
- SB − B = −2.40 pp.
- H − V = +0.39 pp.

Balancing chart mass worked. That intervention failed to reliably improve the downstream decision.

This is a clean architectural boundary. R4 provides no present justification for additional portal development. Preserve R3's successful physical equivalence portals as a separate, task-specific result.

## 3.3 Track 8C — Close T5 and permit one final T6 diagnostic

### T5 — CLOSE

The analytic construction is a useful low-rank sufficiency result on the specified fixture.

Two qualifications matter:

- The reported effective rank 1.00 concerns Cond10b. The two-rule reflector can require correction rank 2.
- The ten-condition 100% column measures target accuracy. The repository's [probe report](https://github.com/erzhu419/MEIS/blob/2c5d2fd6d6bc41a973e69d5c86b8feadb60e9613/workflow/03_meis_v4/w3/report_probes.md#L5-L11) also records 75% paired accuracy under correlated keys in the CPU fixture.

The construction uses benchmark-provided inverse structure. Its most valuable conclusion is that sufficiently aligned update directions can solve the controlled transformation problem with very low effective rank.

Close the current track.

### T6 — One frozen read-address intervention

The existing experiments show that increasing slow-memory write strength does not restore answer accuracy. There is still a sharp causal distinction available between failed storage and failed addressing.

The existing [probe implementation](https://github.com/erzhu419/MEIS/blob/2c5d2fd6d6bc41a973e69d5c86b8feadb60e9613/hegelkv/v4/w3/probes_t5_t6.py#L212-L260) already exposes the slow-memory read and write endpoints.

Use four interventions with identical frozen gates and memory writes:

| Arm | Slow-memory value supplied to answer path |
| --- | --- |
| native | $M_{\rm slow}\hat q$ |
| write_key_read | $M_{\rm slow}\hat k_{\rm third}$ |
| shuffled_write_key | $M_{\rm slow}\hat k_{\rm unrelated}$ |
| slow_zero | Zero |

Keep the fast-memory read, query residual and decoder unchanged.

Evaluate q6/q7 target margins and accuracy, plus q8/q9 collateral.

**Reopen R2 only if** the write-key intervention gains ≥5 pp over both native and shuffled controls, with consistent margin improvements and no more than 1 pp collateral degradation.

Otherwise close T6 completely. The CUSUM persistence finding stands independently, within its tested strong/weak fixture.

---

# Q4. Wave 4 — Three executable breakthrough paths

## Path A — Associative retrieval without full-prefix reader prefill

**Priority 1. Highest open-domain scientific upside.**

Run the following selector arms at fixed K=16 and fixed reader geometry.

| Arm | Implementation |
| --- | --- |
| A0 | Random eligible pages |
| A1 | W3 lexical |
| A2 | W3 IDF |
| A3 | Content-only BM25 |
| A4 | Frozen compact semantic page index |
| A5 | BM25 + semantic RRF |
| A6 | Eight lexical + eight semantic slots |
| A7 | Query associative expansion |
| A8 | Shuffled expansion control |
| A9 | Shortlist-only contextual MaxSim, conditional |
| Reference | Legacy SnapKV and Quest-HierTree |

Use 1.5B for the wide screen. Transfer the frozen winner to 3B only after clearing the retrieval gate.

Run:

- NoLiMa 16K discovery and fresh placement/family confirmation.
- NoLiMa 64K stress.
- KU fixed-pack 16K for continuity.
- KU complete-history and alternative chronological packing for real serving.

**Do not overlook the KU packing issue.** The Wave 3 chronological-blind audit lists lost evidence for 78/78 questions at 16K and 57/78 at 64K.

The implementation [packs oldest-first](https://github.com/erzhu419/MEIS/blob/2c5d2fd6d6bc41a973e69d5c86b8feadb60e9613/hegelkv/v4/w3/runtime.py#L610-L675). Evidence unavailable before routing cannot be recovered by a better selector.

Add three answer-blind archive policies:

1. Existing oldest-first.
2. Newest complete sessions fitting the budget, restored to chronological order.
3. Full authorized history using raw archival storage.

Report all-item accuracy alongside evidence-available conditional accuracy, and separate complete, partial and absent evidence cohorts.

## Path B — Make stateful R6 a genuine scalable memory architecture

**Priority 2. Highest probability of a decisive mechanistic breakthrough.**

The existing 100/50/0 result is an excellent positive control. Its [implementation](https://github.com/erzhu419/MEIS/blob/2c5d2fd6d6bc41a973e69d5c86b8feadb60e9613/hegelkv/v4/w3/run_t7.py#L777-L819) reads the known directive page, extracts the approved binding through a template parser, and rescans public headings at query time.

That explains the route-time increase from 6.8 ms to 30.7 ms.

The next architecture should ingest the full public stream once and maintain two indexes:

$$
\mathcal B[(e,r)]
=
\{(v_0,t_0),(v_{\rm live},t_{\rm live})\},
$$

$$
\mathcal D[v]=\{\text{authorized physical record pages}\}.
$$

The router becomes

$$
p^*=\mathcal D[
\operatorname{resolve}(\mathcal B[e,r],q)
].
$$

Require a payload-blind index, no access to directive_page, no ground-truth metadata, and exact invariance under rebinding every four-digit value.

### Exact arms

| Arm | Purpose |
| --- | --- |
| B0 — W3 IDF | Existing retrieval reference |
| B1 — Payload-masked IDF | Remove digit shortcuts |
| B2 — Matched record-random | Establish the correct retrieval null |
| B3 — Public two-hop binding | Deployment candidate |
| B4 — Shuffled binding | Causal mechanism falsifier |
| B5 — Located regex | Existing positive control |
| B6 — Erased authorized state | Information-loss control |
| B7 — Cross-world swapped state | Directional intervention |

Use both K=1 and K=16. For retained K=16, explicitly retrieve the directive and linked payload, then fill the remaining slots through masked IDF.

### Factor archive length independently from record density

| Archive length | Records | Pairs |
| --- | --- | --- |
| 16K | 32 | 128 |
| 64K | 32 | 128 |
| 64K | 128 | 64 |
| 262K | 128 | 64 |
| 262K | 512 | 64 |

Extend the fixture with distinct multi-token names, shared prefixes, paraphrased approvals, quoted false updates, historical questions and revoked bindings.

### Graduate criteria

- ≥95% correct page resolution under the original grammar.
- ≥90% both-world exact generation.
- ≤1% stale copying.
- ≤5% generation accuracy under swapped live state.
- Zero both-world successes under deterministic stateless control for identical observation pairs with distinct gold answers.
- ≥80% correct binding on held-out wording and at 512 records.
- No more than 10 pp degradation from 128 to 512 records at fixed 262K.
- Zero changes in the binding route under payload-only permutations.

Any ground-truth addressing dependency or retained forbidden state invalidates the affected arm.

This path directly reconnects the original MEIS two-shell hypothesis to a scalable implementation.

## Path C — Establish the actual serving frontier

**Priority 3. Mandatory systems validation.**

The strongest current 3B 16K comparison is:

| Metric | Native Full KV | IDF + Gsafe | Observed ratio |
| --- | --- | --- | --- |
| Ingest | 1411.6 ms | 3.4 ms | 415× |
| Cold TTFT | 1558.7 ms | 143.4 ms | 10.87× |
| Packed KV | 576 MiB | 56.25 MiB derived | 10.24× |
| Peak VRAM | 7790 MiB | 6192 MiB | 1.26× |
| Accuracy | 9/32 | 12/32 | +3 worlds |

These justify a serious matched systems comparison. The 415× measurement concerns ingestion. The 262K result establishes archival scalability with bounded reconstructed reader context. Dense native Qwen execution above its position limit remains unsupported.

### Two corrections before benchmarking

**First, separate suffix_18 from current warm serving.**

The 3B partial replay result reduces replay from 53.1 to 25.4 ms. Charged latency decreases from 329.7 to 301.5 ms, approximately **1.09×**, before charging donor construction.

The current serving command defaults to layer_boundary=0. Positive boundaries in [WarmHybridKVStore](https://github.com/erzhu419/MEIS/blob/2c5d2fd6d6bc41a973e69d5c86b8feadb60e9613/hegelkv/v4/w3/runtime.py#L290-L326) use segmented donor construction. That requires its own quality evaluation.

Graduate suffix_18 only with ≥99% item accuracy, ≥98% both-world accuracy and ≥15% lower amortized latency at eight distinct queries per archive, including donor and transfer costs.

Pause the 1.5B suffix variants.

**Second, repair the timing protocol.**

The existing single-repetition protocol cannot establish within-prompt tail latency. The scoreboard computes medians of per-item percentiles. The serving harness also retains reusable baseline closures during multi-arm execution, creating a potential peak-memory attribution issue.

Use:

- Fresh worker process per arm.
- Same physical GPU for each matched comparison.
- Five global warmups.
- Three repetitions on 32 locked timing prompts per arm.
- Separate natural-EOS quality evaluation.
- Pooled request-level p50/p95.
- Cold and warm 32-token latency, with ingestion charged explicitly.
- Real shared archives with $Q\in\{1,8,32\}$ distinct queries.
- Host memory, index memory, H2D, donor memory and peak device memory.

The benchmark should include Full KV where supported, legacy SnapKV and Quest, sink-heavy-hitter eviction, IDF+D, IDF+Gsafe, the semantic finalist, and a local-block representative retrieval baseline inspired by InfLLM. InfLLM explicitly investigates training-free long-context inference through efficient context memory. [arxiv.org](https://arxiv.org/abs/2402.04617?utm_source=chatgpt.com)

Identify local adaptations accurately and preserve original implementations as separate references wherever available.

**Systems graduation threshold:** ≥3× cold TTFT improvement and ≥1.5× cold 32-token improvement against matched Full KV at supported lengths, ≤2 pp answer degradation, and lower p95 cold TTFT. Report each benchmark separately.

---

# Six-GPU execution budget

I recommend a **24 GPU-hour ceiling**, corresponding to four hours of parallel GPU reservation after implementation readiness.

These are prospective reservations. They are not measured runtime guarantees.

| Logical GPU | Assignment | Budget |
| --- | --- | --- |
| RTX 3080 Ti A0 | 3B crossed geometry, seam placebos, optional suffix replay | 4 GPU-h |
| RTX 3080 Ti A1 | NoLiMa and KU retrieval-generation experiments | 4 GPU-h |
| RTX 3080 Ti A2 | Stateful two-hop R6, density scaling and counterfactual controls | 4 GPU-h |
| RTX 3080 Ti A3 | Isolated matched serving benchmark and 3B anchor | 4 GPU-h |
| RTX 2080 Ti T0 | FP16 compact encoder, BM25, halo and semantic controls | 4 GPU-h |
| RTX 2080 Ti T1 | FP16 associative expansion, shortlist MaxSim and manifest checks | 4 GPU-h |
| **Total** | **16 Ampere + 8 Turing GPU-hours** | **24 GPU-h** |

Use only jtl110gpu, jtl110gpu2, and jtl311linux. **Exclude node007 explicitly.**

Retiming finalists on Ampere is mandatory. Turing results support preliminary selection and correctness checks.

For the expensive 262K sink-heavy-hitter timing arm, use eight locked timing prompts and report descriptive latency without a p95 claim. Its observed 24-second ingestion makes repeated full-matrix timing disproportionately expensive.

Calibrate job lengths with a 16-prompt pilot, reserve 25% overhead, and drop optional donor experiments first if necessary.

### Parallel Codex ownership

| Worker | Exclusive implementation responsibility |
| --- | --- |
| 1 | Contracts, manifests and protected-boundary verification |
| 2 | True sparse postings and BM25 |
| 3 | Frozen compact semantic encoder |
| 4 | Query-only associative expansion |
| 5 | Shortlist MaxSim and retrieval fusion |
| 6 | Public causal binding index |
| 7 | Record-density fixture and counterfactual evaluator |
| 8 | Crossed geometry and separator placebos |
| 9 | Isolated serving harness and byte accounting |
| 10 | Statistical reducer, trace joins and independent audit |

Keep all changes additive under the new Wave 4 namespace.

---

# Final priority ranking

| Rank | Direction | Decision |
| --- | --- | --- |
| 1 | Compact semantic retrieval + associative query expansion | **GO** |
| 2 | Payload-invariant two-hop state with independent density scaling | **GO** |
| 3 | Matched cold/warm serving frontier | **GO** |
| 4 | Bounded write/read geometry and seam falsification | **GO** |
| 5 | 3B suffix replay | Conditional |
| 6 | R2 write-key read diagnostic | One bounded probe |
| 7 | R5 Joint-Address Bloom optimization | Stop |
| 8 | R4 Shadow Portal development | Stop |
| 9 | Further T5 synthetic rank optimization | Stop |

My strongest recommendation is to make **complete, causally appropriate evidence recovery under a bounded reconstruction budget** the organizing objective of Wave 4.

The Diag256 result already points in this direction. Under C, complete evidence averages 43.75% accuracy, while incomplete evidence averages approximately 3.91%. Increasing attention mass or teacher-forced margins does not necessarily close that gap.

You have already demonstrated that the frozen reader can recover dramatically when given the right reconstructed context. The next breakthrough is to make the system reliably construct that context from unrestricted public inputs, at meaningful record density and measured serving cost.

**VERDICT: APPROVE_WAVE4_MEIS_RECONSTRUCT — LOCK_CAUSAL_RECONSTRUCTION, BUILD_ASSOCIATIVE_RETRIEVAL_AND_BINDING, PRUNE_8A_8B, CLOSE_T5_T6, PAPER_OFF.**

MEIS_v4_Wave4_dispatch.mdMEIS_v4_R6_audit.py

ChatGPT 可能会出错。请核查重要信息。
