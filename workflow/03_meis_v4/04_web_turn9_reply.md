03_web_turn9_wave1_results_and_wave2_plan.md文档02_wave1_scoreboard.md文档

[Repository Context: Repo: [https://github.com/erzhu419/MEIS](https://github.com/erzhu419/MEIS) | branch: meis-v4-deep-exploration | commit: d308264ac9ba2a1eaf1ec83162850e2e4cf79dfa | verified: https://github.com/erzhu419/MEIS/commit/d308264ac9ba2a1eaf1ec83162850e2e4cf79dfa]

Please respond strictly in **English**.

**Pre-send decision**: REUSE canonical bound thread `meis-v3-hegel-kv-gpt` (Turn 9 — MEIS v4 Wave 1 complete 86/86 results & Wave 2 design critique).

Attached are:
1. `03_web_turn9_wave1_results_and_wave2_plan.md` — Executive summary of ALL 86/86 completed Wave 1 jobs (0 failed, 0 NaN/Inf, 0 OOMs through 262K on exclusive RTX 3080 Ti), honest P1/P2 caveats, our 3 in-progress Wave 2 tracks (Tracks 4, 5, 6), and specific constructive questions.
2. `02_wave1_scoreboard.md` — Full per-arm quantitative tables across Tracks 1, 2A, 2B, 3A, 3B-1, and 3B-2.

Please adopt a **constructive, innovation-oriented research posture** and answer all 3 questions in Section 3 concretely (root-cause diagnosis of the 3 Wave 1 puzzles, targeted upgrades to fold into Tracks 4/5/6 before the Wave 2 full GPU sweep, and >=2 concrete unification blueprints composing `Track 2A + 2B + 3A + 3B-1` for 64K-256K real LLMs plus the highest-leverage Wave 3 experiment).

# MEIS v4 — Wave 1 adjudication and Wave 2 architecture ruling

**Approve the Wave 2 exploration, with three surgical changes before the full GPU sweep.** Wave 1 has uncovered a stronger research direction than the original geometric KV-cache hypothesis.

The emerging architecture separates four functions that conventional KV compression usually couples together:

1. **Temporal maintenance** determines which version of a fact remains authoritative.
2. **Geometric routing** identifies the relevant physical evidence.
3. **Contextual reconstruction** rebuilds that evidence into a representation the frozen reader can reliably consume.
4. **Physical execution** determines where the evidence resides and how cheaply it can be accessed.

My recommendation is to make **query-conditioned reconstruction of temporally maintained memory** the central MEIS v4 thesis.

I inspected the attached scoreboards, the implementation at [d308264](https://github.com/erzhu419/MEIS/tree/d308264ac9ba2a1eaf1ec83162850e2e4cf79dfa/hegelkv/v4), the Wave 2 implementation specifications, and the underlying frozen benchmark and executor code.

I also prepared a CPU-only diagnostic utility for your existing result files.

It recovers omitted portal interventions, per-seed chart statistics, the 15-preference best-pair falsifier, paired public-benchmark corrections/regressions and actual accumulated reader latency. It passed 200 randomized hypervolume cross-checks against the pinned implementation and synthetic result-schema tests. The raw GPU result JSONs were unavailable in the pinned repository, so I have not executed it against your actual 86 jobs.

---

## 1. Diagnosing the three Wave 1 puzzles

### 1A. Why compact re-prefill succeeds where RoPE shifting fails

**This is the strongest Wave 1 discovery.** It should receive the highest Wave 3 priority.

The important distinction is between changing the coordinates of an existing memory and rebuilding its internal representations.

For a prefix token $i$,

$$
K_i^\ell=R(p_i)W_K^\ell h_i^{\ell-1},
\qquad
V_i^\ell=W_V^\ell h_i^{\ell-1}.
$$

Your RoPE intervention computes

$$
\widetilde K_i^\ell
=R(p'_i-p_i)K_i^\ell.
$$

That corrects positional phase while preserving the residual stream $h_i^{\ell-1}$ and the entire value tensor.

Compact re-prefill additionally replaces

$$
h_i^{\ell-1}(X_{1:i})
\longrightarrow
h_i^{\ell-1}(X_{S\cap[1,i]}).
$$

This changes the evidence representation, its surrounding context, and the subsequent question computation throughout the network.

The implementation confirms this distinction. The [recompression engine](https://github.com/erzhu419/MEIS/blob/d308264ac9ba2a1eaf1ec83162850e2e4cf79dfa/hegelkv/v4/track2_recompress.py#L360-L405) rebuilds a compact prefix and switches the reader to full_kv.

The most revealing R6-Evicted 1.5B comparison is:

| 16K intervention | Exact | Paired exact |
| --- | --- | --- |
| Original physical positions | 56.25% | 31.25% |
| Contiguous RoPE shift | 35.94% | 10.94% |
| Remote packed to tail | 60.16% | 40.62% |
| **Compact re-prefill** | **97.66%** | **95.31%** |

The contiguous shift and compact re-prefill reach the same reported maximum relative position of 674, yet differ by **61.72 pp** in exact accuracy.

That is unusually strong evidence against a distance-only explanation.

However, the current experiment cannot uniquely identify contextualization dilution as the dominant cause. Compact re-prefill simultaneously changes prefill representations, distractor exposure, attention support and question processing.

#### Upgrade A1 — The decisive four-cell reconstruction experiment

Freeze one selected page set per example and replay it through:

| Arm | Prefix representations | Position coordinates |
| --- | --- | --- |
| A | Original contextualized KV | Physical |
| B | Original contextualized KV | Compact |
| C | Re-prefilled selected tokens | Original physical |
| D | Re-prefilled selected tokens | Compact |

Keep the exact same tokens, chronological order, visibility, question attention support and generation policy.

**C is the missing decisive cell.**

- If C approaches D, contextual reconstruction explains most of the recovery.
- If only D works, reconstruction and coordinate compression interact.
- If B works after matching attention support, the existing implementation contains an additional attention-layout confound.

The frozen SparseQwenEngine.prefill_prefix already supports explicit position IDs, making C relatively inexpensive to implement in a v4 wrapper.

#### Upgrade A2 — Select evidence diversity rather than simply increasing the cap

The present selector uses an unweighted Counter over layer-head votes and resolves ties by ascending physical page ID. See [_reprefill_pages](https://github.com/erzhu419/MEIS/blob/d308264ac9ba2a1eaf1ec83162850e2e4cf79dfa/hegelkv/v4/track2_recompress.py#L246-L281).

This creates three problems:

- Highly correlated heads repeatedly purchase the same semantic evidence.
- A page supported by one unusually informative head can lose to a generic page.
- Equal-vote ties favor earlier pages, potentially opposing knowledge-update retrieval.

Keep the ongoing 64/96-page experiments. Add a **fixed-32-page semantic coverage controller**.

For candidate pages $p$, construct nonnegative normalized relevance scores $a_{hp}$ and optimize

$$
F(S)=
\sum_h w_h\max_{p\in S}a_{hp}
+\lambda\sum_c\sqrt{\sum_{p\in S}r_{cp}}
+\mu\sum_{p\in S}m(q,p).
$$

Here:

- $w_h$ measures head specificity using normalized attention entropy.
- $c$ indexes semantic or session clusters.
- $r_{cp}$ represents membership strength.
- $m(q,p)$ measures query-conditioned temporal relevance from the memory controller.

Use greedy marginal-gain selection over the candidate union.

My starting allocation would be:

| Budget | Purpose |
| --- | --- |
| 20 pages | Direct semantic evidence |
| 8 pages | Adjacent turns, session grounding and explanatory context |
| 4 pages | Alternative hypotheses or prior-state evidence |

Allow unused allocations to return to the main pool. Preserve chronological order during reconstruction.

For KU, add **query-conditioned historical protection**. A prior-state question should increase the weight of archived evidence. For NoLiMa, emphasize semantic diversity and neighboring narrative context.

All selection features must be available from the prefix and question. Evidence annotations remain evaluation-only.

A further important measurement correction is that the current PageRec compares dynamic late-layer unions against a single compact page set. These have very different opportunities for coverage. Report matched-budget question-time recall, per-head recall, joint evidence coverage and answer accuracy conditional on evidence retrieval.

#### Upgrade A3 — Partial-layer contextual reconstruction

I would implement this immediately after the four-cell experiment.

Cache one intermediate residual boundary during the original prefill. Given boundary $L_0$,

$$
\widehat H^{L_0}=H^{L_0}[S],
$$

then replay layers $L_0,\ldots,L-1$ over the compact sequence.

For lower layers, retain selected original KV with consistently corrected positional coordinates. Reconstruct the upper layers from the gathered residual boundary.

Test:

| Reader | Boundary sweep |
| --- | --- |
| 1.5B, 28 layers | 0, 6, 12, 18, 24 |
| 3B, 36 layers | 0, 8, 16, 24, 32 |

At the boundary, blend cached residuals with a small learned correction:

$$
\widehat h_i^{L_0}
=h_i^{L_0}
+U\,\sigma\!\left(V[h_i^{L_0};\bar h_S;e_{\rm gap}]\right).
$$

Use zero initialization on the output projection $U$. Train the correction against full compact re-prefill hidden states or logits on disjoint synthetic data.

This gives you a controlled continuum between inexpensive reuse and complete reconstruction.

**Acceptance criterion:** retain at least 95% of the full re-prefill accuracy recovery while cutting reconstruction latency by at least 40%.

Caching only layer-0/1 representations is unlikely to save much computation. A middle-layer boundary has greater upside, although its storage cost must be accounted for. One BF16 residual boundary over 262K tokens costs approximately 768 MiB for 1.5B and 1 GiB for 3B. Keep it in pinned host memory or quantize it.

#### The immediate systems opportunity

The reported decode speedups exclude separate route extraction and re-prefill costs.

From the scoreboard, the approximate equal-output-length break-even is

$$
N^*=\frac{T_{\rm route}+T_{\rm refill}}
{t_{\rm baseline}-t_{\rm compact}}.
$$

| 16K workload | Approximate break-even output tokens |
| --- | --- |
| R6-Evicted 1.5B oracle | 3.7 |
| KU Quest-HierTree | 6.0 |
| KU SnapKV | 12.6 |
| NoLiMa Quest-HierTree | 4.6 |
| NoLiMa SnapKV | 6.0 |

These are indicative estimates because the current per-token timer includes question processing and output lengths can change.

**The largest immediate optimization target is actually route extraction.** KU Quest spends 296.4 ms selecting pages versus 147.4 ms reconstructing them. Replacing the full reader-based selection pass with a lightweight MEIS memory router could save more than partial-layer re-prefill alone.

---

### 1B. Why M4 portals work while M2 portals hurt

There are two important corrections to the interpretation of these results.

#### Finding 1 — R4 may have discovered a training mechanism

The scoreboard reports:

| R4 16K | Accuracy | Hops/query |
| --- | --- | --- |
| Mixed curvature | 18.92% | 0.000 |
| Mixed curvature + portals | **35.03%** | **0.000** |

The +16.11 pp gain cannot currently be attributed to inference-time physical traversal.

This is especially interesting because the [executor](https://github.com/erzhu419/MEIS/blob/d308264ac9ba2a1eaf1ec83162850e2e4cf79dfa/hegelkv/executor.py#L1530-L1557) supplies straight-through gradients to feasible preselection candidates, and the [route loss](https://github.com/erzhu419/MEIS/blob/d308264ac9ba2a1eaf1ec83162850e2e4cf79dfa/hegelkv/train_eval.py#L104-L123) includes edge candidates in its supervised log-sum-exp.

Portals can therefore reshape the learned vertical geometry even when they disappear from the final inference path.

**My leading hypothesis is that lateral proposals act as structured training-time alternatives that improve vertical discrimination.**

The existing [Track 3B runner](https://github.com/erzhu419/MEIS/blob/d308264ac9ba2a1eaf1ec83162850e2e4cf79dfa/hegelkv/v4/run_track3b.py#L146-L185) already saves q_drop and quotient_off_accuracy. Recover them before launching further experiments.

Use the ordered decomposition

$$
P-V=(P-P_{\rm off})+(P_{\rm off}-V).
$$

The first term measures dependence within the fitted checkpoint. The second captures the remaining retraining difference.

**High-upside new arm — t3b_shadow_portal**

- Generate the same valid portal candidates during training.
- Include them in auxiliary route supervision.
- Mask them before physical beam allocation.
- Completely remove their construction during inference.

If this reproduces R4's gain at $j_{\rm rt}=20$, you have discovered a potentially more valuable result than physical shortcut traversal on R4: **lateral structure that can be discarded after training**.

#### Finding 2 — Chart collapse is currently a single-seed diagnostic

The [scoreboard aggregator](https://github.com/erzhu419/MEIS/blob/d308264ac9ba2a1eaf1ec83162850e2e4cf79dfa/workflow/03_meis_v4/aggregate_wave1.py#L202-L215) reads r16[0] for both learned curvature and chart weights.

Consequently, the reported 94–99.6% concentration describes the first sorted fit of each arm. Recover all three seeds before declaring systematic collapse.

I would **welcome specialization** if it replicates. Forcing four charts to participate can destroy an efficient one-chart solution.

Run the following geometry controls:

1. Exact Euclidean $c=0$.
2. Single learnable curvature initialized near $c=1$.
3. Four-chart geometry.
4. Four-chart checkpoint with only its dominant chart retained at evaluation.

Cross the first three with portals on/off, using identical aligned initialization.

The interaction estimand is

$$
I=(A_{\rm mixed,P}-A_{\rm mixed,V})
 -(A_{\rm single,P}-A_{\rm single,V}).
$$

Only a positive matched interaction establishes an incremental benefit from mixed geometry.

Also log $\sqrt c\|v\|$, chart temperature, per-query entropy and the dominant-chart replay loss. Radius, curvature and temperature can compensate for one another.

For a heterogeneous R3/R4 shared model, encourage high **mutual information** between queries and chart choices:

$$
\mathcal L_{\rm chart}
=\lambda\big[\mathbb E_q H(\pi(q))-H(\mathbb E_q\pi(q))\big].
$$

This permits confident specialization while discouraging global collapse. Apply it only after demonstrating heterogeneous demand.

#### Why M2 behaves differently

The strongest comparison is the R3 true portal versus its sham.

| M2 R3 16K | Accuracy | Branch E | Hops |
| --- | --- | --- | --- |
| RC5-only | 80.52% | 64.5% | 0 |
| True portal | 72.09% | 52.4% | 1.029 |
| Sham | 82.73% | 66.6% | 1.033 |
| Weight-preserving sham | 80.51% | 59.2% | 0.870 |

True and sham have almost identical traversal frequency. The true destinations perform substantially worse.

The [M2 implementation](https://github.com/erzhu419/MEIS/blob/d308264ac9ba2a1eaf1ec83162850e2e4cf79dfa/hegelkv/v4/track1_asym_portal.py#L109-L145) groups irregular nodes by

$$
b(u)=\min(6,\lfloor\log_2 |{\rm span}(u)|\rfloor).
$$

M4 instead constructs peers at exact balanced-tree levels.

My diagnosis is **semantic similarity without structural interchangeability**. An M2 peer can have similar content while representing a different granularity, dependency structure or update scope. R3's matched-but-wrong branches make that especially dangerous.

One further confound is that full M2 activates o_inner and its associated training machinery, while RC5-only disables them. Track 1's R3 arms already use Poincaré geometry, so the negative result cannot be explained by the absence of hyperbolic geometry alone.

**Recommended M2 rescue:**

$$
s_{\rm edge}
=s_{\rm semantic}
-\lambda_s|\log(n_u/n_v)|
-\lambda_d|d_u-d_v|
-\lambda_r D_{\rm role}(u,v)
-\lambda_h h.
$$

Initially require compatible span scales, exclude ancestor/descendant pairs, allow one hop, and retain the best vertical continuation. Add RC5 + o_inner + no portal as the missing matched control.

Do not prioritize another unconstrained M2 portal sweep.

---

### 1C. Why four MoE centers still produce two effective Pareto modes

This result has a much sharper explanation than insufficient expert capacity.

#### Bottleneck 1 — The physical purchase combinatorics

The [packed R5 generator](https://github.com/erzhu419/MEIS/blob/d308264ac9ba2a1eaf1ec83162850e2e4cf79dfa/hegelkv/bench_suite.py#L657-L675) defines:

- DETAIL requires $D$.
- Macro requires $B$.
- Exception requires $B+O$.

The shared budget allows two terminal purchases.

Under ideal cold evidence coverage:

| Purchased set | Detail | Macro | Exception |
| --- | --- | --- | --- |
| $D,B$ | 1 | 1 | 0 |
| $B,O$ | 0 | 1 | 1 |
| $D,O$ | 1 | 0 | 0 |

The third set is dominated.

Moreover, [_required_detail](https://github.com/erzhu419/MEIS/blob/d308264ac9ba2a1eaf1ec83162850e2e4cf79dfa/hegelkv/v4/track3b_moe_curvature.py#L222-L285) reserves DETAIL whenever $p_D>0$ and the bid is feasible. Four of the seven canonical preferences have positive DETAIL weight.

Your four experts are operating upstream of a constrained action space with two particularly attractive physical plans.

EffCenters measures aggregate gate utilization. PairCos measures parameter orthogonality. Neither measures diversity of purchased evidence sets.

#### Bottleneck 2 — The learned Bloom sketch loses relational binding

This is the most concrete code-level explanation for the accuracy gap.

The [learned sketch](https://github.com/erzhu419/MEIS/blob/d308264ac9ba2a1eaf1ec83162850e2e4cf79dfa/hegelkv/v4/track3b_moe_curvature.py#L289-L337) represents a page using individual-token codes and elementwise maximum:

$$
b(P)=\max_{t\in P}f(t).
$$

The query representation is

$$
b(q)=\max(f(e),f(r)).
$$

Consider a directory node containing two unrelated records:

$$
(e,r'),\qquad(e',r).
$$

It contains both individual query tokens. Consequently,

$$
b(P)\ge b(q)
$$

coordinatewise, even though the requested pair $(e,r)$ is absent.

Its containment score can therefore reach the same maximum as a genuine match. **Additional training cannot eliminate this particular representational collision.**

The [deterministic sketch](https://github.com/erzhu419/MEIS/blob/d308264ac9ba2a1eaf1ec83162850e2e4cf79dfa/hegelkv/executor.py#L45-L78) hashes the joint entity–relation header before aggregation, preserving precisely that information.

#### Fix R5-A — Joint-address residual Bloom

Replace tokenwise pooling with

$$
b_{er}=\operatorname{TopK}_k
\left(W_2\sigma(W_1[e_e;e_r;e_e\odot e_r])\right),
$$

then OR or max-pool complete header codes into pages and ancestors.

Use an immutable deterministic hash channel plus a learned residual channel. Train with sibling hard negatives that share the entity or relation but never both.

Run:

| Arm | Purpose |
| --- | --- |
| Decoupled MoE + frozen 256-bit sketch | Isolate allocator quality |
| Decoupled MoE + current tokenwise sketch | Existing reference |
| Decoupled MoE + joint learned sketch | Identify binding recovery |
| Decoupled MoE + deterministic/learned hybrid | Highest-upside combination |

Match actual stored bytes. Current 128 floating-point channels occupy 512 bytes per node in FP32. The deterministic 256-element Boolean tensor occupies 256 bytes before bit-packing.

Measure false-positive rate by directory depth, true child survival and final D/B/O page hits.

#### Fix R5-B — Counterfactual plan-conditioned allocation

Remove the unconditional positive-DETAIL reservation and explicitly estimate the outcome of each feasible purchase plan:

$$
\widehat{\mathbf a}_S(x)
=(\widehat a_D,\widehat a_B,\widehat a_O).
$$

Train those estimates against counterfactual realized outcomes on the same training scene, then choose

$$
S^*=\arg\max_S
\left[
p^\top\widehat{\mathbf a}_S
-\lambda\max_g p_g(1-\widehat a_{S,g})
\right].
$$

Sample simplex interiors and faces during training. The present generator trains primarily on the three vertices and centroid, with a single preference per scene.

Before training anything, recompute

$$
\Delta H_{15}
=HV_{15}-\max_{i<j}HV(\{a_i,a_j\}).
$$

The observed $HV_{15}-HV_7=0.0350$ already establishes additional coverage from the larger preference grid. It does not establish a third effective mode.

There is an even subtler guard. Randomizing between DB and BO with probabilities $t$ gives the idealized vector $(t,1,1-t)$. Three mixture rates $t=0.25,0.5,0.75$ give $HV=0.375$ versus a best-pair HV of $0.3125$, despite using exactly two physical plans.

**Require improvement over the two-plan mixture envelope** for a genuine multi-mode claim. If you want a third structurally efficient plan, create a separate R5-v2 regime with three independently valuable pairwise evidence contracts.

---

## 2. Wave 2 changes before the full sweep

These are the changes I would send to the three workers immediately.

### Track 4 — Quotient contraction and fiber transport

**Approve the direction. This has the highest geometric novelty upside.**

Three implementation details determine whether it succeeds.

#### A. Contract only after physical feasibility

The execution order should be:

纯文本

`Propose physical candidates
→ apply visibility, cycle, version and hop masks
→ pack candidates across all live parent paths
→ resolve duplicate physical destinations
→ contract by query, level and equivalence class
→ select distinct classes
→ descend through the exact winning member`

Keep STOP purchases separate. Charge every evaluated candidate to pre-contraction routing width.

There is an important distinction between contracting candidates already in the frontier and scoring off-frontier class members. The latter performs an implicit lateral jump. Log and charge those jumps explicitly.

Add t4_contract_off_matched using exactly the same geometry, aligned initialization and numerical path. The existing glued baseline alone is insufficient to isolate contraction.

#### B. Avoid the zero-fiber gradient trap

A shared base coordinate combined with identically zero fibers makes all members indistinguishable initially. A squared zero-residual term can also have zero gradient.

Use a zero-output, gradient-live residual:

$$
s_u=s_{\rm base}(q,b_C)
+\sigma(g)\,q_f^\top U V z_u,
$$

with $U=0$, nonzero random $V$, nonzero query projections and $g=0$.

Add a class-level loss and a conditional member-level loss. Preserve supervision for the correct member even when its class representative initially loses.

#### C. Use a genuine quotient-preserving sham

The inherited _sham rotates peers independently and recomputes weights. That is unsuitable for testing exact class contraction.

Instead, apply one permutation $\pi$ within each eligible row and level:

$$
u\sim_{\rm sham}v
\iff
\pi^{-1}(u)\sim\pi^{-1}(v).
$$

Transport the original edge weights with that permutation. Assert class-size histogram equality, reciprocity and transitivity.

**Track 4 headline test:** Does contraction improve vertical search independently of physical hops, and do fibers recover member-specific distinctions that the quotient would otherwise erase?

### Track 5 — Multi-head dynamic transport

**The current mathematical success criterion needs correction before launch.**

The [Condition 10b generator](https://github.com/erzhu419/MEIS/blob/d308264ac9ba2a1eaf1ec83162850e2e4cf79dfa/remapkv/benchmark.py#L277-L311) admits a rank-one residual solution.

Let

$$
d=r_1-r_0,\qquad
x_0=\ell,\qquad x_1=\ell+d.
$$

A shared additive displacement cannot reverse their ordering.

However, the following affine reflection can:

$$
T(x)=x+r_1-
2d\frac{d^\top x}{\|d\|^2}.
$$

Because $\ell\perp d$,

$$
T(x_0)=\ell+r_1,\qquad
T(x_1)=\ell+r_0.
$$

The residual operator has rank **one**.

I numerically checked this construction on 192 random orthonormal frames with dimensions 8, 32 and 64. Maximum absolute error was below $10^{-15}$.

This actually sharpens Track 5's scientific contribution.

**The relevant breakthrough is query-dependent signed transport from causal revision evidence.** A single common translation has insufficient expressiveness. A rank-one bilinear residual can already represent a reflection.

Also, any symmetric positive-definite transport $G$ satisfies $d^\top Gd>0$, preventing this exact reversal under a shared affine offset. The support Gram should remain PSD. The query transport must permit signed action.

Add two controls:

- t5_metric_tensor_h1 — one-head bilinear action with the same architecture.
- t5_causal_reflector — construct a reflection from the stored previous and newly admitted rule representations, with no gold-page access.

Remove effective_metric_rank >= 1.9 as a success requirement. Retain it as diagnostic telemetry.

One more important guard: the existing probes have different probe_mix identities and weights, so q_hat is not literally identical across them. Equalize or randomize those nuisance weights independently of the required swap, and permute probe ordering.

For a genuine rank-$r$ discovery, introduce a separate **multi-transposition generalization** benchmark with independently revised orthogonal rule directions and measure operator reconstruction on the affected subspace.

### Track 6 — M3 revival

**This is the most urgent implementation correction.**

The specification currently requires every variable, including CUSUM state, to remain unchanged whenever $\alpha=0$.

That prevents three individually insufficient observations from accumulating evidence, unless an additional independent history mechanism exists.

Separate observation eligibility from durable commitment.

| State transition | Memory/Gram | Pending evidence | CUSUM |
| --- | --- | --- | --- |
| Rejected distractor | Frozen | Frozen | Frozen |
| Eligible observation | Frozen | Update | Update |
| Confirmed revision | Update | Clear | Reset |

Use

$$
e_t=\mathbf1[\ell_{\rm eligible}>\tau_e],
$$

$$
S_t=
\begin{cases}
S_{t-1},&e_t=0,\\
\max(0,S_{t-1}+z_t-\kappa),&\text{consistent evidence},\\
\max(0,z_t-\kappa),&\text{new conflicting candidate}.
\end{cases}
$$

$$
\alpha_t=e_t\,
\operatorname{DeadzoneGate}(\ell_{\rm commit}).
$$

Keep pending records keyed by semantic identity. Provide a direct commitment path for authoritative assertions.

The native [R2 generator](https://github.com/erzhu419/MEIS/blob/d308264ac9ba2a1eaf1ec83162850e2e4cf79dfa/hegelkv/bench_suite.py#L373-L384) explicitly distinguishes BBB from BAB. The second observation must reset incompatible pending evidence.

Two further requirements:

- Train pre-deadzone logits with auxiliary BCE. Native event labels supervise **commitment**, since only the third corroborating observation receives the positive label.
- Test downstream prediction invariance after inserting rejected distractors. The frozen executor exposes a previous-four-key probe window, which can change even when memory tensors remain frozen.

For the 1000:1 stress test, report the probability of **any** false commitment per episode. A per-event false-positive rate of $10^{-3}$ already implies approximately 63.2% contaminated episodes under independent errors.

### Recommended launch order

| Priority | Track | Reason |
| --- | --- | --- |
| P0 | T6 observe/commit separation | Prevents a logically impossible persistence test |
| P0 | T5 one-head and reflector controls | Corrects the central mathematical hypothesis |
| P0 | T4 contraction and gradient invariants | Prevents silent loss of routing supervision |
| P1 | M4 shadow portals | Potentially preserves R4 gains with zero deployment overhead |
| P1 | R5 joint-address sketch | Repairs a representational collision directly |
| P1 | T2A four-cell reconstruction | Establishes the causal reader mechanism |

---

## 3. Two unified 64K–256K architectures

### Blueprint A — MEIS-Reconstruct

**Recommended primary architecture. Highest probability of a decisive Wave 3 result.**

Use the long archive as persistent evidence storage and reconstruct a short, coherent working context for each question.

#### Concrete implementation

- **Track 3A:** Maintain four event-driven shell states and a bounded archive of previous scope states.
- **Track 3B-1:** Construct a hierarchical directory with learned curvature, aligned initialization and selective physical portals.
- **Track 2B:** Keep routing summaries GPU-resident. Use GPU routing and asynchronous host transfers to fetch selected evidence.
- **Track 2A:** Reconstruct the reader context using a shared chronological page set.

Suggested starting configuration:

| Parameter | Initial value |
| --- | --- |
| Physical page size | 64 tokens |
| Archive lengths | 65,536 / 131,072 / 262,144 |
| Shells | 4 |
| Archived scopes | 4 |
| Candidate pages | 64 |
| Reconstructed remote pages | 32 |
| Sink and local tokens | 64 + 512 |
| Compact context | Approximately 2,624 tokens |
| Physical portal hops | Maximum 1 initially |

The critical engineering bridge is a **causal natural-language event encoder** producing (scope, key, value, confidence, page_id, version) from public prefix content. Track 3A currently consumes structured events and explicit scope cues. Transfer to unrestricted English remains an experimental question.

Use chunk-local frozen Qwen representations and train the event adapter on procedurally generated dialogues with changing facts, historical questions, quoted statements and non-updating distractors.

The initial reader can remain fully frozen.

For this architecture, retain raw token IDs in host memory. Compact reconstruction needs those token IDs, so transferring complete KV pages for every selected span would waste bandwidth.

### Blueprint B — MEIS-HybridReplay

**Higher systems upside. Greater engineering differentiation.**

Maintain two reader paths and dynamically choose how much contextual reconstruction is necessary.

| Component | Function |
| --- | --- |
| Fast path | Track 2B sparse Triton decoding over original KV |
| Reconstruction path | Track 2A partial/full contextual replay |
| Temporal controller | Track 3A revision and scope uncertainty |
| Spatial controller | Track 3B curvature, evidence margins and portal ambiguity |

Estimate the expected benefit of reconstruction:

$$
\widehat{\Delta U}(q)
=f_\theta\left(
H_{\rm route},
\Delta s_{\rm top2},
C_{\rm revision},
D_{\rm temporal},
H_{\rm chart},
m_{\rm evidence}
\right).
$$

Reconstruct when

$$
\widehat{\Delta U}(q)>
\lambda_{\rm latency}T_{\rm replay}
+\lambda_{\rm transfer}B_{\rm PCIe}.
$$

Train this small gate on paired synthetic outcomes from the two frozen reader paths. Its labels represent realized improvements under counterfactual reconstruction.

For high-confidence static lookups, execute sparse decoding directly. For revisions, cross-session conflicts and compositional evidence, reconstruct.

A particularly promising extension is **versioned reconstruction caching**:

$$
\operatorname{cache\_key}
=(\text{ordered page IDs},\text{versions},
L_0,\text{position policy},\text{model ID}).
$$

Reuse the compact prefix across related queries until a relevant dependency changes. This directly integrates MEIS's earlier revision-blanket work with the new reader discovery.

### Two important deployment boundaries

**First**, the current Track 2B benchmark is a synthetic all-layer attention benchmark. The [graph implementation](https://github.com/erzhu419/MEIS/blob/d308264ac9ba2a1eaf1ec83162850e2e4cf79dfa/hegelkv/v4/track2_triton_offload.py#L594-L605) supplies every layer's query in advance, and the workload constructs controlled locality.

Real decoder layers have sequential hidden-state dependencies. Therefore the 13.11× speedup and 16.68× memory reduction are valid subsystem results. Real-model speedup and full-process VRAM remain to be measured.

**Second**, the published configurations for both Qwen2.5-1.5B-Instruct and 3B-Instruct specify max_position_embeddings=32768. [Qwen/Qwen2.5-1.5B-Instruct at main](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json?utm_source=chatgpt.com)

Blueprint A provides a clean opportunity to demonstrate retrieval over a 256K external archive while keeping the frozen reader inside its configured context range. Describe this explicitly as **256K-addressable external memory with compact LLM reconstruction**. For a native 256K attention claim, use an appropriately supported reader configuration and validate that separately.

---

## 4. The single highest-leverage Wave 3 experiment

### Causal long-context reconstruction under versioned interference

I would make this the flagship experiment of MEIS v4.

Construct a paired-world benchmark with:

- 64K, 128K and 256K natural-language archives.
- Multiple entities with overlapping semantic attributes.
- A→B→A scope returns and A→B→C revisions.
- Historical, current, comparative and unrelated questions.
- Two-session compositional evidence.
- Quoted and hypothetical distractors.
- Identical questions across paired worlds wherever possible.
- Frozen 1.5B reader, followed by unchanged-route transfer to 3B.

Break the existing rule-aware shortcut. The pinned [Tier-L re-verification](https://github.com/erzhu419/MEIS/blob/d308264ac9ba2a1eaf1ec83162850e2e4cf79dfa/workflow/03_meis_v4/reports/01_tierL_wave1_reverify.md#L48-L52) documents that the modified streaming predictor achieved **9,216/9,216** on Track 3A's tested generator. Include interleaved scopes, overlapping rule/local key populations, balanced repetition patterns and held-out update grammars.

### Exact primary factorial

Run the following $2^3$ design with identical page budgets.

| Arm | Temporal shells + archive | Geometric portals | Compact reconstruction |
| --- | --- | --- | --- |
| B0 | — | — | — |
| B1 | ✓ | — | — |
| B2 | — | ✓ | — |
| B3 | — | — | ✓ |
| B4 | ✓ | ✓ | — |
| B5 | ✓ | — | ✓ |
| B6 | — | ✓ | ✓ |
| **MEIS v4** | **✓** | **✓** | **✓** |

Use a matched single-state writer, aligned vertical geometry and sparse original-KV reader as the respective disabled controls.

Add three external anchors:

- Quest-HierTree + compact re-prefill.
- SnapKV + compact re-prefill.
- Oracle evidence + compact re-prefill.

The first two are particularly important. They directly test whether MEIS's learned memory contributes beyond generic retrieval followed by an improved reader.

Run the real Triton and reference implementations on identical selected routes. Require numerical parity within a predeclared tolerance before comparing deployment latency.

### Primary endpoints

| Endpoint | Proposed success threshold |
| --- | --- |
| Paired generation exact | ≥5 pp above strongest matched standalone arm |
| Temporal contribution | Positive paired gain on revisions and historical queries |
| Geometric contribution | Positive paired gain on compositional queries |
| Reconstruction contribution | ≥15 pp recovery on the reader-stress slice |
| Unrelated collateral | ≤1 pp degradation |
| Peak process VRAM | <12 GB including model and working memory |
| Systems contribution | Lower measured end-to-end latency than matched reference execution |
| Evidence budget | Identical across all non-oracle arms |

Use 256 independent paired scenes per length and three router seeds for confirmation. Freeze the benchmark before examining confirmation outcomes. Report paired scene-level confidence intervals, seed variability, total first-token latency, actual PCIe traffic and realized cache hit rates.

A practical scheduling strategy is:

1. Run the full factorial at 64K on one development seed.
2. Confirm the factorial at 64K and 256K on three independent seeds.
3. Use 128K for interpolation and system scaling.
4. Replay frozen 1.5B routes into 3B.
5. Evaluate KU and NoLiMa as untouched public transfer boundaries.

### Why this is the right flagship

The previous MEIS results established that narrow routing can retrieve the correct memory. Wave 1 established that a correct memory page can still be poorly represented for the frozen reader.

The next breakthrough is demonstrating that **the system can preserve the right historical state, locate the right distributed evidence, and reconstruct a context in which a small frozen LLM reliably understands it**.

That is a substantially stronger contribution than another isolated improvement in cache eviction or sparse attention.

---

## 5. Immediate execution recommendation

Run the attached CPU readback before consuming additional GPU time:

Bash

`python MEIS_v4_wave1_readback.py \
  workflow/03_meis_v4/results_wave1 \
  > wave1_mechanism_readback.json`

Then prioritize the following experimental investments.

| Rank | Experiment | Expected scientific leverage |
| --- | --- | --- |
| 1 | Four-cell compact reconstruction | Establishes the central reader mechanism |
| 2 | M4 shadow portals and fixed-curvature controls | Explains the unexpected R4 breakthrough |
| 3 | Track 5 single-head signed reflection | Corrects the expressiveness hypothesis |
| 4 | Track 6 eligibility/commit separation | Enables genuinely selective persistent memory |
| 5 | R5 joint-address sketch | Directly attacks lost relational information |
| 6 | Track 4 contracted classes and gradient-live fibers | Highest longer-term geometric novelty |

The most credible flagship today is **MEIS-Reconstruct**, with **MEIS-HybridReplay** as the higher-risk systems extension. Keep all three Wave 2 tracks active.

**VERDICT: APPROVE_WAVE2_WITH_SURGICAL_UPGRADES — PRIORITIZE_CAUSAL_CONTEXT_RECONSTRUCTION_FOR_WAVE3**

MEIS_v4_wave1_readback.py

ChatGPT 可能会出错。请核查重要信息。
