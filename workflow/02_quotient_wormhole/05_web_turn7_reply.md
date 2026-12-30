04_web_turn7_quotient_dossier.md文档03_pilot_scoreboard.md文档

[Repository Context: Repo: [https://github.com/erzhu419/MEIS](https://github.com/erzhu419/MEIS) | branch: exp/quotient-wormhole | commit: f1322e7be95f810926ff05bd12a0d7ef4d3e9863 | verified: https://github.com/erzhu419/MEIS/commit/f1322e7be95f810926ff05bd12a0d7ef4d3e9863]

Please respond strictly in **English**.

**Pre-send decision**: REUSE canonical bound thread `meis-v3-hegel-kv-gpt` (Turn 7) — direct architectural continuation and post-Turn-6 breakthrough test on `exp/quotient-wormhole` (`https://github.com/erzhu419/MEIS`, pushed HEAD `f1322e7be95f810926ff05bd12a0d7ef4d3e9863`), leaving frozen mainline `meis-v3-hegel-kv @ 6f627e5` completely untouched (`0 diff`).

Attached files:
1. `04_web_turn7_quotient_dossier.md` — complete self-contained dossier covering: (a) git provenance & Tier-L forensic audit + `69/69` CUDA pytest verification, (b) the user's exact geometric insight (`d = 0` equivalence-relation gluing vs `y = x + 1` function transport pipes in a continuous Poincaré disk), (c) all 5 code-verified root causes of why legacy `m4_hegel`/`m2_hegel` underperformed, (d) the complete Route-B Quotient-Space (`Type I`, implemented) & Fiber-Bundle (`Type II`, proposed) blueprint + `m2_hegel` normalization + two-stage warmup, and (e) full **27-run controlled Ampere results** (`R3`, `R4`, `R6-v4 opt1`) with exact 3-way confound decomposition (`shared-basis init` vs `sham` vs `true d=0 equivalence portal`).
2. `03_pilot_scoreboard.md` — exact auto-generated scoreboard with per-seed `R3` tables, `physical_edge_drop`, `quotient_drop`, `R4`, and real frozen Qwen `R6-v4 opt1` results.

Headline finding to stress-test honestly (no sugar-coating, no over-conservatism):
- `m4_quotient_portal` achieved **5/5 positive `quotient_drop`** (`+1.93±1.02%` 4K / `+1.70±0.73%` 16K) and **5/5 positive `physical_edge_drop`** (`+1.20±0.68%` 4K / `+3.36±1.32%` 16K, `no_hop_flips=0`, only `4` `df_flips` total solely on `s303 16K`, `t_cyc` cut ~5×) on `R3 compact OOD`, hitting **`96.45%` (4K) / `92.86%` (16K)** at `j_rt=22` (`46×` narrower than `b0_flat`'s `1019`), and cleanly self-gated to `hop=0.000, t_cyc=0` on `R4` and real frozen `Qwen2.5-1.5B-Instruct` `R6-v4 opt1` (`94.79% / 89.06%`, `3/3` converged).
- Critically, paired 3-seed controls ALSO exposed that `self.lateral=True` shared-basis init (`address.weight = context.weight`) explains `+4.99 / +5.25 pp` of the raw lift over `m4_vanilla` on `R3` (and ~2× on `R4`), while the pure `d=0` equivalence-portal delta on top of identical init + active rate is `+1.48 / +2.18 pp` vs `portal_sham` (`16K Branch E +6.54 pp`) and `+1.44 / +0.85 pp` vs `portal_OFF` (`16K Branch E +3.22 pp`).

Please answer the **3 focused questions in Section 6** of `04_web_turn7_quotient_dossier.md`:
1. **Paper Strategy**: Fold `m4_quotient_portal` (+ honest 3-way confound decomposition) into the current MEIS v3 paper vs keep `6f627e5` frozen and draft now?
2. **Minimal Closing Experiments** (if folding in): Exact smallest Ampere batch strictly required for top-venue rigor (including inspecting the `portal` vs `portal_OFF` `all_off_acc` nuance, `s303 16K`'s 4 `df_flips`, `m4_vanilla` shared-init control, and whether RC5 `m2_hegel` key normalization is worth testing now).
3. **Geometric / Methodological Critique & `>= 2` Next-Step Paths**: Stress-test Type I Quotient (`B_c^d / ~`) vs Type II Fiber-Bundle separation and our `m4_quotient_glued` failure analysis, and end with one crisp verdict line (`VERDICT: ...`).

# Turn 7 — Architectural and scientific ruling

**Choose Option 1. Fold the quotient portal into the current MEIS v3 manuscript after a tightly bounded closing batch. Keep 6f627e5 frozen and begin writing immediately.**

This result materially improves the paper. It changes the wormhole investigation from a negative architectural diagnosis into a successful mechanism redesign with measurable dependence on physical traversal.

There is also a particularly interesting mathematical discovery hiding in your implementation. The current portal implements a **learned bound on within-class score disagreement**. This provides a more precise theoretical interpretation than claiming exact zero-distance identification.

I inspected both attachments against the [pinned experimental branch](https://github.com/erzhu419/MEIS/commit/f1322e7be95f810926ff05bd12a0d7ef4d3e9863), including the geometry, partitioner, executor, training losses, evaluation interventions and launch manifests. The protected paths are unchanged.

I also prepared the closing experiment package.

It contains three scheduler manifests, an external initialization and replay helper, a reproducible scoreboard audit, reconstructed counts and the analysis protocol. I validated the manifest structure, arithmetic and synthetic callback behavior locally. The actual PyTorch/CUDA execution and checkpoint replay remain unverified here. No jobs were submitted.

---

# 1. Paper strategy — Fold it in

## 1.1 What has genuinely been established?

Your strongest new finding is the consistent reversal of the physical intervention effect.

| R3 compact OOD | Legacy M4 Hegel | M4 quotient portal |
| --- | --- | --- |
| 4K accuracy | 77.86% | **96.45%** |
| 16K accuracy | 76.91% | **92.86%** |
| 4K physical edge drop | −1.22 pp | **+1.20 pp** |
| 16K physical edge drop | −0.44 pp | **+3.36 pp** |
| 16K quotient drop | — | **+1.70 pp** |
| 16K hops/query | .404 | .082 |
| 16K cycle rejections | 1,242 | 254 |
| Peak routing width | 28 | **22** |

All five portal fits exhibit positive physical and quotient intervention effects at both lengths.

This is a meaningful mechanistic result. A trained hierarchy can exploit lateral access beneficially while retaining the successful radial Poincaré machinery.

The five-fit consistency deserves emphasis, although five positive independent signs give an exact two-sided sign-test $p=.0625$ for a single contrast. The two lengths and intervention types share models and cannot be pooled as twenty independent successes.

## 1.2 An important correction to the initialization discovery

I found a stronger initialization confound than the dossier describes.

The [executor initialization](https://github.com/erzhu419/MEIS/blob/f1322e7be95f810926ff05bd12a0d7ef4d3e9863/hegelkv/executor.py#L869-L889) performs **two** changes under lateral routing.

Python

`self.address.weight.copy_(self.context.weight)
self.topology.key.weight.copy_(eye)`

There is also a third difference. The [quotient constructor](https://github.com/erzhu419/MEIS/blob/f1322e7be95f810926ff05bd12a0d7ef4d3e9863/hegelkv/quotient/m4_quotient.py#L263-L280) constructs its directory before the executor. Vanilla constructs its default directory inside the executor, after several randomly initialized layers.

Consequently, identical training seeds can produce different initial tensors throughout the backbone.

The existing equivalence test establishes functional agreement **after loading the same state dictionary**. It does not establish identical initialization under independent construction.

Therefore, revise the three-way decomposition as follows.

| Contrast, matched s301–303 | 4K | 16K | Defensible interpretation |
| --- | --- | --- | --- |
| OFF − vanilla | +4.99 | +5.25 | Combined initialization and construction effect |
| Sham − OFF | −0.03 | −1.33 | Cost of the shuffled-peer implementation |
| Portal − sham | +1.48 | +2.18 | Advantage over corrupted peer assignment |
| Portal − OFF | +1.44 | +0.85 | Incremental retrained architectural benefit |
| Portal − same-weight quotient-off | +1.96 | +2.11 | Dependence on the enabled mechanism |

All differences are percentage points.

A second correction concerns the sham control. Its 16K realized active rate is 2.00% versus 1.82%, routing width is 26 versus 22, and hops are zero versus .077. The [sham implementation](https://github.com/erzhu419/MEIS/blob/f1322e7be95f810926ff05bd12a0d7ef4d3e9863/hegelkv/quotient/equivalence.py#L110-L177) rotates endpoints and recomputes their similarity weights.

It is a valuable corrupted-peer control. Exact matching of realized activity, width and traversal is currently unestablished.

## 1.3 Updated manuscript positioning

Keep the Turn 6 title.

> **What Must a KV Router Remember? Separating Update State, Search Width, and Answer Quality**

The quotient experiment belongs in the existing architectural section under a new subsection.

### When Do Lateral Connections Help?

Organize it into four steps.

1. Legacy affine transport produces strong logical redirection but negative mean physical dependence.
2. Restoring the full Poincaré hierarchy and aligned initialization recovers much of the lost quality.
3. Bounded equivalence-based portals produce consistent positive within-checkpoint intervention effects.
4. R4 and R6 expose selective physical traversal and its limitations.

Upgrade Table 3's R3 panel. Add the portal, OFF, sham and aligned vanilla rows. Put the full geometric derivation and seed-level interventions in the appendix.

**Do not replace the R6 cross-scale mainline.** The portal supplies a strong second architectural contribution that explains when additional topology becomes useful.

---

# 2. Exact minimal closing experiments

## 2.1 The all_off_acc observation is scientifically important

Your intuition about learned dependence is supported, but the current comparison mixes different interventions and populations.

I verified the following distinction directly in the [physical replay implementation](https://github.com/erzhu419/MEIS/blob/f1322e7be95f810926ff05bd12a0d7ef4d3e9863/hegelkv/executor.py#L2053-L2084) and [quotient proposal code](https://github.com/erzhu419/MEIS/blob/f1322e7be95f810926ff05bd12a0d7ef4d3e9863/hegelkv/quotient/m4_quotient.py#L210-L260).

| Intervention | Physical portals | Vertical peer scoring | Training |
| --- | --- | --- | --- |
| Portal | Enabled | Enabled | Portal |
| First-edge removal | First selected edge disabled | Enabled | Portal |
| all_off | Disabled | **Enabled** | Portal |
| quotient_off | Disabled | Disabled | Portal |
| portal_OFF | Disabled | Disabled | Independent OFF |

Moreover, physical diagnostics are governed by --interchange-pairs 32. The full quotient replay uses 128 pairs.

### The clean full-cohort decomposition

Using the rounded scoreboard and reconstructing integer correct counts from the compact R3 sampler, I obtain:

| 16K, matched three fits | s301 | s302 | s303 | Mean |
| --- | --- | --- | --- | --- |
| Portal − OFF | +1.92 | +1.07 | −0.46 | **+0.846** |
| Portal − same-fit quotient-off | +2.08 | +1.69 | +2.54 | **+2.105** |
| Same-fit quotient-off − OFF | −0.16 | −0.62 | −2.99 | **−1.259** |

The exact accounting identity is

$$
\boxed{
\underbrace{0.846}_{\text{net architectural gain}}
=
\underbrace{2.105}_{\text{enabled mechanism benefit}}
-
\underbrace{1.259}_{\text{disabled-backbone deficit}}
}
$$

This is one of the most interesting findings in Turn 7.

**The network learns to rely on the portal while partially sacrificing independent vertical-routing competence.** The evidence is consistent with specialization and co-adaptation. The precise training mechanism still requires identification.

The distinction explains why a strong positive intervention effect can coexist with a modest independently trained improvement.

### Why does OFF achieve 94.88% on the prefix?

The three matched OFF fits have 92.65% full accuracy and 94.88% prefix accuracy. Assuming the disabled-path readback is identical, the implied remaining 96-pair accuracy is approximately **91.91%**.

The first 32 scenes are empirically easier for OFF.

For the corresponding three portal fits, physical all_off accuracy is 90.41%, giving a matched-prefix deficit of 4.47 pp. This deserves investigation through full-cohort replay before assigning the difference to training specialization.

## 2.2 The four df_flips are unlikely to overturn the mechanism result

The [compact R3 sampler](https://github.com/erzhu419/MEIS/blob/f1322e7be95f810926ff05bd12a0d7ef4d3e9863/hegelkv/bench_suite.py#L592-L624) generates 24 query observations per scene pair.

- 16 B/E queries.
- 8 D/F control queries.

Across the five 16K diagnostic prefixes, the scoreboard implies:

| Quantity | Reconstructed count |
| --- | --- |
| Total query observations | 3,840 |
| Queries with a selected hop | 328 |
| Prediction flips | 137 |
| Net correct answers lost after deletion | **129** |
| D/F prediction flips | 4 |
| D/F observations | 1,280 |

Even under the worst possible attribution, where all four D/F changes contributed positively to the reported portal advantage,

$$
\Delta_{\mathrm{B/E}}
\geq
\frac{129-4}{2560}
=
\boxed{4.88\text{ pp}}.
$$

For s303 alone, the corresponding lower bound is $14/512=2.73$ pp.

This is a useful robustness result derived from the existing counts. It does not require another training run.

The remaining investigation should classify the four flips by:

- Scene, world, D versus F, and crossed source/local state.
- Correct → wrong, wrong → correct, or wrong → different wrong.
- First traversed edge and purchased pages before and after deletion.
- Whether the four observations originate from one repeated underlying control fact.

The current df_flips counter measures prediction changes. Its direction remains unknown until replay.

## 2.3 Recommended Ampere batch

**Four new fits are the minimum for the balanced portal comparison. Nine new fits are my recommended manuscript-closing batch.**

| Queue | Experiment | Seeds | New fits | Priority |
| --- | --- | --- | --- | --- |
| A | Full 128-pair physical replay | 303, 301, 302, 304, 305 | 0 | Mandatory |
| B1 | portal_OFF | 304, 305 | 2 | Mandatory |
| B2 | portal_sham | 304, 305 | 2 | Mandatory |
| C | m4_vanilla_aligned_AK | 301–305 | 5 | Strongly recommended |
| D | R6 portal OFF | — | 0 | Skip |
| E | M2 normalization | — | 0 | Defer |
| F | Glued retraining | — | 0 | Defer |

**Total — nine training jobs plus five checkpoint evaluations.**

### Queue C — Correct initialization control

Construct ordinary m4_vanilla using its original RNG order, then apply:

Python

`with torch.no_grad():
    model.address.weight.copy_(model.context.weight)
    torch.nn.init.eye_(model.topology.key.weight)`

Verify that precisely these two initial tensors changed.

This permits the ordered decomposition

$$
\begin{aligned}
P-V
={}&(V_{AK}-V)\\
&+(OFF-V_{AK})\\
&+(P-OFF).
\end{aligned}
$$

The three terms isolate the joint alignment intervention, residual construction differences and incremental portal architecture.

An additional address-only arm would be necessary to attribute the gain specifically to the address copy. I would avoid that stronger individual-matrix claim in this manuscript.

### Queue A — Full intervention replay

Resume final step-1600 checkpoints, retaining the original training configuration and sample stream.

Bash

`--eval-pairs 128 \
--diag-prefix-pairs 32 \
--interchange-pairs 128 \
--resume-from <pilot-checkpoint>/ckpt_latest.pt`

The attached helper records the original predictions, first-edge deletion, physical all-off, full quotient-off and per-query provenance.

Check that s303 reproduces its original 16K prefix counts before interpreting the remaining scenes.

### Statistical decision rule

Lock the principal extension endpoint to **16K paired-seed Portal − OFF accuracy**. Report 4K and Branch E as secondary endpoints.

The current matched 16K result is **+0.846 ± 1.204 pp**, with two positive fits out of three. Five fits may establish a consistent advantage or reveal that the incremental improvement is small.

Either outcome remains publishable alongside replicated physical dependence.

If the full physical effect persists while Portal − OFF disappears, claim **useful learned dependence and architectural co-adaptation**. Reserve a stronger architectural superiority claim for positive matched retraining evidence.

### Why skip RC5?

The [M2 implementation](https://github.com/erzhu419/MEIS/blob/f1322e7be95f810926ff05bd12a0d7ef4d3e9863/hegelkv/modules/m2_hegel.py#L126-L175) already normalizes its stored parent key.

The actual difference is that it propagates an unnormalized route descriptor into subsequent merges. The balanced directory's normalization changes what is propagated between levels.

A future RC5 experiment should test recursive descriptor normalization, preserving semantic summaries and recomputing the associated radii. A superficial additional normalization on the already normalized key could have negligible effect.

This is an independent research question. It adds little to the closing quotient experiment.

---

# 3. Geometric and methodological critique

## 3.1 Your original geometric intuition is fundamentally productive

The distinction between transport and identification is mathematically sound.

Consider

$$
T(x)=x+1.
$$

As a map on $\mathbb R$, it transports a coordinate by one unit.

The same transformation can generate the equivalence relation

$$
x\sim y
\iff
x-y\in\mathbb Z,
$$

producing the quotient $\mathbb R/\mathbb Z$.

Thus, the same function can participate in either construction. The decisive operation is whether the model identifies representatives or preserves them as separate states connected by a transformation.

Continuous hyperbolic geometry permits quotient constructions perfectly well. The associated quotient distance generally requires an infimum over chains of ordinary movements interleaved with free identifications. [webhomes.maths.ed.ac.uk](https://webhomes.maths.ed.ac.uk/~v1ranick/papers/bridsonhaefligerx.pdf?utm_source=chatgpt.com#page=88)

Your original conceptual distinction is worth retaining in the paper.

## 3.2 However, the implemented Type I portal has a more precise interpretation

The current implementation constructs genuine disjoint candidate classes. Its scoring rule remains a weighted approximation to identification.

Consider a two-member class with base scores $b_u,b_v$, shared weight $w$, and

$$
\epsilon=-\log w\geq0.
$$

The vertical peer scores become

$$
\tilde b_u=\max(b_u,b_v-\epsilon),
$$

$$
\tilde b_v=\max(b_v,b_u-\epsilon).
$$

An exact identity follows:

$$
\boxed{
|\tilde b_u-\tilde b_v|
=
\min\left(|b_u-b_v|,\epsilon\right)
}
$$

This deserves a small proposition in the manuscript.

**The portal clips within-class score disagreement to a learned tolerance.**

At high confidence, the representatives become nearly indistinguishable to the routing scorer. At lower confidence, some distinction survives.

This directly explains why approximate equivalence can be useful when learned peer assignments contain errors.

There are three remaining distinctions from exact quotient geometry.

1. With cosine similarity at most one and $\tau\geq0.25$,
  $$
w\leq\sigma(6)\approx0.997527.
$$
  The minimum residual toll is approximately 0.002476.
2. The [geometry implementation](https://github.com/erzhu419/MEIS/blob/f1322e7be95f810926ff05bd12a0d7ef4d3e9863/hegelkv/quotient/m4_quotient.py#L44-L92) retains representative-specific query updates and auxiliary regularization.
3. Equivalent parents can expose different children and different downstream evidence. Their transition behavior has not been identified.

I recommend the manuscript term **weighted quotient-inspired portal routing**, with exact quotient identification presented as the limiting construction.

This correction actually strengthens the mathematics.

## 3.3 Why m4_quotient_glued collapsed

Your gradient-cutoff hypothesis explains part of the risk, but both implementations apply the peer maximum. Consequently, that derivative alone cannot explain their enormous performance difference.

The most plausible explanation is a combination of three mechanisms.

### A. Vertical frontier displacement

Glued injects partner children directly as CHILD or LEAF candidates. These candidates can immediately consume vertical beam capacity and terminal purchase budget.

Portal exposes an explicit edge operation, retaining the destination as a subsequent routing state.

Both still compete in the executor's allocator. Their consequences for downstream search differ substantially.

### B. Self-reinforcing loss of supervision

The [coverage loss](https://github.com/erzhu419/MEIS/blob/f1322e7be95f810926ff05bd12a0d7ef4d3e9863/hegelkv/train_eval.py#L126-L153) contains the critical line

Python

`active = required & has`

When a required role becomes unreachable, its direct coverage loss disappears at that decision.

This permits a destructive training loop:

1. An incorrect partner displaces a gold continuation.
2. Later routing states lose access to that role.
3. The corresponding supervision disappears.
4. Training reinforces the remaining reachable alternatives.

This mechanism is especially plausible for B/E multi-role chains.

### C. The damage persists in the learned backbone

At 16K:

| Glued condition | Accuracy |
| --- | --- |
| Glued trained and enabled | 19.14% |
| Same weights, quotient disabled | 21.39% |
| Independently trained glued OFF | 88.15% |

Disabling the mechanism recovers only 2.25 pp. The remaining 66.76 pp deficit is consistent with a severe training-path failure.

The clean future diagnostic is a matched-initialization $2\times2$ experiment.

|  | No injected children | Injected children |
| --- | --- | --- |
| No peer score maximum | Vanilla control | Injection only |
| Peer score maximum | Scoring only | Current glued |

Record gold-role reachability at every depth, displaced gold candidates, peer overrides and the fraction of required roles excluded from coverage_loss.

---

# 4. Two high-upside next-generation architectures

## Path A — Exact quotient contraction with representative-preserving descent

**Priority 1.** This is the cleanest direct realization of your original insight.

For the finite routing graph, make all within-class transitions free and compute the induced quotient shortest-path distance.

$$
d_\sim([x],[y])
=
\inf_{\substack{x\sim a_1,\ b_m\sim y\\
b_i\sim a_{i+1}}}
\sum_{i=1}^{m}d(a_i,b_i).
$$

A globally exact distance is unnecessary in the production router. Use the finite quotient as a reference implementation and test a bounded approximation.

### Engineering implementation

1. Preserve the current causal LSH partitioner.
2. Assign each equivalence class a canonical ID.
3. Deduplicate the frontier by class before allocation.
4. Score each class once using a hard, untolled representative maximum.
5. Retain the winning physical representative and its provenance.
6. Expand one representative's children, with a bounded second expansion only when the first is inadequate.

Python

`class_score = scatter_max(base_score, class_id)
class_beam = topk(class_score, beam_size)
representative = argmax_member(class_beam)
next_nodes = children[representative]`

The important innovation is **class-level competition before physical expansion**.

This directly addresses the glued variant's beam displacement.

Add a weight-preserving shuffled-class control. Within each level and class-size stratum, permute physical identities and conjugate the adjacency matrix:

$$
A_{\rm sham}=PAP^\top.
$$

Carry the original edge weights with the permutation. This preserves reciprocity, degree, class sizes and the weight distribution. Report actual utilization after frontier deduplication.

This is the stronger falsification experiment for semantic equivalence.

## Path B — Canonical structural base with typed affine fibers

**Priority 2, with greater long-term scientific upside.**

Your Type II proposal becomes especially interesting when applied to the actual R3 generator.

The [R3 affine maps](https://github.com/erzhu419/MEIS/blob/f1322e7be95f810926ff05bd12a0d7ef4d3e9863/hegelkv/bench_suite.py#L400-L426) include permutations, signed scales, offsets and residuals.

A permutation-only fiber would therefore be insufficient.

Define a canonical representation for each branch:

$$
z_i=A_i x_i+b_i,
\qquad
A_i=D_iP_i.
$$

Here $P_i$ is a role permutation and $D_i$ a signed scale matrix.

The induced coordinate conversion becomes

$$
T_{j\leftarrow i}(x)
=
A_j^{-1}(A_ix+b_i-b_j).
$$

For invertible, globally compatible frames, this automatically satisfies

$$
T_{k\leftarrow j}\circ T_{j\leftarrow i}
=
T_{k\leftarrow i}.
$$

The permutation component connects naturally to established permutation-synchronization and cycle-consistency methods. [proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2013/file/3df1d4b96d8976ff5986393e8767f5b2-Paper.pdf?utm_source=chatgpt.com#page=1)

### The key architectural separation

| Component | Responsibility |
| --- | --- |
| Poincaré base | Retrieve the structural skeleton |
| Structural equivalence class | Share search and candidate allocation |
| Local affine frame | Preserve branch-specific coordinates |
| Revision state | Preserve live versus snapshot semantics |
| Final decoder | Apply the required coordinate conversion |

A critical constraint is that deferred conversion works only when earlier routing decisions are invariant or equivariant to the role transformation, or when all necessary roles are fetched together.

Otherwise, apply the appropriate transformation before the first role-sensitive decision.

For contradictory calibration, revoked links and noninvertible relations, retain independent representatives and reject the proposed identification.

This becomes a credible dedicated follow-up paper.

---

# 5. Final framing guards

Three remaining claims should be narrowed before manuscript drafting.

**Cycle reduction.** The 16K cycle-rejection reduction is approximately 4.89×, while hop frequency falls approximately 4.93×. The normalized figures suggest roughly unchanged cycle rejections per executed hop. Claim fewer aggregate cycle rejections. Intrinsically safer traversal remains unestablished.

**Self-gating.** R4 and R6 execute zero observed physical hops, yet their 16K vertical score-override rates are 6.70% and 3.90%. Report selective physical traversal. A zero mean q_drop does not establish identical predictions or complete mechanism inactivity.

**R6 comparison.** The new pilot measures paired routing, which must remain separate from Turn 6's generated-code results. Portal reaches 89.06% at 16K against vanilla's 90.62%. This is a useful compatibility boundary. Retain the stronger frozen B1 cross-scale generation experiment as the manuscript's central reader result.

---

## Final recommendation

The quotient portal has earned a place in the current paper. Its scientific contribution is the demonstration that **appropriately constructed lateral connections can acquire positive physical utility**, alongside a newly exposed interaction between initialization, learned dependence and independent vertical competence.

Complete the nine-fit closing batch and five checkpoint replays. Keep the mainline frozen. Begin drafting in parallel. Reserve exact quotient contraction, typed affine fibers, recursive M2 normalization and glued rehabilitation for the subsequent architectural study.

**VERDICT: OPTION_1_FOLD_IN_AFTER_MINIMAL_BATCH**

MEIS_T7_Closure.zip

ChatGPT 可能会出错。请核查重要信息。
