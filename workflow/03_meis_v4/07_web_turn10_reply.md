05_wave2_scoreboard.md文档06_web_turn10_wave2_results_and_wave3_plan.md文档

[Repository Context: Repo: [https://github.com/erzhu419/MEIS](https://github.com/erzhu419/MEIS) | branch: meis-v4-deep-exploration | commit: b6cf10b332b7c1d3c1a24cd30ffc0f170982553e | verified: https://github.com/erzhu419/MEIS/commit/b6cf10b332b7c1d3c1a24cd30ffc0f170982553e]

Please respond strictly in English.

Pre-send decision: REUSE canonical bound thread `meis-v3-hegel-kv-gpt` (Turn 10 — delta update delivering complete Wave 2 91/91 full-matrix + 8/8 vote-cap results executing Turn 9's surgical upgrades, plus concrete co-design of Wave 3).

Both attached files (`05_wave2_scoreboard.md` and `06_web_turn10_wave2_results_and_wave3_plan.md`) are committed and pushed on branch `meis-v4-deep-exploration` (`b6cf10b`, 0 diff on protected paths vs `744ff24`, Tier-L Pass-2 `VERDICT: PASS_P0_ZERO`, 0 missing, 0 NaN/Inf).

Key highlights to engage with boldly and mechanistically:
1. **Track 2A Four-Cell (`A/B/C/D`, 16K)**: Causal KV recontextualization (`C - A`) drives the huge gains (`+43.75/+40.62 pp` to `100.00%` on R6-Evicted 1.5B/3B, `+5/+6 pp` on NoLiMa, `~46-96 ms` vs `330-532 ms` for RoPE-only B which hurts 3/6 rows), **AND Cell C (physical RoPE + rebuilt KV) beats Cell D (compact RoPE + rebuilt KV) on 5/6 rows** — only LongMemEval-KU Quest shows `D > C` (`58.97% vs 52.56%`, `+6.41 pp`). Also **`Route ms = 213-278 ms` now dominates `Refill ms = 84-96 ms` by 2.5-3x**.
2. **Track 4**: Clean honest negative (`fiber`/`fiber_portal` hurt on R4; routing-side quotient contraction yields no convincing gain despite clean deduplicated switch rates).
3. **Track 5**: Clean rank hierarchy (`rank1/add_h4 = 50%/0%`, `causal_reflector = 100% Cond10b / 0% All-4 2-Rule (rank 1)`, `metric_h1 = 48.6%/0% (rank 2)`, `metric_h4/h8/h4_diag = 100.00% across all 10 conditions, rank 4`), noting the analytical-init caveat.
4. **Track 6**: M3 persistence gate 100% revived (`cond7_noise1000` 100.00% across all 4 suites, 0% EpFalse, 0 drift; `r2_native` 16.0 commits, 100% BBB commit, 100% BAB reject, nonzero ablation diff, 0 without CUSUM), while end-to-end R2 acc remains 6.15-7.08%.

Please answer Q1, Q2, and Q3 in `06_web_turn10_wave2_results_and_wave3_plan.md` with decisive, parallel-Codex-ready Wave 3 engineering specs (`Track 7: MEIS-Reconstruct` + `Track 8: Shadow Portal / R5 Joint-Address Residual Bloom / Track 5-6 triage`), and attach a lightweight helper script only if it adds high analytical value.

# MEIS v4 — Wave 3 architectural ruling

**GO for Wave 3. Make MEIS-Reconstruct the flagship, with Shadow Portal and joint-address binding as two independent breakthrough tracks.**

Wave 2 has changed the most promising scientific direction of MEIS. The strongest opportunity is now to separate **what the system remembers, what it retrieves, and how the frozen reader reconstructs the retrieved information**.

The ambitious target is a system that maintains a 256K-token archive, retrieves approximately 1–2K useful tokens, reconstructs their causal representations, and generates more accurately and efficiently than a conventional long-context reader.

I reviewed the supplied scoreboards and the relevant implementation at [the pinned commit](https://github.com/erzhu419/MEIS/tree/b6cf10b332b7c1d3c1a24cd30ffc0f170982553e).

### Engineering handoff

- MEIS_v4_wave3_dispatch.md — independent work packages for ten Codex workers, tensor contracts, experiments, controls and promotion gates.
- MEIS_v4_fourcell_audit.py — dependency-free paired-result analyzer, timing accounting and gap-bounded position implementation.

The helper passed synthetic schema tests for all six experimental rows and exhaustive checks on 1,023 small survivor layouts. The original per-item result JSONs were unavailable, so the actual paired fix/regression counts remain to be computed.

---

# Q1 — Track 7 · MEIS-Reconstruct

## 1.1 The most important new mechanistic finding

There is a particularly revealing interaction hidden in the Wave 2 scoreboard.

First, the precise comparison is **C wins four rows, ties one and loses one** against D. C is therefore undefeated on five of six rows.

More interestingly, consider the exact KU success counts implied by the percentages.

| KU metric | Selector | A | B | C | D | B−A | D−C | Interaction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Substring | Quest | 38 | 41 | 41 | 46 | +3 | +5 | **+2** |
| Substring | SnapKV | 44 | 41 | 46 | 45 | −3 | −1 | **+2** |
| Numeric | Quest | 39 | 45 | 43 | 50 | +6 | +7 | **+1** |
| Numeric | SnapKV | 46 | 45 | 48 | 48 | −1 | 0 | **+1** |

All denominators are 78. Define the difference in differences as

$$
I=(D-C)-(B-A).
$$

**The interaction is identical across both selectors on both metrics.**

The six-answer difference between Quest and SnapKV's substring response to compaction already exists before reconstruction. The corresponding numeric difference is seven answers.

This strongly motivates a different mechanistic interpretation of the Quest exception.

### My leading hypothesis

Three effects coexist.

1. **Contextual contamination.** Original prefix KV tensors incorporate information from preceding distractors. Selecting a page subsequently does not remove that information from its contextual representations.
2. **Artificial adjacency.** D makes originally distant records adjacent during reconstruction. This can introduce spurious associations between unrelated fragments.
3. **Read accessibility.** Compact positions change the query's relative rotational phases against selected evidence. This may help selectors delivering fragmented or incomplete evidence.

Quest's lower KU evidence-page recall and different selection geometry make the third effect particularly plausible. However, recall alone cannot establish this explanation.

RoPE is also not a monotonic distance-decay function. Its frequency-dependent interactions matter. D preserves chronological ordering while changing distances and adjacency.

One important qualification concerns R6-Evicted. Its oracle-page result establishes exceptional **reader recovery**. The [dataset implementation](https://github.com/erzhu419/MEIS/blob/b6cf10b332b7c1d3c1a24cd30ffc0f170982553e/hegelkv/sota_bench/datasets.py#L153-L179) neutralizes and excludes the directive page. Consequently, the two worlds have identical visible inputs. Correct oracle selection already resolves their ambiguity.

The unrelated-code recovery from 50–55% to 100% further supports the contextual-reconstruction explanation.

---

## 1.2 Track 7A — Crossed write/read RoPE

**This is my highest-priority Wave 3 mechanistic experiment.**

Your current four cells conflate two position-dependent operations inside C and D.

- Position coordinates when constructing the surviving prefix representations.
- Position coordinates when the subsequent question attends to those representations.

Separate them.

| Prefix KV source | Physical reading | Compact reading |
| --- | --- | --- |
| Original contextual KV | A | B-static |
| Physically rebuilt KV | C | **X — new** |
| Compactly rebuilt KV | **Y — new** | D |

For each layer, transform the prefix keys according to

$$
K_i^{w\rightarrow r}
=
R(p_i^r)R(p_i^w)^\top K_i^w.
$$

Keep $V_i$ unchanged. Use the corresponding read coordinates for the question and every subsequent generated token.

Prefer capturing pre-RoPE keys and applying one FP32 rotation. This avoids accumulated numerical round-trip error.

### Why this experiment is unusually valuable

**X and Y require two additional decodes and no additional reconstructed prefills**, provided C and D prefix states are retained.

| Contrast | Mechanism isolated |
| --- | --- |
| X−C | Compact reading after physical reconstruction |
| D−Y | Compact reading after compact reconstruction |
| Y−C | Compact reconstruction under physical reading |
| D−X | Compact reconstruction under compact reading |
| X−B-static | Reconstruction benefit under compact reading |

The particularly exciting outcome would be

$$
X>C,\qquad X>D.
$$

That would suggest a new architecture preserving physical geometry during memory formation while improving accessibility during retrieval.

### Mandatory implementation control

The current [recompression implementation](https://github.com/erzhu419/MEIS/blob/b6cf10b332b7c1d3c1a24cd30ffc0f170982553e/hegelkv/v4/track2_recompress.py#L149-L180) performs repeated online operations for B.

Implement B_static by rotating the selected prefix keys once per KV head and then using the same packed attention backend as C/D.

The existing 330–532 ms overhead represents the current implementation's cost. It does not establish an inherent computational disadvantage of static RoPE relocation.

---

## 1.3 Track 7A+ — Gap-bounded geometry

I recommend adding exactly two primary intermediate arms.

- G64_G64 — bounded gaps during both reconstruction and reading.
- P_G64 — physical reconstruction followed by bounded-gap reading.

For surviving physical token indices $p_i$, define

$$
\tilde p_i =
\tilde p_{i-1}+1+
\min(p_i-p_{i-1}-1,\Delta).
$$

Include the final gap to state.next_position, including when the original prefix endpoint has been excluded.

| $\Delta$ | Interpretation |
| --- | --- |
| 0 | D |
| 64 | One page of maximum empty spacing |
| 256 | Optional intermediate diagnostic |
| $\infty$ | C |

This preserves within-page geometry and separates disconnected records without consuming arbitrarily large position ranges.

### Decisive falsification experiment

Create 256 independent synthetic diagnostic scenes.

| Evidence completeness | Distractor similarity | Scenes |
| --- | --- | --- |
| Complete | Low | 64 |
| Complete | High | 64 |
| Incomplete | Low | 64 |
| Incomplete | High | 64 |

Hold surviving token counts constant. Additionally test shuffled internal gap lengths at fixed total span and isolated compression of the remote-to-tail gap.

Measure exact generation, correct-versus-foil logit margins and evidence attention mass.

This distinguishes temporal geometry, accidental adjacency and read accessibility.

**Do not train an adaptive C/D switch until measuring its attainable headroom.** For a paired binary endpoint,

$$
H_{\mathrm{switch}}
=
\frac{\min(n_{\mathrm{fix}},n_{\mathrm{regress}})}{n}.
$$

If this is below 2 pp on development data, prioritize a single intermediate geometry. An intermediate geometry can still repair examples missed by both endpoints.

---

## 1.4 Track 7B — Partial-layer causal replay

The most important implementation detail is that layer $b$'s prefix K/V are projected from the **input** residual $H_b$.

Consequently, replay starting at layer $b$ first changes contextual prefix KV at layer $b+1$, assuming unchanged positions.

### Exact screening matrix

Use zero-based layer indices.

| Arm | Qwen 1.5B | Qwen 3B | Purpose |
| --- | --- | --- | --- |
| full_refill | 0–27 | 0–35 | C reference |
| suffix_half | 14–27 | 18–35 | Retain upper-half reconstruction |
| suffix_quarter | 21–27 | 27–35 | Aggressive latency target |
| donor_only | None | None | Packed A reference |

The published model configurations specify 28 and 36 layers respectively, both with two KV heads. [Qwen/Qwen2.5-1.5B-Instruct at main](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json?utm_source=chatgpt.com)

### Implementation

At ingestion, optionally retain $H_b$ and the lower-layer KV.

At query time:

1. Gather the selected $H_b$ and lower-layer KV.
2. Reconstruct the surviving upper layers causally.
3. Assemble a consistent prefix cache.
4. Run the question through all layers.
5. Charge all gather, transfer and reconstruction costs.

Avoid strided layer replacement initially. Replaying isolated layers while retaining incompatible downstream residuals creates a substantially harder attribution problem.

### A higher-upside experiment before optimizing suffix replay

**Perform a remote-versus-tail KV intervention.**

Using the already generated A and C states, construct four physical-coordinate combinations.

| Remote KV | Tail KV | Interpretation |
| --- | --- | --- |
| Original | Original | A |
| Rebuilt | Original | Evidence representation repair |
| Original | Rebuilt | Local contextual repair |
| Rebuilt | Rebuilt | C |

If tail-only replacement recovers at least 80% of the R6 gain, implement a genuine tail-only causal refill conditioned on the original selected remote KV.

That could be substantially cheaper than storing intermediate residuals throughout a 256K archive.

### Promotion gates

- R6 world accuracy ≥99% and both-world paired accuracy ≥98%.
- At most one additional net error per public evaluation row relative to full reconstruction.
- Median charged refill ≤30 ms for approximately 1,600 surviving tokens.
- At least 1.5× faster than optimized full reconstruction on the same GPU.

For a literal +40 pp recovery on the existing 3B R6 cohort, all 128 worlds must remain correct.

A suffix inherits discarded context through $H_b$. Test this directly by changing only discarded tokens while freezing survivors, positions and routes. Strict deletion-sensitive applications should retain full causal reconstruction.

---

## 1.5 Track 7C — The 10× router redesign

**This deserves the largest individual systems-engineering allocation.**

The [current routing path](https://github.com/erzhu419/MEIS/blob/b6cf10b332b7c1d3c1a24cd30ffc0f170982553e/hegelkv/v4/track2_recompress.py#L285-L294) executes a full question forward pass, followed by GPU-to-host conversion, Python voting and sorting.

Optimizing Counter alone is unlikely to deliver the desired improvement.

I recommend three progressively stronger implementations.

### R0 — Exact GPU voting

- Device-resident integer histogram.
- One vote per eligible layer/head/page.
- Stable tie-breaking by physical page.
- No .tolist() synchronization.
- No unused vocabulary projection.

Require exact page-set parity with the current selector.

### R1 — Independent semantic page selector

Construct a small, persistent page index.

$$
Z_p\in\mathbb R^{4\times64}.
$$

Each 64-token page produces four 16-token subspan embeddings. Encode questions into up to eight corresponding subqueries.

The initial relevance score is

$$
s(p)=
\sum_j w_j\max_t\langle q_j,Z_{p,t}\rangle
+\lambda s_{\mathrm{lex}}(p).
$$

At 256K, the directory contains only 4,096 pages. Four BF16 64-dimensional vectors per page require **2 MiB**.

Start with direct GPU matrix multiplication over this directory. Require the hierarchical alternative to earn its advantage against this small exact scan.

Train the lightweight projection using disjoint synthetic dialogues containing revisions, historical questions, associative retrieval and semantically similar distractors. Include a training-free lexical control.

### R2 — Adaptive semantic coverage

Replace independent top-K with nested selection maximizing marginal semantic coverage.

$$
F(S)=
\sum_j w_j\max_{p\in S,t}
[\langle q_j,Z_{p,t}\rangle]_+.
$$

Penalize redundant candidates during greedy selection. Count neighboring context pages against the same K budget.

Choose among $K\in\{8,16,32\}$ using

$$
K^*=
\arg\max_K
\left[
\widehat P(\mathrm{correct}\mid x,K)
-\lambda T(K)
\right].
$$

Allowed features include score margins, entropy, subquery coverage, redundancy and session dispersion.

Train the controller on synthetic reader outcomes. Freeze it before public evaluation. Never expose gold evidence recall, benchmark identity or reference correctness.

**Mandatory falsifier:** shuffle the controller's K assignments across questions within length while retaining the exact K histogram.

If adaptive K cannot beat this control, its apparent benefit probably comes from the budget distribution.

### Router targets

| Metric | Target |
| --- | --- |
| Median routing latency | ≤20 ms |
| Relative speedup | ≥10× against exclusive-GPU re-timing |
| Mean selected pages | ≤16 |
| Public accuracy loss | ≤1 net item per suite |
| Adaptive-policy gain | ≥2 pp or ≥20% fewer pages at matched quality |

Wave 2 already demonstrates why this approach matters. NoLiMa SnapKV reached 11% accuracy at only 54% recall, yet fell to 5% at 100% recall.

The controller should optimize expected reader success.

---

## 1.6 Track 7D — Real 64K–256K deployment

I recommend building two serving paths sharing the same retrieval interface.

### Path A — Raw archive reconstruction

This is my preferred flagship.

Keep raw token IDs, the semantic index, causal update memory and version information. Reconstruct the selected prefix directly.

At 262,144 tokens, int32 token IDs occupy only 1 MiB. This path can avoid constructing an entire long-prefix reader KV cache.

### Path B — Warm hybrid KV replay

For previously materialized prefixes, use Track 2B's pinned-memory handling, versioned GPU page cache and coalesced transfers.

Use dense causal attention for multi-token reconstruction. Compare Track 2B's single-query Triton kernel with dense packed attention for actual sequential decoding.

The Wave 1 scoreboard contains an important distinction.

| 262K, K=4 | GPU-resident Triton | CPU offload, 90% hit |
| --- | --- | --- |
| 1.5B | 13.11× | 1.40× |
| 3B | 12.54× | 1.35× |

The large speedup and large memory reduction came from different configurations. Wave 3 should explicitly attempt to combine them.

### Position-range contract

Both published Qwen configurations specify max_position_embeddings=32768. [Qwen/Qwen2.5-1.5B-Instruct at main](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json?utm_source=chatgpt.com)

For longer archives, I recommend bounded reader coordinates with

$$
\Delta_{\mathrm{safe}}=
\min\left(
64,
\left\lfloor
\frac{32768-N_{\mathrm{surv}}-N_{\mathrm{online}}}{m}
\right\rfloor
\right),
$$

where $m$ counts nonempty omitted gaps.

Report 256K archive access separately from native 256K full-model attention.

### End-to-end evaluation

Run genuine native Full KV separately. The current four-cell selector can [truncate full_kv to the earliest eligible pages](https://github.com/erzhu419/MEIS/blob/b6cf10b332b7c1d3c1a24cd30ffc0f170982553e/hegelkv/v4/track2_recompress.py#L281-L283).

Measure:

- Cold ingestion-to-first-token latency.
- Warm question-to-first-token latency.
- Incremental decoding latency.
- Total time for fixed 8-token and 32-token outputs.
- Natural-generation accuracy.
- Peak VRAM including index construction.
- CPU memory, transfer bytes and actual cache hit rates.
- Amortization over 1, 8 and 32 queries per archive.

Include ordinary retrieved-text concatenation with contiguous prefill as a serious baseline. This will establish whether MEIS adds value beyond conventional retrieval and reprompting.

Defer 7B until the first two models pass the integrated system gate.

---

# Q2 — Track 8 · Independent breakthrough branches

## 2.1 Track 8A — Standalone Shadow Portal

**This is my highest-upside learning-mechanism experiment.**

Wave 1's zero inference hops do not establish zero training hops. The existing implementation also contains a straight-through gradient path and a candidate-dependent geometric regularizer.

The [executor](https://github.com/erzhu419/MEIS/blob/b6cf10b332b7c1d3c1a24cd30ffc0f170982553e/hegelkv/executor.py#L1530-L1557) provides a clean intervention point.

### Proposed operator

Let $V$ denote feasible vertical candidates and $E$ the legal shadow edges at the same vertical parents.

Define

$$
u(S)=
\sum_{i\in S}
\operatorname{softmax}(s_S)_i
\operatorname{sg}(f_i),
$$

$$
d=u(V\cup E)-u(V).
$$

Add the following term to the existing vertical evidence update:

$$
\boxed{
h_{\mathrm{new}}
=
h_{\mathrm{vertical}}
+
\lambda[d-\operatorname{sg}(d)]
}
$$

Start with $\lambda=1$.

The hard forward trajectory remains vertical. The backward pass receives the counterfactual candidate-score gradient.

Keep geometric radius penalties, hard allocations, actual evidence reads and route supervision vertical-only.

### Minimal R4 matrix

| Arm | Curvature | Shadow | Balance | Physical edges |
| --- | --- | --- | --- | --- |
| V | Mixed | — | — | — |
| S | Mixed | Real | — | — |
| Z | Mixed | Permuted | — | — |
| B | Mixed | — | Yes | — |
| S+B | Mixed | Real | Yes | — |
| H | Mixed | — | — | Original |
| FV | Fixed four charts | — | — | — |
| FS | Fixed four charts | Real | — | — |

**24 discovery fits**, followed by five-seed confirmation of the locked finalists.

Use live chart probabilities for

$$
L_{\mathrm{balance}}
=
0.01\,D_{\mathrm{KL}}
(\bar\pi\parallel U_4).
$$

The stored last_chart_weights are detached and unsuitable as a training loss.

### Promotion

Require all of the following.

- S−V ≥5 pp at 16K.
- S−Z ≥3 pp.
- Positive direction on at least two of three discovery seeds.
- Zero physical shadow hops during both training and inference.
- Identical exported vertical inference width and fixed-weight forward logits.

If B alone matches S within 1 pp, prioritize the simpler chart-balancing mechanism. If S+B wins independently, promote their interaction.

---

## 2.2 Track 8B — R5 Joint-Address Residual Bloom

The current learned sketch has a fundamental representational limitation.

Suppose an interior directory node contains

$$
(e,r'),\quad(e',r).
$$

Tokenwise max pooling can report a match for the absent address $(e,r)$.

Increasing the number of token-level bits cannot eliminate that ambiguity in general.

### Proposed joint sketch

For each complete public record header,

$$
a=(e,r),
$$

construct

$$
b(a)=
\left[
H_{128}(e,r),
\operatorname{Top4}
\left(
\mathrm{MLP}[e,r,e\odot r]
\right)
\right].
$$

Use:

- 128 deterministic joint-hash bits.
- 128 learned four-hot residual bits.
- Straight-through sparse training.
- Bitwise OR over complete, causally visible records.
- The same encoder for query and record addresses.
- Crossed-address and wrong-relation hard negatives.

Exclude private bytes, values and answer-role annotations.

### The overlooked zero-training ceiling

The [R5 generator](https://github.com/erzhu419/MEIS/blob/b6cf10b332b7c1d3c1a24cd30ffc0f170982553e/hegelkv/bench_suite.py#L666-L684) has only

$$
64\times16=1024
$$

possible public addresses.

An exact address-presence bitmap costs **128 bytes per node**. The current 128-channel FP32 soft sketch occupies 512 bytes before other overheads.

Implement this exact bitmap immediately as a diagnostic ceiling. It will reveal whether binding collisions are still the dominant limitation.

### Eight-arm R5 matrix

| Arm | Sketch | Allocator |
| --- | --- | --- |
| Original | Soft-128 | Existing |
| T256 | Tokenwise sparse | Existing |
| H256 | Joint hash | Existing |
| U | Joint hash + unbound residual | Existing |
| J | Joint hash + bound residual | Existing |
| Exact1024 | Exact address bitmap | Existing |
| H256-A | Joint hash | Conditional |
| J-A | Joint residual | Conditional |

**24 discovery fits.**

The second allocator matters because the existing [detail reservation mechanism](https://github.com/erzhu419/MEIS/blob/b6cf10b332b7c1d3c1a24cd30ffc0f170982553e/hegelkv/v4/track3b_moe_curvature.py#L222-L237) encourages the persistent DB/BO two-mode solution.

Replace mandatory detail reservation with predicted preference-weighted marginal utility over feasible page sets, conditioned on valid cached dependencies.

### Critical dH15 correction

The existing [Track 3B runner](https://github.com/erzhu419/MEIS/blob/b6cf10b332b7c1d3c1a24cd30ffc0f170982553e/hegelkv/v4/run_track3b.py#L210-L218) computes its stored delta_H using the first seven preferences.

Recompute independently:

$$
dH_{15}
=
HV(P_{15})
-
\max_{i<j}HV(\{p_i,p_j\}).
$$

Enumerate all 105 pairs.

Also distinguish newly paid physical pages from evidence carried through a valid cache hit. Evaluate original and post-edit cuts separately.

### Two independent breakthrough criteria

**Binding breakthrough**

- J exceeds H256 and U by ≥0.02 HV at 16K.
- Lower subtree false-positive rates.
- Worst-goal floor regression ≤0.01.

**Policy breakthrough**

- $dH_{15}\ge0.01$ on at least four of five confirmation fits.
- Positive scene-bootstrap lower bound.
- Held-out preference utility exceeds the best two-policy mixture.

The second criterion matters because a nonlinear hypervolume improvement can arise from probabilistic mixtures of two existing action policies.

---

## 2.3 Track 5, Track 6 and Track 4 triage

### Track 5 — Spend 2%

There is a particularly important mathematical countercontrol.

For two independent orthogonal symbol swaps, define

$$
D=[v'_1-v_1,\ v'_2-v_2].
$$

Then

$$
T=I-2D(D^\top D)^\dagger D^\top
$$

implements both reflections when the swap directions have the required orthogonality.

The correction has rank at most two.

The present causal reflector retains only the latest rebind direction. Its failure establishes a limitation of that implementation. H4 establishes constructive sufficiency, while the minimum necessary rank remains open.

Run:

1. Two-stored-reflector analytical control.
2. H4 analytical geometry with admission-only training.
3. H4 random gains.
4. H4 independently initialized projections and gains.

Changing only the shared orthogonal QR seed is insufficient because the transformations can cancel algebraically.

Log actual semantic rebind activation and per-head gradient norms.

### Track 6 — Spend 3%

I found a more actionable discrepancy than the training duration.

The synthetic revival uses approximately

$$
M' = M+\alpha(v-Mk)k^\top.
$$

The inherited native [slow-memory update](https://github.com/erzhu419/MEIS/blob/b6cf10b332b7c1d3c1a24cd30ffc0f170982553e/hegelkv/executor.py#L424-L434) uses

$$
M' = M+0.15\alpha(v-Mk)k^\top.
$$

A perfect single commit can therefore move the native slow memory only 15% toward its target.

Test frozen checkpoints with:

| Intervention | Diagnostic |
| --- | --- |
| Persistence off | Existing causal reference |
| Slow gain 0.15 | Existing behavior |
| Slow gain 1.0 | Write-strength bottleneck |
| Three-match-only | Isolate Page/CUSUM contribution |

For the gain comparison, replay identical gate outputs.

Measure $M_{\mathrm{slow}}k_{\mathrm{write}}$, $M_{\mathrm{slow}}q$, BBB target-minus-old margins, actual answer flips and BAB collateral.

The reported 0.0123 logit difference is a maximum. Its downstream decision effect is still unknown.

Only promote a 1,200-step training comparison if the stronger write produces at least +5 pp BBB accuracy with ≤1 pp BAB regression.

### Track 4 — Retire

**Approve retirement of routing-side contraction and fiber transport under the tested schedule.**

The substantial argmax switching establishes that the operator is active. Its lack of reliable accuracy improvement, combined with R4 degradation, makes it a poor next investment.

Keep the implementation archived. Allocate zero additional Wave 3 jobs.

---

# Q3 — Wave 3 master launch contract

## 3.1 GPU-hour allocation

| Priority | Track | Allocation | Principal objective |
| --- | --- | --- | --- |
| 1 | T7C semantic routing | 25% | 10× faster selection |
| 2 | T7D integrated serving | 20% | Real 64K–256K quality and latency |
| 3 | T7A crossed geometry | 15% | Separate write/read effects |
| 4 | T8A Shadow Portal | 15% | Training-only geometric transfer |
| 5 | T7B partial replay | 10% | ≤30 ms reconstruction |
| 6 | T8B joint binding | 10% | HV and allocation breakthrough |
| 7 | T6 native readout | 3% | Commit-to-answer causality |
| 8 | T5 learned geometry | 2% | Analytical-init falsification |
| — | T4 | 0% | Closed |

**95% of compute goes to the three main breakthrough directions.**

## 3.2 Ten independent Codex work packages

| Worker | New module responsibility |
| --- | --- |
| 0 | Shared contracts, runner, manifests, integrity audit |
| 1 | Crossed RoPE and bounded-gap layouts |
| 2 | Packed KV parity, causal replay and tail intervention |
| 3 | Exact GPU voting and question-forward profiling |
| 4 | Independent semantic page index and selector |
| 5 | Adaptive semantic coverage and page-budget controller |
| 6 | Triton integration, offload and end-to-end timing |
| 7 | Shadow Portal |
| 8 | Joint-address Bloom and allocation |
| 9 | Track 5/6 bounded probes |

Use separate worktrees with exclusively additive files under hegelkv/v4/w3/. Worker 0 exclusively owns shared interfaces and aggregation.

## 3.3 Launch sequence

| Stage | Experiments | Gate |
| --- | --- | --- |
| 3.0 | Existing JSON paired audit, CPU fixtures, packed parity | Exact identities |
| 3.1 | Six 16K reader rows × A/B-static/C/D/X/Y | Reproduce C recovery |
| 3.2 | G64, suffix replay, GPU voting, independent selector | Mechanism and timing gates |
| 3.3 | R4 24 fits + R5 24 fits, parallel | Promote only qualifying arms |
| 3.4 | 16K/64K integrated 1.5B and 3B | Quality and end-to-end latency |
| 3.5 | 128K/256K scaling and five-seed branch confirmation | Locked confirmation |

Use fresh discovery seeds 401–403 and confirmation seeds 404–408 for the learning branches.

### Integrity requirements

- Distinguish R6's 128 world observations from 64 paired observations.
- Record selected page IDs, token hashes, write/read layout hashes and prefix versions.
- Preserve the current KU evidence-preserving packing protocol for compatibility. Add a separate chronological answer-blind packing protocol because the [existing packer](https://github.com/erzhu419/MEIS/blob/b6cf10b332b7c1d3c1a24cd30ffc0f170982553e/hegelkv/sota_bench/datasets.py#L204-L231) reserves evidence sessions using annotations.
- Require independent causal memory for live R6-Evicted routing. Identical stateless inputs cannot distinguish its two worlds.
- Keep public evaluation labels entirely outside router development.
- Re-time exclusive GPUs with fresh allocation accounting.
- Preserve all protected paths and verify the frozen diff after integration.

The largest observed primary C/D difference is five net answers. Even an ideal 5–0 discordance table gives a two-sided exact McNemar $p=0.0625$. Treat geometry selection as discovery until independent confirmation.

### Final system promotion

At 64K, require:

- At least 20% lower median warm end-to-end latency for 32 generated tokens.
- No p95 latency regression.
- Fresh synthetic quality within 1 pp of the strongest comparable baseline.
- Separate measurements against the fastest and most accurate baseline.
- Positive paired quality and latency evidence against the same comparator before claiming simultaneous superiority.

---

# Final strategic judgment

The strongest potential breakthrough is **query-conditioned causal reconstruction of memory**, combining three independently testable innovations:

1. A fast semantic directory deciding what information deserves reconstruction.
2. Separate memory-writing and memory-reading coordinate systems.
3. A compact causal reader that reconstructs useful representations on demand.

Shadow Portal offers a complementary breakthrough in training-time geometry. Joint-address binding offers a complementary breakthrough in preference-conditioned memory allocation.

If Wave 3 succeeds, MEIS could advance from a hierarchical KV routing architecture into a general architecture for maintaining large memories and dynamically constructing small, high-quality inference contexts.

**VERDICT: APPROVE_WAVE3_MEIS_RECONSTRUCT — PRIORITIZE CROSSED WRITE/READ GEOMETRY, INDEPENDENT SEMANTIC ROUTING, AND REAL END-TO-END SCALING.**

MEIS_v4_wave3_dispatch.mdMEIS_v4_fourcell_audit.py

ChatGPT 可能会出错。请核查重要信息。
