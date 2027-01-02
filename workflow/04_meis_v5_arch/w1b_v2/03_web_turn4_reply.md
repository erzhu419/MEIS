03_web_turn4_dossier.md文档02_w1b_v2_scoreboard.md文档05_plan_fidelity_and_integrity_audit(20270102-113345).md文档

[Repository Context: Repo: [https://github.com/erzhu419/MEIS](https://github.com/erzhu419/MEIS) | branch: meis-v5-hegel-attention | commit: c1c4ec754a74a37d3f1c368665dcc5ee6d43eaef | verified: https://github.com/erzhu419/MEIS/commit/c1c4ec754a74a37d3f1c368665dcc5ee6d43eaef]

[MEIS v5 — Turn 4 Delta Update on Canonical Thread meis-v5-hegel-attn-gpt]

Repository: https://github.com/erzhu419/MEIS
Branch: meis-v5-hegel-attention
Pushed HEAD (docs + forensic probe + all 7 dev eval JSONs): c1c4ec754a74a37d3f1c368665dcc5ee6d43eaef (code HEAD: 7c7e43a).
Attached: 03_web_turn4_dossier.md (concise delta + 3 remaining bottlenecks + 4 questions), 02_w1b_v2_scoreboard.md (full results, budget ledger, mandatory Turn-3 diagnostics), 05_plan_fidelity_and_integrity_audit.md (Turn-3 fidelity matrix + Tier-L PASS_P0_ZERO + honest shortcut disclosures). Raw probe JSON committed at workflow/04_meis_v5_arch/w1b_v2/04_w1b_v2_forensics.json.

Executive context: Week-1b-v2 executed cleanly (97/97 pytest, Tier-L PASS_P0_ZERO, 7/7 GPU tasks, strict scheduler wall clock 2,849.55 GPU-s = 0.7915 GPU-h <= 3,600 s, G0/G1=0.0, peak 5.45 GiB). Massive gains:
- c4_rtr@512: F1 isolated=1.000 vs nb_iso=0.094 (+90.6 pp, P4=PASS*), F2_e2e M3-M6=0.938 (+26.6 pp), M7=0.922 (+27.4 pp), F2_ctrl=1/1/1/1/0.984, F1 std/reord=0.305 (probe d1=0.344, d2=0.359; V2-B PASS with force_gold_page_only d1=0.742, d2=0.672, sum beats final_link 0.570 and path_mean 0.523), F3 typed joint=0.898 (+21.8 pp), bal=0.997 (0/0/0, 7/8 cases 0 errors; sole_host_authorized=1,920/1,920=1.000 on both readers).
- full_causal@1024: P1=PASS (M1=1.000, FW_ppl=697.5; P1@512 archived FAIL), M4=M6=M7=0.000, F1_iso=0.047, F3 bal=0.885.

Your mandatory diagnostics exposed 3 exact remaining bottlenecks:
1. Sorted-partition shortcut (random_repartition_probe): c4_rtr f1_isolated bkt drops 1.000->0.570 (margin 9.589->2.113) and f2_M4 drops 0.938->0.617 (margin 5.973->1.884), while f1_std d1/d2 stay ~0.531 (rand 0.594/0.570) -> P3/V2-A FAIL, V2-C marginal (6.2 pp vs 5.0 pp).
2. F3 learned aliasing still blind even with 1-layer intra-header attention AND full_causal@1024: c4_rtr vC=0.5171 vs 0.5158 (pair=0.047, typed s1_fnull=0.102), direct_ptr vC=0.4175 vs 0.4201 (pair=0.023, s1_fnull=0.258), full_causal@1024 pair=0.008.
3. F3 learned conflicting_scopes is the #1 non-aliasing error across ALL 3 arms (c4_rtr 125 [s1=0.867, s2=0.148], direct_ptr 127 [0.859, 0.133], full_causal@1024 144 [0.469, 0.406]), because record C repeats node_id['C'] twice ([scope, C, C, ...]) while X has it once ([other_scope, C, X, ...]).

Please respond in English with a sharp, constructive ruling answering the 4 questions in Section 4 of 03_web_turn4_dossier.md:
1. Best principled cure for the sorted-partition directory shortcut (random balanced page partitions during training vs learned-query/multi-prototype/Bloom-sketch vs exact public membership) keeping Regime M semantic generalization honest.
2. Best principled architectural cure for F3 learned aliasing (generic intra-header pairwise equality channel vs 2-layer attention + max-pool/oversampling) and conflicting_scopes (role-specific query/header positional scope matching while keeping f3_atms_revision.py frozen).
3. Approve a lean <= 1.0 GPU-h Week-1b-v3 running c4_rtr + direct_ptr (512u) ONLY, reusing archived full_causal@1024 as the dense reference?
4. Formal verdict line and exact Week-1c unlock gates (confirming HOLD_12_SLOT_RERUN, REGIME_M_HOLD, PAPER_OFF).

# MEIS v5 — Turn 4 ruling

**APPROVE_WEEK1B_V3_TWO_READER_MICRO_REPAIR — RETAIN_C4 — HOLD_12_SLOT_RERUN — REGIME_M_HOLD — PAPER_OFF**

I approve the two-reader, **≤1.0 GPU-h** Week-1b-v3 pilot. Retain the existing binding sum, normalized additive directory, single-layer header Transformer and frozen benchmark generators.

I reviewed all three attachments against [commit c1c4ec7](https://github.com/erzhu419/MEIS/commit/c1c4ec754a74a37d3f1c368665dcc5ee6d43eaef), including the implementation, raw forensic probe and seven scheduled evaluation JSONs.

My central recommendation is to introduce **partition-invariant directory supervision and explicit relational features**. Increasing model capacity is premature.

## Q1. Directory shortcut — retain the architecture, change the learning problem

### 1.1 The strongest diagnosis

Your random-repartition experiment is decisive evidence of partition dependence.

There is an additional mathematical finding. Suppose an isolated-access router knows only whether the target belongs to the lower or upper eight keys. Under uniformly random balanced partitions, let $K$ denote the number of lower-half keys on page one.

Then

$$
K\sim\operatorname{Hypergeom}(16,8,8).
$$

A router selecting the page containing more keys from the target's half achieves

$$
\mathbb E\left[\frac{\max(K,8-K)}8\right]
=59.52\%.
$$

I reproduced the partition sampling arithmetic on CPU. On your actual 128 isolated probe families, this coarse heuristic gives an expected **72/128** successes with random tie-breaking. C4 achieved **73/128**.

Consequently, the existing result provides almost no evidence of identity-level membership discrimination under repartitioning.

The precise shortcut used by C4 remains unproven.

### 1.2 Recommended breakthrough — supervise all balanced partitions simultaneously

Regime S has an unusually attractive property. Sixteen terminal records admit only

$$
\frac12\binom{16}{8}=6,435
$$

distinct unordered balanced partitions.

We can supervise **every partition simultaneously**, while maintaining the original inference architecture.

Retain the existing [normalized directory implementation](https://github.com/erzhu419/MEIS/blob/c1c4ec754a74a37d3f1c368665dcc5ee6d43eaef/meis_v5/arms.py#L272-L295).

Define

$$
z_i=u^\top e_i,
$$

where $u$ is the normalized conditional query and $e_i$ the normalized public address embedding.

Precompute

$$
S\in\{-1,+1\}^{6435\times16},
$$

with eight positive entries per row and the first column fixed positive to eliminate complementary duplicates.

For target index $t$, the signed correct-page margin under partition $r$ is

$$
m_r=\frac{\tau}{\sqrt8}S_{rt}\sum_i S_{ri}z_i.
$$

Replace the existing single-partition bucket CE with

$$
\boxed{
L_{\mathrm{bucket}}
=\frac1{6435}\sum_{r=1}^{6435}
\operatorname{softplus}(-m_r)
}
$$

Python

`# Training-only directory objective
# E: [batch, 16, 128], normalized public address keys
# u: [batch, 128], normalized conditional query
# S: [6435, 16], fixed balanced sign matrix

z = torch.einsum("bd,bnd->bn", u.float(), E.float())
delta = (tau / math.sqrt(8)) * (z @ S.T)
signed_margin = delta * S[:, target_idx].T

loss_bucket = F.softplus(-signed_margin).mean(dim=-1)`

Keep FP32 scoring, the existing learned temperature and the current total routing-loss weight.

I verified the signed-margin identity and its first two moments numerically on CPU across all 6,435 partitions.

The sign matrix occupies approximately **0.393 MiB in FP32**. Its compute overhead should be modest relative to the decoder, subject to canary measurement.

### Why this objective is particularly powerful

Let $\bar z_-$ and $\sigma_-$ denote the mean and population standard deviation of the fifteen distractor scores. Uniform balanced partitioning gives

$$
\mathbb E[m]
=\frac{\tau}{\sqrt8}(z_t-\bar z_-),
$$

$$
\operatorname{SD}(m)
=\frac{4\tau}{\sqrt8}\sigma_-.
$$

The objective simultaneously rewards target discrimination and penalizes distractor-induced instability.

That is exactly the behavior needed from a compositional membership directory.

### 1.3 Locked implementation choices

| Option | Turn-4 ruling |
| --- | --- |
| Normalized additive directory | **RETAIN** |
| Random balanced physical pages during training | **REQUIRED** |
| All-partition bucket supervision | **SELECT** |
| Learned-query or multi-prototype summaries | Reserve if membership remains inadequate |
| Bloom-style discrete sketch | Defer |
| Exact public-key membership | Diagnostic upper bound only |

Use one independently randomized physical partition per training world for actual opening and fine ranking. The exhaustive objective operates exclusively on public directory keys after the natural route has been committed.

No extra fine-header inspections or payload reads are permitted for the natural route. Preserve the existing auxiliary gold-page supervision.

For larger Regime M directories, approximate the same objective through sampled balanced partitions and competing-page subsets. Exhaustive enumeration is specific to this small training regime.

The serving representation remains $O(Nd/B)$ with cached summaries. Semantic transfer remains unverified, particularly because the current text path is separate.

### 1.4 Mandatory evaluation correction

The existing [repartition probe](https://github.com/erzhu419/MEIS/blob/c1c4ec754a74a37d3f1c368665dcc5ee6d43eaef/workflow/04_meis_v5_arch/w1b_v2/forensic_w1b_v2_probe.py#L149-L189) rescored the directory without opening the alternative page.

V3 requires genuine end-to-end evaluations on:

1. Original sorted pages.
2. Fresh, independently randomized 8+8 pages.
3. Rank-stratified pages containing exactly four lower-half and four upper-half keys per page.

The third condition reduces the coarse low/high heuristic to 50%.

Keep physical record assignments matched across counterfactual twins, particularly M7. Otherwise sorting by key can conceal whether the target actually moves between pages.

Also report exhaustive directory accuracy, signed gold margins, singleton-key top-1 accuracy and within-page versus cross-page M7 responsiveness.

**Freeze _binding_vectors completely.** Its current performance under forced gold pages supports retaining the existing summation.

---

## Q2. F3 — introduce explicit relational inductive biases

### 2.1 Aliasing

**Select generic pairwise equality relations.** Keep the current one-layer attention encoder and existing data mixture.

A second layer and oversampling could eventually learn equality, but the observed failure across C4, direct pointer and dense attention makes an explicit relational prior the cleaner intervention.

For public header positions $i,j$, define

$$
R_{ij}=
\mathbf1[i\ne j]\,
\mathbf1[t_i=t_j]\,
\mathbf1[r_i=r_j],
$$

where $r_i$ denotes the public field role when available. Exclude padding.

Modify intra-header attention using learned relation bias and relation values:

$$
A_{ij}^{h}
=\operatorname{softmax}_j
\left(
\frac{Q_i^h(K_j^h)^\top}{\sqrt{d_h}}
+\beta_h R_{ij}
\right),
$$

$$
y_i^h=\sum_j A_{ij}^h
\left(V_j^h+R_{ij}v_{\rm eq}^{h}\right).
$$

Add a per-position residual equality feature as well:

$$
x_i'=x_i+w_{\rm eq}\max_j R_{ij}.
$$

Lock the following constraints.

- Apply the mechanism uniformly to public headers.
- Preserve header positions and the existing padding mask.
- Never inspect latent graph truth, groundedness, authorization labels or case names.
- Never hardcode positions 7 and 10.
- Share the implementation identically across both readers.

A single header-wide repetition flag would be insufficient because the OR and AND headers already contain other repeated tokens.

### Essential anti-shortcut diagnostic

The existing [alias generator](https://github.com/erzhu419/MEIS/blob/c1c4ec754a74a37d3f1c368665dcc5ee6d43eaef/meis_v5/benchmarks/f3_atms_revision.py#L84-L88) always revokes A and preserves B. A simple group-equality detector can therefore solve the entire current contrast.

Add a separate diagnostic with four premises, A and D revoked, B and E live:

$$
C_1=(A\land D)\lor(B\land E)=1,
$$

$$
C_2=(A\land B)\lor(D\land E)=0.
$$

Both worlds have identical premise sets, clause counts and group multiplicities. Every group identifier occurs twice.

Randomize identifiers and premise presentation while preserving the intended partition.

This distinguishes genuine clause-sensitive processing from simple repetition counting. Keep this outside the frozen primary generator.

### 2.2 Conflicting scopes

**Approve role-specific query/header matching. Freeze f3_atms_revision.py.**

The duplicated C identifier offers a plausible explanation, although the current aggregate results do not establish causality.

Introduce separate public-field similarity terms into terminal ranking:

$$
s_i'=s_i-
\sum_{r\in\{\mathrm{scope},\mathrm{entity}\}}
\lambda_r
\left(1-\hat q_r^\top\hat k_{ir}\right).
$$

Use shared, role-specific projections for each query/header field, normalized to unit length. Initialize each $\lambda_r=4$, learnable within $[0,8]$.

Apply the penalty only when both corresponding public fields exist.

This formulation preserves the matching candidate's score relative to NULL and penalizes field mismatches. Keep validity estimation and learned NULL competition separate.

**Important implementation detail:** the query sometimes begins with CONFIRM. Extract the scope/entity suffix before ANS_ID, as specified by the [public serialization](https://github.com/erzhu419/MEIS/blob/c1c4ec754a74a37d3f1c368665dcc5ee6d43eaef/meis_v5/benchmarks/f3_atms_revision.py#L134-L159).

Do not supply host scope masks to the learned tier.

Add two diagnostics:

- Swap the duplicated node-ID field between C and X while retaining their scope, entity and payload associations.
- Switch the requested scope while holding the displayed records fixed.

Require paired success across both requested scopes. Report wrong-record selections separately from abstentions.

### 2.3 Why these two changes deserve priority

The authoritative batched evaluation JSONs give the following error decomposition.

| Learned F3 errors | C4 | Direct |
| --- | --- | --- |
| Aliasing | 124 | 126 |
| Conflicting scopes | 126 | 129 |
| All other events | 10 | 10 |
| **Total** | **260** | **265** |
| **Fraction explained by these two cases** | **96.15%** | **96.23%** |

The concentration is unusually strong.

Use the batched evaluation as the official gate source. Its paired aliasing result is 5/128 for each reader, whereas the single-sample forensic path produces 6/128 and 3/128. Reconcile discrepancies through row-level FP32 replay.

---

## Q3. Approve the two-reader pilot

**Yes. Reuse full_causal@1024 as the archived dense sensitivity reference.**

One useful correction is that the longer cosine schedule already reached **89.06% M1 at update 512**. Its eventual success cannot be attributed exclusively to the additional 512 updates.

Also, F1 isolated explicitly segments the dense model's query from history. Dense isolated accuracy consequently cannot establish adaptive retrieval superiority. The access-matched reader controls remain indispensable.

### Locked Week-1b-v3 execution contract

YAML

`stage: week1b_v3
gpu_second_cap: 3600
seed: 501
dev_seed: 202702
dev_families: 128

arms:
  - c4_rtr
  - direct_ptr

updates: 512
lr_total_updates: 512
charged_canary: 96
eval_steps: [64, 512]
microbatch_size: 8

directory:
  representation: normalized_additive
  width: 128
  page_size: 8
  train_layout: random_balanced
  supervision: exhaustive_balanced_6435
  inference_pages_opened: 1
  temperature_init: 16
  temperature_bounds: [1, 64]

header:
  layers: 1
  width: 128
  heads: 4
  ffn: 256
  pairwise_equality: true
  role_specific_matching: true

preserve:
  - binding_vectors
  - benchmark_generators
  - data_mixture
  - loss_weights
  - teacher_route_k1
  - learned_null_policy
  - existing_header_budgets
  - frozen_archives

dense_reference: archived_full_causal_1024
hardware: jtl110gpu
exclude: node007
peak_vram_gib_strict_upper: 10.8`

### Budget correction

The proposed 0.50 GPU-h estimate including diagnostics is optimistic.

| Historical v2 component | GPU-seconds |
| --- | --- |
| C4 canary + resume | 1,044.22 |
| Direct canary + resume | 856.49 |
| Entire previous forensic probe | 288.20 |
| **Historical total** | **2,188.91** |
| **GPU-hours** | **0.6080** |

Use the following charged-canary repricing rule.

$$
S_{\rm forecast}=
S_{\rm sched}
+1.10\sum_{i=1}^{2}
(416t_{75,i}+E_{64,i})
+600.
$$

Using the previous measurements gives approximately **2,914 GPU-seconds**, leaving 686 seconds of headroom.

The 600-second reserve covers expanded diagnostics and operational overhead.

**Kill switches:**

- Forecast exceeds 3,600 cumulative GPU-seconds.
- Peak VRAM reaches 10.8 GiB.
- G0/G1 fails, unauthorized payload inspection occurs, or gradients become nonfinite.
- Exhaustive directory scoring disagrees with explicit two-page scoring in FP32 unit tests.
- Random partition generation depends on target identity or payload.

Use an external cumulative scheduler watchdog. The existing [v2 trainer](https://github.com/erzhu419/MEIS/blob/c1c4ec754a74a37d3f1c368665dcc5ee6d43eaef/meis_v5/train_week1b_v2.py#L122-L177) records timing and forecasts but does not independently enforce the aggregate hard stop.

---

## Q4. Formal Week-1c unlock gates

Retain all previously registered P1–P7 and V2 requirements. Add three prospective V3 requirements.

### Existing gates

| Gate | Required at graduation |
| --- | --- |
| P1 | Both readers M1 ≥80%, archived dense@1024 ≥80% |
| P2 | Both readers controlled M4 ≥90% |
| **P3** | C4 standard and reordered F1 each ≥50% |
| P4 | C4 isolated ≥70%, no-binding drop ≥20 pp |
| P5 | Typed balanced ≥90%, zero closure/stale/collateral errors |
| P6 | Learned balanced ≥75% |
| P7 | G0/G1, telemetry, VRAM and cumulative budget pass |
| **V2-A** | C4 page accuracy ≥90% separately on d1, d2, isolated and M4 |
| V2-B | Gold-page-only EM ≥60% separately on d1 and d2 |
| **V2-C** | Natural M4 ≥90%, within 5 pp of direct |
| **V2-D** | Both readers paired learned alias ≥80%, typed s1 false NULL ≤5% |
| **V2-E** | Both readers learned 21-event joint ≥25% |

At 128 families, V2-C requires at least **122/128** C4 successes when direct achieves 128/128. The current C4 obtains 120/128.

### New prospective gates

| Gate | Locked criterion |
| --- | --- |
| **V3-A — Partition robustness** | Repeat P3, P4, V2-A/B/C on fresh balanced random layouts. Require ≥90% exhaustive mean directory accuracy on each of the four routing panels. Require ≥90% page accuracy on rank-stratified isolated and M4 layouts. |
| **V3-B — Scope resolution** | Both readers achieve ≥80% paired learned conflicting-scope accuracy, including the duplicate-ID swap diagnostic. |
| **V3-C — Joint revision** | Both readers achieve ≥50% learned 21-event joint accuracy, with ≤14 errors across the other 17 events per family aggregated over the 128 families. |

The strengthened joint requirement has a mathematical justification.

With both paired aliasing and paired scope accuracy ≥103/128, at most 25 families fail each contrast. If the remaining events contribute at most 14 errors, the union bound gives

$$
\mathrm{Joint}\ge
1-\frac{25+25+14}{128}
=50\%.
$$

This is achievable without demanding near-perfect individual event performance.

The four-premise diagnostic should be reported separately. Reserve it as a required mechanism-transfer test before Regime M.

### Subsequent decisions

| V3 outcome | Decision |
| --- | --- |
| Singleton discrimination succeeds, exhaustive page accuracy fails | Upgrade to multi-prototype directory |
| Singleton discrimination remains weak | Repair conditional destination-address alignment |
| Aliasing succeeds, four-premise transfer fails | Develop explicit clause-level relational aggregation |
| Scope matching fails | Investigate field extraction and query/header alignment |
| All graduation gates pass | Approve preparation of matched Week-1c confirmation |

Week-1c must restore c1_sparse, c1_diff, c2_fixed, c3_loglinear, swa_256 and local4_swa12, with fresh confirmation families and matched architectural access where applicable.

The new equality and field-matching priors must be available to comparable structured-reader controls. Their contribution must be separated from C4's adaptive-routing advantage.

G4 remains unresolved until the sparse and differential controls return.

---

## Final assessment

The most interesting Turn-4 development is the possibility of learning **directory membership through invariance across alternative partitions**.

This connects the hierarchical attention problem to the underlying MEIS research objective. The model must preserve addressable evidence when its physical organization changes.

That is a substantially stronger architectural direction than optimizing performance on one favorable memory layout.

**APPROVE_WEEK1B_V3_TWO_READER_MICRO_REPAIR ≤1.0 GPU-h**

**RETAIN_C4 — FREEZE_BINDING_SUM — FREEZE_BENCHMARK_GENERATORS**

**HOLD_12_SLOT_RERUN — REGIME_M_HOLD — PAPER_OFF**

No repository files were modified or GPU jobs launched during this review.

ChatGPT 可能会出错。请核查重要信息。
