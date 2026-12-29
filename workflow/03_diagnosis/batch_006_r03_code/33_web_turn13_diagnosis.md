33_stageBplus_kvbind_v4_breakthrough_and_turn13.md文档33_codex_kvbind_v4_tierL_audit.md文档

Turn 13 Milestone Review — Regime 2 Breakthrough on Frozen `Qwen2.5-1.5B-Instruct` (`CausalKVBind-W16`, Stage B+ v4, Tier-L `PASS_P0_ZERO`) & Stage C → Stage D Confirmation Gate.

Please respond strictly in English.

We are continuing our canonical MEIS / ReMapKV thread (`https://github.com/erzhu419/MEIS`, branch `meis-v2-concentric-kv`, newly pushed HEAD commit included in the repo context). All 5 frozen files remain bit-for-bit untouched, and the held-out `test` split remains strictly sealed.

After your Turn-12 stop-loss ruling on the `h_12`-only Stage B router (`J4 = 0%`), the user explicitly authorized one focused architectural breakthrough iteration ("Option 2b") before starting paper writing. Attached are:
1. `33_stageBplus_kvbind_v4_breakthrough_and_turn13.md` — full Stage B+ v4 tables (all 7 arms + 3 GDN decay biases at 4K `128p/64q` and 16K zero-shot `64p/32q`), all 3 causal 4K ablations (`W=1`, `lambda_qdiv=0`, `exchangeable-only` zero-shot compositional transfer), 8/8 seed-convergence stress test, proactive fair `slot_memory` (`K=8/32`, `scale=8/16`) & fair `a3_residual` controls, 16K `copy_gen | route_correct` breakdown, and our honest two-regime synthesis (explicitly NOT overclaiming `A4 > A2` on Regime 2 where trainable GDN learns `gamma -> 1`).
2. `33_codex_kvbind_v4_tierL_audit.md` — independent read-only Codex `gpt-6.3-astra @ ultra` forensic audit across all 4,032 JSONL rows, 56 panels, 11,728 decoder requests, and in-memory causality/redaction tests (**Verdict: `PASS_P0_ZERO`**, 5 disclosed P1 caveats).

Please provide a rigorous, adversarial, yet constructive critique addressing all 4 questions in Section 6 of the dossier:
1. Do you endorse upgrading this paper from Regime-1-only + Regime-2-negative-boundary to a **positive Two-Regime ReMapKV paper** (Regime 1 native co-trained `A4 > A2/A3/A7` + Regime 2 frozen pretrained `Qwen2.5-1.5B` immutable-KV associative query transport hitting `98.4%` 4K & 16K-ZS J4)?
2. Should we upgrade `slot_memory` (to temperature-scaled `K=8, scale=8.0` or learnable temperature) and `a3_residual` (to `fair_norm`) when promoting `CausalKVBind-W16` into `remapkv/regime2/` before locked confirmation?
3. How should we frame and test `a2_gdn` in Regime 2 Stage C/D (keep trainable `b=9.5` honestly + optional fixed-decay diagnostic)?
4. Explicit **`GO / CONDITIONAL GO / HOLD`** ruling and exact preregistered pass criteria for **Stage C (3-seed fresh dev `82–84`) → Stage D (5-seed locked sealed `test` confirmation `91–95`)** before transitioning to `paper-writing-relay`.

# Turn-13 SAC ruling — CausalKVBind-W16

**Overall verdict: CONDITIONAL GO.**

The breakthrough is scientifically meaningful. It warrants reopening Regime 2 and pursuing a positive two-regime manuscript. The central contribution has also become clearer than it was at Turn 12.

| Decision | Ruling |
| --- | --- |
| Reopen Regime 2 as a positive scientific result | **GO** |
| Promote CausalKVBind-W16 into remapkv/regime2/ | **GO**, preserving all five frozen files |
| Upgrade slot_memory and a3_residual | **Mandatory** |
| Retain trainable GDN, $b_0=9.5$ | **Mandatory** |
| Launch Stage C, seeds 82–84 | **CONDITIONAL GO** |
| Unlock Stage D, seeds 91–95 | **HOLD until Stage C and independent implementation audit pass** |
| Additional architectural exploration, Gate 3, Stage 0B | **HOLD** |

The most important qualification is that **Regime 2 now supports the feasibility of selective associative address transport on a frozen pretrained backbone. It does not yet establish that ReMapKV is uniquely responsible for that success.** GDN's performance makes this distinction unavoidable.

---

# 1. Independent forensic assessment

I inspected both attachments and the pushed repository at [commit 2fbeee52df8e9633bcefd37151c15d2b26767774](https://github.com/erzhu419/MEIS/commit/2fbeee52df8e9633bcefd37151c15d2b26767774).

I independently decompressed the archived prediction ledgers, recomputed the principal joint endpoints from predictions and gold answers, checked the checkpoint associations, and verified the frozen-file hashes.

| Verification | Independent result |
| --- | --- |
| Attached dossiers matching GitHub blobs | 2/2 |
| Frozen-file SHA-256 matches | 5/5 |
| Main prediction rows | 4,608 |
| Additional ablation rows | 1,728 |
| Total prediction rows checked | **6,336** |
| Evaluation panels reconciled | **82/82** |
| Decompressed JSONL SHA-256 matches | **8/8** |
| Distinct evaluation documents across panels | 288 |
| Non-development prediction rows | 0 |

I found **no new P0 ledger-integrity failure**. I did not independently rerun the pretrained GPU forward passes. The unavailable production feature cache and original GPU environment remain limitations.

I have also provided a standalone read-only verifier covering the archived results and the new generation-error diagnosis below.

## 1.1 The breakthrough survives fixed-checkpoint evaluation

For publication, I would prioritize the fixed final checkpoint over the validation-selected checkpoint.

### Recomputed results at exactly 1,200 steps

| Arm | 4K J4 | 4K crossed-all3 | 16K J4 | 16K crossed-all3 | 16K copy J4 |
| --- | --- | --- | --- | --- | --- |
| A4-WY | 96.88% | 93.75% | 96.88% | 93.75% | 78.13% |
| A4-Innov | 97.66% | 95.31% | 98.44% | 96.88% | 79.69% |
| GDN 9.5 | 97.66% | **98.44%** | 98.44% | **100.00%** | 79.69% |
| GDN 11.5 | 98.44% | 95.31% | 98.44% | **100.00%** | 79.69% |
| GDN 7.5 | 96.88% | 95.31% | 98.44% | 93.75% | 78.13% |
| Original slots | 0% | 0% | 0% | 0% | 0% |
| Original A3 | 0% | 0% | 0% | 0% | 0% |

This is a genuine qualitative transition from Turn 12. The previous router could frequently answer the revised question while effectively destroying the unrelated association. The new architecture can simultaneously recover multiple independent associations across counterfactual worlds.

The result survives removal of best-checkpoint selection. That substantially increases my confidence in the architectural discovery.

## 1.2 Four corrections required before manuscript promotion

### P1-01 — Mixed checkpoint reporting

[The diagnostic implementation](https://github.com/erzhu419/MEIS/blob/2fbeee52df8e9633bcefd37151c15d2b26767774/remapkv/runs/regime2_stage0a/option2b_dualstream_pilots/scripts/pilot_causal_kvbind_full.py#L575-L597) calculates balanced routing accuracy from the final checkpoint, whereas Table 1A identifies its rows as validation-selected.

The corrected selected-checkpoint values are:

| Arm | Dossier balanced accuracy | Correct selected accuracy |
| --- | --- | --- |
| A4-WY | 98.4% | **98.83%** |
| A4-Innov | 99.0% | **99.22%** |
| Query-blind | 5.7% | **8.01%** |
| C0 | 6.4% | **4.49%** |

This is a presentation defect. It does not undermine the primary joint accuracy results.

**Repair:** Every derived metric must carry its own checkpoint SHA and checkpoint type.

### P1-02 — ABL3 has crossed-aware validation

The exchangeable-only ablation genuinely contains zero crossed training documents.

However, [the cache generator](https://github.com/erzhu419/MEIS/blob/2fbeee52df8e9633bcefd37151c15d2b26767774/remapkv/runs/regime2_stage0a/option2b_dualstream_pilots/scripts/pilot_dualstream_crossed.py#L275-L309) still creates eight crossed validation documents. [Checkpoint selection](https://github.com/erzhu419/MEIS/blob/2fbeee52df8e9633bcefd37151c15d2b26767774/remapkv/runs/regime2_stage0a/option2b_dualstream_pilots/scripts/pilot_causal_kvbind_full.py#L401-L407) explicitly maximizes

$$
J4_{\mathrm{val}}+X3_{\mathrm{val}},
$$

with validation CE as the tie-breaker.

Fortunately, both ABL3 arms select the final 1,200-step checkpoint. The substantive transfer finding survives.

At matched final checkpoints, the improvement from mixed training on crossed-all3 is:

- A4-WY — $93.75-87.50=\mathbf{+6.25}$ pp.
- A4-Innov — $95.31-84.38=\mathbf{+10.94}$ pp.

Use **“transfer from training exclusively on single-update documents”** for the present result.

A strict zero-shot compositional claim requires excluding crossed examples from checkpoint selection and model selection.

### P1-03 — Additional fair controls and eight-seed stress remain incompletely archived

The [pushed commit comparison](https://github.com/erzhu419/MEIS/compare/f015118a36d5d780f75a4a75d18810189093334f...2fbeee52df8e9633bcefd37151c15d2b26767774) contains the five main batches, three ablation batches and two pilot scripts.

I could not locate the dedicated 600-step strengthened-slot/A3 implementation and result ledgers or the eight-seed convergence ledgers in that delta.

The supplied Tier-L audit also predates B5 and those additional controls.

Consequently, these additional findings remain **author-reported exploratory evidence** until archived or superseded by the promoted implementation's fresh runs.

### P1-04 — The claimed causal explanation exceeds the ablations

The geometry probe is valuable, but the manuscript should withdraw the assertion that it has isolated the reason Stage B failed.

The successful intervention simultaneously introduced:

- Frozen lexical identity features.
- Separate contextual control features.
- Two independently normalized binding heads.
- Local causal token selection.
- Query diversity regularization.
- A learned page prior.
- Different optimization and write-activity schedules.

Moreover, $W=1$ makes both binding heads select the same token and eliminates meaningful softmax selection gradients.

The observed collapse establishes the importance of local binding **under this optimization recipe**. It does not establish a universal architectural necessity.

Likewise, $L_{\mathrm{qdiv}}$ uses no explicit entity or page labels, but it benefits from the construction of groups containing distinct questions. This is legitimate structural supervision and should be disclosed.

---

# 2. Q1 — Is this now a positive two-regime paper?

**Yes. Provisionally and substantially.**

Turn 12's stop-loss remains correct for the original $h_{12}$-only architecture. Option 2b produced a sufficiently different architecture and sufficiently strong falsification evidence to justify reopening the research line.

## 2.1 The strongest defensible scientific thesis

I would reorganize the manuscript around the following question.

> Can a dedicated recurrent address pathway support selective revision over immutable evidence, and what representational conditions allow that pathway to preserve multiple independent associations?

This creates a coherent connection between the two regimes.

|  | Regime 1 — Native | Regime 2 — Frozen pretrained |
| --- | --- | --- |
| Primary question | Does dedicated address revision improve retrieval under residual contention? | Can associative address revision operate over frozen pretrained features? |
| Main evidence | Five-seed comparative superiority | Joint multi-entity and counterfactual retrieval |
| Strongest comparator | A3 residual transport | Trainable GDN |
| Principal contribution | Conditional architectural advantage | Successful representation and binding design |
| Important boundary | Standard revision misses the quality threshold | GDN is competitive and generation remains imperfect |

The [native confirmation](https://github.com/erzhu419/MEIS/blob/2fbeee52df8e9633bcefd37151c15d2b26767774/workflow/03_diagnosis/batch_005_turn6_confirm_5seed/05_plan_fidelity_and_integrity_audit.md#L15-L34) and [M1–M4 findings](https://github.com/erzhu419/MEIS/blob/2fbeee52df8e9633bcefd37151c15d2b26767774/workflow/03_diagnosis/batch_006_r03_code/06_track1_mech_pack_summary.md#L9-L16) remain the foundation for comparative architectural claims.

Regime 2 contributes a complementary positive result and an instructive sequence of failed designs.

## 2.2 The most dangerous remaining reviewer objection

A hostile reviewer will argue:

> The pretrained benchmark reduces to constructing a small dictionary over exact lexical identifiers. The contribution might be the learned local binding frontend, while the recurrent matrix merely implements conventional associative storage.

This objection is scientifically legitimate.

The [benchmark generator](https://github.com/erzhu419/MEIS/blob/2fbeee52df8e9633bcefd37151c15d2b26767774/remapkv/regime2/nope_router_runner.py#L218-L347) uses single-token identifiers, repeated lexical addresses, two or three entities, one or two updates, and highly structured directive locations. Crossed documents contain nine archive records at both lengths.

Consequently, 16K transfer demonstrates substantial distance generalization under this workload. It provides limited evidence about arbitrary memory capacity or open-domain semantic revision.

**The highest-value optional additional control is a matched additive associative memory.**

$$
M_t=M_{t-1}+\alpha_t v_tk_t^\top,
$$

with the same chunk-boundary Frobenius projection, binder, query pooling, prior, training budget and supervision as WY.

Compare this against:

$$
M_t=M_{t-1}
+\alpha_t(v_t-M_{t-1}k_t)k_t^\top.
$$

This directly tests the incremental contribution of error-correcting delta writes.

If additive memory matches WY, the two-regime paper remains viable. The pretrained contribution would concentrate on binding and dedicated address transport.

I would include this as **one Stage C mechanistic diagnostic**, ahead of any additional decay sweep.

---

# 3. Q2 — Promotion and baseline fairness

**Promote the architecture. Upgrade both controls.**

The current [pilot implementation](https://github.com/erzhu419/MEIS/blob/2fbeee52df8e9633bcefd37151c15d2b26767774/remapkv/runs/regime2_stage0a/option2b_dualstream_pilots/scripts/pilot_causal_kvbind_full.py#L50-L210) should remain an immutable historical artifact. Create standalone production modules and tests under remapkv/regime2/.

## 3.1 Slot memory

The original slot control is mathematically disadvantaged.

With normalized keys and queries, its maximum eight-slot attention probability satisfies

$$
p_{\max}
\leq
\frac{e^{1/8}}{e^{1/8}+7e^{-1/8}}
\approx 0.155.
$$

The uniform probability is already $0.125$.

### Mandatory replacement

Use

$$
w_{ti}=\operatorname{softmax}_i(s_w K_i^\top k_t),
$$

$$
r_t=\sum_i
\operatorname{softmax}_i(s_rK_i^\top\hat q_t)V_i.
$$

My preferred primary configuration is:

- $K=8$.
- $s_w=s_r=8$ at initialization.
- Independently learnable log-scales constrained to $[1,64]$.
- Identical chronological EMA semantics.
- Identical training steps, objective and optimizer schedule.

Retain $K=32$ as a capacity sensitivity if already available. It matches the matrix's 4,096 **readable** state scalars. A4-Innov additionally carries support statistics, which must appear in total-state accounting.

Describe this comparator as *chunk-assigned EMA slot memory*. The [implementation](https://github.com/erzhu419/MEIS/blob/2fbeee52df8e9633bcefd37151c15d2b26767774/remapkv/regime2/nope_router.py#L220-L250) assigns slots against chunk-start keys.

## 3.2 A3 residual

I would strengthen A3 one step beyond the proposed fair_norm.

The random initialization with standard deviation $0.02$ removes the zero-gradient barrier. However, A3 must still learn how to map a 64-dimensional memory read back through a fixed 1,536-dimensional residual representation.

Your frozen projection has orthonormal rows:

$$
W_{\mathrm{addr}}W_{\mathrm{addr}}^\top=I_{64}.
$$

Therefore, a natural aligned initialization exists:

$$
U_0=W_{\mathrm{addr}}^\top.
$$

For $r=M\hat q$, use a scale-matched residual injection such as

$$
z=\operatorname{RMSNorm}(h_{\mathrm{pool}}),
$$

$$
z'=z+\beta\operatorname{RMSNorm}(Ur),
$$

$$
r_{\mathrm{A3}}
=
\operatorname{norm}\left(
W_{\mathrm{addr}}\operatorname{RMSNorm}(z')
\right),
$$

with $U$ trainable, $U_0=W_{\mathrm{addr}}^\top$, and positive learnable $\beta$ initialized to one.

This gives A3 access to the same known address geometry.

**This is the control I would most want to see as a reviewer.** It removes the objection that A4 succeeds because A3 is forced to discover an arbitrary inverse projection from scratch.

Important qualification: if $\beta$ grows sufficiently large, A3 can approximate the dedicated readout direction. Report its learned value and residual-to-memory norm ratio. Any successful convergence toward that solution is scientifically informative.

---

# 4. Q3 — GDN and the decay hypothesis

## 4.1 Keep trainable GDN at $b_0=9.5$

**Mandatory in both Stage C and Stage D.**

The exact recurrence is:

$$
M_t=
\gamma_t M_{t-1}
+\alpha_t(v_t-\gamma_tM_{t-1}k_t)k_t^\top.
$$

Setting $\gamma_t=1$ recovers plain delta memory, subject to matching projection and gate semantics.

This means the WY recurrence is nested within the limiting behavior of this GDN family. Competitive GDN performance is theoretically unsurprising.

## 4.2 Withdraw the claim that GDN has learned $\gamma\to1$

I inspected the GDN implementation and all three archived decay-bias ledgers.

The [decay network](https://github.com/erzhu419/MEIS/blob/2fbeee52df8e9633bcefd37151c15d2b26767774/remapkv/runs/regime2_stage0a/option2b_dualstream_pilots/scripts/pilot_causal_kvbind_full.py#L113-L117) is present and trainable. The archived summaries do not provide the learned decay trajectories necessary to establish the claimed mechanism.

mean_alpha measures write admission.

For context, the scalar retention implied by a constant gate is:

| Bias | $\gamma^{4096}$ | $\gamma^{16384}$ |
| --- | --- | --- |
| 6.0 | 0.0039% | Approximately zero |
| 7.5 | 10.39% | 0.0116% |
| 9.5 | 73.60% | 29.34% |
| 11.5 | 95.94% | 84.71% |

These are full-horizon illustrations without intervening delta interactions.

### Mandatory GDN telemetry

Log

$$
D_{a:b}=-\sum_{t=a+1}^{b}\log\gamma_t,
\qquad
R_{a:b}=e^{-D_{a:b}}.
$$

Report both distributions for the actual intervals:

- Initial binding → query.
- Confirmed update → query.
- First update → second update.
- Filler-only intervals.

Also record early, middle and final training quantiles of $\gamma_t$, and the fraction of values numerically saturated at one.

### Optional fixed-decay diagnostic

I prefer **fixed $\gamma=\sigma(9.5)$** as the first control because it matches the primary initialization.

A cheaper alternative is evaluating the trained GDN checkpoint under three inference-time interventions:

1. Native learned decay.
2. $\gamma_t\equiv1$.
3. $\gamma_t\equiv\sigma(9.5)$.

A substantial degradation under intervention 3 alongside negligible change under intervention 2 would support a long-retention interpretation.

Fixed $\sigma(6.0)$ is excessively destructive over these horizons and provides little incremental scientific evidence.

**Do not require A4 to defeat GDN to validate the pretrained feasibility claim.** Preserve a separate superiority criterion.

---

# 5. New forensic finding — The 16K copy failure is highly localized

This deserves immediate attention because it materially changes the interpretation of the remaining generation gap.

I independently inspected the selected A4-WY prediction rows, restricted them to correctly routed pages, and deduplicated identical decoder requests across counterfactual worlds.

## 5.1 All observed copy errors begin at digit four

| 16K correctly routed requests | Distinct requests | Copy errors | First error at fourth digit |
| --- | --- | --- | --- |
| Exchangeable | 191 | 14 | 14/14 |
| Crossed | 160 | 6 | 6/6 |
| **Total** | **351** | **20** | **20/20** |

The first three digit tokens were correct in every one of these failed requests.

## 5.2 The errors concentrate on late archive pages

Using page 108 as the beginning of the final quarter of the 16K archive-placement region:

| Selected archive page | Errors / requests | Error rate |
| --- | --- | --- |
| Pages below 108 | 1/273 | **0.37%** |
| Pages 108 and above | 19/78 | **24.36%** |

Some failed outputs replace the fourth digit with punctuation or an end-of-message token.

This is a much more specific diagnosis than generic 16K reader degradation. Interestingly, the problematic archive records are generally **closer to the query** than the earlier records.

It suggests an interaction among positional behavior, digit termination, and the 4K-calibrated reader. The current evidence cannot isolate RoPE as the cause.

### Recommended investigation

During Stage C, record the following without changing any architecture:

- Teacher-forced correct-token probability at digits 1–4.
- Fourth-digit margin against EOS, punctuation and the strongest competing digit.
- Absolute archive page and query-to-record distance.
- Position-stratified forced-gold-page copy accuracy.

Then allow **one separately specified reader sensitivity** using 4K+16K calibration on training documents exclusively.

Retain the original 4K-only reader as the primary zero-shot endpoint. Any mixed-length reader result must be labeled length-calibrated generation.

This diagnostic has much higher expected value than another router optimization iteration.

---

# 6. Q4 — Exact Stage C → Stage D protocol

The [Turn-11 confirmation proposal](https://github.com/erzhu419/MEIS/blob/2fbeee52df8e9633bcefd37151c15d2b26767774/workflow/03_diagnosis/batch_006_r03_code/26_web_turn11_diagnosis.md#L757-L810) originally specified 2,000 steps, 256 pairs at both lengths and comparative superiority requirements.

Option 2b changes the architecture and the scientific endpoint. You may prospectively amend that protocol before confirmation. Preserve the original decisions and clearly version the replacement.

I recommend the following amendment.

## 6.1 Locked training and evaluation contract

| Parameter | Stage C | Stage D |
| --- | --- | --- |
| Seeds | 82–84 | 91–95 |
| Split | Fresh dev | Locked test |
| Primary arms | 7 | 7 |
| Training length | 4,096 | 4,096 |
| Primary checkpoint | **Final step 1,200** | **Final step 1,200** |
| Training cache | 800 documents | 800 documents |
| Mixed training | 400 exchangeable + 400 crossed | Identical |
| Document batch | 2 | 2 |
| 4K evaluation | 128 pairs + 64 quartets | 256 pairs + 128 quartets |
| 16K evaluation | 64 pairs + 32 quartets | 128 pairs + 64 quartets |
| Copy calibration | 60 steps, 4K only | Identical |
| Checkpoint selection | Diagnostic only | None |
| Configuration changes | Before freeze only | Prohibited |

I accept the proposed smaller 16K Stage D panel for absolute feasibility confirmation. It is insufficient for confident sub-percentage superiority claims near saturation.

The seven primary arms should be:

1. a4_wy — prespecified primary architecture.
2. a4_innov — incremental admission contribution.
3. a2_gdn — trainable decay, $b_0=9.5$.
4. a3_residual — strengthened aligned residual.
5. slot_memory — temperature-corrected EMA.
6. query_blind.
7. c0_static.

I designate plain WY as the primary arm because it provides the simplest explanation and requires fewer architectural qualifications. A4-Innov must earn any additional contribution empirically.

## 6.2 Mandatory implementation gates before Stage C

The existing [pilot argument parser](https://github.com/erzhu419/MEIS/blob/2fbeee52df8e9633bcefd37151c15d2b26767774/remapkv/runs/regime2_stage0a/option2b_dualstream_pilots/scripts/pilot_causal_kvbind_full.py#L650-L710) currently accepts only dev, defaults to 2,000 steps and silently caps default 16K crossed evaluation at 32.

The promoted runner must explicitly enforce the new protocol.

Required checks:

- All five frozen-file hashes unchanged.
- Explicit panel counts with fail-closed assertions.
- Separate training, validation and locked evaluation entry points.
- Cache key includes tokenizer, model revision, generator and feature-construction hashes.
- Persist actual shared initialization tensors and checkpoint hashes.
- Gradient and recurrence equivalence of exact GDN with $\gamma=1$ against WY.
- Verified slot read/write temperature symmetry.
- Independent suffix causality, payload-redaction and directive-isolation tests.
- Prefix KV hash checks before and after evaluation.
- Exact pilot-to-production replay on a small **development-only** fixture.

The dossier mentions ns82 among its previous stress seeds. Use fresh phase-specific RNG namespaces for all Stage C jobs, including initialization, sampling order and evaluation documents. Prove document disjointness using hashes.

## 6.3 Stage C continuation criteria

These are prospective thresholds for fixed-step A4-WY, evaluated **separately at both lengths**.

| Metric | Three-seed mean minimum | Every-seed minimum |
| --- | --- | --- |
| Target paired routing | 95% | 90% |
| Unrelated routing in each world | 90% | 85% |
| J4 | 90% | 80% |
| Crossed-both | 90% | 80% |
| Crossed-all3 | 85% | 70% |
| Genuine donor redirects | 90% | 80% |
| Conditional copy rebinding retention | 85% | 75% |

Additionally:

- C0 paired routing must remain exactly zero.
- Query-blind J4 and crossed-all3 must remain exactly zero.
- Zero-state paired accuracy must remain zero.
- Prediction exchange must remain exactly 100%.
- Prefix KV mutation count must remain zero.
- A4-WY must complete all three seeds without numerical or gate extinction.

**Failure of any primary continuation condition holds Stage D.** No replacing a poor seed and no switching the primary arm to A4-Innov after observing outcomes.

If a comparator approaches or exceeds WY, preserve it in Stage D. That is a scientifically useful result.

### Bounded Stage C mechanism pack

I authorize the following development-only diagnostics, in priority order:

1. Repeat WY exchangeable-only training with fixed 1,200 steps and zero crossed validation.
2. Matched additive associative memory.
3. GDN decay-clamp evaluation.
4. Reader position-and-digit diagnostics.

If making a strong causal claim about the architectural ingredients, repeat $W=1$ and $\lambda_{\mathrm{qdiv}}=0$ across the three development seeds.

No hyperparameter sweep is authorized by this recommendation.

## 6.4 Stage D confirmation criteria

Before accessing test, freeze all **35 trained primary checkpoints**, their corresponding readers, the evaluator, the analysis script, and the complete metric contract.

Require an independent Tier-L audit with zero P0 findings and no unresolved P1 affecting evaluation validity, comparator fairness or split isolation.

### Gate D1 — Positive pretrained associative routing

For each length independently:

| Primary endpoint | Five-seed mean | Lower endpoint of 95% seed-level CI |
| --- | --- | --- |
| Target paired routing | ≥95% | >85% |
| Unrelated routing, each world | ≥90% | >80% |
| **J4** | **≥90%** | **>80%** |
| Crossed-both | ≥90% | >80% |
| **Crossed-all3** | **≥85%** | **>75%** |
| Genuine donor redirects | ≥90% | >80% |

Retain the Stage C individual-seed floors and all categorical integrity requirements.

Compute the confidence intervals using the prespecified five-seed Student-$t$ convention:

$$
\mathrm{CI}_{95\%}
=
\bar x\pm2.776445\frac{s_x}{\sqrt5}.
$$

Report individual seed values and document-level paired discordances alongside them. The four answers within a pair and twelve answers within a quartet are dependent observations.

### Gate D2 — End-to-end generation

Keep this separate from D1.

| Metric | 4K | 16K zero-shot |
| --- | --- | --- |
| Copy-reader J4 | ≥85% | ≥70% |
| Copy-reader crossed-all3 | ≥80% | ≥65% |
| Conditional fresh-payload retention | ≥85% | ≥85% |

Publish frozen generation regardless of its performance.

If D1 passes and D2 fails, the manuscript can still claim successful pretrained page routing. Its end-to-end generation limitation must be prominent.

### Gate D3 — Comparative superiority

Preserve the earlier superiority standard as a separate, stronger claim.

Require A4 to achieve at least $+5$ pp over the strongest matched recurrent competitor on the prespecified target endpoint, with a positive paired seed-level lower confidence bound and preserved unrelated performance.

I do not expect D3 to pass against GDN given the present ceiling.

For a formal **noninferiority** statement, prespecify a three-percentage-point margin:

$$
\operatorname{LCB}_{95\%}
\left(A4-A2\right)>-3\text{ pp},
$$

for J4 and crossed-all3 at both lengths.

A nonsignificant difference alone does not establish equivalence.

---

# 7. Mandatory manuscript claim boundaries

| Proposed claim | Ruling |
| --- | --- |
| Native A4 improves retrieval under residual contention at a matched fixed budget | **Supported** |
| Native A4 universally outperforms residual architectures | Reject |
| Frozen pretrained features support selective multi-entity associative revision | Strong development evidence, confirm through D1 |
| Immutable prefix KV is preserved during these interventions | Supported under the audited interface |
| The pretrained backbone remains frozen | Supported |
| The complete system requires no learned adaptation | Reject |
| No gold page is required at routing inference | Supported |
| Routing training is fully self-supervised | Reject |
| Query diversity has no direct entity or page labels | Supported, disclose grouped-question assumption |
| A4 uniquely enables the pretrained breakthrough | Reject |
| GDN succeeds by disabling decay | Unverified |
| $h_{12}$ geometry was the uniquely isolated failure cause | Reject |
| One-update training transfers to two-update evaluation | Supported with validation qualification |
| General semantic compositional reasoning | Reject |
| 98.4% end-to-end frozen-LLM accuracy | Reject |
| Reduced inference latency or memory cost | Unsupported |
| Entire project has never accessed test vocabulary or test examples | Reject, disclose historical seed-78 verification |

One further distinction matters for systems reviewers. Regime 2 constructs neutral decoder hosts, separately redacted writer inputs, and explicit directive-page exclusions. Its standalone router uses a learned semantic scoring pathway over additional representations. This supports a controlled immutable-evidence experiment. Deployment with automatically detected updates and end-to-end efficient online processing remains future work.

---

# 8. Final strategic recommendation

I would now target approximately **60% native architecture and mechanism, 30% pretrained transfer, and 10% evaluation methodology and failure analysis** in the main manuscript's scientific content.

A stronger working title is:

> **ReMapKV: Selective Address Revision over Immutable Long-Context Evidence**

The most compelling paper narrative is the progression from failed target-only diagnostics, through the discovery of single-slot-like shortcuts, to an architecture that survives joint preservation and crossed counterfactual tests.

That progression provides a more defensible scientific contribution than a marginal leaderboard advantage over GDN.

**My final authorization is to promote the code, complete the bounded Stage C comparison, and unlock Stage D automatically upon satisfying the specified gates and independent audit.** After Stage D, transition directly to paper-writing-relay, including negative or mixed results without further test-driven architecture changes.

The project has earned confirmation compute. It has not yet earned unconditional pretrained superiority claims.

Turn13_KVBind_Readback.py

ChatGPT 可能会出错。请核查重要信息。
