22_stage4_canary_dossier.md文档

Turn-4 Milestone Update on ReMapKV (MEIS v2.1.1) — please respond strictly in **English**.

**Repository & Pushed Anchor**: `https://github.com/erzhu419/MEIS`, branch `meis-v2-concentric-kv`, code commit `c66cc16` (independent `read-only` audit `21_b002b_audit.md` returned `PASS`, `P0=0, P1=0`, `231/231` pytest passed), with all Turn-3 Stages 1–4 JSON ledgers committed and pushed at the latest `HEAD` (attached: `22_stage4_canary_dossier.md`).

**Key Results From Completing Your Turn-3 Stages 1–4 Plan on RTX 4060**:
1. **Stages 1–3 (`512` tokens)**:
   - Stage C1 standalone zero-recurrent reader warmup hit **`100.0%` (seed 0)** and **`99.61%` (seed 1)** with random query perturbations.
   - `full_admission` alone cut `A4` archive-header write mass `112×` (`3.475 -> 0.031`), jumping `A4` from `13.3% -> 48.8%` (`P(Y|H)=97.7%`).
   - `Lexical × Soft` proved lexical alignment is causally necessary (`T1/T3=0%`) and **hard `K=1` training (`soft_fraction=0.0`) beat `soft_fraction=0.6` by `+16.8 pp`**.
   - Crucially, `use_read_norm=False` + arm-symmetric `--reader-lr-scale 0.15` boosted **every** serial arm (`A2 +29pp`, `A3 +21pp`, `A4 +35pp`, `A7 +6pp`) while preserving our exact linear rank-1 leverage theorem!
2. **Stage 4 Decisive 4K Canary (`seq_len=4096, 128 pages, 512 fresh hard K=1 pairs, 1,000 steps B=4`)**:
   - **Massive win over `laNSA (A2)` and `Slot Resolver (A7)`**: Editable `(M, G)` + deadzone (`A3/A4`) crushed `A2` by **`+27.7 to +33.2 pp`** (`49.0–66.4%` vs `21.3–33.2%`) and `A7` by **`+36.3 to +62.1 pp`** (`12.7–4.3%`), with `57×` lower nuisance write mass (`0.05` vs `2.87`) and `100.0%` `A4` common-hit 32-bit copying (`86/86` and `132/132` vs `97.0–97.7%` on `A3` and `70.9–81.1%` on `A2`).
   - **Exact mechanistic isolation on `A4`**: `swap_post_fork_kv` `in/loc L2 = 0.000/0.000` (vs `42.3/1.29` on `A3`, `61.5/2.34` on `A2`); `swap_recurrent_state` `loc_L2 = 0.000` (vs `2.26` on `A3`), `paired_interchange = 66.4%` (`100%` of paired correct!), `unrelated_invariance = 84.0%` (`+8 pp` over `A3`), and `25%` lower `D_collateral` (`0.319` vs `0.426`).
   - **Three honest problems we caught immediately**:
     1. **`A4` vs `A3`**: `-3.3 pp` on unconstrained `standard_revision` (`49.0%` vs `52.3%`), `+3.7 pp` on `residual_contention` (`66.4%` vs `62.7%`, with `+7.3 pp` unrelated and `+11.0 pp` modality-only).
     2. **Structural bug in `residual_contention`'s `local_probe`**: `loc = 1.0–2.0%` (`1/64` chance!) across ALL 5 arms because 0-prefix-block `first_ffn` is pointwise at `tag+2` and cannot see `LOCAL_TAG_OPEN` at `tag`! So real `C B != 0` residual contention hasn't even fired yet!
     3. **Under-convergence at 1,000 steps** (`route` loss still `0.99–2.54`) and `global_rule_compatible` at `1.6%` across all arms.

Please read the attached `22_stage4_canary_dossier.md` and give your ruthless, concrete Turn-4 ruling on **Questions 1–4** (especially the `A4` vs `A3` Gate 2 strategic decision, the cleanest fix for `residual_contention`'s `local_probe`, 2,000-step convergence, and exact next experiment authorization).

# Turn-4 Adversarial Ruling — ReMapKV v2.1.1

**VERDICT: CONDITIONAL GO for one additional 4K diagnostic canary. HOLD the three-seed pilot. Gate 2 remains unpassed.**

I verified the attached dossier against pushed HEAD [26a097c](https://github.com/erzhu419/MEIS/commit/26a097c3dcd75ae8329623ad1e7dafc24f2bb59e), inspected the implementation at [c66cc16](https://github.com/erzhu419/MEIS/commit/c66cc162cf84dc79bb0aff26e0e44eadb7eca6b5), and examined all three experimental ledgers. I also independently exercised the benchmark generator using NumPy, without rerunning CUDA training.

**The most consequential finding is that your proposed diagnosis of the local-probe failure is mathematically incorrect.** I found a constructive counterexample using your existing RoPE frequencies. There is also a previously unidentified initialization and data-generation confound between your two regimes.

Both findings materially change my recommendation.

---

# Q1. Gate 2 and the A4 versus A3 strategic decision

## Ruling — Path 1, with Path 2 retained as a contingent scientific outcome

Do not stop yet. Do not retrospectively redefine Gate 2.

The evidence supports continued investigation of two distinct hypotheses.

| Hypothesis | Current evidence | Ruling |
| --- | --- | --- |
| Editable memory architecture improves revision over A2/A7 | Large observed advantage | Strong preliminary evidence |
| Dedicated query transport improves accuracy over A3 | −3.32 / +3.71 pp | Unresolved |
| Dedicated transport isolates the local attention branch | Exact structural isolation | Established |
| Isolation improves competing local-task performance | Local task remains at chance | Unestablished |
| A4 offers superior decoding efficiency | Slower than every eligible competitor | Currently implausible |

### 1.1 The entire A4–A3 sign reversal comes from routing

Reconstructing the exact counts from the [standard ledger](https://github.com/erzhu419/MEIS/blob/26a097c3dcd75ae8329623ad1e7dafc24f2bb59e/remapkv/runs/phase2_gate2/turn3_stages/stage4_4k_canary_standard_revision.json) and [contention ledger](https://github.com/erzhu419/MEIS/blob/26a097c3dcd75ae8329623ad1e7dafc24f2bb59e/remapkv/runs/phase2_gate2/turn3_stages/stage4_4k_canary_residual_contention.json) reveals something important.

| Exact counts out of 512 pairs | Standard A3 | Standard A4 | Contention A3 | Contention A4 |
| --- | --- | --- | --- | --- |
| Correct paired pages | 274 | 251 | 327 | 340 |
| Copy failures after paired hits | 6 | 0 | 6 | 0 |
| Correct paired payloads | 268 | 251 | 321 | 340 |
| A4 advantage |  | **−17** |  | **+19** |

Consequently,

$$
\Delta Y_{\mathrm{standard}}=\frac{-23+6}{512},
\qquad
\Delta Y_{\mathrm{contention}}=\frac{13+6}{512}.
$$

The six-copy advantage is identical in both regimes. The entire 7.03-point interaction comes from paired routing.

More concerning, in contention, A4 achieves **424/512 revision-world page hits versus A3's 428/512**. Its control-world advantage is 398 versus 374.

The observed improvement is predominantly associated with preservation and joint correctness. You have yet to demonstrate superior revision-world retrieval.

### 1.2 New P0 — The cross-regime comparison is confounded

Two implementation details undermine causal interpretation of the sign reversal.

- [phase2_models.py](https://github.com/erzhu419/MEIS/blob/c66cc162cf84dc79bb0aff26e0e44eadb7eca6b5/remapkv/phase2_models.py#L638-L652) initializes local_head before the FFN and recurrent mixer. Enabling it advances the PyTorch RNG and changes downstream initial weights.
- [phase2_benchmark.py](https://github.com/erzhu419/MEIS/blob/c66cc162cf84dc79bb0aff26e0e44eadb7eca6b5/remapkv/phase2_benchmark.py#L419-L425) draws an additional random local label only in contention. This changes subsequent episodes within the same batch.

In my independent check of 200 training pairs across 50 matched 4K primary batches, **39/200 archives differed between nominally identical seeds**.

The within-regime arm comparisons remain informative. The cross-regime interaction lacks causal identification.

**Required repair:** instantiate identical models with the local head present, clone initial states, generate identical tagged episodes and vary only

$$
\mathcal L(\eta)=
\mathcal L_{\mathrm{original}}+\eta\mathcal L_{\mathrm{local}},
\qquad \eta\in\{0,1\}.
$$

Estimate the interaction directly.

$$
I=
(Y_{A4,1}-Y_{A3,1})
-
(Y_{A4,0}-Y_{A3,0}).
$$

Preserve the original standard_revision endpoint separately.

### 1.3 Downgrade two mechanistic claims

**Zero KV contamination is structurally guaranteed in the current primary setting.** A4 receives identical visible suffixes, its historical local KV excludes recurrent corrections, and the intervention implementation explicitly reuses the host output when the swapped KV is unchanged. See [the implementation](https://github.com/erzhu419/MEIS/blob/c66cc162cf84dc79bb0aff26e0e44eadb7eca6b5/remapkv/phase2_models.py#L354-L362).

Both A4 ledgers report intervention_active_fraction=0 for the primary historical-KV swap.

Likewise, identical host/donor query contexts make A4's state-swap reconstruction of donor behavior largely architectural. The observed 66.4% interchange success is valuable implementation validation, with limited independent evidential weight.

The common-hit copying result also needs qualification. On the predefined **all-four-serial-arm intersection**, A3 and A4 both achieve 31/31 and 12/12. The three-arm intersection favors A4 by only two and four examples respectively.

Keep these diagnostics. Remove claims of demonstrated causal superiority until active interventions and downstream local predictions support them.

---

# Q2. Cleanest repair of residual_contention

## Ruling — Retain the two-block architecture. Calibrate the existing probe first, then use a randomized-offset variant of Fix 2A if necessary.

### 2.1 Your structural-impossibility diagnosis is false

The assertion that z[tag+2] cannot see the preceding marker is correct for zero-prefix A4.

The conclusion that the local reader therefore cannot recover the label is false.

The [generator](https://github.com/erzhu419/MEIS/blob/c66cc162cf84dc79bb0aff26e0e44eadb7eca6b5/remapkv/phase2_benchmark.py#L131-L193) excludes unstructured mentions from the final 128-token window on the primary task.

Consequently, the primary window contains exactly four relation-vocabulary tokens, at relative lags

$$
\{1,5,d,d+1\},\qquad d\in[30,62],
$$

where $d$ identifies the desired local value.

A marker-blind decoder simply selects the most recent relation token within lags 30–62.

I independently tested this rule.

| Generator configuration | Correct local labels |
| --- | --- |
| 4K, 512 fresh pairs | **1,024/1,024** |
| 16K, 512 fresh pairs | **1,024/1,024** |

There is an even stronger constructive counterexample.

Using two frequencies already present in your 32-dimensional RoPE heads, let

$$
s(t)=4\sin(0.1t)+10\sin(\omega t)-5\cos(\omega t),
\qquad \omega=10^{-1.25}.
$$

Assign this positional score to relation tokens and zero to all other tokens. Numerical enumeration gives

$$
\begin{aligned}
\min_{30\le d\le62}s(d)&=0.99190,\\
s(1)&=-4.03072,\\
s(5)&=-0.11115,\\
\min_{30\le d\le62}[s(d)-s(d+1)]&=0.20083.
\end{aligned}
$$

Thus a single existing RoPE head can select the correct token with arbitrarily sharp attention by scaling the scores.

**This is a learnability failure, not a representational impossibility.**

Moreover, reader.local and local_head already receive full learning rates under the current [optimizer grouping](https://github.com/erzhu419/MEIS/blob/c66cc162cf84dc79bb0aff26e0e44eadb7eca6b5/remapkv/phase2_experiment.py#L176-L195).

### 2.2 Recommended repair sequence

| Priority | Intervention | Ruling |
| --- | --- | --- |
| 1 | Existing random-lag task with standalone local-reader calibration | **Approve first** |
| 2 | Distinct local-value vocabulary, randomized lag, identical across arms | **Approve fallback** |
| 3 | Fixed offset of 48 | Engineering positive control only |
| 4 | Two additional prefix blocks | Separate architectural experiment |

For the calibration, train a shared nonrecurrent local reader on independent tagged suffixes, preserving the warmed remote-copy pathway. Measure local CE, attention mass on the value token, local-head gradients and post-fusion accuracy. Transfer identical calibrated weights across arms and both $\eta$ conditions.

Require at least **90% held-out local accuracy in both worlds** before interpreting the competitive contention experiment. Also verify that remote copying retains its existing threshold.

### 2.3 Fix 2B introduces a new shortcut

Two additional 128-token local prefix blocks expand the ordinary local receptive field to

$$
3(128-1)=381
$$

tokens for the serial models, and 508 tokens for A0/A1.

Your primary generator guarantees only approximately 256 tokens of fork separation.

In my 512-pair 4K sample, 36 forks fell within 381 tokens and 77 within 508 tokens.

Therefore, naïve Fix 2B can expose the revision through an ordinary local path and invalidate the original isolation interpretation.

If pursued separately, enforce a minimum fork distance of **520 tokens from the earliest scored query** and rerun the shortcut audit.

### 2.4 A solved local task still does not establish the theorem's premise

The theorem concerns the feasibility of

$$
W_QB=\gamma P_Q,\qquad CB=0.
$$

High local accuracy alone cannot establish that a learned residual correction necessarily violates the preservation constraint. A3 may discover an approximately orthogonal subspace.

Measure actual interference under active state and correction substitutions.

$$
D_{\mathrm{local}}^{\mathrm{swap}}
=
\mathbb E\!\left[
D_{\mathrm{KL}}\left(
p_{\mathrm{local}}^{\mathrm{host}}
\parallel
p_{\mathrm{local}}^{\mathrm{swap}}
\right)\right].
$$

Report local prediction flips, local accuracy loss and remote accuracy jointly.

This matters because your local_head consumes the **post-fusion hidden state**, whereas the current local_output_l2_diff measures the pre-fusion local branch. A4 can preserve the latter while corrupting the former.

---

# Q3. Convergence and global-rule learning

## 3.1 Approve 2,000 steps. Withdraw the convergence claim.

The [training schedule](https://github.com/erzhu419/MEIS/blob/c66cc162cf84dc79bb0aff26e0e44eadb7eca6b5/remapkv/phase2_experiment.py#L229-L263) cycles through ten conditions.

Steps 250, 500, 750 and 1,000 all measure modality_only_counterfactual.

Furthermore, A4's recorded route loss actually increases between the final two snapshots.

| Regime | Step 750 | Step 1,000 |
| --- | --- | --- |
| Standard | 1.783 | 2.040 |
| Contention | 0.934 | 1.128 |

Neither convergence nor continued primary improvement is established.

Run a **fresh 2,000-step cosine schedule** across all arms. Resuming the completed 1,000-step schedule would introduce an additional optimization confound.

Evaluate an identical, independent 512-pair development panel at steps 500, 1,000, 1,500, 1,750 and 2,000.

Record $P(H)$, $P(Y\mid H)$, $P(Y)$, route CE, revision/control accuracy and local accuracy separately.

My proposed operational plateau criterion is less than 2 pp change in paired accuracy and less than 0.05 change in held-out route CE across the final two checkpoint intervals. Treat this as an investment-screening criterion.

## 3.2 Do not add naïve RULE_OPEN lexical alignment

global_rule_compatible already occurs in 10% of training batches. It is an **in-distribution compositional failure**.

The actual outcome is worse than the headline 1.6% suggests. Every arm in both regimes achieves **0/64 on all_payloads_both_worlds**.

Inspecting the [rule generator](https://github.com/erzhu419/MEIS/blob/c66cc162cf84dc79bb0aff26e0e44eadb7eca6b5/remapkv/phase2_benchmark.py#L230-L245) explains why extending the existing lexical mask is dangerous.

- The rule subject is the rule owner, whereas queries identify dependent aliases.
- The rule object $(a,b)$ represents a suffix transformation, whereas ordinary binding objects identify archive pages.
- Directly reusing QK supervision would classify relevant rules as negatives.
- Directly reusing VA supervision could reward an accidental archive-header match.

**Freeze the current recipe for Gate 2.** Report the global failure explicitly.

A subsequent, separately registered experiment can introduce symmetric compositional supervision for the transformation

$$
(i,a)\longmapsto(i,b),
$$

using observed lexical components without supplying resolved query destinations or validity labels through an additional oracle.

The present results do not justify claiming learned one-to-many global revision.

---

# Q4. Exact next experiment authorization

## Stage 4B — CONDITIONAL GO

I authorize the following sequence as a scientific diagnostic.

### Step 1 — Local calibration

- Keep num_local_prefix_blocks=0.
- Preserve the current benchmark initially.
- Verify local-only learnability and the ≥90% floor.
- Verify that shared reader copying remains ≥99.5%.
- Introduce disjoint randomized local values only if calibration fails.

### Step 2 — One-seed matched 4K canary

| Setting | Locked specification |
| --- | --- |
| Arms | A2, A3, A4, A7, with A0 as local positive control |
| Length | 4,096 |
| Training | Fresh 2,000 steps, B=4 |
| Architecture | Two blocks |
| Admission | Full-width |
| Read normalization | Disabled symmetrically |
| Reader LR scale | 0.15 |
| Routing | Hard $K=1$ throughout |
| Auxiliary losses | Existing Path C, $(\lambda_r,\lambda_e,\lambda_a)=(1,2,1)$ |
| Conditions | Original standard plus matched tagged $\eta=0,1$ |
| Final evaluation | 1,024 fresh pairs per condition |
| Global lexical changes | None |

Use a dedicated diagnostic runner. The current --pilot interface correctly requires at least three seeds.

Retain per-pair outcomes and intervention effects. Aggregate accuracy alone prevents reconstruction of paired discordance and uncertainty.

### Step 3 — Investment decision

These are my recommended screening thresholds, separate from the existing formal Gate 2.

| Observed outcome after calibration and convergence | Decision |
| --- | --- |
| A4 exceeds strongest eligible competitor by ≥5 pp on standard | **GO — original three-seed pilot** |
| A4 roughly matches A3 on standard, wins contention by ≥5 pp, positive interaction, successful local preservation | **GO — explicitly conditional architectural hypothesis** |
| A3 tracks A4 within approximately 1 pp across both regimes with comparable local preservation | **STOP scaling A4** |
| A3 consistently outperforms A4 by ≥3 pp across both regimes | **STOP scaling A4** |
| Local task remains unsuccessful | **HOLD contention interpretation** |
| Global rules remain unsuccessful | Withdraw global-revision capability claim |

The conditional hypothesis must be registered prospectively and reported separately from the original standard-revision result.

Preserve the [formal Gate 2 implementation](https://github.com/erzhu419/MEIS/blob/c66cc162cf84dc79bb0aff26e0e44eadb7eca6b5/remapkv/phase2_experiment.py#L605-L734), including the same-route requirement at 4K and 16K, simultaneous comparisons against all eligible competitors, and fresh five-seed confirmation. Explicitly reserve disjoint pilot and confirmation seeds because the current CLI defaults overlap.

Efficiency offers little realistic rescue. Against A2's 2.346 ms/token, A4 must reach approximately **1.994 ms/token**, requiring a 36.3% reduction from its current standard latency.

---

## Two additional scientific-integrity corrections

1. **The 57× nuisance-write claim needs correction.** Summing archive, filler and rejected-clause mass using the unrounded ledgers gives A2/A4 ratios of approximately **48.5× standard and 8.0× contention**. Also, the current comparison cannot separately attribute the improvement to Gram support, the deadzone or the editable recurrence. A future A2-plus-deadzone ablation is essential if selective writing becomes the main contribution.
2. **The 512-token follow-up needs its own ledger.** The committed Stage 1–3 JSON does not contain the reported 57.0% A4 follow-up. Its recorded hard-routing, normalized A4 result is 30.9%, whereas 14.1% corresponds to the soft-routing condition. Reconcile the reported +35 pp and +42.9 pp figures before manuscript use.

---

# Final Senior Area Chair assessment

The strongest emerging scientific result is currently **selective recurrent admission over immutable evidence**. Dedicated address transport remains an attractive, independently falsifiable second hypothesis.

The decisive experiment is whether A4 preserves an actually learned competing function while delivering superior remote revision under identical inputs and initializations.

If that effect survives, the conditional residual-separation theorem becomes a compelling architectural explanation. If it disappears, A3 may be the scientifically preferable architecture, and the editable-memory contribution deserves its own clean ablation study.

**Final authorization**

| Milestone | Verdict |
| --- | --- |
| Stage 4B local calibration | **GO** |
| Matched 2,000-step 4K canary | **CONDITIONAL GO** |
| Full three-seed pilot | **HOLD** |
| Gate 2 confirmation | **HOLD** |
| Second concentric shell | **HOLD** |
| Regime 2 pretrained adaptation | **HOLD** |

There is sufficient evidence to justify one more controlled experiment. There is insufficient evidence to declare architectural victory.

ChatGPT 可能会出错。请核查重要信息。
