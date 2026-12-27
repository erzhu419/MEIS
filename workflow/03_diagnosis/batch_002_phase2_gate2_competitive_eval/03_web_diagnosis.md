05_plan_fidelity_and_integrity_audit(20261227-070735).md文档

Delta milestone update on ReMapKV (MEIS v2.1.1) — please respond strictly in **English**.

**Repository & Pushed Anchor**: `https://github.com/erzhu419/MEIS`, branch `meis-v2-concentric-kv`, pushed `HEAD = 8db60d0dcc2d6e108536cdb1bacbf99fc737e638` (Batch 001 verified Gate 0 & Phase I Gate 1 at `25597d1`; Batch 002 verified Phase II harness + 16× 4K CUDAGraph perf detour at `cee87be`; zero edits to frozen MEIS v1 `master@aeec2c0`).

**Summary of What Happened Since Your Turn-2 `CONDITIONAL GO`**:
1. **Batch 001 (Gate 0 & Phase I Gate 1)**: **PASSED** (`77/77` pytest, independent `read-only` audit `P0=0, P1=0`, 3-seed 4K Phase I `100.0%` target / `99.98%` paired & interchange, Step-0 random init `0%` FAIL).
2. **Batch 002 (Phase II 6-Arm Harness `A0/A1/A2/A3/A4/A7`, Zero-Leak Benchmark, 16× CUDA Speedup)**: Built, hardened against 11 conventional + rule-owner + binomial clause-spacing timing attacks (`<= 1.07%` primary paired, `0%` modality-only paired, `0/768` rule-owner), verified `0.0` payload-swap invariance, 4K/16K gradient parity, `188/188` pytest passed (`16/16` CUDA Graph equivalence).
3. **Why We Are Pausing Before Burning 2–3 GPU Hours on the Full 4K Pilot**: A 6-minute 4K learning-curve canary revealed that under cold-start `route_only` AND unweighted `route_plus_event`, **both `A2 (laNSA)` and `A4 (ReMapKV)` remain frozen at exact uniform chance (`route_loss = 4.86 ≈ ln(128)`, `task_loss = 5.55 ≈ ln(256)`)**. Four controlled RTX 4060 X-ray probes (detailed in the attached dossier `05_plan_fidelity_and_integrity_audit.md`) pinpointed all four causes:
   - 400:1 unweighted event BCE collapse;
   - A bilinear `(q·k) × (v·a_b)` initialization saddle point across `3,072` `(alias, rel)` keys × `4,096` `(id1, id2)` IDs (immediately broken across `A2=78.1%`, `A3=68.8%`, `A4=68.8%` hard `K=1` paired page routing in 500 steps once we restore §3.1.4's self-supervised lexical `L_addr` (`QK + VA`) with zero gold query/world/modality leakage!);
   - An unintended implementation handicap on `A3/A4` vs. `A2`: `A3/A4`'s `admission` MLP only sees 32 channels/head (vs. `A2`/`A7`'s full 128-dim `write(context)`), causing **562–596 false writes** (`+11.71` logit, hitting `REC_OPEN`) vs. only **4** on `A2` (`+0.55`), plus missing `read_norm` (`34×` smaller `||droute||` and `600×` `||corr||` collapse on `A4`);
   - A shared 4-byte (32-bit) payload-copying bottleneck (`task_loss = 5.56 = ln(256)`, `0%` 32-bit exact across ALL THREE arms `A2/A3/A4` even at `92.2%` page routing!) because `q_tilde` must encode 4,096 random `(id1, id2)` directions while also extracting 4 fixed byte slots `4..7`.

**What We Need From You (Attached: `05_plan_fidelity_and_integrity_audit.md`)**:
Please answer Questions 1–4 in Section 5 of the attached dossier rigorously and concisely, and provide:
1. Your **fairness & scientific-integrity verdict** on the `A3/A4` parity fixes (`admission` full-width context visibility + `read_norm` / scale alignment across `A2/A3/A4/A7`).
2. Your **ranked recommendation across ≥2 concrete, 100%-arm-symmetric Phase II training & 4-byte copy solutions** (e.g., Path A shared direct-ID archive lookup pretraining vs. Path B single-stage §3.1.4 `L_addr` vs. Path C hybrid) that keep zero oracle at eval, zero bias toward `A4`, and zero violation of same-score-space `q_tilde`.
3. A **ruthless strategic check on Gate 2 viability**: once `A3/A4`'s 562-FP handicap is fixed, do you see a genuine Quality Route path (`>= +5 pp` paired 32-bit accuracy over strongest `A2/A3/A7` at 4K & 16K), or where should we be watching for an honest early `STOP` falsification?

# ReMapKV v2.1.1 — Turn 3 Pre-Pilot Adversarial Review

## Executive verdict

**CONDITIONAL GO — approve the parity repairs and a revised training canary. HOLD the full six-arm pilot until that canary passes.**

Your decision to pause was correct. The current experiments establish a trainability problem, but they have not yet established an architectural failure of ReMapKV.

I found four additional issues that materially affect the proposed next step.

1. **Path A's direct-ID warmup is structurally incapable of working as currently described** with the default two-block serial architecture.
2. The existing supposedly shared non-recurrent warmup actually trains a complete A4 model before discarding its recurrent weights.
3. Adding read_norm changes the exact mathematical scope of your rank-one leverage theorem.
4. The Gate 2 implementation permits different success routes at 4K and 16K to produce a confirmed pass.

I verified [HEAD 8db60d0](https://github.com/erzhu419/MEIS/commit/8db60d0dcc2d6e108536cdb1bacbf99fc737e638), its branch identity, the unchanged code relative to cee87be, and the byte-identical attached dossier. The comparison against aeec2c0 contains only additions.

The committed Gate 1 ledger confirms the initial three-seed pass. The four new X-ray probes are documented in the dossier, without accompanying raw probe ledgers in the pushed delta. I therefore treat their numerical results as reported evidence. I independently replayed the benchmark generator and Gate 2 decision logic, without rerunning CUDA training.

---

# Q1. Are the A3/A4 parity fixes scientifically legitimate?

## Ruling — YES, with one theoretical qualification

The asymmetry is real in the [pinned mixer implementation](https://github.com/erzhu419/MEIS/blob/8db60d0dcc2d6e108536cdb1bacbf99fc737e638/remapkv/phase2_models.py#L74-L166).

| Component | A2 | A3/A4 | A7 |
| --- | --- | --- | --- |
| Admission context visibility | 128 | **32** | 128 |
| Value normalization | Unrestricted | Unit norm | Unrestricted |
| Read normalization | RMSNorm | **Absent** | Absent |
| Write activation | Sigmoid | Deadzone | Sigmoid × slot assignment |

The limited visibility affects the admission network specifically. The QKV projections already receive the complete context.

### 1.1 Approve full-width admission

Use

$$
h_{t,j}=W_x^{(j)}x_t+
W_s[f_{t,j}^{\rm sup},s_{t,j}^{\rm resp},\delta_{t,j}],
$$

$$
\ell_{t,j}=w^\top\operatorname{SiLU}(h_{t,j})+b.
$$

A concrete implementation budget is:

- Linear(128, 4*32) context projection.
- Shared Linear(3,32,bias=False) statistics projection.
- Shared Linear(32,1) output.
- Per-head RMS normalization with 32 shared affine parameters.

This would give approximately **556,578 A3/A4 parameters**, versus 540,973 for A2, a difference of **+2.885%**.

That satisfies your proposed ±3% parameter envelope.

Preserve byte-identical A3/A4 initialization and architecture-specific state semantics. Update resource_profile() so the full-width trunk is charged once rather than four times.

### 1.2 Approve read normalization across all recurrent arms

Apply the same read-scale treatment to A1/A2/A3/A4/A7.

$$
r_{t,j}^{\rm norm}=
\operatorname{RMSNorm}(r_{t,j}).
$$

Keep A3/A4's bounded write targets. Removing their value normalization would invalidate an assumption underlying the Frobenius stability result.

Retain A7's existing write.bias=-4.5 long-horizon initialization initially. Give A7 the same normalization opportunity. Its initial correction norm of 0.080 deserves equal scrutiny.

**However, RMSNorm changes the leverage theorem.**

For a fixed context, the actual normalized correction becomes

$$
\Delta q=
\gamma P_Q
\left[
N(r+\Delta r)-N(r)
\right].
$$

Generally,

$$
N(r+\Delta r)-N(r)\neq N(\Delta r).
$$

The normalization denominator depends on the original read and the update. Different queries receive different scaling changes.

I independently constructed a two-dimensional example in which a rank-one read perturbation becomes a rank-two perturbation after RMS normalization.

Therefore:

- Retain the exact rank-one theorem for the linear, fixed-gain mechanism.
- Evaluate the normalized production model through observed routing-margin changes.
- Include a fixed per-head gain control preserving the linear theorem.

### 1.3 The 562 false positives do not yet establish causality

A3/A4's actual write threshold is

$$
p_t>0.4
\iff
\ell_t>-0.4055.
$$

A2's sigmoid writes continuously, including below zero logits.

Consequently, counting positive logits does not compare equivalent write behavior.

Moreover, false writes at REC_OPEN occur before the initial bindings. They can contaminate initialization and Gram support, but cannot directly overwrite a subsequent revision that has not happened yet.

Run the following small factorial before attributing the performance gap.

| A3/A4 configuration | Full admission | Read norm |
| --- | --- | --- |
| Original | No | No |
| Width only | Yes | No |
| Scale only | No | Yes |
| Combined repair | Yes | Yes |

Measure actual nuisance write mass, state displacement, support saturation and retrieval-margin degradation separately for archive headers, filler, rejected clauses and post-revision distractors.

**These are legitimate parity repairs. Calling their benefit causally established would be premature.**

---

# Q2. Which Phase II training protocol should be adopted?

## Critical finding — Path A and Path C require an architectural correction

The default serial architecture has zero local prefix blocks.

Inspect [model construction and forward execution](https://github.com/erzhu419/MEIS/blob/8db60d0dcc2d6e108536cdb1bacbf99fc737e638/remapkv/phase2_models.py#L511-L613) and [reader query construction](https://github.com/erzhu419/MEIS/blob/8db60d0dcc2d6e108536cdb1bacbf99fc737e638/remapkv/phase2_models.py#L451-L466).

When recurrence is disabled, the representation at QUERY_CLOSE is effectively

$$
z_t=N_2\big(\operatorname{FFN}_1(E[\text{QUERY\_CLOSE}])\big).
$$

The two preceding ID tokens cannot affect it.

Local attention is computed in parallel with remote routing. Its output arrives too late to construct the page-selection query.

Therefore, for a shared archive containing $P$ uniformly queried IDs,

$$
P(\text{correct page})\le\frac1P.
$$

That is 0.78125% at 4K and 0.19531% at 16K.

**Direct-ID warmup as written will encounter another structurally induced chance plateau.**

### Second integrity finding

The [existing oracle_copy_check](https://github.com/erzhu419/MEIS/blob/8db60d0dcc2d6e108536cdb1bacbf99fc737e638/remapkv/phase2_experiment.py#L613-L646) optimizes all parameters of a complete model. The [short-control initialization](https://github.com/erzhu419/MEIS/blob/8db60d0dcc2d6e108536cdb1bacbf99fc737e638/remapkv/phase2_experiment.py#L800-L810) specifically trains A4 and subsequently removes memory.* weights.

This is acceptable as an isolated engineering diagnostic. It is unsuitable as the shared competitive initialization because the retained reader was optimized jointly with A4's recurrent computation.

## Ranked recommendation

| Rank | Protocol | Scientific cleanliness | Expected tractability |
| --- | --- | --- | --- |
| **1** | **Modified Path C — independent copy warmup + lexical alignment** | Excellent | High |
| **2** | Modified Path B — joint lexical and independent copying objectives | Excellent | Medium |
| **3** | Modified Path A — genuinely contextual direct-ID warmup | Good | Medium |
| Reject | Original Path A/C without contextual ID access | Invalid | Structurally blocked |

### Rank 1 — Modified Path C

This is my recommended primary protocol for the RTX 4060.

#### Stage C1 — Independent, architecture-neutral reader warmup

Construct a standalone reader without any recurrent mixer.

Train on independently generated random 16-token records, presenting exactly one complete page per copying example.

Each page contains four independent random bytes. With one available page, no gold page selector or alias-resolution mechanism is needed.

Train only the common components:

- Token embedding.
- Semantic fine-KV projection.
- Within-page role embeddings.
- Shared remote query projection.
- Reader output projection and common FFN.
- Four-byte classifier.

Use the existing duplicate-aware byte-matching objective during the first 50 steps, then byte cross-entropy alone.

Start with the same approximately 40,960 record examples that worked in the engineering control.

Include randomized query perturbations during reader warmup so the reader does not specialize to one constant query direction.

Require **≥99.5% held-out four-byte exact copying** before competition.

Load the identical common checkpoint into all six arms using an explicit shared-parameter whitelist. Record checkpoint hashes per seed.

#### Stage C2 — Competitive learning

Train the six arms using the same data schedule and shared objectives.

$$
\mathcal L=
\mathcal L_{\rm task}
+\lambda_r\mathcal L_{\rm route}
+\lambda_e\mathcal L_{\rm event}
+\lambda_a(\mathcal L_{\rm QK}+\mathcal L_{\rm VA}).
$$

Use lexical equalities from raw tokens for QK and VA alignment. Include valid and rejected clauses symmetrically.

Do not provide gold resolved destinations, world identity, or modality decisions through these lexical losses.

One terminology correction matters. The new lexical QK/VA objective is **an amendment** to the locked §3.1.4 objective. The original objective specifies contrastive learning on $(Mk_a,v_a)$. Lexical projection alignment is related but mathematically different.

Document that amendment before training.

A0 has no recurrent address state. Apply the common reader and task supervision to all six arms, with the same applicable recurrent auxiliaries across A1/A2/A3/A4/A7. Avoid claiming literal loss identity where architectures lack corresponding components.

### Rank 2 — Modified Path B

Train from random initialization with the same lexical and event objectives, adding an independent copy minibatch to each optimization step.

$$
\mathcal L_B=
\mathcal L_{\rm competitive}
+\lambda_{\rm copy}\mathcal L_{\rm copy}.
$$

Use fresh random standalone pages for the copy loss.

This is a strong secondary control because it tests whether the curriculum itself determines the outcome.

Its disadvantage is greater optimization interference and potentially higher peak memory. Your current A7 performance report already records approximately 7,264 MiB reserved at four training pairs on an 8 GiB device.

### Rank 3 — Corrected Path A

If direct-ID retrieval pretraining is important, supply a genuine causal ID-composition mechanism before remote routing.

Two defensible implementations are:

- A shared contextual prefix retained across every competing model, with its compute charged.
- A training-only ID-composition encoder that creates the warmup retrieval query and is discarded before competition.

I prefer the first if pursuing this path. It introduces additional architectural cost and complicates the clean two-block comparison.

---

## Two training corrections are mandatory

### 2.1 Replace fixed positive weighting with stratified event loss

I independently replayed the pinned NumPy episode generator on 256 primary pairs per length, using seed 20261227.

| Length | Mean valid event tokens | Candidate clauses | Negative-to-positive token ratio |
| --- | --- | --- | --- |
| 512 | 12.04 | 22 | 41.5:1 |
| 4,096 | 11.91 | 144 | 343.0:1 |
| 16,384 | 11.93 | 144 | 1,372.4:1 |

The successful 512-token pos_weight=50 does not automatically transfer.

Separate positive events $P$, rejected candidates $R$, and noncandidate background $B$.

$$
\boxed{
\mathcal L_{\rm event}
=
w_P\operatorname{mean}_{P}\operatorname{BCE}
+w_R\operatorname{mean}_{R}\operatorname{BCE}
+w_B\operatorname{mean}_{B}\operatorname{BCE}
}
$$

Start with equal group weights and handle empty groups explicitly.

This prevents length-dependent loss dilution while preserving pressure against false background writes.

### 2.2 Control the soft-routing confound

The successful Probe B.5 used soft routing during training.

The [current competitive training loop](https://github.com/erzhu419/MEIS/blob/8db60d0dcc2d6e108536cdb1bacbf99fc737e638/remapkv/phase2_experiment.py#L120-L132) uses hard routing.

You therefore have not isolated the causal effect of lexical alignment.

Run a small matched comparison with balanced event supervision held fixed.

| Training condition | Lexical alignment | Soft training |
| --- | --- | --- |
| T1 | No | No |
| T2 | Yes | No |
| T3 | No | Yes |
| T4 | Yes | Yes |

For the primary competitive recipe, I recommend a common soft-routing warmup followed by a hard-routing finish. Keep hard $K=1$ throughout scored evaluation.

Charge the dense training relaxation equally across arms.

Also, describe the cold-start finding as **bilinear alignment failure consistent with a low-signal initialization regime**. The current measurements do not prove an exact stationary saddle with zero expected gradients.

---

# Q3. Does sharing $\tilde q$ create an intrinsic four-byte copying impossibility?

**No. This is a solvable representation and optimization problem.**

The [remote reader](https://github.com/erzhu419/MEIS/blob/8db60d0dcc2d6e108536cdb1bacbf99fc737e638/remapkv/phase2_models.py#L397-L449) already contains the necessary within-page role parameters.

A constructive solution factors each query head as

$$
\tilde q_h=
\begin{bmatrix}
u_h\\
b_h
\end{bmatrix},
$$

where $u_h$ carries address information and $b_h$ provides stable extraction information.

Let archive address projections and fine-attention keys satisfy

$$
a_{p,h}=
\begin{bmatrix}
A_{p,h}\\
0
\end{bmatrix},
\qquad
k_{p,i,h}^{\rm fine}=
\begin{bmatrix}
0\\
r_{i,h}
\end{bmatrix}.
$$

Then

$$
\tilde q_h^\top a_{p,h}=u_h^\top A_{p,h},
$$

$$
\tilde q_h^\top k_{p,i,h}^{\rm fine}=b_h^\top r_{i,h}.
$$

The same query supports both roles in the same unrotated space.

Furthermore, 4,096 compositional IDs require only 12 binary coordinates for a constructive unique address representation. They do not require 4,096 mutually orthogonal directions.

### Most important additional metric

Define

$$
H=\{\text{both worlds retrieve the correct page}\},
$$

$$
Y=\{\text{both worlds reproduce all four bytes exactly}\}.
$$

Report

$$
P(H),\qquad P(Y\mid H),\qquad P(Y).
$$

With fresh random payloads and payload-independent routing, successful exact copying after an incorrect fetch should be negligible.

Therefore,

$$
P(Y)\approx P(H)P(Y\mid H).
$$

Also compare conditional copy accuracy on the subset where **all four serial arms** retrieved the correct pages.

This distinguishes a routing advantage from a reader advantage.

The reported 92.2% is A2's revision-world page accuracy. Its paired page accuracy is 78.1%. Keep these quantities separate.

---

# Q4. Does A4 have a realistic Quality Route?

## Ruthless assessment — possible, but currently unfavorable

I would not forecast a five-percentage-point victory from the existing evidence.

The largest threat is **A3**, followed by A2.

A3 already possesses:

- The same exact-zero deadzone.
- The same Gram-support state.
- The same associative update.
- The same repaired admission network.
- The same proposed read normalization.

None of these mechanisms can explain an advantage over A3.

**A4 must demonstrate incremental value from the dedicated communication path itself.**

| Condition | Expected opportunity for A4 | Assessment |
| --- | --- | --- |
| Standard single-alias flip, balanced supervision | Limited | A2/A3 may saturate |
| Long irrelevant suffix at 16K | Moderate against A2 | A3 shares protection |
| Residual contention | **Strongest opportunity** | Direct test of communication interference |
| Global rule plus local churn | Moderate | Useful mechanism stress, potentially favors later two-shell work |
| Sparse-supervision training | Uncertain | Optimization difficulty may dominate |
| Correlated addresses | Potentially adverse | Gram support and interference remain difficult |
| Near-boundary immediate revision | Adverse | A4 Mode W reads prior-chunk state |

### Why 16K may help less than expected

The generator replay reveals that the primary 4K and 16K tasks both contain 144 candidate clauses and approximately 12 valid writes.

The longer task increases archive size and irrelevant-token exposure considerably, while keeping the number of active revisions nearly constant.

This creates a retention test that may differentiate A4 from GDN. It provides less reason to expect separation from A3.

### Residual contention requires one additional guard

The [current Gate 2 implementation](https://github.com/erzhu419/MEIS/blob/8db60d0dcc2d6e108536cdb1bacbf99fc737e638/remapkv/phase2_experiment.py#L444-L559) uses paired payload accuracy as its primary decision metric.

Local probe accuracy is recorded but does not participate in the gate.

Require local-task noninferiority within a preregistered margin, such as one percentage point, before claiming that A4 protects local computation.

Otherwise, a model can improve remote accuracy by sacrificing the competing objective.

Similarly, global_rule_plus_local_churn is currently a stress slice. It cannot rescue a failed primary Gate 2 under the locked protocol.

---

## Gate 2 integrity correction

I independently executed the repository's gate2() decision function using its own synthetic test fixtures.

| Length | Quality | Efficiency | Returned status |
| --- | --- | --- | --- |
| 4K | PASS | FAIL | Preliminary |
| 16K | FAIL | PASS | **GATE2_CONFIRMED_PASS** |

The present implementation permits route switching across lengths.

For a claim that the same architectural advantage replicates at both lengths, replace the final condition with:

Python

`confirmed = (
    prior["quality_route"] and report["quality_route"]
) or (
    prior["efficiency_route"] and report["efficiency_route"]
)`

Also extend load_prior() to verify the new admission configuration, normalization policy, warmup checkpoint provenance, lexical-loss specification, event weighting and soft-routing schedule.

Reserve five fresh paired training seeds for confirmation after all recipe selection.

### Efficiency reality check

The committed smoke ledger contains **16 timed decode tokens**, following 16 warmup tokens. The dossier's description of 128 measured tokens is inaccurate for that ledger.

Using its reported smoke numbers:

| Arm | Measured ms/token |
| --- | --- |
| A2 | 2.526 |
| A3 | 2.950 |
| A4 | 2.980 |
| A7 | 2.432 |

Against the fastest eligible competitor, A4 would need approximately

$$
0.85(2.432)=2.067\text{ ms/token}.
$$

That requires roughly a **30.6% reduction from current A4 latency**, before accounting for the parity changes.

Efficiency is currently an unlikely escape route. Reprofile trained models using the longer protocol before ruling it out definitively.

---

# Recommended next execution sequence

| Stage | Experiment | Go criterion |
| --- | --- | --- |
| 1 | Full-width admission × read-normalization factorial | Establish actual contribution of each repair |
| 2 | Independent shared reader warmup | ≥99.5% held-out four-byte exact |
| 3 | 512-token matched lexical × soft-routing ablation | Identify which interventions unlock learning |
| 4 | 4K, one-seed A2/A3/A4/A7 canary | Clear learning, high conditional copying, no unresolved parity defect |
| 5 | 4K six-arm three-seed pilot | Credible quality or efficiency advantage |
| 6 | Fresh five-seed confirmation at 4K and 16K | Locked Gate 2 criteria |

### Honest early-stop conditions

I would stop scaling the current architecture if:

- The strongest eligible competitor exceeds **95% paired 32-bit accuracy**, mathematically eliminating a five-point quality victory at that configuration, and efficiency remains uncompetitive.
- A3 tracks A4 within approximately one percentage point across both standard revision and residual contention after convergence, with no measurable local-preservation advantage.
- The pilot's paired confidence interval makes a five-point improvement implausible against an eligible competitor, after verifying that copying and optimization have converged.
- The apparent A4 advantage disappears under identical lexical supervision, reader initialization and routing relaxation.

These are early research-investment decisions. Retain the formal five-seed requirements for a confirmed scientific verdict.

---

## Final ruling

| Item | Decision |
| --- | --- |
| Full-width A3/A4 admission | **APPROVE** |
| Read normalization across recurrent arms | **APPROVE with linear-theory qualification** |
| Existing A4-derived shared checkpoint for competition | **REJECT** |
| Modified Path C | **PRIMARY RECOMMENDATION** |
| Modified Path B | **SECONDARY CONTROL** |
| Original direct-ID warmup | **REJECT until contextual access is repaired** |
| Short 4K learning canary | **GO** |
| Full 4K pilot | **CONDITIONAL GO after canary** |
| Two-shell extension / Regime 2 | **HOLD** |

**The project remains scientifically alive.** The cold-start failure is explainable and appears tractable. The unresolved research question is whether the dedicated query side-channel provides an advantage large enough to survive competition against A3.

I would spend the next GPU budget answering that question as directly as possible.

ChatGPT 可能会出错。请核查重要信息。
