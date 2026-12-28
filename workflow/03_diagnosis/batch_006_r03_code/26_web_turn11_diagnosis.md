26_turn11_option2a_nope_router_breakthrough.md文档

Please respond strictly in **English**.

**Turn-11 Milestone Breakthrough & Adversarial Audit — Option 2a Probes 1–4c (`NoPEPageRouter` on Frozen `Qwen2.5-1.5B-Instruct`)**

- **Repository / Branch / Pushed HEAD**: `https://github.com/erzhu419/MEIS` · branch `meis-v2-concentric-kv` · pushed HEAD `fc57b7c7dfd2705830eab300b08feba0c00e9492` (ZERO edits to `remapkv/core.py`, `remapkv/phase2_benchmark.py`, `remapkv/regime2/*.py`, or frozen MEIS v1; all 8 probe scripts and all raw probe JSONs archived under `remapkv/runs/regime2_stage0a/option2a_probes_s79/`).
- **Attached Dossier**: `26_turn11_option2a_nope_router_breakthrough.md` — full 4-arm converged ledger (`Probe 4c`), Probes 1–3 falsification summary, and 5 proactively flagged reviewer caveats.

### Headline Result (After User Opted to Probe Option 2a)
1. **Probes 1 & 3 Confirmed Pre-RoPE `top_k=4` Surgery Still Fails (`0–3.1%` OOD)**: Even with `W_K` LoRA + broad 274v + `rank=32` + saddle-free quasi-NoPE init, hard-`amax` `top_k=4` routing fails (`P1a..P1d`, `P3a..P3c`).
2. **Probes 2 & 2b Proved Token-Level Chunkwise WY Breaks the 4K Writer Bottleneck**: `core.mode_w_chunk_wy` (`C=64`) + RMSNorm + mild sparsity achieved `100% (4/4)` on full 4K evicted overfit (`loss=0.0003`, `7.5x` spontaneous selectivity).
3. **Probe 4c Breakthrough — Dedicated Layer-12 Shared-Subspace `NoPEPageRouter` (`top_k=1`, smooth `LogSumExp`, `d_state=64`, 2,000 steps on shared 800-pair RAM cache, 100% immutable prefix KV, unchanged unseen `dev` split, sealed `test`)**:
   - **4K OOD (`64` unseen `dev` pairs)**:
     - **`A4+ (ReMapKV + Innovation Admission)`**: **`57.81% (37/64)`** paired exact (`ctrl=70.3%/rev=71.9%`), **`59.38% (38/64, 102.7%)` fresh-payload rebinding**, **`71.09% (91/128)` donor redirects**, **`0.0%` zero / `0.0%` swap**, `18.75%` zero-edit frozen generation, `alpha_conf/rej = 0.665/0.0019 (350x)` with zero write supervision!
     - **`A4 (ReMapKV WY plain)`**: **`48.44% (31/64)`**, `45.31%` fresh rebinding (`93.5%`), `68.75%` donor redirects, `alpha_conf/filler = 0.662/0.00016 (4,138x)`.
     - **`A2 (Fair Slow-Decay GDN, b=7.5)`**: `31.25% (20/64)`, `32.81%` fresh rebinding, `50.00%` donor redirects (**`A4+` beats fair GDN by `+26.56 pp`**!).
     - **`C0 (Static)`**: **`0.00% (0/64)`**.
   - **Zero-Shot `4K -> 16K` Extrapolation (`32` unseen `dev` pairs, never trained on 16K)**:
     - **`A4+ (ReMapKV + Innovation)`**: **`40.62%` (`route 43.75%`)**, `31.25%` fresh rebind, `59.38%` donor redirects.
     - **`A4 (ReMapKV WY)`**: **`31.25%` (`route 34.38%`)**, `25.00%` fresh rebind, `57.81%` donor redirects.
     - **`A2 (Fair GDN)`**: `15.62%` (**`A4+` beats fair GDN by `+25.00 pp`, `2.6x`!**).
     - **`C0 (Static)`**: **`0.00%`**.
   - **Proactively Disclosed Open Gap (`unrelated`)**: `A4+ = 27.3%` / `A4 = 32.0%` vs `GDN = 50.8%` @ 4K (`31.2%` vs `42.2%` @ 16K), because `unrelated` is written ONLY on `init_page` (where `M=0`, so `delta_innov=0`) and `init_page` had only 1 train phrasing.

### What We Need From You in Turn-11
1. **Ruthless Adversarial Audit of `NoPEPageRouter` (`Probe 4c`)**: Attack EVERY potential reviewer objection (explicit `CE(gold_page)` routing supervision, shared 60-step stateless `Copy Q-LoRA`, broad disjoint train vocab `120p/194v/10c/12vb`, `GDN` fairness / step-2000 minibatch loss variance, and the `unrelated` preservation gap).
2. **Exact Go/No-Go Promotion Protocol**: If valid, specify the **minimum bulletproof protocol** (fixing `unrelated >= 80%` so `A4+` beats `GDN` on BOTH target AND unrelated, fair `GDN` tuning + `A3` residual comparator if needed, multi-seed dev + sealed `test` confirmation at 4K & 16K, and whether Stage 0B `LongMemEval`/`NoLiMa` should follow or stay deferred) before we promote this into `remapkv/regime2/` production code.

# Turn-11 Senior Area Chair Ruling

## Executive verdict

**CONDITIONAL GO — reopen Regime 2 for the dedicated NoPEPageRouter interface.**

Probe 4c materially changes my Turn-10 assessment. You have demonstrated a viable route to state-mediated address revision on a frozen pretrained backbone. However, I found **two implementation-level P0 issues and one experimental-design P0 issue** that prevent promotion of the current results.

| Decision | Ruling |
| --- | --- |
| Turn-10 stop-loss on pre-RoPE top_k=4 adapters | **UPHOLD** |
| Dedicated NoPE router feasibility | **PASS — exploratory** |
| Claimed superiority over fair Gated DeltaNet | **INVALID pending correction** |
| Claimed innovation-admission advantage | **Promising, unconfirmed** |
| Claimed 71.09% donor redirects | **Metric incorrect** |
| Unrelated preservation | **FAIL — substantial** |
| Controlled development of the new interface | **GO** |
| Production integration and main-paper promotion | **HOLD** |
| Stage 0B | **HOLD pending confirmation** |

I inspected the pinned [HEAD fc57b7c](https://github.com/erzhu419/MEIS/commit/fc57b7c7dfd2705830eab300b08feba0c00e9492), all eight archived scripts and nine JSON ledgers, the underlying production implementations, and the attached dossier. The dossier matches the committed Git blob. The commit introduces no production Python changes.

I also independently checked the GDN mathematics, training-stream sampling and statistical bounds using CPU calculations. I did not rerun the Qwen GPU experiments.

---

# 1. What genuinely changed since Turn 10?

Your strongest result is the following comparison.

| Configuration | 4K paired exact | 16K paired exact |
| --- | --- | --- |
| Previous evicted E3 | 0/64 | — |
| Previous B8 rescue | 1/64 | — |
| Dedicated router A4 | 31/64 | 10/32 |
| Dedicated router A4+ | **37/64** | **13/32** |
| A4+ with zero-edit reader | 12/64 | 2/32 |

Source: [Probe 4c raw ledger](https://github.com/erzhu419/MEIS/blob/fc57b7c7dfd2705830eab300b08feba0c00e9492/remapkv/runs/regime2_stage0a/option2a_probes_s79/probe4c_converged_2000st/probe4c_converged_2000st.json).

The result is scientifically meaningful for three reasons.

1. The redacted writer receives the counterfactual directive while the decoder receives a common neutral history.
2. The router successfully generalizes across held-out vocabulary and templates on the development panel.
3. Substantial fresh-payload performance survives with the original recurrent state held fixed.

I found no obvious gold-page leakage into the natural Probe 4c evaluation path.

**This reverses the broader pessimism about frozen-backbone feasibility.** It also reinforces my Turn-10 rejection of the full-rank lexical necessity argument.

The new architecture learns an accessible semantic address space independently of Qwen's native attention projections. That is a potentially publishable architectural insight.

However, Probe 4c changes multiple components simultaneously. It identifies a successful configuration while leaving the individual contributions unresolved.

---

# 2. Fatal / P0 findings

## P0-01 — Your GDN baseline implements the wrong recurrence

**This is the most consequential implementation finding.**

The [actual GDN branch](https://github.com/erzhu419/MEIS/blob/fc57b7c7dfd2705830eab300b08feba0c00e9492/remapkv/runs/regime2_stage0a/option2a_probes_s79/scripts/probe4_nope_router_qwen.py#L169-L181) computes the product of all token decays in a chunk, applies it to the incoming state, and then executes ordinary WY updates.

The published Gated DeltaNet recurrence, Equation 8, applies decay at every token. [arxiv.org](https://arxiv.org/html/2412.06464v1?utm_source=chatgpt.com)

Writing $d_t$ for decay and $\beta_t$ for write strength,

$$
M_t=d_tM_{t-1}(I-\beta_t k_tk_t^\top)
+\beta_t v_tk_t^\top.
$$

Your implementation instead computes

$$
M'_0=\left(\prod_{t=1}^{C}d_t\right)M_0
$$

followed by ordinary undamped delta writes.

It omits the decay of earlier writes by subsequent tokens **inside the same chunk**.

### Minimal counterexample

Take two tokens with

$$
M_0=0,\qquad \beta_1=1,\qquad
\beta_2=0,\qquad d_2=\frac12.
$$

Then

$$
M_2^{\rm GDN}=\frac12v_1k_1^\top,
\qquad
M_2^{\rm probe}=v_1k_1^\top.
$$

The distinction survives even with perfectly implemented WY solves.

### Exact repair using your existing WY kernel

Define

$$
D=\prod_{j=1}^{C}d_j,\qquad
s_i=\prod_{j=i+1}^{C}d_j.
$$

For fixed token gates, invoke ordinary WY with

$$
\boxed{
M'_0=DM_0,\qquad
v'_i=s_iv_i.
}
$$

Keep the original keys and write gates. Apply any shared Frobenius projection at the chunk boundary.

I independently tested this correction on 256 randomized FP64 instances with $C=d=64$.

| Test | Result |
| --- | --- |
| Corrected WY versus sequential GDN | Maximum absolute error $3.33\times10^{-16}$ |
| Existing approximation, near $b=7.5$ initialization | Mean relative matrix error 1.83% |
| Existing approximation, randomized stronger decay | Mean relative matrix error 267% |

These are mathematical stress tests, not estimates of the error in your trained checkpoints.

**Required action:** Rename the existing arm chunk_predecay_delta. Implement and validate exact token-decay GDN, including backward parity against a sequential reference.

The direction of its eventual performance change is unknown. Withdraw the current claim of a fair GDN victory until rerunning it.

---

## P0-02 — donor_redirect is currently a duplicate of ordinary directional accuracy

The imported [evaluation code](https://github.com/erzhu419/MEIS/blob/fc57b7c7dfd2705830eab300b08feba0c00e9492/remapkv/runs/regime2_stage0a/option2a_probes_s79/scripts/probe4b_nope_router_fair.py#L197-L225) computes:

Python

`route_redir.append(p_swp == other_w.gold_page)
cgen_redir.append(gs == other_ans)`

A genuine redirect additionally requires a change from the original prediction.

Under exact paired exchange,

$$
\hat y_0^{\rm swap}=\hat y_1,
\qquad
\hat y_1^{\rm swap}=\hat y_0.
$$

Consequently, your reported redirect statistic satisfies

$$
R_{\rm current}
=\frac{\operatorname{Acc}_{\rm ctrl}
+\operatorname{Acc}_{\rm rev}}{2}.
$$

That identity reproduces all four reported scores.

| Arm | Ordinary directional accuracy | Reported redirect |
| --- | --- | --- |
| A4+ | 71.09% | 71.09% |
| A4 | 68.75% | 68.75% |
| GDN | 50.00% | 50.00% |
| C0 | 5.47% | 5.47% |

C0 has no dynamic state capable of changing its prediction, yet receives seven purported redirects.

### Exact correction

Python

`route_redir.append(
    p_swp != p_nat and p_swp == other_w.gold_page
)

cgen_redir.append(
    gs != gn and gs == other_ans
)`

Also assert exact directional prediction exchange and archive the raw predictions.

### How much evidence survives?

Let $J$ be the number of naturally correct pairs and $H$ the total number of correct directional answers.

Under exact exchange, genuine redirects satisfy

$$
2J\leq R_{\rm genuine}\leq H.
$$

Therefore:

| A4+ | Guaranteed lower bound | Upper bound |
| --- | --- | --- |
| 4K | 74/128 = **57.81%** | 91/128 |
| 16K | 26/64 = **40.63%** | 38/64 |

The lower bounds still exceed the old donor criterion, conditional on verified exchange.

**The state-mediated feasibility finding survives this bug. The reported redirect percentages do not.**

---

## P0-03 — The headline victory currently conceals a target–preservation trade-off

Your router trains with equally weighted target and unrelated page cross-entropy. A corresponding descriptive accuracy measure is

$$
A_{\rm balanced}
=
\frac{A_{\rm ctrl}+A_{\rm rev}}4
+\frac{A_{\rm unrelated}}2.
$$

Reconstructing the counts from the raw JSON:

| 4K arm | Target hits /128 | Unrelated hits /128 | Balanced accuracy |
| --- | --- | --- | --- |
| A4+ | **91** | 35 | **49.22%** |
| A4 | 88 | 41 | **50.39%** |
| Current GDN | 64 | **65** | **50.39%** |

A4+ gains 27 target answers relative to the current GDN and loses 30 unrelated answers.

At 16K, balanced accuracy is 45.31% versus 40.63%, a more encouraging but smaller advantage.

This descriptive calculation does not replace the registered paired endpoint. It exposes the different conclusion obtained when both trained capabilities receive equal weight.

### Introduce a joint endpoint immediately

For pair $i$, define

$$
J_i=
T_i^{(0)}T_i^{(1)}
U_i^{(0)}U_i^{(1)},
$$

where each variable indicates exact correctness.

This requires all four answers to be correct.

From the currently available counts,

$$
J_{\rm A4+,4K}
\leq
\frac{\lfloor35/2\rfloor}{64}
=
26.56\%.
$$

The true joint rate could be lower.

A hostile reviewer can legitimately argue that A4+ has learned to sacrifice persistent information to maximize revision success.

**Until this objection is closed, the manuscript cannot claim superior selective revision.**

---

# 3. Root-cause diagnosis of the unrelated collapse

## 3.1 Your current explanation is mathematically unsupported

You hypothesize that $M=0$ at the initial binding page, thereby suppressing innovation-based admission.

The [implementation](https://github.com/erzhu419/MEIS/blob/fc57b7c7dfd2705830eab300b08feba0c00e9492/remapkv/runs/regime2_stage0a/option2a_probes_s79/scripts/probe4c_converged_nope.py#L48-L101) initializes $M=0$ at the beginning of the prefix.

The initial binding appears around page 35 at 4K, following more than 2,000 writer transitions.

There is no state reset there.

Furthermore:

- The three admission-statistic weights start at zero and acquire unconstrained learned signs.
- alpha_init_page averages an entire 64-token page.
- That page includes both binding clauses and filler.
- The current GDN achieves higher unrelated accuracy despite its lower mean initial-page gate.

The observed numbers do not identify an empty-memory admission failure.

### Do not simply add $1-f_{\rm sup}$

Your gate already contains an unconstrained bias and a linear support feature.

Adding the complementary feature gives

$$
b+w_1f+w_2(1-f)
=
(b+w_2)+(w_1-w_2)f.
$$

This provides no additional representational capacity.

A genuinely new feature would involve an interaction, for example

$$
(1-f_{\rm sup})\,
\exp(-\|Mk\|_2^2/\sigma^2).
$$

I would defer even this until identifying the failure stage.

## 3.2 My leading hypothesis — accumulated interference and role specialization

Another important clue comes from cumulative admission.

At 4K, the A4+ post-directive filler admission averages approximately 0.007875. There are at least 1,073 post-directive tokens.

Therefore,

$$
\sum_{\rm post}\alpha_t\geq8.45.
$$

The entire three-token confirmed clause contributes approximately

$$
3(0.665)\approx2.00.
$$

At 16K, cumulative post-directive admission reaches at least 21.1.

These are gate-mass bounds, without accounting for alignment or cancellation. They show why reporting only per-token selectivity ratios can be misleading.

A4+'s impressive confirmed/rejected discrimination coexists with considerable cumulative opportunity for interference.

## 3.3 Exact diagnostic before architectural modification

For every evaluated example, save the recurrent state at four locations.

| State | Location | Diagnostic question |
| --- | --- | --- |
| $M_I$ | Immediately after initial bindings | Was unrelated information acquired? |
| $M_B$ | Immediately before the directive | Did ordinary filler erase it? |
| $M_D$ | Immediately after the directive | Did revision interfere with it? |
| $M_F$ | Final prefix state | Did subsequent writing erase it? |

Using the same unrelated question and archive, measure

$$
m_U(M)=
\ell_{p_U}(M)-\max_{p\neq p_U}\ell_p(M).
$$

Report unrelated top-1 accuracy and the margin distribution at every cut.

Interpret the results prospectively.

| Observation | Likely failure | Targeted repair |
| --- | --- | --- |
| Low accuracy already at $M_I$ | Initial binding extraction | Template and role augmentation |
| Large $M_I\rightarrow M_B$ deterioration | Passive contamination | Stronger selective-write regularization |
| Large $M_B\rightarrow M_D$ deterioration | Binding collision | Key discrimination and interference control |
| Large $M_D\rightarrow M_F$ deterioration | Accumulated nuisance writes | Filler suppression or stability objective |

This single diagnostic will save substantially more compute than another blind hyperparameter search.

---

# 4. Recommended preservation repair

**Choose your Option (a) first. Keep static fallback outside the primary experiment.**

I recommend three changes.

### R1. Make initial bindings exchangeable

The current benchmark uses systematically different language for the target and unrelated projects.

Examples include “initially used” and “officially uses.”

That creates a role shortcut.

Generate both initial bindings using the same sampled template family. Randomly choose which project subsequently receives an update.

Use at least eight training paraphrase families, with disjoint development and test phrasing. Preserve the existing benchmark as a legacy evaluation panel.

### R2. Require independently addressable updates

This is the largest remaining benchmark-validity threat.

With only one updated project, a model can learn to store the sole approved vault as a global answer while largely ignoring entity identity.

Introduce a small crossed-update challenge:

- Three projects with exchangeable initial bindings.
- Two projects receive independently randomized updates.
- One project remains unchanged.
- Counterfactual worlds differ in exactly one updated binding.
- Query all three projects using identical question templates.
- Evaluate each project under all four combinations of the two independent updates.

Include a query-blind router using a learned constant query vector.

If the constant-query control performs comparably on the original target endpoint, the current task permits substantial shortcut learning.

A successful crossed-update result would be substantially stronger evidence of associative address revision.

### R3. Add an arm-symmetric preservation objective only if needed

Start with template augmentation alone.

If state-cut diagnostics identify post-write interference, introduce

$$
\mathcal L =
\frac12\mathcal L_T+
\frac12\mathcal L_U+
\lambda_\alpha\overline{\alpha}
+
\lambda_P\mathcal L_P,
$$

where

$$
\mathcal L_P=
\max\left(
0,\,
\operatorname{sg}[m_U(M_I)]
-m_U(M_F)-\epsilon
\right).
$$

Use $\epsilon=0.1$ in consistently scaled margin units, with an initial $\lambda_P\in\{0,0.1\}$.

Apply this objective identically to every stateful competitor and disclose its training-time access to the initial checkpoint.

Maintain a separate intervention measuring passive retention without preservation supervision.

---

# 5. Audit of the remaining scientific claims

## 5.1 Explicit CE(gold_page) — APPROVED

Direct evidence supervision is scientifically acceptable for a learned retrieval system.

Your legitimate claim is:

> A recurrent page-address router trained with supervised evidence locations, without token-level write annotations or inference-time gold-page access.

Be precise when citing LISA. Its indexer receives per-head KL supervision from teacher attention distributions. Your direct gold-page targets represent stronger task-specific information. [arxiv.org](https://arxiv.org/abs/2607.19358?utm_source=chatgpt.com)

I would **not require a straight-through or differentiable soft-page LM-loss experiment** for the initial promotion.

I would require:

- Identical evidence labels and eligible-page sets across learned competitors.
- A separately reported route-only endpoint.
- An explicit statement that page labels are derived from synthetic data generation.
- A control using a simple trainable retrieval architecture with the same evidence supervision.

Drop claims of unsupervised routing and end-to-end LM adaptation.

Your write admission is indirectly supervised through retrieval loss and explicitly regularized through sparsity.

## 5.2 Shared Copy Q-LoRA — APPROVED with reporting corrections

The [copy-reader training and evaluation paths](https://github.com/erzhu419/MEIS/blob/fc57b7c7dfd2705830eab300b08feba0c00e9492/remapkv/runs/regime2_stage0a/option2a_probes_s79/scripts/probe4b_nope_router_fair.py#L86-L153) appear scientifically defensible.

Training uses single gold-page access on training examples. Evaluation supplies the selected page.

Keep three separate measurements:

| Endpoint | What it establishes |
| --- | --- |
| route_paired | Address retrieval capability |
| frozen_gen_paired | Compatibility with the original frozen reader |
| copy_gen_paired | Complete system using shared copy calibration |

There are two corrections.

**First**, the production dimension calculation gives a rank-8 copy adapter with 688,128 parameters. The Probe 4b docstring says rank 4.

**Second**, the original Probe 4 oracle checker compares a Python list against a tuple. Its archived oracle JSON consequently contains zeros. The [corrected diagnostic](https://github.com/erzhu419/MEIS/blob/fc57b7c7dfd2705830eab300b08feba0c00e9492/remapkv/runs/regime2_stage0a/option2a_probes_s79/scripts/diag_single_page_oracle.py#L33-L47) prints only six sampled pairs and does not archive a complete error histogram.

The statement that every error was "1234" requires a regenerated ledger.

### Prompt-only control

Run one preregistered generic reader instruction:

> The retrieved record contains the active code for the requested project. Copy its four-digit code exactly. Output four digits only.

Use it identically across arms and selected pages. Ensure it contains no project, vault or payload information.

If oracle-page copying reaches at least 95% paired accuracy at both lengths, prefer this simpler reader. Otherwise, keep the shared copy adapter.

A prompt cannot guarantee 90% end-to-end success when page retrieval succeeds on 58% of pairs. Report conditional copying and routing separately.

## 5.3 Fresh rebinding — stronger measurement required

The reported $38/37=102.7\%$ is a ratio of marginal success rates.

It does not measure retention among previously successful examples.

With 37 original successes and 38 rebound successes among 64 pairs, the overlap can range from 11 to 37.

Require

$$
R_{\rm retain}
=
\frac{\sum_i T_i^{\rm original}T_i^{\rm fresh}}
{\sum_iT_i^{\rm original}}.
$$

Also report two interventions:

1. **Fixed-page rebinding** to isolate copying.
2. **Rerouted rebinding** to measure end-to-end address stability.

The [current evaluator](https://github.com/erzhu419/MEIS/blob/fc57b7c7dfd2705830eab300b08feba0c00e9492/remapkv/runs/regime2_stage0a/option2a_probes_s79/scripts/probe4b_nope_router_fair.py#L226-L242) recomputes archive addresses and reroutes.

At 16K, even the best possible conditional retention is $10/13=76.92\%$, below the original 85% threshold.

## 5.4 Vocabulary and test integrity — acceptable with qualifications

The broad vocabulary construction is directionally sound. Export and hash the actual token-ID manifests in the production version.

Three qualifications matter:

- Probes 2 and 2b directly trained on the first four development examples later included in Probe 4c's evaluation. I found no evidence that their trained weights were transferred to 4c. These remain adaptively reused development examples.
- Seed-79 development examples at both lengths were already inspected during Probe 4b.
- The previous [seed-78 test oracle verification](https://github.com/erzhu419/MEIS/blob/fc57b7c7dfd2705830eab300b08feba0c00e9492/remapkv/runs/regime2_stage0a/verify_v5_2_1_4k_s78/test/verify_4k_s78_test_64p.json#L204-L219) evaluated the test distribution.

Describe the forthcoming test as **fresh, locked router evaluation with no prior router-based selection on those examples**.

## 5.5 Training fidelity and resource accounting

The [training loop](https://github.com/erzhu419/MEIS/blob/fc57b7c7dfd2705830eab300b08feba0c00e9492/remapkv/runs/regime2_stage0a/option2a_probes_s79/scripts/probe4c_converged_nope.py#L142-L196) reveals several correctable discrepancies.

| Item | Actual implementation |
| --- | --- |
| Five epochs | 4,000 draws with replacement. Replaying the RNG gives 795 distinct cache entries, with individual usage ranging from 0 to 12 |
| lambda_sparse=0.01 | Added twice per world, giving effective coefficient 0.02 relative to world-averaged CE |
| Logged loss | Six individual minibatch observations, excluding sparsity |
| Shared initialization | GDN constructs additional decay layers before shared query modules, changing their RNG initialization |
| A4 router parameters | 607,810 registered |
| A4+ router parameters | 607,813 registered |
| Current GDN parameters | 656,995 registered |
| A4+ training time | 3,085 seconds versus 1,901 for GDN and 1,618 for A4 |

Fix shared initializations by copying common parameter tensors from one master initialization.

Report matched example budgets and actual training costs separately.

### Another mathematical caveat

Your [page scorer](https://github.com/erzhu419/MEIS/blob/fc57b7c7dfd2705830eab300b08feba0c00e9492/remapkv/runs/regime2_stage0a/option2a_probes_s79/scripts/probe4_nope_router_qwen.py#L204-L230) normalizes archive addresses but leaves $r=M\hat q$ unnormalized.

Consequently,

$$
s_p=\tau\log\sum_{s\in p}
\exp\left(\frac{\|r\|\cos\theta_s}{\tau}\right)
$$

has effective temperature $\tau/\|r\|$.

Different memory decay laws can therefore change the smoothness of token aggregation itself.

Include an arm-symmetric normalized-read ablation,

$$
\bar r=\frac{r}{\max(\|r\|,\epsilon)},
$$

and log read norms across arms. This is a particularly important control for GDN fairness.

---

# 6. What the earlier probes actually establish

| Probe | Defensible conclusion |
| --- | --- |
| 1 and 3 | The tested pre-RoPE adaptation configurations generalize poorly under their respective budgets |
| 2 and 2b | A token-level writer can fit the four-example full-prefix problem |
| 4 and 4b | Dedicated semantic routing warrants further investigation |
| 4c | A supervised recurrent router achieves substantial development-set transfer and partial length extrapolation |

Two overclaims require removal.

**Probe 2b:** The successful pure-state configuration has confirmed admission 0.746 and rejected admission 0.700. Its 7.5× selectivity concerns filler. It provides weak evidence of semantic rejection discrimination. The corresponding hybrid configuration achieves 0/4, and the successful pure-state arm achieves 0/4 fresh rebinding.

**Probe 1/3 versus 4c:** You changed reader architecture, writer resolution, activation processing, attention selection, training duration, supervision, state width, vocabulary and optimization simultaneously.

Use this comparison as a development trajectory. A causal NoPE-versus-RoPE ablation requires a controlled comparison within the new architecture.

I would require two inexpensive routing ablations before manuscript promotion:

- Replace LogSumExp with hard maximum while retaining the new router and all other settings.
- Untie the writer's address-value projection from the archive address projection, with parameter accounting.

These are more informative than repeating the old failed interface.

---

# 7. Exact minimum promotion protocol

## Stage A — Correctness lock

**GO immediately for implementation in an isolated experimental module.**

Keep the v5.2.2 production path frozen.

Require all of the following before additional training:

1. Exact token-decay GDN with sequential forward and backward verification.
2. Corrected donor, flip, exchange and conditional-rebinding metrics.
3. Per-example archived predictions and selected page IDs for every intervention.
4. Deterministic shared initialization hashes, copy-reader hash, cache hash and presentation-order hash.
5. Separate RNG namespaces for training, evaluation, lengths and rebinding.
6. Automated checks for neutral host identity, redacted writer inputs and excluded directive pages.
7. Runtime KV fingerprints before and after evaluation.
8. Explicit objective normalization with the intended sparsity coefficient applied once.
9. Reconstructed single-page oracle ledger, including a complete error histogram.

The KV fingerprint requirement matters because the production [verification switch defaults to false](https://github.com/erzhu419/MEIS/blob/fc57b7c7dfd2705830eab300b08feba0c00e9492/remapkv/regime2/rope_adapter.py#L804-L832).

## Stage B — Preservation and falsification canary

Use one fresh development seed, for example 81.

| Setting | Lock |
| --- | --- |
| Length | 4K |
| Training cache | 800 pairs |
| Training | 2,000 steps |
| Effective batch | Two pairs |
| Evaluation | 128 fresh pairs |
| Writer | Token-level, $C=64,\ d=64$ |
| Reader | Identical shared copy checkpoint |
| Training variant | Exchangeable initial templates |
| Diagnostics | Four state cuts and crossed-update challenge |

Run A4+, plain A4 and corrected GDN.

My proposed continuation criteria are:

| Metric | Minimum |
| --- | --- |
| Target paired exact | 60% |
| Unrelated accuracy in each world | 70% |
| Joint four-answer accuracy | 45% |
| Conditional fresh rebinding | 85% |
| Genuine donor redirects | 50% |
| Fixed-state paired performance | 0% |
| Prediction exchange | 100% |
| KV mutation | Zero |

If preservation fails, permit **one** diagnosis-driven repair from Section 4.

If the second canary fails, stop the specific preservation-repair line and retain Probe 4c as exploratory evidence. Do not start an open-ended sweep.

## Stage C — Fair three-seed development comparison

### Required competitors

| Arm | Purpose |
| --- | --- |
| C0 static | Information-barrier integrity |
| Query-blind learned read | Single-update shortcut detection |
| Simple learned associative or slot memory | Architectural simplicity challenge |
| Exact GDN | Strong recurrent baseline |
| A4 plain WY | Incremental value of predictive statistics |
| A4+ | Proposed method |
| A3 residual-conditioned router | Isolation of direct address readout |

**I would include A3.** Your native paper draws its strongest attribution from residual-versus-dedicated query placement. A pretrained bridge without this comparator cannot establish continuity of that attribution.

Implement its matched alternative using the same writer and archive address projection, placing the state read into the standalone query representation before its final address projection. Match parameter count and score normalization as closely as practical.

Separately report a direct update-replay baseline when raw directive retention is permitted. A single short update is cheap to store. This prevents reviewers from mistaking the information-barrier experiment for a demonstrated memory-efficiency advantage.

### GDN tuning

For the corrected decay law, I recommend

$$
b_d\in\{7.5,9.5,11.5\},
\qquad
\mathrm{LR}\in\{10^{-3},2\times10^{-3}\}.
$$

The initialization consequences are substantial.

| Decay bias | Scalar retention over 4,096 tokens | Over 16,384 tokens |
| --- | --- | --- |
| 7.5 | 10.39% | 0.012% |
| 9.5 | 73.60% | 29.34% |
| 11.5 | 95.94% | 84.71% |

These describe constant initial decay without intervening writes.

Provide A4 and A4+ the same six-configuration search allowance using LR and sparsity or admission-bias choices. Use equal development budgets for the remaining learned competitors.

### Selection rules

- Development seeds 81–83.
- Separate selection panels from reporting panels.
- Log 100-step moving-average CE, validation CE, target accuracy, unrelated accuracy and joint accuracy.
- Evaluate every 250 steps.
- Use the same 2,000-step endpoint as the primary analysis.
- Permit a prespecified best-validation endpoint as a sensitivity analysis.
- Select one configuration per arm across development seeds using joint performance.
- Freeze configuration before accessing confirmation data.

The existing GDN $0.2371\rightarrow1.2261$ observations are insufficient to diagnose overfitting. They are two small minibatches.

Also disclose that Probe 4b's earlier GDN configuration outperformed plain A4 on paired generation at both lengths. That makes the convergence and tuning controls particularly important.

---

## Stage D — Sealed confirmation

I would strengthen your proposed sample size.

**Three seeds with 64/32 pairs are adequate for development. They are too fragile for the headline architecture comparison.**

For example, the observed 16K difference of 13/32 versus 5/32 admits exact two-sided McNemar $p$-values ranging from approximately 0.0078 to 0.0963, depending on the unarchived paired overlap.

The A4+ versus A4 difference of 13 versus 10 cannot reach nominal significance even under maximally favorable overlap.

### Recommended confirmation lock

| Setting | Required |
| --- | --- |
| Fresh training seeds | 91–95 |
| Training length | 4K only |
| 4K test | 256 pairs per seed |
| 16K test | 256 pairs per seed |
| Primary training endpoint | Fixed 2,000 steps |
| Test exposure | Once after configuration freeze |
| Reader | Identical between arms within seed |
| Statistical unit | Paired training seed |
| Additional analysis | Paired example-level discordances and confidence intervals |

Use fresh matched panels within each seed. Report seed-level differences and their 95% intervals. Do not pool all individual examples into a fictitious independent training-seed sample.

### Proposed main-paper promotion gate

These are new prospective criteria for the dedicated router.

| Endpoint | 4K | 16K zero-shot |
| --- | --- | --- |
| Target paired exact | ≥75% | ≥75% |
| Unrelated accuracy, each world | ≥80% | ≥80% |
| Joint four-answer accuracy | ≥60% | ≥60% |
| Conditional fresh rebinding | ≥85% | ≥85% |
| Fixed-state paired exact | 0% | 0% |
| Swap prediction exchange | 100% | 100% |
| Target advantage over strongest matched external recurrent comparator | ≥5 pp | ≥5 pp |
| Target paired seed-level CI lower bound | >0 | >0 |
| Unrelated advantage over corrected GDN | >0 | >0 |
| Unrelated paired seed-level CI lower bound | >0 | >0 |
| KV mutation | Zero | Zero |

Keep the crossed-update challenge as an additional required mechanistic check. Require at least 70% target paired accuracy and a clear advantage over query-blind memory on that challenge.

### Separate the scientific conclusions

- If A4+ clears absolute thresholds but ties GDN, report successful pretrained recurrent routing.
- If A4+ beats GDN but ties A4, report the dedicated router contribution and demote innovation admission to an ablation.
- If A4+ beats both with preserved unrelated performance, promote the full architecture.
- If only 4K passes, restrict the validated scope to 4K.

Do not adjust these thresholds after seeing the sealed results.

---

# 8. Stage 0B and systems claims

## Stage 0B — conditional release after Stage 0A confirmation

My recommendation is to run **one compact LongMemEval reality check** after successful confirmation.

LongMemEval directly includes knowledge updates, temporal reasoning and abstention among its evaluated abilities. NoLiMa emphasizes retrieval through latent associations with minimal lexical overlap. The former aligns more closely with your revision mechanism. [arxiv.org](https://arxiv.org/abs/2410.10813?utm_source=chatgpt.com)

Start with a locked knowledge-update subset and matched non-update controls. Use identical context division and reader access across competitors.

Avoid forcing natural-language examples into the synthetic one-page contract through gold evidence selection. If performing a constructed eviction experiment on LongMemEval, explicitly label it as a modified diagnostic protocol and report the original-access benchmark separately.

**Defer NoLiMa initially.** Its relevance increases if you eventually claim broader semantic long-context retrieval benefits.

## Efficiency claims — remain prohibited by the evidence

The current implementation still:

- Computes dense prefix-key scores before masking and gathering.
- Executes the complete standalone Qwen backbone while capturing layer-12 outputs.
- Requires additional writer-prefill processing.
- Stores 64-dimensional token-level address vectors.

At FP32, those addresses alone require approximately 4 MiB per 16K request before accounting for recurrent state.

The [current sparse attention implementation](https://github.com/erzhu419/MEIS/blob/fc57b7c7dfd2705830eab300b08feba0c00e9492/remapkv/regime2/rope_adapter.py#L263-L309) establishes restricted attention delivery. It does not establish reduced end-to-end inference cost.

Keep all present claims quality- and mechanism-oriented.

---

# 9. Final strategic recommendation

I would revise the manuscript trajectory if this confirmation succeeds.

The strongest emerging thesis is:

> A separately learned semantic address space can enable recurrent revision of retrieval decisions over immutable pretrained evidence, even when direct adaptation of native rotary attention proves ineffective under comparable development efforts.

This connects your native positive result and pretrained experiments through the separation of mutable addressing from historical evidence.

Be careful with terminology. The new address vectors derive from position-aware Qwen hidden states. NoPE accurately describes the absence of additional positional rotation in the router score, while position invariance remains unestablished.

## Final authorization

YAML

`turn10_stoploss:
  pre_rope_topk4_adapters: UPHOLD

regime2_nope_router:
  exploratory_feasibility: PASS
  experimental_implementation: GO
  production_promotion: HOLD
  main_paper_confirmation: HOLD

mandatory_repairs:
  exact_token_decay_gdn: REQUIRED
  donor_redirect_metric: REQUIRED
  conditional_rebinding_metric: REQUIRED
  joint_preservation_endpoint: REQUIRED
  crossed_entity_challenge: REQUIRED
  training_and_parameter_accounting: REQUIRED

next_execution:
  stage_A_correctness: GO
  stage_B_preservation_canary: CONDITIONAL_GO
  stage_C_three_seed_development: CONDITIONAL_GO
  stage_D_five_seed_confirmation: HOLD

stage_0B:
  LongMemEval: CONDITIONAL_AFTER_CONFIRMATION
  NoLiMa: DEFER

gate_3_two_shell: HOLD`

**Bottom line:** This is the first pretrained result in your project that justifies reopening the implementation stage. The evidence for a viable dedicated address router is convincing enough to warrant further investment. The evidence for ReMapKV-specific superiority remains incomplete.

The decisive next experiment is **whether a corrected, fairly tuned A4+ can simultaneously revise one entity, preserve another, and distinguish multiple independently changing bindings better than exact GDN and simpler associative-memory controls**.

That result would substantially strengthen the paper.

ChatGPT 可能会出错。请核查重要信息。
