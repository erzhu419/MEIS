MEIS_v2_concentric_kv_plan.md文档kv_cache_gemini_dialogue.md文档

You are acting as a brutally rigorous NeurIPS / ICML Senior Area Chair, mathematical deep-learning theorist, and LLM systems architect. Please respond entirely in **English**.

### Context & Provenance Anchors
- **Repository**: `https://github.com/erzhu419/MEIS`
- **Active Branch & Pushed Commit**: `meis-v2-concentric-kv` @ `e817bdf77eaa2f3032cc7369f0fc9b6c98b96a39` (branched from MEIS v1 `master` @ `aeec2c0`, which archived the 9-page MEIS v1 negative-diagnostic paper `paper_unified/main.tex` proving encoding-invariance impossibility under LLM→PyMC translation).
- **Attached Files (5 files total)**:
  1. `MEIS_v2_concentric_kv_plan.md` — Full revised **MEIS v2 (`Concentric-KV` / `ReMapKV`)** architecture & dual-regime research plan, explicitly repairing **6 mathematical/engineering bugs** identified in an earlier Gemini Web Turn-4 draft, contrasting every 2024–2026 competitor with verified arXiv URLs, and proposing a combined **Option A (Zero-Cache-Invalidation Belief-Remapped Sparse KV) + Option B (MEIS v2 Translation-Free Differentiable Coherence Score $D_{\text{neural}}$)** scope.
  2. `kv_cache_gemini_dialogue.md` — Complete verbatim 4-turn Gemini Web ideation dialogue (`kv-cache-gemini`, originally in Chinese) showing the raw evolution from hub-and-spoke KV routing → causal abstraction → concentric circles / continuous gradient sphere / MAML gradient geometry → Turn 4's first-draft equations.
  3. `fig1_concentric_circles.png` — User's Figure 1 (concentric inner meta circle + outer execution circle linked by 4 radial coupling spokes, illustrating $R/r$ geometric leverage).
  4. `fig2_gradient_sphere.png` — User's Figure 2 (continuous gradient sphere representing a continuous radial timescale spectrum / PDE).
  5. `fig3_maml_meta_learning.png` — User's Figure 3 (MAML meta-learning trajectory $\theta$ vs. task-adaptation gradients $\nabla\mathcal{L}_1, \nabla\mathcal{L}_2, \nabla\mathcal{L}_3$, Finn et al. 2017).

### Review Task
Inspect **all 5 attachments** (including the 3 figures and the raw 4-turn Gemini dialogue alongside our repaired `MEIS_v2_concentric_kv_plan.md`) and give us a sharp, zero-fluff pre-implementation adversarial audit before we write a single line of PyTorch code.

Please structure your Markdown response around:

1. **Fatal / P0 Blockers** (mathematical errors, hidden optimization/gradient traps, fatal baseline threats, or novelty collisions with 2024–2026 papers including Titans `2501.00663`, MIRAS `2504.13173`, ATLAS `2505.23735`, Nested Learning / CMS / HOPE `2512.24695`, Gated DeltaNet `2412.06464`, Kalman Delta Networks `2609.07816`, Native Sparse DeltaNet `2612.30355`, DeepSeek NSA `2502.11089`, MoBA `2502.13189`, Quest `2406.10774`, SIEVE `2612.40324`, FwPKM `2601.00671`, Log-Linear Attention `2506.04761`, MesaNet `2506.05233`).
2. **Direct Rulings on Our 5 Key Design Questions**:
   - **Q1 (The Multi-Layer Residual Threat)**: In a multi-layer interleaved `GDN → NSA` architecture, Layer $L$ (GDN) can write a resolved alias into the residual stream $x^{(L+1)}$, and Layer $L+1$ (NSA) queries its frozen KV cache with updated $q^{(L+1)}$. When — mathematically or operationally — is *intra-layer* Belief-Conditioned Query Transport $\tilde{q}_t = q_t + \gamma P_Q M_t \hat{q}_t$ strictly superior to *inter-layer* interleaved `GDN + NSA`, and what exact controlled experiment isolates this difference?
   - **Q2 (Stress-Testing Our 6 Bug Fixes in §3.1–§3.6)**: Did our fixes actually close all 6 bugs, or did any fix introduce a subtle new flaw? Specifically scrutinize:
     - Two-signal $(f_t, \delta_t)$ familiarity vs. directional conflict (e.g., what happens to $\|\hat{v}_t\|_2$ under superposed non-orthogonal keys or partial delta decay?);
     - Bottom-up consolidation $g_t^{\text{cons}}$ + salience $u_t$ (could learned salience bypass consolidation or leak distractors into Core?);
     - Chunk-Synchronized WY update (does chunk boundary $C=16/32$ miss sharp single-sentence transitions or cause boundary artifacts?);
     - Quest min-max envelope upper bound $(k_b^{\min}, k_b^{\max})$ under dynamically transported $\tilde{q}_t$ (how tight is the bound in practice when $\tilde{q}_t$ rotates away from the block's key distribution, and does RoPE vs. NoPE on remote fine attention break alignment?);
     - Top-down Core→Periphery conditioning + differentiable coarse branch $o_t^{\text{coarse}}$.
   - **Q3 (Bullet-Proof Novelty Positioning & Enrichments)**: Looking back at the raw 4-turn Gemini dialogue and the 3 figures, did our plan miss any deeper insight from the user's original diagrams (e.g., hyperbolic/radial geometry, multi-objective/Pareto conflict handling, or true causal abstraction), or should we simplify further to make the core contribution razor-sharp?
   - **Q4 (Hard Ruling on Combining Option A + Option B)**: Should Option B ($D_{\text{neural}}(h, \mathcal{M})$ bridging MEIS v1's Quinean minimal-embedding coherence score to MEIS v2) stay inside the SAME paper as a Section 5 diagnostic corollary, or does combining Option A (efficient belief-remapped sparse KV) and Option B (epistemic coherence scoring) risk splitting focus and hurting acceptance at NeurIPS/ICML?
   - **Q5 (Killer Failure Mode & Redesigned Day-1 Falsification Gate)**: What single failure mode or missing baseline is most likely to break this design first, and what exact minimal Day-1 synthetic benchmark + kill-switch thresholds should we run before touching Regime 2 (1.5B–3B pretrained adapter on NoLiMa `2502.05167` & LongMemEval `2410.10813`)?
3. **Medium Issues & Concrete Mathematical / Experimental Patches** (give exact replacement formulas or concrete experimental changes, not vague advice).
4. **What Already Holds Up** (explicitly identify which pieces are genuinely strong and should NOT be cut).

Put the complete structured verdict directly in your main Markdown response.

# MEIS v2 / ReMapKV — Adversarial Pre-Implementation Audit

## Executive verdict

**Decision: MAJOR REDESIGN REQUIRED — authorize a minimal falsification prototype, withhold approval for the full architecture and Regime 2.**

The underlying research idea remains worth pursuing. However, the current proposal substantially overestimates its mathematical guarantees, novelty, and separation from existing hybrid architectures.

The most serious discovery is that **the multi-layer residual threat in Q1 has already been independently demonstrated experimentally in pretrained hybrid language models.** Furthermore, an existing architecture explicitly interleaves Gated DeltaNet and NSA.

Your proposed primary baseline is therefore insufficient.

| Dimension | Assessment | Ruling |
| --- | --- | --- |
| Original research intuition | 8/10 | Preserve |
| Mathematical correctness | 4/10 | Several P0 errors |
| Architectural novelty as currently claimed | 4/10 | Direct prior-art collisions |
| Novelty after recommended restructuring | 7/10 | Promising, experimentally contingent |
| Experimental identification | 3/10 | Rebuild the primary comparison |
| Systems feasibility | 6/10 | Plausible, substantial overhead unaccounted for |
| Option A + B coherence | 3/10 | Separate |
| Potential for a strong NeurIPS/ICML submission | 7/10 | Conditional on decisive experimental results |

These are design-review judgments, not acceptance probabilities.

**My recommendation is to retain the central insight of Figure 1, substantially simplify the architecture, and elevate counterfactual retrieval intervention into the central scientific contribution.**

---

## 0. Provenance and independent verification

I verified the following through the GitHub connector.

| Artifact | Verification |
| --- | --- |
| [Pinned commit e817bdf7](https://github.com/erzhu419/MEIS/commit/e817bdf77eaa2f3032cc7369f0fc9b6c98b96a39) | Confirmed |
| Branch meis-v2-concentric-kv | Identical to pinned commit |
| Parent aeec2c0 | Confirmed, exactly one commit behind |
| [Revised architecture plan](https://github.com/erzhu419/MEIS/blob/e817bdf77eaa2f3032cc7369f0fc9b6c98b96a39/md/MEIS_v2_concentric_kv_plan.md) | All 237 lines inspected, attachment matches Git blob |
| [Gemini dialogue](https://github.com/erzhu419/MEIS/blob/e817bdf77eaa2f3032cc7369f0fc9b6c98b96a39/md/kv_cache_gemini_dialogue.md) | All 300 lines inspected, attachment matches Git blob |
| Figures 1–3 | All three inspected visually, including repository PNG counterparts |
| [Companion mathematical audit](https://github.com/erzhu419/MEIS/blob/e817bdf77eaa2f3032cc7369f0fc9b6c98b96a39/md/kv_cache_literature_and_math_audit.md) | Inspected |
| [MEIS v1 manuscript](https://github.com/erzhu419/MEIS/blob/aeec2c07e75b72a138caf3a06a4d06874500e3dc/paper_unified/main.tex) | Original impossibility claim and its qualifications checked |

One provenance correction: the dialogue archive explicitly records that Gemini's four responses survived, while the user's second and fourth messages were collapsed during export. It is therefore incomplete as a verbatim conversation.

I also independently ran two numerical experiments using NumPy, covering the proposed WY recurrence and Quest envelope ranking. **No PyTorch model was trained, and no repository files were modified.**

---

# 1. Fatal / P0 blockers

## P0-01 — Your central architectural distinction already has direct prior art

This is the most consequential finding.

### Three missing papers materially change the review

| Missing competitor | What it establishes | Threat |
| --- | --- | --- |
| [He & Garner, 2510.20787](https://arxiv.org/abs/2510.20787?utm_source=chatgpt.com) | **laNSA**, explicitly interleaving Gated DeltaNet and native sparse attention at a 1:1 ratio | Direct architectural baseline |
| [Zeng et al., 2611.01909](https://arxiv.org/abs/2611.01909?utm_source=chatgpt.com) | Recurrent layers construct downstream softmax retrieval queries in pretrained hybrid models | Direct mechanistic collision |
| [ATTUNER, 2609.36722](https://arxiv.org/abs/2609.36722?utm_source=chatgpt.com) | Query-only adapters learn to recover retrieval quality over unchanged artifact KV caches | Direct Regime 2 baseline |

The first paper explicitly implements the architecture that your Q1 currently treats as a hypothetical objection. [arxiv.org](https://arxiv.org/html/2510.20787v2?utm_source=chatgpt.com)

The second is even more damaging. Zeng et al. identify a recurrent address-construction mechanism in Qwen3.5 and Granite4.0. Transplanting the relevant representation redirects retrieval in **97–99% of their tested cases**. [arxiv.org](https://arxiv.org/html/2611.01909v1?utm_source=chatgpt.com)

ATTUNER further demonstrates that adapting the query projection while retaining frozen artifact KV is already a viable research direction, albeit under a different caching problem. [arxiv.org](https://arxiv.org/abs/2609.36722?utm_source=chatgpt.com)

Even the generic additive query-rewriting operation has much older predecessors. End-to-End Memory Networks and Key-Value Memory Networks explicitly update retrieval queries after reading a memory. [arxiv.org](https://arxiv.org/pdf/1606.03126?utm_source=chatgpt.com)

### Consequence

Delete the following claims from the plan immediately.

- Only explicit belief-conditioned query transport can solve non-literal alias remapping.
- Existing hybrids cannot change frozen-cache retrieval after premise updates.
- Parallel GDN + NSA isolates the proposed contribution.
- Query rewriting over immutable memory is independently novel.

None survives scrutiny.

What remains potentially novel is a narrower combination of **selectively updated associative address memory, counterfactually identifiable retrieval remapping, and improved accuracy-efficiency under sparse read constraints**.

That remains a credible research program.

---

## P0-02 — The proposed WY recurrence is mathematically incorrect

**Location:** §3.4(a), lines 102–104, inherited by §3.4(b).

Your convention is

$$
M\in\mathbb R^{d_v\times d_k},
\qquad
\hat v=Mk,
$$

with chronological keys stored as columns of $K$.

The sequential delta update is

$$
M_i=M_{i-1}
+\alpha_i(v_i-M_{i-1}k_i)k_i^\top.
$$

Under this convention, the printed formula uses the wrong triangular orientation.

### Minimal decisive counterexample

Take

$$
M_0=0,\quad
k_1=k_2=1,\quad
v_1=1,\quad v_2=-1,
\quad \alpha_1=\alpha_2=1.
$$

Sequential execution yields

$$
M_1=1,\qquad M_2=-1.
$$

Your printed lower-triangular formula produces

$$
\boxed{M_2=+1}.
$$

It preserves the obsolete binding.

This error directly attacks the premise-flip behavior that the architecture is intended to solve.

### Correct replacement

Define

$$
D=1-\lambda\bar\alpha,
\qquad
A=\operatorname{diag}(\alpha_1,\ldots,\alpha_C),
$$

$$
U=\operatorname{triu}(K^\top K,1).
$$

Let $E$ contain the chronological residual writes as columns. Then

$$
\boxed{
E(I+UA)=(V-DM_0K)A
}
$$

and

$$
\boxed{
M_c=DM_0+EK^\top.
}
$$

Equivalently, when every $\alpha_i>0$,

$$
\Gamma=(A^{-1}+U)^{-1}.
$$

Use the first formulation in implementation. It supports exactly zero write gates without division by zero.

### Independent numerical verification

I tested chronological sequential execution against both formulations using FP64, $d=32$, $C\in\{16,32\}$, random normalized vectors, repeated keys, random gates and chunk damping.

| Test | Result |
| --- | --- |
| Printed recurrence, positive-gate trials exceeding $10^{-5}$ error | **500/500** |
| Printed recurrence, median maximum-entry error | 0.64455 |
| Corrected recurrence, maximum error across 1,000 trials | **$2.44\times10^{-15}$** |
| Corrected recurrence with zero gates | Passed |

This fix is independently established.

One qualification matters. The corrected equations implement **one pre-chunk damping operation followed by sequential delta writes with predetermined gates**. They do not reproduce Turn 4's per-token damped nonlinear recurrence.

Define the intended recurrence explicitly before implementing either reference path.

---

## P0-03 — The event-frozen Core cannot satisfy its own falsification gate

**Location:** §3.4(b), lines 109–119, §3.6 line 161, Gate 2 line 223.

Your proposed revision gate is

$$
g_t^{\rm rev}
=
\sigma\left(
\beta_2[
\max(\delta_t,m_c)-0.35]
\right).
$$

Consider the most favorable possible distractor.

$$
\delta_t=m_c=0.
$$

Then

$$
g_{\min}^{\rm rev}=\sigma(-0.35\beta_2).
$$

| Training stage | $\beta_2$ | Minimum revision gate |
| --- | --- | --- |
| Initialization | 1 | 0.41338 |
| Intermediate | 4 | 0.19782 |
| Final | 8 | **0.05732** |

Your required distractor median is below 0.05.

**That threshold is mathematically unattainable for the printed revision gate at the stated temperatures.**

Moreover, a positive write gate invalidates the asserted exact clock-time freeze, even when $\lambda_2=0$.

### A second failure exists in momentum pooling

If LogSumExpPool means ordinary log-sum-exp, a chunk containing only zero conflicts produces

$$
\operatorname{LSE}(0,\ldots,0)=\log C.
$$

For $C=32$, this is approximately 3.466.

The resulting momentum can eventually saturate the entire Core.

Even normalized pooling retains a separate problem. Broadcasting one chunk's maximum conflict into every token's write gate can turn one genuine revision into 31 additional distractor writes.

### Required replacement

Separate event admission from write magnitude.

$$
p_t=\sigma(h_\phi(x_t,f_t,\delta_t,\text{support}_t)),
$$

$$
g_t=
\left[
\frac{p_t-\tau}{1-\tau}
\right]_0^1,
\qquad
\alpha_t=\eta_tg_t.
$$

Here $[z]_0^1=\min(1,\max(0,z))$.

This provides genuine zero-write regions. Train the admission probability with an auxiliary event-classification objective on the synthetic benchmark so closed gates can still receive learning signals.

For chunk aggregation, use

$$
\bar\delta_c=
T\log\left(
\frac{1}{|\mathcal T_c|}
\sum_{t\in\mathcal T_c}
e^{\delta_t/T}
\right).
$$

Use this quantity to modulate detection sensitivity or initiate candidate examination. Individual writes must remain token- or binding-specific.

**Remove the positive minimum Core activity budget.** It contradicts the requirement that a completely irrelevant 32K context should permit zero updates.

---

## P0-04 — The spectral stability guarantee is false

**Location:** §3.3 line 82 and §3.4(a) line 104.

You correctly establish that the elementary homogeneous transition

$$
T_t=I-\alpha_t k_tk_t^\top
$$

has eigenvalues in $[0,1]$ under the stated conditions.

However,

$$
\|T_t\|_2=1
$$

for $d_h>1$, because every direction orthogonal to $k_t$ remains unchanged.

The transition is nonexpansive. Strict contraction is absent.

More importantly, the actual update is affine and includes a new write at every step.

### Constructive unbounded-growth counterexample

Let

$$
M=uw^\top,\qquad \|u\|=1,
$$

and choose a unit key $k\perp w$, with target value $v=u$.

Then $Mk=0$, so the delta update gives

$$
M'=u(w+\alpha k)^\top.
$$

Consequently,

$$
\|M'\|_2^2
=
\|M\|_2^2+\alpha^2.
$$

Repeating this construction in dimension two already permits unbounded growth when $\lambda=0$.

The individual homogeneous transition factors remain nonexpansive throughout.

### A defensible replacement theorem

For unit keys, bounded targets $\|v_t\|\le1$, and $0\le\alpha_t\le1$,

$$
\|M'\|_F^2
\le
\|M\|_F^2+\alpha_t.
$$

For the corrected chunk recurrence,

$$
\|M_c\|_F^2
\le
(1-\lambda\bar\alpha_c)^2
\|M_{c-1}\|_F^2+C\bar\alpha_c.
$$

When $\lambda>0$ and $0\le\lambda\bar\alpha_c\le1$, this implies

$$
\boxed{
\|M_c\|_F^2
\le
\max\left(
\|M_0\|_F^2,\frac C\lambda
\right).
}
$$

This bound is weak but valid. It requires bounded consolidation targets as well.

For an exactly zero-decay Core, either project the state into a bounded norm ball at chunk boundaries or present stability as an empirical property.

A separate gradient analysis remains necessary because the gates depend on the recurrent state. The derivative contains additional gate-feedback terms.

---

## P0-05 — Familiarity is not identifiable from associative readout magnitude

**Location:** §3.3.

The proposed decomposition into familiarity and conflict is conceptually useful. The interpretation as prior precision is mathematically unsupported.

### Counterexample A — A known binding appears completely novel

Write two unit-key associations with full-strength updates.

$$
(k_1,v),\qquad(k_2,-v),
$$

where

$$
k_1^\top k_2=c.
$$

After the second update,

$$
M_2k_1=(1-c-c^2)v.
$$

Choose

$$
c=\frac{\sqrt5-1}{2}\approx0.618.
$$

Then

$$
M_2k_1=0.
$$

The model previously saw and stored $k_1$, yet

$$
f(k_1)=0.
$$

### Counterexample B — A novel direction appears maximally familiar

Write

$$
(e_1,v),\qquad(e_2,v).
$$

For the previously unseen direction

$$
k=\frac{e_1+e_2}{\sqrt2},
$$

we obtain

$$
Mk=\sqrt2v,\qquad f(k)=1.
$$

### Counterexample C — Partial revision destroys the conflict signal

Given $Mk=v$, perform an antipodal revision toward $-v$ with $\alpha=0.5$.

Then

$$
M'k=(1-\alpha)v-\alpha v=0.
$$

A maximally contradictory event can leave the system reporting complete unfamiliarity.

### Required redesign

Separate the following quantities.

| Quantity | What it measures |
| --- | --- |
| Response strength | $\|Mk\|$ |
| Key support | Whether similar addresses were previously written |
| Directional innovation | Disagreement between expected and observed values |
| Write eligibility | Whether the current statement should alter persistent state |

A minimal additional support estimator is

$$
G_c=\rho G_{c-1}
+\sum_{t\in\mathcal T_c}a_t k_tk_t^\top,
$$

$$
f_{\rm support}(k)
=
1-\lambda k^\top(G_c+\lambda I)^{-1}k.
$$

For positive semidefinite $G_c$, unit $k$, and $\lambda>0$, this lies in $[0,1]$.

It measures directional coverage. It still cannot establish semantic familiarity or distinguish every collision.

Include a diagonal approximation and a Kalman-style uncertainty baseline. Kalman Delta Networks already explicitly propagate uncertainty and use it to determine associative updates. [arxiv.org](https://arxiv.org/abs/2609.07816?utm_source=chatgpt.com)

**Retain the two-signal hypothesis. Withdraw the precision interpretation until independently validated.**

---

## P0-06 — The Quest bound does not guarantee successful retrieval

**Location:** §3.5, lines 141–150.

Your Proposition 1 is correct for the indicated RoPE-free inner products.

Its practical implication has been overstated.

### An upper bound can produce incorrect Top-1 selection

Let

$$
q=(1,1).
$$

Consider two pages.

$$
K_A=\{(1,-1),(-1,1)\},
$$

$$
K_B=\{(0.75,0.75)\}.
$$

Ignoring the common scaling factor,

| Page | True maximum logit | Quest envelope |
| --- | --- | --- |
| A | 0 | **2** |
| B | **1.5** | 1.5 |

The envelope selects page A and loses the correct page.

The underlying issue is that coordinate-wise extrema can originate from mutually incompatible tokens.

### How bad can query rotation make this?

Under an illustrative null model,

$$
k_i\overset{\rm iid}{\sim}\mathcal N(0,I_d),
$$

with a fixed independent query $q$, let

$$
m_B=\mathbb E\max_{i\le B}Z_i,
\quad Z_i\sim\mathcal N(0,1).
$$

Then

$$
\mathbb E[r^{\rm env}]
=
\frac{m_B\|q\|_1}{\sqrt d},
$$

while

$$
\mathbb E[\max_i q^\top k_i/\sqrt d]
=
\frac{m_B\|q\|_2}{\sqrt d}.
$$

Therefore,

$$
\boxed{
\frac{\mathbb E[r^{\rm env}]}
{\mathbb E[\text{true maximum}]}
=
\frac{\|q\|_1}{\|q\|_2}
\in[1,\sqrt d].
}
$$

At $d=64$, rotating a query from one coordinate axis into a dense equal-coordinate direction can inflate this ratio from 1 to 8, while preserving the distribution of actual maximum logits.

### Independent numerical stress test

I ran 2,048 synthetic trials with 128 pages per trial, 32 independent Gaussian keys per page, $d=64$, and normalized queries with varying numbers of active coordinates. Random seed was 20261227.

The retrieval target was the page containing the actual maximum-logit token.

| Active query coordinates | Mean envelope / mean true maximum | Recall@1 | Recall@4 |
| --- | --- | --- | --- |
| 1 | 1.00 | 100.00% | 100.00% |
| 4 | 2.00 | 5.86% | 18.46% |
| 16 | 4.00 | 2.34% | 7.71% |
| 64 | 8.00 | **1.66%** | **6.05%** |

Random Recall@4 is 3.125%.

These are deliberately synthetic Gaussian results. They do not establish the failure rate on learned LLM keys. They establish that bound validity provides very little information about ranking quality.

### RoPE introduces another mismatch

Your envelope bounds

$$
\tilde q_t^\top k_i.
$$

The actual remote fine-attention logit is proportional to

$$
(R_t\tilde q_t)^\top R_i k_i
=
\tilde q_t^\top R_{i-t}k_i.
$$

The former does not generally bound the latter.

Use one of these consistent designs.

| Design | Index | Fine attention | Guarantee |
| --- | --- | --- | --- |
| Semantic remote | Unrotated keys | Unrotated query and keys | Valid, same score space |
| Positional remote | Rotated keys | Rotated query and keys | Valid, same score space |
| Dual index | Both | Separate semantic and positional candidates | Valid per corresponding branch |
| Current proposal | Unrotated keys | Rotated keys | No bound on actual fine logits |

If implementing semantic remote attention, you must also retain or reconstruct the unrotated keys. The existing cache specification only stores full rotated keys.

Finally, adding a learned coarse logit to an envelope does not generally preserve its upper-bound interpretation.

**Keep Quest as an optional engineering mechanism. Remove it from the load-bearing novelty claim.**

---

## P0-07 — Differentiable coarse attention does not solve discrete routing credit assignment

**Location:** §3.5–§3.6.

The revised coarse branch provides gradients into shared query and memory representations.

That is a genuine improvement.

However, define

$$
s_b=\tilde q^\top\bar k_b+\omega_{\rm env}r_b^{\rm env},
$$

$$
\mathcal B=\operatorname{TopK}(s).
$$

If $\omega_{\rm env}$ affects only the selected indices, then under ordinary differentiation,

$$
\boxed{
\frac{\partial\mathcal L_{\rm LM}}
{\partial\omega_{\rm env}}=0
\quad\text{almost everywhere}.
}
$$

Meanwhile, the coarse branch can learn to encode answers directly into compressed values, making successful final prediction possible even when the correct remote page is never retrieved.

### Required patch

Supervise the actual deployed routing logits.

For synthetic examples with known gold pages $G_t$,

$$
\mathcal L_{\rm route}
=
-\log
\frac{
\sum_{b\in G_t}e^{s_{t,b}/T}
}{
\sum_{b\in\mathcal C_t}e^{s_{t,b}/T}
}.
$$

For natural-language mid-training, use a detached dense-attention teacher with block masses

$$
p_b^*=
\frac{\sum_{i\in b}\exp(\ell_i)}
{\sum_j\exp(\ell_j)},
$$

and

$$
\mathcal L_{\rm distill}
=
D_{\rm KL}
\left(
\operatorname{sg}(p^*)
\|
\operatorname{softmax}(s/T)
\right).
$$

Give competing routers the same supervision.

This also addresses another omitted competitor. LISA already combines linear and sparse attention branches, with teacher-derived indexer supervision. [arxiv.org](https://arxiv.org/abs/2607.19358?utm_source=chatgpt.com)

---

# 2. Direct rulings on the five design questions

## Q1 — Is intra-layer query transport strictly superior to interleaved GDN → NSA?

**Ruling: No general representational separation exists under the proposed assumptions.**

### Constructive equivalence

Suppose the recurrent module produces

$$
r_t=M_t\hat q_t.
$$

Your proposed query is

$$
q_{\rm explicit}=W_Qx_t+\gamma P_Qr_t.
$$

An interleaved residual architecture can produce

$$
x'_t=x_t+Br_t,
$$

followed by

$$
q_{\rm residual}
=
W_Qx'_t
=
W_Qx_t+W_QBr_t.
$$

Whenever

$$
W_QB=\gamma P_Q,
$$

the two queries are identical.

If $W_Q$ has full row rank, choose

$$
B=W_Q^\dagger\gamma P_Q.
$$

Then

$$
\boxed{q_{\rm residual}=q_{\rm explicit}}.
$$

This is an exact equivalence for the linear residual-to-query path, conditional on the same memory read, input, and historical cache.

Normalization, intervening nonlinearities and shared projections can break this exact construction in a particular implementation. They do not establish an inherent expressivity advantage.

Even a positive scalar normalization of the resulting query preserves Top-$K$ ranking for positively homogeneous routing scores.

### When can your mechanism genuinely win?

There are four defensible possibilities.

| Possible advantage | Required evidence |
| --- | --- |
| Reduced depth | Equivalent retrieval with fewer sequential processing stages |
| Reduced interference | Better remapping while preserving local queries and unrelated residual features |
| Better inductive bias | Faster learning or higher out-of-distribution accuracy |
| Better systems efficiency | Lower measured latency or memory traffic at matched retrieval quality |

A particularly interesting case arises when the residual rewrite must preserve other computations.

Suppose $C$ represents projections whose outputs must remain unaffected by the address rewrite.

Residual transport must satisfy

$$
W_QB=\gamma P_Q,
\qquad CB=0.
$$

A solution exists only when

$$
\operatorname{Im}(P_Q)
\subseteq
W_Q(\ker C).
$$

A dedicated query side channel can avoid this restriction.

**This is a legitimate conditional separation theorem.** It becomes scientifically meaningful if preserving local computation or other heads measurably matters.

### Exact controlled experiment

Use the following comparison matrix.

| Arm | Memory | Communication with sparse router |
| --- | --- | --- |
| A0 | None | Standard NSA-style router |
| A1 | GDN | Parallel output fusion |
| A2 | GDN | Interleaved GDN → NSA, laNSA-style |
| A3 | GDN | Explicit residual query rewriting |
| A4 | Single delta state | Dedicated query projection |
| A5 | Two states | Dedicated query projection without event hierarchy |
| A6 | Full ReMapKV | Event-driven hierarchical query transport |
| A7 | Equal-capacity explicit alias table | Learned resolver followed by identical sparse router |

Additionally, construct an exact residual simulator using the preceding factorization.

**It must tie the explicit implementation numerically.** Its purpose is to validate equivalence.

Match the practical competing implementations on:

- Total trainable parameters and recurrent-state bytes.
- Total training FLOPs and tokens.
- Number of sequential memory-read and attention stages.
- Aggregate remote pages read across all heads and layers.
- Coarse metadata traffic.
- Auxiliary supervision and optimization budget.

Do not force equal nominal layer counts while giving one method two serial computations inside each named layer.

That would artificially favor ReMapKV.

---

## Q2 — Did the six mathematical repairs actually close the original six bugs?

**Ruling: No. None is completely closed under its current strong claim. Some substantial subproblems have been fixed.**

| Original bug | Status | Remaining issue |
| --- | --- | --- |
| 1. Novelty/conflict and cold start | **Open — P0** | Readout norm does not identify confidence, salience bypass remains undefined |
| 2. Query/value spaces and remapping | Partial | Separate projections help, but address learning and RoPE consistency remain unresolved |
| 3. Chunk training/inference mismatch | **Open — P0** | Correct synchronized semantics, incorrect WY orientation and stale event detection |
| 4. Deep-shell starvation | **Open — P0** | Auxiliary shortcut, impossible null-gate threshold |
| 5. Phrase-level detection and signed keys | Partial | RMSNorm does not center, four-token convolution cannot guarantee proposition binding |
| 6. Missing coupling and discrete routing | Partial | Explicit coupling exists, routing gradients and actual utilization remain unproven |

### Q2.1 — The proposed conflict threshold is weaker than it appears

For orthogonal categorical replacement,

$$
\delta=\frac f2.
$$

The proposed threshold 0.35 therefore requires

$$
f>0.7
$$

to activate the revision gate above its midpoint through instantaneous conflict alone.

A partially decayed or interfered-with association can miss a genuine replacement.

For antipodal replacement, the corresponding threshold is $f>0.35$.

Additionally, successful overwrite requires sufficient update magnitude. For unit old and new target vectors,

$$
M'k=(1-\alpha)v_{\rm old}
+\alpha v_{\rm new}.
$$

For distinct equal-norm targets, the new target becomes more similar than the old one only when

$$
\boxed{\alpha>0.5}.
$$

A gate spike is insufficient evidence of revision.

Measure the post-update retrieval margin directly.

### Q2.2 — The consolidation mechanism has several specification holes

The current equations contain four problems.

1. The advertised access trace $R_c$ and utility $a_t$ never enter the consolidation gate.
2. The proposed first-encounter salience channel $g^{\rm sal}$ is absent from the combined write equation.
3. Simultaneous revision and consolidation do not have an unambiguous target.
4. Using $M_c^{(1)}k_t$ as the consolidation target permits later events in the same chunk to affect what an earlier candidate contributes.

The fourth issue remains causal for subsequent chunks, but can corrupt binding-level semantics.

A learned salience gate can also learn superficial shortcuts such as punctuation, capitalization, or phrases like “important update.”

### Recommended consolidation rule

Maintain candidate-level evidence.

$$
a_t^{\rm cons}
=
\mathbf 1[N_t\ge m]
\mathbf 1[\operatorname{agreement}_t\ge\tau_a]
\mathbf 1[f_t^{\rm core}<\tau_f]
u_t.
$$

Here $N_t$ counts distinct supporting occurrences or accesses within a defined binding identity.

Use mutually exclusive write priorities.

1. Confirmed revision.
2. Supported consolidation.
3. Explicit one-shot admission, if enabled.
4. No write.

Normalize the consolidated target and enforce the same write budget across ablations.

The single most important ablation is **removing $u_t$ entirely while keeping consolidation and revision**.

If performance collapses only because the salience classifier recognizes artificial update templates, the proposed epistemic mechanism has failed.

### Q2.3 — The architecture has not defined a stable address

This is an especially important design omission.

Consider:

- “Alice belongs to Red.”
- “Alice has transferred to Blue.”

For conflict detection to work, both statements must generate approximately the same address and different values.

The existing architecture projects a contextual embedding into both key and value spaces. Nothing guarantees that replacing “Red” with “Blue” preserves the key.

If

$$
k(\text{Alice, Red})
\perp
k(\text{Alice, Blue}),
$$

the detector interprets a revision as novelty.

This failure precedes every proposed Core gate.

**Introduce explicit binding factorization in the synthetic prototype.**

$$
k_{\rm addr}
=
\operatorname{Norm}
\left(
W_a[h_{\rm entity};h_{\rm relation}]
\right),
$$

$$
v_{\rm bind}
=
\operatorname{Norm}(W_vh_{\rm object}).
$$

For the eventual neural version, use intervention pairs that change the object while preserving the subject and relation.

Evaluate same-binding key similarity, different-binding separation and replacement accuracy independently.

### Q2.4 — Chunk synchronization retains a fundamental timing problem

Suppose a binding starts at $A$, then receives

$$
A\rightarrow B\rightarrow A
$$

inside one chunk.

All conflict scores are evaluated against the preceding chunk's state containing $A$.

The first update is detected as conflict. The restoration to $A$ looks consistent with the old state and may receive no write.

The resulting Core can incorrectly retain $B$.

This failure survives a perfectly corrected WY implementation.

Also, a premise flip early in a chunk cannot influence the current chunk's inner-state-driven router until the boundary. Local attention can read the update, but the parallel remote router does not automatically receive that local result.

### Required tests and patch

- Sweep every update offset modulo $C$.
- Test post-update query lags $1,2,4,8,16,32,128,512$.
- Include $A\rightarrow B\rightarrow A$ and $A\rightarrow B\rightarrow C$ within one chunk.
- Compare $C=1,4,16,32$.
- Recompute gates sequentially for repeated-address candidates, or coalesce them using an explicit last-valid-write rule.

A promising compromise is to retain chunk-parallel computation for ordinary tokens and serialize only shortlisted revision candidates.

Whether that is efficient must be measured.

### Q2.5 — Signed keys and the short convolution are incomplete repairs

Three corrections are necessary.

- SiLU permits negative outputs. The original assertion that it forces all vectors into the positive orthant is inaccurate.
- RMSNorm does not subtract the mean. It does not establish zero-centered representations.
- Dividing by $\|x\|+\epsilon$ produces norm at most one, with exact unit norm generally absent.

Use simple signed normalization,

$$
k=\frac{z}{\max(\|z\|_2,\epsilon)},
$$

and measure the empirical key Gram matrix, mean pairwise cosine, effective rank and collision rate.

A kernel-size-four convolution is a useful local inductive bias. It provides no guarantee that a 20-token proposition, nested negation or quoted statement will be bound correctly.

### Q2.6 — Top-down conditioning introduces another gradient trap

For

$$
z=\hat q+\gamma Pr,
\qquad u=\frac z{\|z\|},
$$

the normalization Jacobian is

$$
\frac{\partial u}{\partial z}
=
\frac{I-uu^\top}{\|z\|}.
$$

If the learned correction nearly cancels $\hat q$, gradients can become arbitrarily large.

Use a bounded correction, a normalization floor, and explicit telemetry on

$$
\min_t\|z_t\|,
\qquad
\left\|\frac{\partial u}{\partial z}\right\|_2.
$$

The presence of a Core-to-Periphery edge is structurally verified. Its actual functional contribution must be tested by intervention.

---

## Q3 — What is the strongest remaining novelty, and what did the original diagrams actually contribute?

### 2.3.1 Competitive landscape after independent literature verification

The plan correctly identified many important competitors. Several characterizations require substantial tightening.

| Prior work | Existing contribution | Defensible distinction remaining |
| --- | --- | --- |
| Titans | Surprise-driven neural memory, multiple memory-attention compositions | Selective address revisions evaluated against immutable sparse evidence |
| MIRAS | Unified associative-memory objectives, retention and optimization | A particular state-to-retrieval mechanism with measurable intervention effects |
| ATLAS | Improved high-capacity contextual memory optimization | Address adaptation separated from payload preservation |
| Nested Learning / CMS / HOPE | Multi-frequency memory systems and self-modification | Content-selective update admission with demonstrated null-context preservation |
| Gated DeltaNet | Gated delta updates and parallel training | Additional control over a separate external router |
| Kalman Delta Networks | Explicit uncertainty propagation | Semantic revision objectives, if genuinely established |
| Native Sparse DeltaNet | Sparse paged memory, zero-decay session state, residual-gated admission | Exact historical evidence retained independently from editable address state |
| FwPKM / Sparse Delta Memory | Sparse memory capacity and trainable associative storage | Query-directed access to historical token-level evidence |
| NSA | Compressed, selected and local attention paths | Explicit, independently editable address state |
| MoBA | Query-dependent block selection | Improved address formation under premise changes |
| Quest | Frozen extrema with query-aware page scoring | Learned state-conditioned query supplied to the selector |
| SIEVE | Query-induced clustering and estimation-error control | Online semantic state interventions without reindexing |
| Log-Linear Attention | Increasing multi-scale state capacity | Event-selective control under explicit binding revisions |
| MesaNet | In-context regression via conjugate-gradient solvers | Evidence routing and controlled address revision |

The Titans/MIRAS/ATLAS and Nested Learning descriptions are supported by the original papers. Titans' MAL variant explicitly performs memory processing before attention, contradicting the plan's output-fusion-only characterization. [arxiv.org](https://arxiv.org/html/2501.00663v1?utm_source=chatgpt.com)

GDN, KDN, NSD, FwPKM and Sparse Delta Memory already occupy much of the recurrent-memory design space. In particular, NSD separates residual-based admission from the correction applied to session memory. [arxiv.org](https://arxiv.org/abs/2412.06464?utm_source=chatgpt.com)

NSA and MoBA should also be distinguished. MoBA's block gate uses mean-pooled block keys, whereas NSA explicitly implements three attention branches. Quest already uses query-dependent selection over cached extrema. [arxiv.org](https://arxiv.org/html/2502.11089v2?utm_source=chatgpt.com)

**The characterization of SIEVE as using only an offline query distribution is incorrect.** Its default method estimates moments from prefill queries. Its appendices evaluate offline alternatives and query-distribution drift. [arxiv.org](https://arxiv.org/html/2612.40324v1?utm_source=chatgpt.com)

Log-Linear Attention and MesaNet are relevant capacity and optimization controls. MesaNet also explicitly studies finite conjugate-gradient iteration budgets, making an unconditional numerical-exactness characterization inappropriate. [arxiv.org](https://arxiv.org/abs/2506.04761?utm_source=chatgpt.com)

### Additional collisions missing from the plan

| Paper | Why it matters |
| --- | --- |
| [Integral DeltaNet, 2611.32063](https://arxiv.org/abs/2611.32063?utm_source=chatgpt.com) | Fast delta state plus a slower state integrating historical fast states |
| [SDG, 2611.26637](https://arxiv.org/abs/2611.26637?utm_source=chatgpt.com) | State-dependent gating at chunk boundaries |
| [MMLA, 2606.28876](https://arxiv.org/abs/2606.28876?utm_source=chatgpt.com) | Explicit editable request-local memory, overwrite and protection tests, sparse fallback |
| [Compute, Commit, Retrieve, 2612.23920](https://arxiv.org/abs/2612.23920?utm_source=chatgpt.com) | Recurrent computation can become committed into attention KV during prefill |

Integral DeltaNet and SDG particularly weaken claims around the independent novelty of coupled timescales and chunk-level state feedback. MMLA threatens the proposed synthetic task framing. [arxiv.org](https://arxiv.org/html/2611.32063v1?utm_source=chatgpt.com)

The last paper identifies an important confound. Query-time recurrent-state intervention alone can miss computations already written into historical KV during prefill. [arxiv.org](https://arxiv.org/abs/2612.23920?utm_source=chatgpt.com)

I would also retain GDN-2, Q-Delta and Dual DeltaNet in the related-work discussion. Their respective erase/write decoupling, query-aware recurrent evolution, and value-side address reorganization further narrow the space for broad update-rule novelty. [arxiv.org](https://arxiv.org/abs/2605.22791?utm_source=chatgpt.com)

### 2.3.2 Figure 1 contains the strongest actionable insight

The original concentric-circle drawing suggests that a small internal change can reorganize the use of a much larger external memory.

The important scientific quantity is **the functional leverage of an individual memory update**.

Your plan has not yet formalized this.

Consider a single write,

$$
\Delta M=\alpha(v-Mk)k^\top.
$$

For a fixed query and fixed transport coefficient,

$$
\Delta q
=
\gamma P_Q\Delta M\hat q.
$$

Therefore,

$$
\Delta q
=
\gamma\alpha
(k^\top\hat q)P_Q(v-Mk).
$$

Let $a_+$ and $a_-$ be frozen addresses representing the correct and stale evidence pages.

The exact change in their linear routing margin is

$$
\boxed{
\Delta m(q)
=
\frac{\gamma\alpha}{\sqrt{d_h}}
\underbrace{(k^\top\hat q)}_{\text{address selectivity}}
\underbrace{(a_+-a_-)^\top P_Q(v-Mk)}_{\text{correction alignment}}.
}
$$

This identity is substantially more useful than the original $R/r$ analogy.

It reveals three independent requirements.

1. The correct update must be admitted.
2. The changed address must be relevant to the query.
3. The innovation must point toward the correct evidence rather than the obsolete evidence.

It also gives a collateral-effect bound for an unrelated query $q'$.

$$
|\Delta m(q')|
\le
\frac{
\gamma\alpha
|k^\top\hat q'|
\|a_+-a_-\|
\|P_Q\|_2
\|v-Mk\|
}{\sqrt{d_h}}.
$$

**This should become the mathematical foundation of the paper.**

Measure how many genuinely affected queries switch correctly following one edit, and how many unaffected queries are damaged.

That captures the user's original geometric insight far more directly.

The identity is exact for the single-write, fixed-query, linear-score case. Extend it experimentally to the nonlinear hierarchy and hybrid router.

### 2.3.3 Figure 2 — Continuous gradient sphere

The figure supports a continuum-of-timescales hypothesis.

It does not establish hyperbolic geometry, a Riemannian metric, renormalization-group equivalence, or a particular PDE.

Those are different mathematical structures requiring additional assumptions.

The useful experiment is to measure memory behavior against two clocks.

- Elapsed token count.
- Number and magnitude of relevant update events.

For event-driven memory, define

$$
\tau_s(t)=\sum_{i\le t}g_i^{(s)}.
$$

Compare retention curves against $t$ and $\tau_s(t)$.

If performance remains invariant to inserting 32K irrelevant tokens but changes systematically with relevant events, the architecture has demonstrated a meaningful event-time memory property.

**Defer the continuous PDE, hyperbolic parameterization and additional shells.**

### 2.3.4 Figure 3 — MAML and gradient conflict

The original question about conflicting gradients is valid. MAML optimizes post-adaptation performance and permits substantially different task-specific adaptation directions. [arxiv.org](https://arxiv.org/pdf/1703.03400?utm_source=chatgpt.com)

Your current architecture has a more immediate multi-objective conflict.

$$
\mathcal L_{\rm LM},\quad
\mathcal L_{\rm route},\quad
\mathcal L_{\rm aux}^{(1)},\quad
\mathcal L_{\rm aux}^{(2)},\quad
\mathcal L_{\rm budget}.
$$

These objectives may disagree over shared keys, values and memory states.

Measure pairwise gradient alignment on the shared parameters.

$$
C_{ij}=
\frac{
\langle\nabla_\theta\mathcal L_i,
\nabla_\theta\mathcal L_j\rangle
}{
\|\nabla_\theta\mathcal L_i\|
\|\nabla_\theta\mathcal L_j\|+\epsilon
}.
$$

Track this by training stage.

Do not introduce a Pareto hypernetwork before demonstrating persistent, consequential gradient conflict.

### 2.3.5 The most valuable overlooked insight comes from Gemini Turn 2

The dialogue introduced **interchange interventions and causal abstraction**, but the revised plan largely dropped them.

Restore this component.

Interchange interventions have an established methodological foundation for testing whether neural representations play the roles assigned to corresponding abstract variables. [arxiv.org](https://arxiv.org/abs/2106.02997?utm_source=chatgpt.com)

For paired contexts differing only in an alias revision:

- Keep the evidence archive fixed.
- Swap only the Core state.
- Swap only the Periphery state.
- Swap only the projected address correction $P_Qr$.
- Independently swap prefill-derived KV and final recurrent states.
- Measure target-page changes, stale-page changes, answer changes and unchanged-query interference.

The decisive intervention is

$$
\operatorname{do}
\left(
\Delta q_{\rm host}
\leftarrow
\Delta q_{\rm donor}
\right).
$$

A genuinely functional address controller should redirect retrieval in the predicted direction while preserving unrelated retrieval.

This is the strongest enrichment available from the original discussion.

### Recommended novelty statement

> We investigate whether a selectively editable associative address state can improve retrieval over immutable token-level evidence after contextual revisions. We identify its contribution through counterfactual address interventions and evaluate its advantage against interleaved recurrent–sparse architectures under matched memory traffic and computational budgets.

This is defensible as a research question. Priority and performance remain empirical.

---

## Q4 — Should Option A and Option B share the same paper?

**Hard ruling: Remove Option B as an independent contribution from the main paper.**

Allow a small supplementary mechanism diagnostic if it becomes useful.

There are three reasons.

### Reason 1 — The claimed displacement score is largely algebraically predetermined

For a single unit-key delta write with zero decay,

$$
\Delta M=\alpha(v-Mk)k^\top.
$$

Therefore,

$$
\|\Delta M\|_F^2
=
\alpha^2
\left(
1+\|Mk\|^2
-2\|Mk\|\cos\theta
\right).
$$

When $\|Mk\|\le1$, ignoring the numerical cosine stabilizer,

$$
\boxed{
\|\Delta M\|_F^2
=
\alpha^2[(1-f)^2+4\delta].
}
$$

Your proposed coherence score directly reconstructs the magnitude and conflict quantities driving its own gate.

If the gate is designed to activate on contradictions, a large displacement on contradictions is partly built into the architecture.

An AUROC of 0.85 could therefore demonstrate little beyond successful implementation of the designed detector.

### Reason 2 — Displacement is not minimal embedding distance

The proposed score measures the result of a particular learned update process.

It has no minimization over admissible state modifications, no specified equivalence class of representations and no guarantee that semantically equivalent hypotheses produce similar displacement.

Several failures follow.

- A false claim ignored by the gate can receive zero displacement.
- A novel but correct high-salience fact can generate a large displacement.
- Two opposing updates can produce zero net displacement.
- Equivalent information expressed using different token lengths can generate different state changes.
- Changing shell parameterization or write magnitude can alter displacement without corresponding changes in predictions.

The $(R/r)^2$ weighting has no established justification.

### Reason 3 — MEIS v1's impossibility claim is being overstated

The archived [v1 manuscript](https://github.com/erzhu419/MEIS/blob/aeec2c07e75b72a138caf3a06a4d06874500e3dc/paper_unified/main.tex) explicitly limits its empirical impossibility argument to the two tested normalization-rule families and evaluated examples.

It explicitly leaves universal encoding-only impossibility unproved.

Consequently, v2 cannot claim to overcome a general impossibility theorem established by v1.

Moving the score into a neural representation also does not automatically establish representation invariance.

### What to retain from Option B

Use a functional diagnostic over a fixed set of probe queries $\mathcal Q$.

$$
D_{\rm functional}(h)
=
\mathbb E_{q\sim\mathcal Q}
D_{\rm KL}
\left[
p_{\mathcal M}(\cdot\mid q)
\|
p_{\mathcal M'}(\cdot\mid q)
\right].
$$

Separate affected and unaffected probes.

$$
D_{\rm target},\qquad D_{\rm collateral}.
$$

This measures consequences of revision in the output space.

For a subsequent MEIS paper, a genuinely minimal-revision formulation could optimize

$$
\min_{\Delta\mathcal M}
D_{\rm collateral}(\Delta\mathcal M)
+\lambda\|\Delta\mathcal M\|^2
$$

subject to

$$
\mathcal L_h(\mathcal M+\Delta\mathcal M)\le\epsilon.
$$

That is a substantially stronger continuation of MEIS v1.

It deserves separate research.

**Remove Option B's AUROC requirement from Gate 2.**

---

## Q5 — What is the most likely fatal failure, and what should Day 1 test?

### Single most likely scientific failure

**A simple interleaved GDN → sparse attention model, or a one-state address resolver, matches ReMapKV's accuracy at lower complexity.**

This is more dangerous than a difficult optimization bug.

Optimization failures can often be repaired. A simpler architecture accomplishing the proposed contribution removes its main justification.

### Redesigned Day-1 benchmark

I recommend a controlled **counterfactual alias-revision benchmark** with no natural-language confounds initially.

#### Dataset specification

| Parameter | Primary configuration |
| --- | --- |
| Context length | 4,096 tokens |
| Archive | 128 shuffled pages |
| Page size | 16 tokens |
| Active aliases | 8 |
| Primary remote read budget | Exactly one page |
| Secondary remote read budget | Two pages |
| Memory chunk | 16 tokens |
| Local window | 128 tokens |
| Payload | Independent random 32-bit value per archive record |
| Test set | At least 2,048 fresh paired episodes per seed |
| Initial seeds | 3 |
| Confirmation seeds | 5 |

Generate archive records such as

纯文本

`Record K17 contains payload 8F31C2A7.
Record K93 contains payload 62AB04E1.`

Establish an initial binding.

纯文本

`Alias MIRA refers to K17.`

Fork the context into two otherwise matched worlds.

| Control world | Revision world |
| --- | --- |
| Alias NOVA now refers to K93. | Alias MIRA now refers to K93. |
| Identical distractor suffix | Identical distractor suffix |
| Retrieve MIRA's payload. | Retrieve MIRA's payload. |
| Correct payload 8F31C2A7 | Correct payload 62AB04E1 |

Randomize all record names, aliases, positions and payloads independently across episodes.

Counterbalance update templates and query identities.

The new destination is uniformly sampled from the other 127 records.

### Phase I — Isolate the address mechanism

For the first experiment:

- Freeze the evidence archive separately from the update stream.
- Permit the recurrent module to see binding updates.
- Prevent payloads from entering recurrent state or compressed-value outputs.
- Give the router address-only summaries.
- Require the answer to be copied from the selected page.
- Permit precisely one remote retrieval before answering.

This establishes whether the mechanism changes the retrieval address.

It removes the possibility that the model answers correctly through an unobserved value shortcut.

For a selector conditionally blind to the new destination, the flipped-case success probability satisfies

$$
\boxed{
P(\text{hit})\le\frac{K}{127}.
}
$$

At $K=1$, this is approximately 0.79%.

This bound applies only to the deliberately isolated blind selector. It cannot be applied to a deep NSA model whose query already contains the revision.

### Phase II — Restore realistic competition

Restore:

- Full residual connections.
- Standard contextual keys and values.
- All permitted recurrent and attention output paths.
- Interleaved recurrent–sparse layers.
- Full coarse attention.
- Trainable binding extraction.

This second phase determines whether the proposed advantage survives realistic architectures.

Passing Phase I alone has limited publication value.

### Mandatory stress conditions

| Condition | Failure being tested |
| --- | --- |
| No revision | Unnecessary memory edits |
| Alias replacement | Basic remapping |
| Two-hop alias chain | Compositional retrieval |
| $A\rightarrow B\rightarrow A$ within one chunk | Stale gate evaluation |
| Same update at every chunk offset | Boundary artifacts |
| Correlated binding keys | Associative interference |
| Quoted, hypothetical or rejected revisions | Salience shortcuts |
| Distractor mentioning the correct destination | Lexical shortcuts |
| Multiple unrelated bindings | Collateral damage |
| One global rule affecting many queries | Actual geometric leverage |
| Fresh aliases and unseen syntax | Generalization |

The **one-to-many rule revision** is particularly important.

For example, establish many individually addressed objects whose canonical locations depend on one shared routing rule. Change that rule once and query previously unseen affected objects.

A successful change should redirect many dependent queries without rewriting all individual bindings.

That is much closer to the original concentric-circle insight than a single alias lookup.

---

## Replacement falsification gates

These thresholds are proposed preregistration decisions, not empirical results or universal standards.

### Gate 0 — Mathematical and implementation validity

| Test | Required result |
| --- | --- |
| FP64 corrected WY vs independent token loop | Maximum absolute error $<10^{-10}$ |
| FP32 recurrence vs reference on bounded tests | $<10^{-5}$, with separately reported long-sequence drift |
| Analytical backward vs finite differences | Relative error $<10^{-4}$ on smooth test cases |
| Train/inference chunk semantics | Identical logical outputs and state transitions |
| Explicit transport vs exact residual simulator | Numerical equivalence |
| Zero-write chunk | Bitwise unchanged state |
| Future-token perturbation | No change to earlier outputs |
| Envelope inequality in matching score space | Zero violations beyond numerical tolerance |
| Repeated-write chronological tests | 100% |

**Any failure blocks architecture training.**

### Gate 1 — Minimal mechanism viability

| Metric | Proposed threshold |
| --- | --- |
| Oracle-address retrieval | ≥99% |
| Blind one-page selector | ≤2% on randomized flipped trials |
| Correct target-page selection after revision | ≥95% |
| Both members of a counterfactual pair answered correctly | ≥90% |
| Unrelated-query degradation | ≤2 percentage points |
| Stale-page selection after revision | ≤5% |
| Address-correction interchange success | ≥90% |
| Performance variation across chunk offsets | ≤5 percentage points for an immediate-remapping claim |

Run delayed queries separately from same-chunk queries.

If the mechanism succeeds only after a boundary, revise the claim to chunk-delayed remapping.

### Gate 2 — Irreducible architectural advantage

Compare against the strongest practical serial baseline, including laNSA-style interleaving and simple address resolution.

Require at least one of the following.

**Quality route**

- At least five percentage points improvement in paired revision accuracy.
- Positive lower bound of a paired 95% confidence interval.
- No more than two percentage points degradation on unaffected queries.
- Matched aggregate remote traffic and comparable training compute.

**Efficiency route**

- Accuracy within one percentage point under a prespecified noninferiority test.
- At least 15% lower measured end-to-end decoding latency, or a substantial predeclared resource reduction with no latency regression.
- Identical hardware, batch size, context length and output-length protocol.

Confirm the result at 16K before Regime 2.

Use paired evaluation and uncertainty estimates that account for training seeds. Thousands of test episodes from one trained checkpoint do not substitute for independent training runs.

### Gate 3 — Does the concentric hierarchy itself contribute?

Require the full two-shell model to beat a resource-matched single-state query transport model by either:

- At least three percentage points on the preregistered revision/interference stress composite, or
- At least a 30% relative reduction in collateral retrieval errors at matched revision accuracy.

Otherwise remove the second shell.

This decision is important. A successful address transport mechanism does not automatically validate the concentric hierarchy.

### Decision tree

---

# 3. Medium issues and concrete patches

## M-01 — The architecture still has quadratic prefill work

Every query reads all page envelopes and compressed summaries.

For sequence length $L$, block size $B$, remote budget $K$, and head dimension $d_h$,

$$
T_{\rm decode}
=
\Theta\left(
\frac{Ld_h}{B}
+KBd_h
+Wd_h
+Sd_h^2
\right).
$$

Across prefill,

$$
T_{\rm prefill}
=
\Theta\left(
\frac{L^2d_h}{B}
+LKBd_h
+LWd_h
+LSd_h^2
\right),
$$

excluding additional triangular-solve and projection overhead.

Updating the recurrent controller has constant dependence on context length. Scoring the complete historical page index does not.

Furthermore, autoregressive attention already normally retains previously computed historical KV entries without rewriting them.

The real systems distinction must be measured through memory traffic, latency, and retrieval quality after updates.

## M-02 — Metadata costs must enter the KV budget

With two extrema vectors and a compressed key-value pair, each page stores four additional $d_h$-dimensional vectors.

At equal precision, relative to ordinary KV:

$$
\frac{4d_h}{2Bd_h}
=
\frac2B.
$$

| Block size | Additional metadata |
| --- | --- |
| 16 | 12.5% |
| 32 | 6.25% |
| 64 | 3.125% |

This excludes recurrent state, candidate traces, additional unrotated keys, routing workspaces and differences arising from grouped-query attention.

At $d_h=64$, two BF16 recurrent matrices also consume 16 KiB per head per layer.

Report bytes read per generated token, total resident bytes, offloaded bytes and actual latency separately.

## M-03 — The four-branch gate saves no computation

The current architecture computes

$$
o^{\rm inner},\quad
o^{\rm coarse},\quad
o^{\rm fine},\quad
o^{\rm local}
$$

before deciding how to weight them.

This is a fusion gate. It does not skip expensive retrieval.

If the original motivation includes avoiding unnecessary remote accesses, introduce an independently evaluated acquisition decision before the fine read.

For example,

$$
p_{\rm fetch}
=
\sigma\big(
w^\top[x_t,H_t,\text{margin}_t,f_t]
\big),
$$

with

$$
\mathcal L_{\rm cost}
=
\lambda_{\rm read}\,
\mathbb E[\operatorname{bytes}_{\rm fetched}].
$$

Defer this mechanism until fixed-budget retrieval works. Otherwise, the additional gate will obscure the primary finding.

## M-04 — The auxiliary objectives admit degenerate solutions

Your future association losses use future contextual keys to predict future values.

Suppose the network learns

$$
k_t=k_0,\quad v_t=v_0,\quad Mk_0=v_0.
$$

Both horizon-separated auxiliary objectives can become small despite the complete collapse of distinguishable bindings.

Stop-gradient on the target alone cannot prevent this.

Use independent binding queries and contrastive targets.

$$
\mathcal L_{\rm addr}
=
-\log
\frac{
\exp(\operatorname{sim}(M k_a,v_a)/T)
}{
\sum_j\exp(\operatorname{sim}(M k_a,v_j)/T)
}.
$$

Include hard negatives from the same entity under outdated bindings and from other entities with similar names.

Also report effective rank, cross-binding collision rates and performance after removing each memory branch.

## M-05 — A fixed update schedule does not imply unavoidable forgetting

The plan argues that CMS necessarily overwrites slow knowledge whenever a periodic boundary occurs.

CMS does use periodic update scheduling in the relevant formulation. However, update magnitude and direction still depend on the learning objective and gradients. [arxiv.org](https://arxiv.org/html/2512.24695v1?utm_source=chatgpt.com)

A scheduled update can be negligible.

Use matched comparisons:

- Periodic updates with learned gates.
- Event admission with matched total update magnitude.
- Random admission with matched write count.
- Oracle admission.

This separates timing from total plasticity and prevents an artificially weak CMS comparison.

## M-06 — Regime 2 needs different controls

The proposed pretrained adapter evaluation is reasonable after the earlier gates pass.

Required comparisons include:

1. Unmodified pretrained backbone.
2. Backbone with fixed-budget Quest or equivalent sparse attention.
3. Backbone with matched query-only LoRA.
4. Backbone with recurrent residual adaptation.
5. Backbone with single-state ReMapKV.
6. Backbone with full concentric ReMapKV, if Gate 3 justifies it.

NoLiMa tests retrieval under minimal lexical overlap. It does not independently establish belief revision. LongMemEval explicitly includes knowledge updates and temporal reasoning. LongMemEval-V2 evaluates a substantially different environment-oriented agent-memory setting. [arxiv.org](https://arxiv.org/abs/2502.05167?utm_source=chatgpt.com)

Keep their conclusions separate.

Also, replacing only a fraction of the attention layers limits realizable speedups. If the modified layers account for a fraction $p$ of total runtime, even an infinitely fast replacement has the upper bound

$$
\text{Speedup}\le\frac1{1-p}.
$$

At $p=0.25$, that ceiling is approximately $1.33\times$, before adding recurrent overhead.

---

# 4. What already holds up

Several components are genuinely worth preserving.

| Component | Ruling | Reason |
| --- | --- | --- |
| Immutable evidence archive | **Keep** | Separates high-capacity evidence preservation from editable state |
| Dedicated address projection | **Keep** | Allows targeted intervention and potentially reduces residual interference |
| Novelty/conflict decomposition | **Keep, reformulate** | More informative than a single unbounded prediction-residual magnitude |
| Event-time retention | **Keep** | Provides a concrete falsifiable invariance hypothesis |
| Chunk-synchronized semantics | **Keep** | Eliminates one major training/inference discrepancy |
| Differentiable coarse objective | **Keep with direct routing supervision** | Useful learning signal and diagnostic |
| Inter-shell coupling | **Experimental** | Expresses Figure 1's original intuition, requires incremental evidence |
| Quest envelopes | **Optional** | Valid conditional bound, uncertain ranking benefit |
| Two-regime evaluation | **Keep** | Sensible allocation of experimental resources |
| Explicit stop rules | **Keep** | Particularly valuable in a crowded architecture literature |
| Neural coherence scoring | **Separate** | Requires its own definitions, invariance controls and baselines |
| Hyperbolic geometry, PDE and Pareto extensions | **Defer** | No demonstrated need in the current mechanism |

---

# 5. Recommended architecture before writing PyTorch

I would reduce the initial prototype to the following.

### Minimum mathematical specification

Start with one editable state.

$$
k_t=\operatorname{Norm}(W_ah_t^{\rm addr}),
\qquad
v_t=\operatorname{Norm}(W_bh_t^{\rm target}).
$$

$$
\alpha_t=
\eta_t
\left[
\frac{
\sigma(h_\phi(x_t,f_t,\delta_t))-\tau
}{1-\tau}
\right]_0^1.
$$

$$
M_t=M_{t-1}
+\alpha_t(v_t-M_{t-1}k_t)k_t^\top.
$$

$$
r_t=M_{t-1}\hat q_t.
$$

$$
\tilde q_t=q_t+\gamma_tP_Qr_t.
$$

$$
s_{t,b}
=
\frac{\tilde q_t^\top a_b}{\sqrt{d_h}}.
$$

$$
\mathcal L
=
\mathcal L_{\rm task}
+\lambda_r\mathcal L_{\rm route}
+\lambda_e\mathcal L_{\rm event}.
$$

Start with a sequential correctness reference. Introduce the corrected WY realization only after the intended gate semantics are established.

Do not initially include:

- A second memory shell.
- The Quest envelope.
- Chunk-level surprise momentum.
- Direct recurrent answer readout.
- Four-branch sufficiency fusion.
- Option B.
- A continuous timescale spectrum.

Each must earn its place through an incremental experiment.

---

# 6. Final Senior Area Chair assessment

If the current plan were submitted as a completed manuscript with positive results only against the presently specified baselines, my likely recommendation would be **Reject**.

The strongest reviewer argument would be:

> The proposed architecture combines existing associative-memory updates, hierarchical sparse attention, and memory-conditioned query formation. The evaluation omits the most relevant interleaved hybrid baseline, while the theoretical analysis confuses nonexpansive transitions with state stability and valid page bounds with correct retrieval.

That argument would be difficult to rebut.

However, the original idea contains a stronger research direction than the current architecture communicates.

**The central question should be whether a small editable address state can selectively reorganize access to a large immutable evidence archive, while preserving unrelated retrieval, at a computational cost that existing hybrid architectures cannot match.**

The most valuable result would demonstrate all four properties together:

1. **Leverage** — a single update redirects many genuinely dependent queries.
2. **Selectivity** — unrelated evidence retrieval remains stable.
3. **Causal attribution** — targeted address interventions reproduce the predicted retrieval changes.
4. **Efficiency** — the effect survives comparison with interleaved GDN–NSA and simpler address resolvers under matched resource budgets.

That would turn the original concentric-circle intuition into a measurable architectural principle.

**Final authorization**

| Decision | Status |
| --- | --- |
| Mathematical reference implementation after corrections | **GO** |
| Minimal single-state falsification prototype | **GO** |
| Full two-shell Concentric-KV implementation | **HOLD** |
| Regime 1 large-scale training | **HOLD** |
| Regime 2 pretrained adaptation | **HOLD** |
| Option B as a main-paper contribution | **CUT** |
| Counterfactual address-intervention experiments | **MANDATORY** |

My preferred working title is **ReMapKV: Selective Address Revision over Immutable Long-Context Evidence**.

Preserve the original ambition. Make the architecture earn its complexity.

ChatGPT 可能会出错。请核查重要信息。
