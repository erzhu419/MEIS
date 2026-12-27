MEIS_v2_1_remapkv_plan.md文档

Thank you for the razor-sharp Round-1 audit — your NumPy counterexample on the WY triangular orientation (`P0-02`), the missing `laNSA` / `Zeng et al.` / `ATTUNER` / `LISA` / `Integral DeltaNet` / `SDG` / `MMLA` / `Compute, Commit, Retrieve` prior art (`P0-01`), and the routing-margin leverage identity $\Delta m(q)$ completely reshaped the plan.

Please respond entirely in **English**.

### Delta Update (Same Branch `meis-v2-concentric-kv`)
- **Repository & New Pushed Commit**: `https://github.com/erzhu419/MEIS` · branch `meis-v2-concentric-kv` @ `c513c959605abc14ae6a4c0d4792505d5dcaad0b`
- **Attached Revised Plan**: `md/MEIS_v2_1_remapkv_plan.md` (superseding v2.0 `e817bdf`; your Round-1 audit is also archived at `reviews/20261227_0959_meis_v2_plan_gpt63_astra_pro_review.md`).

### Summary of Closures Applied in v2.1
1. **`P0-01` (Prior Art & Framing)**: Reframed cleanly as **ReMapKV: Selective Address Revision over Immutable Long-Context Evidence**; deleted all 4 invalidated overclaims; added all missing 2025–2026 citations with exact arXiv URLs; corrected SIEVE, Titans-MAL, MoBA/NSA, MesaNet, and CMS characterizations; upgraded primary comparison to the 8-arm matrix **A0–A7** led by **`laNSA`-style interleaved `GDN → NSA`** + **exact residual simulator**, matched on serial memory/attention stages, params, FLOPs, remote bytes, and metadata overhead.
2. **`P0-02` (WY Recurrence)**: Explicitly defined pre-chunk scalar damping $D_c = 1 - \lambda \bar{\alpha}_c$ + chronological sequential delta writes with chunk-determined gates, implemented via the **strictly upper-triangular, zero-gate-safe solve** $E_c(I + U_c A_c) = (V_c - D_c M_{c-1} K_c) A_c$, $M_c = D_c M_{c-1} + E_c K_c^\top$.
3. **`P0-03` (Gate Deadzone & Chunk Pooling)**: Replaced sigmoid floor with hard-zero deadzone $g_t = \operatorname{clip}((p_t - \tau)/(1 - \tau), 0, 1)$, removed positive min Core activity budget, removed distractor-polluting chunk-max broadcast, and added auxiliary event loss $\mathcal{L}_{\text{event}}$.
4. **`P0-04` (Stability)**: Withdrew false spectral contraction claim; replaced with exact valid Frobenius bound $\|M_c\|_F^2 \le \max(\|M_0\|_F^2, C/\lambda)$ (plus explicit chunk-boundary Frobenius ball projection for $\lambda = 0$).
5. **`P0-05` & `Q2.3` (Support & Address Stability)**: Withdrew prior-precision claim for $\|Mk\|_2$; separated response strength, PSD Gram key-support $f_t^{\text{sup}} = 1 - \lambda_g k_t^\top (G_{c-1} + \lambda_g I)^{-1} k_t$ (+ diagonal/KDN comparison), directional innovation $\delta_t$, and eligibility $p_t$; added explicit Phase-I binding factorization `k_addr(entity, relation)` / `v_bind(object)` and exact signed normalization $z/\max(\|z\|_2, \epsilon)$.
6. **`P0-06` & `P0-07` & `M-01..M-06` (Score Space, Routing Loss, Contrastive Loss, Systems Accounting)**: Unified remote routing & remote fine attention in the **same unrotated NoPE semantic score space** (Quest demoted to optional future ablation); added direct routing loss $\mathcal{L}_{\text{route}}$ / $\mathcal{L}_{\text{distill}}$ (shared identically across routers) and contrastive InfoNCE $\mathcal{L}_{\text{addr}}$ with stale-binding hard negatives; deferred 4-branch fusion and fetch-skipping; added explicit prefill/decode complexity and metadata byte accounting.
7. **`Q3` & `Q4` & `Q5` (Core Foundation & Option B Cut)**: Elevated $\Delta m(q)$ leverage identity + collateral bound + Conditional Residual Separation ($\operatorname{Im}(P_Q) \subseteq W_Q(\ker C)$) + Counterfactual Interchange Interventions ($\operatorname{do}(\Delta q_{\text{host}} \leftarrow \Delta q_{\text{donor}})$ + prefill-KV vs. recurrent-state swap) + One-to-Many Global Rule Revision + 12-condition stress suite; cut raw $\|\Delta M\|_F^2$ Option B from the main paper (retaining functional output sensitivity $D_{\text{target}}$ vs. $D_{\text{collateral}}$ and moving constrained minimal-revision MEIS v2 to separate future work); enforced strict **Stage 1 (single-state `ReMapKV` Gate 0 → 1 → 2) BEFORE Stage 2 (2-shell Gate 3) and Regime 2**.

### Focused Turn-2 Re-Verification Request (Pre-Implementation Sign-Off)
Please inspect the attached `md/MEIS_v2_1_remapkv_plan.md` and give a concise, surgical Round-2 ruling:
1. **Closure Audit**: Are all 7 P0 blockers and 6 medium issues cleanly closed, or did ANY new mathematical loophole, hidden confound, or notation inconsistency sneak into v2.1?
2. **Stage-1 PyTorch Implementation Contract Check** (specifically before we start coding Gate 0 / Phase I / Phase II):
   - Any numerical/computational hazard in $f_t^{\text{sup}} = 1 - \lambda_g k_t^\top (G_{c-1} + \lambda_g I)^{-1} k_t$ (e.g., should we maintain $P_c = (G_c + \lambda_g I)^{-1}$ via Woodbury / chunk-Woodbury or use diagonal/trace approximation in Stage 1)?
   - Exact fairness specification for matching **serial stages** between Arm A2 (`laNSA` interleaved `GDN → NSA`) and Arm A4 (single-state `ReMapKV`) in a small 2–4 layer synthetic Phase-II Transformer (give exact layer-count / block-count pairing so no reviewer can cry foul!).
   - Cleanest exact rule for handling **intra-chunk repeated addresses ($A \to B \to A$)** in Stage 1 without complicating Gate 0.
3. **Final Go/No-Go Sign-Off**: Explicit `GO` / `CONDITIONAL GO (with exact inline fixes)` / `NO-GO` verdict on launching Stage-1 PyTorch implementation (Gate 0 → Gate 1 → Gate 2).

# ReMapKV v2.1 — Round 2 Pre-Implementation Sign-Off

## Executive verdict

**CONDITIONAL GO — Stage 1 PyTorch implementation authorized with the inline corrections below.**

The redesign has successfully removed the fundamental architectural objections from Round 1. The revised proposal is sufficiently focused, mathematically grounded, and falsifiable to justify implementation.

I found **three remaining mathematical loopholes and several experimental contract ambiguities**. None requires another architectural redesign.

| Decision | Ruling |
| --- | --- |
| Gate 0 — Mathematical reference implementation | **GO** |
| Gate 1 — Phase I address isolation | **CONDITIONAL GO** |
| Gate 2 — Phase II competitive evaluation | **CONDITIONAL GO** |
| Gate 3 — Two-shell extension | **HOLD** |
| Regime 2 — Pretrained adaptation | **HOLD** |
| Further architecture expansion before Gate 2 | **NO-GO** |

I verified [commit c513c959](https://github.com/erzhu419/MEIS/commit/c513c959605abc14ae6a4c0d4792505d5dcaad0b), confirmed that the active branch points exactly to it, and established that the 203-line attachment matches the [committed v2.1 plan](https://github.com/erzhu419/MEIS/blob/c513c959605abc14ae6a4c0d4792505d5dcaad0b/md/MEIS_v2_1_remapkv_plan.md) byte-for-byte.

---

# 1. Closure audit

## 1.1 Original seven P0 findings

| Finding | Status | Round-2 assessment |
| --- | --- | --- |
| P0-01 — Prior art and residual baseline | **CLOSED** | Correct positioning and baseline family |
| P0-02 — WY orientation | **CLOSED** | Independently numerically reverified |
| P0-03 — Gate floor and pooling | **CLOSED** | Exact zero admission is now possible |
| P0-04 — Spectral stability | **CLOSED** | Frobenius bound is valid under stated conditions |
| P0-05 — Familiarity and support | **PARTIAL** | Subunit and zero-key loophole remains |
| P0-06 — Quest/RoPE mismatch | **CLOSED** | Unified NoPE remote scoring, Quest deferred |
| P0-07 — Routing gradient | **CLOSED** | Direct supervision reaches deployed routing logits |

## 1.2 Original six medium findings

| Finding | Status | Remaining qualification |
| --- | --- | --- |
| M-01 — Complexity | **PARTIAL** | Full Gram-support computation is missing from complexity |
| M-02 — Memory accounting | **PARTIAL** | Include $G$, factorization workspace and support state |
| M-03 — Fusion and computational skipping | **CLOSED** | Correctly deferred |
| M-04 — Auxiliary collapse | **PARTIAL** | InfoNCE discourages collapse without guaranteeing its elimination |
| M-05 — CMS fairness | **CLOSED** | Matched-plasticity controls specified |
| M-06 — Regime 2 controls | **CLOSED** | Appropriate future comparisons |

The remaining issues can be resolved directly in the implementation contract.

## 1.3 Independent WY re-verification

I reran a fresh NumPy comparison using $d_k=32$, $d_v=24$, $C\in\{1,4,16,32\}$, partially zero gates, completely zero gates, repeated keys and nonzero damping.

| Test | Trials | Maximum absolute error | Ruling |
| --- | --- | --- | --- |
| FP64 WY vs chronological reference | 1,000 | $5.55\times10^{-16}$ | PASS |
| FP32 WY vs chronological reference | 1,000 | $3.58\times10^{-7}$ | PASS |
| Frobenius one-chunk inequality | 2,000 | No positive violation | PASS |

The corrected recurrence is sound.

The numerical tolerances remain empirical acceptance criteria. The unit diagonal of the triangular system establishes algebraic invertibility, without guaranteeing arbitrary floating-point accuracy for every possible input.

---

# 2. Three remaining mathematical loopholes

## R2-01 — A zero key currently reports maximum familiarity

**Severity: P0 before Gate 1.**
**Location: §3.1, lines 97–107.**

Your normalization is

$$
k=\frac{z}{\max(\|z\|,\epsilon)}.
$$

Consequently, $\|k\|\le1$, including potentially $k=0$.

At cold start, $G=0$, the proposed estimator becomes

$$
f_{\rm sup}(k)=1-\|k\|^2.
$$

Therefore,

$$
\boxed{f_{\rm sup}(0)=1.}
$$

An invalid address receives maximal support.

### Exact replacement

Define

$$
\boxed{
f_{\rm sup}(k)
=
k^\top G(G+\lambda_gI)^{-1}k
}
$$

or equivalently,

$$
f_{\rm sup}(k)
=
\|k\|^2-
\lambda_g k^\top(G+\lambda_gI)^{-1}k.
$$

This preserves the original result for unit keys and guarantees

$$
0\le f_{\rm sup}(k)\le\|k\|^2\le1.
$$

Additionally, specify

$$
G_0=0,\qquad
G_c=\rho G_{c-1}
+\sum_i\alpha_i k_i k_i^\top,
\qquad
\lambda_g>0.
$$

Use $\rho=1$ initially so zero-write chunks leave both $M$ and $G$ unchanged.

For innovation, explicitly define

$$
\hat v_t=M_{\rm prev}k_t,
$$

$$
\delta_t=
\begin{cases}
0,&\min(\|\hat v_t\|,\|v_t\|)<\epsilon,\\[3pt]
\dfrac12\left(
1-\dfrac{\hat v_t^\top v_t}
{\|\hat v_t\|\|v_t\|}
\right),&\text{otherwise}.
\end{cases}
$$

Mask invalid keys and target values from admission.

Otherwise, the current cosine convention assigns conflict $0.5$ to an empty prediction.

---

## R2-02 — The one-to-many leverage corollary is too strong

**Severity: P0 for the theoretical claim.**
**Location: §2.1, line 67.**

The routing-margin identity is correct. The claimed corollary that high absolute rule-key alignment guarantees successful one-to-many remapping is false.

For multiple queries $j$ and archive pages $b$, one elementary write produces

$$
\Delta s_{j,b}
=
\underbrace{
\frac{\gamma_j\alpha}{\sqrt{d_h}}
k^\top\hat q_j
}_{c_j}
\underbrace{
a_b^\top P_Q(v-Mk)
}_{u_b}.
$$

Therefore,

$$
\boxed{\Delta S=cu^\top,\qquad
\operatorname{rank}(\Delta S)\le1.}
$$

This is an important new limitation.

Two queries with positive $c_j$ cannot simultaneously require opposite changes in the relative ranking of the same two pages.

For example:

- Query 1 must switch from page A to page B.
- Query 2 must switch from page B to page A.
- Both queries have positive alignment with the updated rule key.

A single linear-head write cannot accomplish both switches.

### Replace the corollary

Successful revision of query $j$ toward target $b_j^*$ requires

$$
\boxed{
s_{j,b_j^*}-s_{j,b}
+c_j(u_{b_j^*}-u_b)>0
\quad\forall b\ne b_j^*.
}
$$

High address alignment provides potential leverage. Signed correction alignment and existing routing margins determine whether that leverage succeeds.

Add two benchmark cases:

1. **Compatible global revision**, where many queries require compatible routing changes.
2. **Incompatible permutation revision**, where a single-head rank-one correction is structurally insufficient.

The second case is a negative control, not a mandatory accuracy target for the restricted single-head model.

This is a stronger theoretical contribution than the current unrestricted leverage claim. It characterizes both the power and limitations of a single address update.

Two smaller qualifications:

- Use $|\gamma|$ in the collateral bound unless $\gamma\ge0$ is enforced.
- State explicitly that the identity isolates an elementary write with fixed query, transport parameters and archive addresses, excluding simultaneous damping or norm projection.

---

## R2-03 — Sequential gate recomputation and pre-chunk damping can become circular

**Severity: P0 before implementing optimized chunk execution.**
**Location: §2.3 and §3.1, line 108.**

Your current recurrence starts from

$$
M^{(0)}=
\left(1-\lambda\frac1C\sum_i\alpha_i\right)M_{c-1}.
$$

But shortlisted sequential recomputation proposes

$$
\alpha_i=h_\phi(M^{(i-1)},x_i,\ldots).
$$

Combining these definitions creates a circular dependency.

The initialization requires the gates, while the gates require the initialized state.

There is also a separate stale-shortlist problem. If the second event in $A\rightarrow B\rightarrow A$ initially receives $g=0$, shortlisting only positive-gate candidates permanently excludes the restoration.

**The proposed shortlist is therefore not generally exact.**

The clean implementation resolution follows below.

---

# 3. Stage-1 PyTorch implementation contract

## 3.1 Gram-support estimator — use Cholesky first

**Recommendation: Full Gram matrix with Cholesky-based solves for the correctness reference. No explicit inverse. Defer Woodbury optimization.**

| Method | Recommendation | Reason |
| --- | --- | --- |
| Explicit matrix inverse | Reject | Unnecessary numerical and computational exposure |
| Full Gram + Cholesky solve | **Gate 0 reference** | Straightforward, independently verifiable |
| Diagonal support | Mandatory ablation | Cheap, loses cross-coordinate information |
| Scalar trace approximation | Diagnostic only | Cannot distinguish address directions |
| Sherman–Morrison / Woodbury | Later optimization | Requires additional numerical equivalence testing |

For chunk queries $K$, solve

$$
(G+\lambda_gI)Y=K,
$$

then compute

$$
f_i=\|k_i\|^2-\lambda_g k_i^\top Y_i.
$$

Use FP64 for reference tests and FP32 for support computation during mixed-precision training. Clamp tiny floating-point excursions to the valid interval.

### Why diagonal support cannot silently replace full support

I independently checked the following case.

$$
k_+=\frac{(1,1)}{\sqrt2},
\qquad
k_-=\frac{(1,-1)}{\sqrt2},
$$

with

$$
G=k_+k_+^\top,\qquad \lambda_g=1.
$$

| Query | Full Gram support | Diagonal support |
| --- | --- | --- |
| Previously written $k_+$ | 0.5 | 0.3333 |
| Orthogonal $k_-$ | 0 | 0.3333 |
| Zero key, corrected formula | 0 | 0 |

The diagonal approximation makes the known and orthogonal addresses indistinguishable.

### Woodbury qualification

If later maintaining

$$
P_c=(G_c+\lambda_gI)^{-1},
$$

then for $\rho=1$, with

$$
Z=K A^{1/2},
$$

the valid update is

$$
P_c=P_{c-1}
-P_{c-1}Z
(I+Z^\top P_{c-1}Z)^{-1}
Z^\top P_{c-1}.
$$

For $\rho<1$, the pre-update regularized matrix becomes

$$
\rho(G_{c-1}+\lambda_gI)
+(1-\rho)\lambda_gI.
$$

Simply scaling $P_{c-1}$ by $1/\rho$ is incorrect.

### Systems accounting amendment

Full Gram support adds

$$
O(d_k^2)
$$

persistent state per head, plus approximately

$$
O(d_k^3/C+d_k^2)
$$

amortized arithmetic per token when one factorization serves a frozen chunk.

For $C=1$, naive refactorization is cubic per token.

With equal dimensions, storing $M$ and $G$ doubles the number of persistent matrix elements. If $G$ uses higher precision, the byte increase is greater.

Thus A4 is a **single associative memory with auxiliary support state**. Both must enter resource matching.

Also monitor whether $G$ saturates under long sequences. With $\rho=1$, sufficiently comprehensive repeated writes can drive support toward one in nearly every direction.

---

## 3.2 Exact A2 versus A4 serial-stage fairness

The original laNSA architecture explicitly uses 1:1 interleaving of Gated DeltaNet and alternative attention mixers. [arxiv.org](https://arxiv.org/html/2510.20787v2?utm_source=chatgpt.com)

Use the following minimal pairing.

### Primary configuration — two mixer blocks

| Serial stage | A2 — laNSA-style | A3 — Residual control | A4 — ReMapKV |
| --- | --- | --- | --- |
| Block 1 mixer | GDN | Same editable $M$ as A4 | Editable $M$ |
| Communication | Recurrent residual | Explicit residual correction | Dedicated address correction |
| Block 1 FFN | FFN-1 | FFN-1 | FFN-1 |
| Block 2 mixer | Sparse remote + local attention | Identical sparse reader | Identical sparse reader |
| Block 2 FFN | FFN-2 | FFN-2 | FFN-2 |
| Serial recurrent stages | 1 | 1 | 1 |
| Serial sparse-reader stages | 1 | 1 | 1 |
| Remote fetch budget | 1 page | 1 page | 1 page |

In Phase II, use the same policy for recurrent answer readout in the controlled A3/A4 comparison.

A3 and A4 must share the same update rule, support estimator, admission network, auxiliary losses, memory dimensions, read timing and correction capacity.

Their intended difference is where the correction enters.

**A3 versus A4 isolates communication topology. A2 versus A4 tests the complete architectural package.**

Both comparisons are necessary.

### Four-block confirmation

For the primary one-page budget, prepend two identical local-only blocks to each arm.

$$
\begin{aligned}
A2 &: L\rightarrow L\rightarrow GDN\rightarrow NSA,\\
A4 &: L\rightarrow L\rightarrow M\rightarrow NSA_{\Delta q}.
\end{aligned}
$$

Alternatively, repeat the matched two-block pair twice under a declared two-page total budget.

Do not give A4 four composite memory-plus-attention blocks against four alternating A2 blocks.

### Additional matching requirements

- Use identical local windows, page sizes, head dimensions and embedding vocabularies.
- Share the one-page selection across heads in the primary $K=1$ benchmark.
- Charge every distinct remote fetch and all actual memory traffic, including retrieval opportunities during answer generation.
- Give all practical competitors equivalent access to synthetic supervision. A7 receives raw inputs in Phase II. Parsed binding IDs constitute an oracle.
- Report unmatched costs explicitly. A0 cannot literally match recurrent-state capacity while remaining a recurrent-free baseline.

For the Gate 0 residual simulator, use

$$
B=W_Q^\dagger P_Q,\qquad r'_t=\gamma_t r_t.
$$

Then

$$
W_Q(x_t+Br'_t)
=
W_Qx_t+\gamma_tP_Qr_t
$$

under the stated full-row-rank condition.

Test this isolated linear equivalence separately from the nonlinear Transformer comparison.

---

## 3.3 Cleanest repeated-address contract

**Use two explicitly distinct execution modes.**

### Mode S — Sequential semantic reference

For Gate 0 and initial Gate 1, use $C=1$.

At each token:

1. Read the preceding $M,G$.
2. Compute response strength, support and innovation.
3. Compute admission and write magnitude.
4. Produce the current query using the prescribed read-before-write convention.
5. Apply damping and chronological delta update.
6. Update support.
7. Apply projection at the declared cadence.

This automatically handles

$$
A\rightarrow B\rightarrow A
$$

because the restoration sees the actual intervening $B$.

Start with $\lambda=0,\rho=1$ for the cleanest behavioral reference. Test nonzero damping separately.

### Mode W — Fixed-gate chunk WY reference

For $C\in\{4,16,32\}$, supply predetermined chronological gates and apply the corrected WY solve.

Its correctness comparator is an independent sequential loop using **the same fixed gates and the same single pre-chunk damping operation**.

Do not require Mode W to reproduce dynamically recomputed Mode S gates.

| Comparison | Expected result |
| --- | --- |
| Fixed-gate WY vs fixed-gate sequential | Numerical equality |
| Train vs inference under identical semantics | Numerical equality |
| Chunk-frozen gates vs dynamic token gates | Measure behavioral difference |
| Double flip under Mode S | Correct restoration under valid overwrite gates |
| Double flip under chunk-frozen detection | Explicit stress test |

Only optimize candidate serialization after establishing the sequential reference.

A future exact shortlist must include every structurally possible write candidate independently of the stale gate value.

**Do not complicate Gate 0 with an adaptive shortlist.**

---

# 4. Remaining experimental contract corrections

These are small changes, but they prevent avoidable reviewer objections.

| Location | Required correction |
| --- | --- |
| §3.1 — InfoNCE | Exclude negatives semantically identical to the current target, including restored historical values after $A\rightarrow B\rightarrow A$. |
| §3.1 — Gate supervision | Specify $0\le\tau<1$, $0\le\eta_t\le1$. Apply event classification to admission logits. Exact zero on distractors is tested, never assumed. |
| §4.1 — Phase I | Treat deterministic payload copying as an evaluation mechanism. Train selection through the differentiable routing objective. |
| §4.3 — KV intervention | Swapping an identical frozen archive is vacuous. In Phase II swap post-fork contextual KV and recurrent state independently while fixing the archive and other causal paths. |
| §4.3 — Functional KL | Use soft page distributions or finite output distributions. Different deterministic payload point masses can produce infinite KL. |
| §4.4 — A5 | Explicitly reserve both A5 and A6 for Stage 2. Equal-write-rate controls can still be implemented on single-state A4. |
| Gate 0.4 | Require bitwise identity for true no-op state updates. Use numerical tolerances for mathematically equivalent execution kernels. |
| Gate 0.6 | Quest is deferred. Replace the envelope test with direct NoPE score-reference and selected-page consistency checks. |
| Gate 2 | Require the selected success route against the strongest eligible A2/A3/A7 competitor. The current hard-stop sentence mentions only A2. |
| 16K confirmation | Increase searchable archive size as well as filler length. Otherwise the experiment measures distractor persistence without increasing retrieval difficulty. |

For Gate 2, preselect the strongest comparator on validation data or require the declared margins against all eligible serial competitors. Use paired training seeds as the uncertainty unit, and require the lower confidence bound to exceed $-1$ percentage point for the noninferiority route.

Retain the existing quality and efficiency thresholds.

---

# 5. Final sign-off

## CONDITIONAL GO

I would freeze v2.1 as the architectural basis for Stage 1 with the following five implementation amendments.

1. **Correct support at zero and subunit keys.** Use the full Gram Cholesky reference.
2. **Replace unconditional one-to-many leverage with signed margin-crossing conditions and the rank-one limitation.**
3. **Separate dynamic sequential semantics from fixed-gate WY equivalence.**
4. **Implement the exact two-block A2/A3/A4 comparison**, maintaining aggregate page and supervision fairness.
5. **Resolve the Gate 2 strongest-baseline inconsistency** and distinguish immutable archive interventions from contextual KV interventions.

No further pre-implementation architecture review is necessary once these amendments are incorporated.

The principal scientific risk remains whether A4 can outperform both the practical interleaved architecture and the simpler residual controller. That question now deserves experimental resolution.

**Proceed with Stage 1. Keep the second shell, Quest optimization, pretrained adaptation and Option B on hold.**

ChatGPT 可能会出错。请核查重要信息。
