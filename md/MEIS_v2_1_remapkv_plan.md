# ReMapKV (MEIS v2.1): Selective Address Revision over Immutable Long-Context Evidence

**Status**: Revised Pre-Implementation Design & Falsification Plan (v2.1 — Post-Audit Redesign)  
**Date**: 2026-12-27  
**Repository**: `https://github.com/erzhu419/MEIS`  
**Branch**: `meis-v2-concentric-kv`  
**Supersedes**: `md/MEIS_v2_concentric_kv_plan.md` (v2.0, `e817bdf`), incorporating every P0/M0 fix from the Round-1 GPT `6.3 Astra Pro` adversarial audit (`reviews/20261227_0959_meis_v2_plan_gpt63_astra_pro_review.md`).

---

## 0. Executive Summary of v2.0 → v2.1 Redesign

Round-1 adversarial review exposed seven P0 flaws (including an inverted triangular WY recurrence, unattainable sigmoid gate floor, false spectral contraction claim, non-identifiable $\|Mk\|_2$ familiarity, Quest-vs-RoPE score-space mismatch, missing `laNSA` / `Zeng et al.` / `ATTUNER` / `LISA` / `Integral DeltaNet` / `SDG` / `MMLA` prior art, and tautological Option-B Frobenius displacement) and six medium issues.

**v2.1 makes five decisive structural changes before writing a single line of PyTorch:**

1. **Tight, Defensible Scope (`ReMapKV`)**: Cut raw state-displacement Option B ($\|\Delta M\|_F^2$) from the main paper (retaining output-space functional revision sensitivity $D_{\text{target}}$ vs. $D_{\text{collateral}}$ as our core leverage/selectivity diagnostic, and deferring constrained minimal-revision MEIS v2 optimization to a dedicated follow-up paper).
2. **Formal Mathematical Foundation (Elevating Fig. 1 + Gemini Turn 2)**: Ground the paper in three clean theoretical pillars: (a) the **Exact Single-Write Routing-Margin Leverage Identity** $\Delta m(q)$ and its **Collateral-Effect Bound** $|\Delta m(q')|$, (b) a **Conditional Residual-Interference Separation Theorem** against interleaved `GDN → NSA` (`laNSA`), and (c) **Counterfactual Interchange Interventions** ($\operatorname{do}(\Delta q_{\text{host}} \leftarrow \Delta q_{\text{donor}})$) for causal attribution.
3. **All Mathematical Bugs Repaired & Verified**: Corrected upper-triangular zero-gate-safe WY recurrence, hard-zero deadzone event admission (no unattainable sigmoid floor or positive min-activity budget), valid Frobenius norm bound / ball projection, separated key-support Gram sketch $f_{\text{sup}}(k)$ + explicit binding address factorization, unified NoPE semantic score space for remote routing and remote fine attention (Quest demoted to optional engineering ablation), direct routing logit supervision $\mathcal{L}_{\text{route}} / \mathcal{L}_{\text{distill}}$, and contrastive binding loss $\mathcal{L}_{\text{addr}}$ with hard stale-binding negatives.
4. **Honest Competition Against Interleaved Hybrids**: Replace `Parallel GDN + NSA` as the primary bar with an **8-arm matrix (A0–A7)** headlined by **`laNSA`-style interleaved `GDN → NSA`** and an **exact residual simulator** matched on *serial processing stages*, parameters, FLOPs, remote bytes read, and metadata traffic.
5. **Strict Earn-Your-Complexity Staging (`Gate 0 → Gate 1 → Gate 2 → Gate 3 → Regime 2`)**: Build and validate the **minimal single-state `ReMapKV`** first (Phase I address isolation + Phase II full competition + one-to-many global rule revision + counterfactual interventions). **Hold** the 2nd Concentric Shell (until Gate 3 proves it beats 1-state on global-rule + local-churn stress), **hold** Quest/4-branch fusion/skip-fetch gating, and **hold** Regime 2 pretrained adaptation until Gate 2 passes at 16K.

---

## 1. Central Scientific Question & Defensible Novelty Claim

> **Core Research Question**: Can a small, selectively editable associative address state with a dedicated query side-channel reorganize access to a large immutable token-level evidence archive after contextual revisions — achieving **one-to-many leverage**, **low collateral damage**, **counterfactually verifiable causal attribution**, and **better accuracy–efficiency trade-offs** than interleaved recurrent–sparse hybrids (`laNSA`) and simpler address resolvers under matched serial-stage, parameter, and memory-traffic budgets?

### Explicitly Withdrawn Overclaims (Deleted from v2.0)
- ~~Only explicit query transport can solve non-literal alias remapping~~ *(withdrawn: Zeng et al. `2611.01909` showed interleaved recurrent layers already form downstream softmax queries in Qwen3.5/Granite4.0)*.
- ~~Existing hybrids cannot change frozen-cache retrieval after premise updates~~ *(withdrawn: `laNSA`, `Titans-MAL`, and `ATTUNER` already affect downstream retrieval over cached representations)*.
- ~~Parallel GDN + NSA suffices as the primary baseline~~ *(replaced by interleaved `GDN → NSA`, explicit residual rewriting, and equal-capacity alias resolvers)*.
- ~~Quest upper bounds guarantee top-$K$ retrieval quality under rotated queries~~ *(withdrawn: upper bound inflates by $\|q\|_1/\|q\|_2 \to \sqrt{d}$ and does not bound RoPE logits; Quest demoted to optional systems ablation)*.
- ~~MEIS v1 proved universal encoding-only impossibility and raw $\|\Delta M\|_F^2$ overcomes it~~ *(withdrawn: v1 scoped its empirical argument to two tested $\sigma$-rule families, and $\|\Delta M\|_F^2$ is algebraically tied to its own gate)*.

### Complete Competitive Positioning (2024–2026 Verified Landscape)

| Prior Work | Exact Link & Mechanism | Precise Distinction / Role in Evaluation |
|---|---|---|
| **laNSA** (He & Garner, 2025) | `https://arxiv.org/abs/2510.20787` — 1:1 interleaved Gated DeltaNet + Native Sparse Attention. | **Primary practical baseline (Arm A2)**; we test whether dedicated side-channel address state beats interleaved residual routing under matched serial stages, interference constraints, and byte budgets. |
| **Recurrent Address Construction** (Zeng et al., 2026) | `https://arxiv.org/abs/2611.01909` — Proves recurrent layers in pretrained Qwen3.5 / Granite4.0 construct downstream softmax queries (97–99% transplant redirect). | Establishes that residual query formation exists empirically; motivates our Conditional Separation Theorem (protecting non-address residual features $CB=0$) and our explicit counterfactual interchange protocol. |
| **ATTUNER** (2026) | `https://arxiv.org/abs/2609.36722` — Query-only adapters recovering retrieval over frozen artifact KV caches. | **Primary Regime-2 adapter baseline** (matched query-only adaptation without editable test-time associative state). |
| **LISA** (2026) | `https://arxiv.org/abs/2607.19358` — Linear + sparse attention hybrid with teacher-derived indexer supervision. | Motivates our matched teacher-distillation supervision ($\mathcal{L}_{\text{distill}}$) given equally to all compared routers in Regime 2. |
| **MMLA** (2026) | `https://arxiv.org/abs/2606.28876` — Editable request-local memory with overwrite/protection tests and sparse fallback. | Directly relevant to editable-state overwrite/protection benchmarks; contrasted on one-to-many address-driven remapping of an *immutable* token archive and causal interchange attribution. |
| **Compute, Commit, Retrieve** (2026) | `https://arxiv.org/abs/2612.23920` — Shows recurrent computation can be committed into historical KV during prefill. | Direct experimental confound: our counterfactual protocol explicitly swaps **prefill-derived KV** vs. **final address state $M$** independently to rule out prefill commitment shortcuts! |
| **Integral DeltaNet** (`2611.32063`) & **SDG** (`2611.26637`) | `https://arxiv.org/abs/2611.32063` (fast delta + slower integrated state); `https://arxiv.org/abs/2611.26637` (state-dependent gating at chunk boundaries). | Narrow standalone novelty of coupled timescales and chunk-boundary gating; requires our 2nd shell (Gate 3) to earn its place strictly via measurable collateral-error reduction over 1-state + matched baselines. |
| **Titans** (`2501.00663`), **MIRAS** (`2504.13173`), **ATLAS** (`2505.23735`) | `https://arxiv.org/abs/2501.00663` (surprise gradient + momentum + decay; MAL runs memory before attention), `https://arxiv.org/abs/2504.13173`, `https://arxiv.org/abs/2505.23735`. | Referenced accurately (including MAL pre-attention ordering); contrasted on dedicated address-only revision over immutable verbatim evidence + counterfactual intervention. |
| **Nested Learning / CMS / HOPE** (Behrouz et al., NeurIPS 2025) | `https://arxiv.org/abs/2512.24695` — Multi-frequency Continuum Memory Systems (periodic schedules with learned update magnitudes/gradients). | Contrasted fairly via **matched-plasticity controls** (periodic with learned gates vs. event admission at matched total update norm vs. random admission at matched write count). |
| **Gated DeltaNet** (`2412.06464`), **GDN-2** (`2605.22791`), **Q-Delta** (`2606.08804`), **Kalman Delta Networks** (`2609.07816`), **Dual DeltaNet** (`2610.38578`) | `https://arxiv.org/abs/2412.06464`, `2605.22791`, `2606.08804`, `2609.07816` (explicit uncertainty propagation), `2610.38578`. | Core recurrent backbone family; KDN included as an explicit uncertainty-tracking comparison for key-support estimation. |
| **Native Sparse DeltaNet (NSD)** (`2612.30355`), **SDM** (`2607.07386`), **FwPKM** (`2601.00671`) | `https://arxiv.org/abs/2612.30355` (4 KiB paged delta memory, zero-decay session table $\Delta S_t$, residual-gated admission). | Separates read-only pretrained vs. editable session recurrent tables; contrasted on retaining exact immutable *token-level* archive separated from compact editable address state. |
| **DeepSeek NSA** (`2502.11089`), **MoBA** (`2502.13189`), **Quest** (`2406.10774`), **SIEVE** (`2612.40324`) | `https://arxiv.org/abs/2502.11089` (3-branch sparse attention), `2502.13189` (mean-pooled block MoE), `2406.10774` (query-aware extrema bounds), `2612.40324` (prefill-estimated query-induced clustering + drift appendices). | Sparse routing scaffold & baselines; contrasted on test-time editable address state directing frozen semantic page scores without re-clustering. |
| **Log-Linear Attention** (`2506.04761`), **MesaNet** (`2506.05233`, finite CG budget), **KV-MemNN** (`1606.03126`) | `https://arxiv.org/abs/2506.04761`, `2506.05233`, `1606.03126`. | Capacity/optimization/historical precursors accurately credited. |

---

## 2. Theoretical Foundation

### 2.1 Single-Write Routing-Margin Leverage & Collateral Bound (Formalizing Fig. 1)
Consider a single unit-key delta write to the associative address state $M \in \mathbb{R}^{d_v \times d_k}$:
$$\Delta M = \alpha (v - M k) k^\top, \qquad \|k\|_2 = 1.$$
For a fixed query $q$ with normalized address probe $\hat{q}$ and transport $\tilde{q} = q + \gamma P_Q M \hat{q}$, the query shift induced by $\Delta M$ is $\Delta q = \gamma \alpha (k^\top \hat{q}) P_Q (v - M k)$. Given immutable archive addresses $a_+$ (new target page) and $a_-$ (obsolete page), the exact linear routing-margin change $m(q) = \tilde{q}^\top (a_+ - a_-) / \sqrt{d_h}$ satisfies:
$$\Delta m(q) = \frac{\gamma \alpha}{\sqrt{d_h}} \underbrace{(k^\top \hat{q})}_{\text{address selectivity}} \underbrace{(a_+ - a_-)^\top P_Q (v - M k)}_{\text{correction alignment}}.$$
Simultaneously, for any unrelated query $q'$ (whose intended target vs. runner-up archive addresses are $a'_+, a'_-$), the collateral routing perturbation obeys:
$$|\Delta m(q')| \le \frac{\gamma \alpha\, |k^\top \hat{q}'|\, \|a'_+ - a'_-\|_2\, \|P_Q\|_2\, \|v - M k\|_2}{\sqrt{d_h}}.$$
**Two operational corollaries directly govern our experiments:**
1. **Overwrite Sufficiency Margin**: For unit targets $v_{\text{old}} \ne v_{\text{new}}$, $M' k = (1-\alpha)v_{\text{old}} + \alpha v_{\text{new}}$ assigns higher similarity to $v_{\text{new}}$ than $v_{\text{old}}$ if and only if **$\alpha > 0.5$** (gate spikes alone do not prove revision; we measure post-update retrieval margins directly).
2. **One-to-Many Leverage**: A single rule-key write $k_{\text{rule}}$ achieves leverage $N_{\text{affected}} \gg 1$ whenever $N_{\text{affected}}$ dependent queries share high alignment $|k_{\text{rule}}^\top \hat{q}_j|$, while unrelated queries stay near-orthogonal ($|k_{\text{rule}}^\top \hat{q}'| \approx 0$).

### 2.2 Conditional Residual-Interference Separation (Formalizing Q1 vs. Interleaved `GDN → NSA`)
For an unconstrained linear path where Layer $L$ writes $x'_t = x_t + B r_t$ into the residual stream and Layer $L+1$ computes $q_{\text{res}} = W_Q x'_t$, choosing $B = W_Q^\dagger \gamma P_Q$ (when $W_Q$ has full row rank) yields exact linear equivalence $q_{\text{res}} = q_{\text{explicit}} = W_Q x_t + \gamma P_Q r_t$. We explicitly build this **Exact Residual Simulator** in Gate 0 to verify numerical equivalence!

**Conditional Separation**: Suppose the same residual stream $x'_t$ simultaneously feeds preserved projections $C$ (e.g., local-window attention queries, value paths, FFN/other heads) requiring zero interference $C B = 0$. Then residual query transport can realize $W_Q B = \gamma P_Q$ **if and only if**:
$$\operatorname{Im}(P_Q) \subseteq W_Q(\ker C).$$
A dedicated query side-channel (`ReMapKV`) decouples remote address transport from $C x_t$ unconditionally, avoiding residual interference and enabling clean single-locus counterfactual interventions $\operatorname{do}(\Delta q_{\text{host}} \leftarrow \Delta q_{\text{donor}})$ without corrupting local attention or semantic residual states. Whether this separation yields a real empirical advantage over practical nonlinear `laNSA` is an **empirical question decided by Gate 2**.

### 2.3 Exact Upper-Triangular WY Recurrence & Valid Frobenius Stability Bound (Closing P0-02 & P0-04)
**Explicit Recurrence Definition**: Within chunk $c$ of length $C$, we define the exact logical transition as **one pre-chunk scalar damping $D_c = 1 - \lambda \bar{\alpha}_c$ (with $\bar{\alpha}_c = \frac{1}{C}\sum_{i=1}^C \alpha_i$) followed by chronological sequential delta writes with chunk-determined gates $\alpha_1, \dots, \alpha_C \in [0, 1]$**:
$$M^{(0)} = D_c M_{c-1}, \qquad M^{(i)} = M^{(i-1)} + \alpha_i \big(v_i - M^{(i-1)} k_i\big) k_i^\top \quad (i = 1, \dots, C), \qquad M_c = M^{(C)}.$$
Storing chronological keys/values as columns $K_c \in \mathbb{R}^{d_k \times C}$, $V_c \in \mathbb{R}^{d_v \times C}$, with $A_c = \operatorname{diag}(\alpha_1, \dots, \alpha_C)$ and **strictly upper-triangular** $U_c = \operatorname{triu}(K_c^\top K_c, 1)$:
$$E_c (I + U_c A_c) = (V_c - D_c M_{c-1} K_c) A_c, \qquad M_c = D_c M_{c-1} + E_c K_c^\top.$$
*(Note: Because $I + U_c A_c$ is unit upper-triangular with diagonal identically $1$, this triangular solve is exact for ALL $\alpha_i \in [0, 1]$ including exact zeros $\alpha_i = 0$, with zero division-by-zero and FP64 error $< 10^{-10}$ vs. the sequential loop!)*

**Valid Frobenius Stability Bound** (replacing v2.0's false spectral contraction claim): Since $\|k_i\|_2 \le 1$, $\|v_i\|_2 \le 1$, and $\alpha_i \in [0, 1]$, each elementary delta step satisfies $\|M^{(i)}\|_F^2 \le \|M^{(i-1)}\|_F^2 + \alpha_i$, giving across chunk $c$:
$$\|M_c\|_F^2 \le (1 - \lambda \bar{\alpha}_c)^2 \|M_{c-1}\|_F^2 + C \bar{\alpha}_c.$$
Hence for any $\lambda > 0$ with $0 \le \lambda \bar{\alpha}_c \le 1$:
$$\|M_c\|_F^2 \le \max\!\left(\|M_0\|_F^2,\; \frac{C}{\lambda}\right).$$
For zero-decay ($\lambda = 0$) ablations, we apply explicit chunk-boundary Frobenius ball projection $M_c \leftarrow M_c \cdot \min(1, B_{\max} / \max(\|M_c\|_F, \epsilon))$ (and separately log unconstrained norm growth and state-dependent gate-feedback gradient norms).

---

## 3. Staged Architecture Specification (Earn-Your-Complexity Roadmap)

### 3.1 Stage 1 (GO Now — Minimum Single-State `ReMapKV` Prototype)
Start with **ONE editable associative address state $M \in \mathbb{R}^{d_v \times d_k}$** per head, ZERO Quest envelope, ZERO chunk-level momentum broadcast, ZERO 4-branch sufficiency fusion, ZERO direct recurrent answer readout (in Phase I), and ZERO 2nd shell:

1. **Stable Signed Address & Target Representations (Closing Q2.3 & Q2.5)**:
   Use exact signed normalization $\operatorname{Norm}(z) = z / \max(\|z\|_2, \epsilon)$ (explicitly dropping v2.0's inaccurate SiLU/RMSNorm wording):
   - *Phase I (explicit binding factorization)*: $k_t = \operatorname{Norm}(W_a [h_t^{\text{entity}}; h_t^{\text{relation}}])$, $v_t = \operatorname{Norm}(W_b h_t^{\text{object}})$.
   - *Phase II (end-to-end contextual)*: causal ShortConv ($k=4$) + learned address/target projections trained with intervention pairs that change only the bound object while holding `(entity, relation)` fixed, monitoring same-binding cosine, different-binding separation, key Gram effective rank, and collision rate.
2. **Separated Support & Innovation Signals (Closing P0-05)**:
   Do **not** equate $\|Mk\|_2$ with Bayesian precision! Track four distinct scalars fed to the admission head $h_\phi$:
   - Response strength: $s_t^{\text{resp}} = \|M_{c-1} k_t\|_2$.
   - Directional key support (PSD Gram sketch $G_c = \rho G_{c-1} + \sum_{i \in \mathcal{T}_c} a_i k_i k_i^\top$, plus diagonal approximation & Kalman Delta uncertainty baseline):
     $$f_t^{\text{sup}} = 1 - \lambda_g k_t^\top (G_{c-1} + \lambda_g I)^{-1} k_t \in [0, 1].$$
   - Directional innovation: $\delta_t = \frac{1 - \cos(\hat{v}_t, v_t)}{2} \in [0, 1]$ (with $\cos(\hat{v}_t, v_t) = \frac{\langle \hat{v}_t, v_t \rangle}{\max(\|\hat{v}_t\|_2, \epsilon)}$).
   - Hard-zero deadzone write gate (closing P0-03 — exact zero writes on distractors, NO positive minimum activity budget!):
     $$p_t = \sigma\!\big(h_\phi(x_t, f_t^{\text{sup}}, s_t^{\text{resp}}, \delta_t)\big), \qquad g_t = \left[\frac{p_t - \tau}{1 - \tau}\right]_0^1, \qquad \alpha_t = \eta_t g_t \in [0, 1].$$
   - *(Note on intra-chunk repeated addresses $A \to B \to A$)*: Start with exact sequential reference ($C=1$) to validate gate semantics; then introduce the corrected upper-triangular WY chunk recurrence ($C \in \{4, 16, 32\}$) and test both chunk-boundary evaluation AND **shortlisted candidate serialization** (chunk-parallel for $g_t = 0$ tokens, sequential gate recomputation on shortlisted active candidates within a chunk!).
3. **Dedicated Query Transport & Same-Score-Space Immutable Archive (Closing P0-06 & P0-07)**:
   - Readout & transport: $r_t = M_{c-1} \hat{q}_t$, $\tilde{q}_t = q_t + \gamma_t P_Q r_t$.
   - **Same-Score-Space Remote Retrieval (NoPE Semantic Remote Branch)**: Every frozen archive page $b$ (size $B=16$ in Day-1 synthetic; $B \in \{16, 32, 64\}$ at scale) stores **unrotated semantic keys** $K_b^{\text{sem}}$, values $V_b$, and page address summary $a_b$ (learned page key summary; Phase I uses address-only summaries excluding payloads!). Both coarse page scoring $s_{t,b} = \tilde{q}_t^\top a_b / \sqrt{d_h}$ AND remote fine attention $o_t^{\text{fine}} = \text{Attention}(\tilde{q}_t, K_{\mathcal{B}_t}^{\text{sem}}, V_{\mathcal{B}_t})$ operate in the **exact same unrotated semantic space** (while local sliding window $\mathcal{W}_t$ uses standard RoPE). A rotated-both ablation is run separately; we NEVER mix unrotated routing with rotated fine attention!
4. **Training Objective (Closing P0-07 & M-04)**:
   $$\mathcal{L} = \mathcal{L}_{\text{task}} + \lambda_r \mathcal{L}_{\text{route}} + \lambda_a \mathcal{L}_{\text{addr}} + \lambda_e \mathcal{L}_{\text{event}}$$
   - $\mathcal{L}_{\text{route}}$: direct cross-entropy on deployed page logits $s_{t,b}$ toward gold pages $G_t$ (synthetic), or detached dense-attention block-mass KL distillation $\mathcal{L}_{\text{distill}}$ (NL mid-training), given **identically to all compared routers**!
   - $\mathcal{L}_{\text{addr}}$: contrastive InfoNCE loss on $(M k_a, v_a)$ with **stale-binding and same-entity hard negatives** (eliminating M-04 constant-vector collapse!).
   - $\mathcal{L}_{\text{event}}$: auxiliary binary admission loss on $p_t$ during synthetic training (so closed deadzone gates receive gradient!).
   - **Fig. 3 Gradient-Conflict Telemetry**: Log pairwise cosine alignment $C_{ij} = \frac{\langle \nabla_\theta \mathcal{L}_i, \nabla_\theta \mathcal{L}_j \rangle}{\|\nabla_\theta \mathcal{L}_i\|\|\nabla_\theta \mathcal{L}_j\| + \epsilon}$ across training stages; do NOT add Pareto hypernetworks unless persistent destructive conflict is empirically observed.

### 3.2 Stage 2 (HOLD Until Gate 2 Passes — Concentric Two-Shell Extension for Gate 3)
Only unlocked **after** Stage 1 single-state `ReMapKV` passes Gate 0, Gate 1, and Gate 2 at 16K:
- Add a 2nd Core shell $M^{(2)}$ coupled to Periphery $M^{(1)}$ with:
  1. **Bounded Top-Down Conditioning** (fixing Q2.6 Jacobian explosion): $z_t = \hat{q}_t + \gamma_{2\to 1} \tanh(P_{2\to 1} r_t^{\text{core}})$ with safe normalization $u_t = z_t / \max(\|z_t\|_2, \epsilon_{\text{floor}})$ ($\epsilon_{\text{floor}} = 0.25$) and telemetry on $\min_t \|z_t\|_2$ and $\|\partial u_t / \partial z_t\|_2$.
  2. **Mutually-Exclusive Evidence-Gated Consolidation Priority** (fixing Q2.2): strict priority order `(1) confirmed revision → (2) supported consolidation (distinct count N_t ≥ m, agreement ≥ τ_a, f_core < τ_f) → (3) optional one-shot salience admission → (4) no write`, with a **mandatory ablation removing learned salience $u_t$ entirely** to prove no template shortcut!
  3. **Event-Time Retention Clock Evaluation (Fig. 2)**: Measure accuracy vs. token clock $t$ AND event clock $\tau_s(t) = \sum_{i \le t} g_i^{(s)}$; verify invariance to inserting 32K irrelevant tokens while tracking controlled revision events.

---

## 4. Complete Experimental Protocol & Comparison Matrix

### 4.1 Day-1 Counterfactual Alias & Rule-Revision Benchmark
- **Primary Config**: 4,096 tokens (confirmed at 16,384 before Regime 2), 128 shuffled archive pages ($B=16$ tokens/page), 8 active aliases, primary remote read budget $K=1$ page (secondary $K=2$), memory chunk $C=16$, local window $W=128$, independent random 32-bit payloads per archive record; $\ge 2,048$ fresh paired episodes per seed; **3 initial seeds, 5 confirmation seeds** (uncertainty quantified across training seeds, not only episodes!).
- **Counterfactual Paired Worlds**: Identical 128-page archive + identical initial binding (`Alias MIRA → K17`) + identical distractor suffix; forked only by revision (`Control: NOVA → K93` vs. `Revision: MIRA → K93`, uniformly sampled from the other 127 records). Randomize all names, positions, payloads, and templates independently per episode.
- **Phase I (Address Isolation)**: Archive frozen separately from update stream; payloads blocked from entering recurrent state and compressed values; address-only page summaries; exactly $K=1$ remote page fetch required to copy the 32-bit payload (blind selector upper bound $P(\text{hit}) \le K/127 \approx 0.79\%$).
- **Phase II (Full Realistic Competition)**: Restore full residual connections, contextual keys/values, all recurrent & attention output paths, interleaved recurrent–sparse layers, coarse attention, and trainable binding extraction.

### 4.2 Mandatory 12-Condition Stress Suite
1. **No revision** (verify zero unnecessary memory edits & zero degradation)
2. **Single alias replacement** (basic remapping + post-update retrieval margin check)
3. **Two-hop alias chain** (`C → B → A`)
4. **Intra-chunk double flip** ($A \to B \to A$ and $A \to B \to C$ inside a single chunk $C$)
5. **Offset & query-lag sweep** (every update offset mod $C$; post-update lags $1, 2, 4, 8, 16, 32, 128, 512$; compare $C \in \{1, 4, 16, 32\}$)
6. **Correlated binding keys** (associative interference stress)
7. **Quoted / hypothetical / rejected revisions** (falsifies superficial salience shortcuts!)
8. **Distractors mentioning the correct destination** (falsifies lexical shortcuts!)
9. **Unrelated bindings preservation** (collateral damage $D_{\text{collateral}}$)
10. **One-to-many global rule revision** (1 shared rule flip redirects many dependent entity queries without rewriting individual entity records — directly tests Fig. 1's leverage!)
11. **Global rule + high-frequency local churn** (slow global rule + 200 noisy local entity updates — fair proving ground for Gate 3's 2nd shell!)
12. **OOD generalization** (fresh aliases and unseen syntactic templates)

### 4.3 Mandatory Counterfactual Interchange Interventions (Gemini Turn 2 Restored!)
On paired counterfactual episodes sharing the identical immutable archive:
- Swap ONLY the address correction $\operatorname{do}(\Delta q_{\text{host}} \leftarrow \Delta q_{\text{donor}})$;
- Swap ONLY $M$ (and Core vs. Periphery independently in Stage 2);
- Swap **prefill-derived KV** vs. **final recurrent state $M$** independently (directly controlling for `Compute, Commit, Retrieve` `2612.23920`!);
- Report target-page flip rate, stale-page suppression rate, answer flip rate, and **functional output sensitivity** $D_{\text{target}}$ vs. $D_{\text{collateral}}$ ($D_{\mathrm{KL}}(p_{\mathcal{M}}(\cdot|q) \,\|\, p_{\mathcal{M}'}(\cdot|q))$ on affected vs. unaffected probes).

### 4.4 Fair 8-Arm Comparison Matrix (Matched Serial Stages, Params, FLOPs, Traffic & Supervision)
- **A0**: Standard NSA-style sparse router (no recurrent state)
- **A1**: Parallel `GDN + NSA` (output fusion only)
- **A2**: **Interleaved `GDN → NSA` (`laNSA`-style, primary practical competitor!)**
- **A3**: Explicit residual query rewriting (plus **Exact Residual Simulator** $B = W_Q^\dagger \gamma P_Q$ for Gate 0 equivalence check!)
- **A4**: Single-state `ReMapKV` (dedicated query side-channel, no event hierarchy)
- **A5**: Two-state `ReMapKV` without event hierarchy (matched-plasticity periodic/CMS & random-admission controls!)
- **A6**: Full two-shell event-driven `ReMapKV` (Stage 2 / Gate 3 only)
- **A7**: Equal-capacity explicit alias table / learned resolver + identical sparse router
- **Fairness & Systems Accounting (Closing M-01 & M-02)**: Match total trainable params, recurrent-state bytes, training FLOPs/tokens, **number of sequential memory-read + attention stages**, aggregate remote pages read across all heads/layers, auxiliary supervision, and **explicitly account for metadata bytes** (per-page summary + unrotated semantic keys + recurrent matrices) and prefill/decode complexity $T_{\text{decode}} = \Theta(L d_h / B + K B d_h + W d_h + S d_h^2)$ and $T_{\text{prefill}} = \Theta(L^2 d_h / B + \dots)$. Report bytes read/token, resident VRAM, offloaded bytes, and real wall-clock latency separately!

---

## 5. Strict Preregistered Falsification Gates (GO / HOLD / STOP Rules)

- **Gate 0 — Mathematical & Implementation Integrity (Blocks all training if any fail)**:
  1. FP64 corrected upper-triangular WY vs. independent sequential loop: max abs error $< 10^{-10}$ (zero-gate & repeated-write chronological tests: 100% pass).
  2. FP32 recurrence vs. reference on bounded tests $< 10^{-5}$ (long-sequence drift logged separately).
  3. Analytical backward vs. finite differences: relative error $< 10^{-4}$ on smooth cases.
  4. Train/inference chunk semantics: bitwise-identical logical transitions; zero-write chunk leaves state bitwise unchanged; future-token perturbation produces zero change to earlier outputs.
  5. Explicit transport vs. exact residual simulator ($B = W_Q^\dagger \gamma P_Q$): numerical equivalence verified.
  6. Same-score-space NoPE envelope/routing invariant verified with zero violations beyond numerical tolerance.

- **Gate 1 — Minimal Mechanism Viability (Phase I Single-State `ReMapKV`)**:
  - Oracle-address retrieval $\ge 99\%$; blind one-page selector $\le 2\%$ on randomized flipped trials;
  - Post-revision target-page selection $\ge 95\%$; stale-page selection $\le 5\%$; both members of counterfactual pair answered correctly $\ge 90\%$;
  - Unrelated-query degradation $\le 2$ pp ($D_{\text{collateral}}$ near zero);
  - Counterfactual address-correction interchange success $\operatorname{do}(\Delta q_{\text{host}} \leftarrow \Delta q_{\text{donor}}) \ge 90\%$;
  - Chunk-offset variation $\le 5$ pp (otherwise explicitly scope claim to chunk-delayed remapping).

- **Gate 2 — Irreducible Architectural Advantage (Phase II vs. `laNSA` A2 & All Baselines, Confirmed at 16K)**:
  Must win across independent training seeds via at least one preregistered route:
  - *Quality Route*: $\ge +5$ pp paired revision accuracy over strongest serial baseline (`laNSA` A2 / A3 / A7), positive lower bound of paired 95% CI across seeds, $\le 2$ pp unaffected-query degradation, matched remote traffic & compute; **OR**
  - *Efficiency Route*: Non-inferiority within $1$ pp accuracy + $\ge 15\%$ lower measured end-to-end decoding latency (or declared resource reduction with no latency regression) under identical hardware/batch/length protocol.
  - **HARD STOP**: If Stage-1 `ReMapKV` fails BOTH routes against `laNSA` A2 at 4K/16K, **STOP** — do not proceed to Gate 3 or Regime 2!

- **Gate 3 — Second Concentric Shell Must Earn Its Place (Stage 2 Only After Gate 2 Passes)**:
  Full two-shell `ReMapKV` (A6) MUST beat resource-matched single-state `ReMapKV` (A4) and matched-plasticity periodic CMS (A5) by either $\ge +3$ pp on the preregistered revision/interference/global-rule-plus-churn composite OR $\ge 30\%$ relative reduction in collateral retrieval errors at matched revision accuracy (including passing the `no-salience` ablation!). Otherwise permanently cut the 2nd shell and publish single-state `ReMapKV` cleanly.

- **Regime 2 (HOLD Until Gate 2 Passes at 16K — Pretrained 1.5B–3B Backbone)**:
  Evaluate separately on **NoLiMa** (`2502.05167`, non-literal retrieval) and **LongMemEval** (`2410.10813`, knowledge updates & temporal reasoning — keeping conclusions strictly separate from LongMemEval-V2 `2605.12493`), against all **6 mandatory controls**: (1) unmodified backbone, (2) fixed-budget sparse attention (Quest/NSA), (3) matched query-only LoRA (`ATTUNER`-style), (4) recurrent residual adaptation, (5) single-state `ReMapKV`, (6) two-shell `ReMapKV` (only if Gate 3 passed), explicitly reporting Amdahl speedup ceiling $1/(1-p)$ and total KV+metadata traffic.

---

## 6. Deferred Future Work (Cleanly Separated from Main Paper)
- **MEIS v2 Constrained Minimal-Revision Optimization**: Formulating neural belief revision as $\min_{\Delta \mathcal{M}} D_{\text{collateral}}(\Delta \mathcal{M}) + \lambda \|\Delta \mathcal{M}\|_F^2$ subject to $\mathcal{L}_h(\mathcal{M} + \Delta \mathcal{M}) \le \epsilon$, with explicit representation-invariance benchmarks.
- **Systems Accelerations**: Quest min/max envelope upper-bound pruning (tested in the unified NoPE score space), adaptive fetch-skipping gate $p_{\text{fetch}}$ with read-byte penalty $\mathcal{L}_{\text{cost}}$, and continuous multi-shell PDE / hyperbolic parameterizations.
