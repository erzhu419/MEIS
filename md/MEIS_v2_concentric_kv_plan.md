# MEIS v2 — Concentric Belief-Remapped Sparse KV (`Concentric-KV` / `ReMapKV`): Full Architecture & Research Plan

**Status**: Pre-Implementation Architecture & Research Plan (for Adversarial Design Review)  
**Date**: 2026-12-27  
**Repository**: `https://github.com/erzhu419/MEIS`  
**Branch**: `meis-v2-concentric-kv` (branched from MEIS v1 `master` at `aeec2c0`)  
**Companion Source Artifacts (also attached / archived in repo)**:
- Original 4-turn Gemini Web ideation dialogue (`kv-cache-gemini`): `md/kv_cache_gemini_dialogue.md`
- User's 3 foundational conceptual figures:
  - `md/assets/kv_cache_gemini/fig1_concentric_circles.png` (Concentric Circles: Inner Meta Policy vs. Outer Execution Policy with 4 radial coupling spokes)
  - `md/assets/kv_cache_gemini/fig2_gradient_sphere.png` (Continuous Gradient Sphere: Continuous radial timescale spectrum / PDE)
  - `md/assets/kv_cache_gemini/fig3_maml_meta_learning.png` (MAML meta-learning trajectory vs. task-specific adaptation gradients, Finn et al. 2017)
- Verified 2024–2026 Literature Overlap & 6-Bug Mathematical Audit: `md/kv_cache_literature_and_math_audit.md`
- MEIS v1 Original Philosophy & Final Diagnostic Report: `md/Claude_comment.md`, `md/MEIS_plan.md`, `md/SESSION_2026-04-25_to_2026-04-26.md`, `paper_unified/main.tex`

---

## 1. Original Conception & Evolution Arc (MEIS v1 → `kv-cache-gemini` → MEIS v2)

### 1.1 Epistemic Genesis (MEIS v1, April–May 2026)
MEIS began from a Quinean / Lakatosian epistemological insight (`md/Claude_comment.md`, `md/MEIS_plan.md`): intelligent agents evaluate new hypotheses by **minimal-revision embedding** into a persistent core–periphery belief network — peripheral beliefs absorb routine fluctuations cheaply, while the hard core stays protected unless forced to revise by severe contradiction.

In **MEIS v1** (`master@aeec2c0`, 9-page paper `paper_unified/main.tex`, 71 commits, 30 test modules), we instantiated this via an external **NL → LLM translator → PyMC probabilistic program** pipeline scoring $D(h, \mathcal{B}) = D_{\mathrm{KL}}(P(\theta^* \mid \mathcal{D}) \,\|\, P(\theta^* \mid \mathcal{D}, E_h)) + \lambda |\Delta_h|$. Across 26 rounds of adversarial review and 8 cached experiments, MEIS v1 established a sharp **negative diagnostic result**:
- Hand-coded encodings passed orphan-last on $3/3$ benchmarks, but swapping in three independent LLM translators (`gpt-5.5`, `gpt-5.4-mini`, `gemini-3.1-pro-preview`) collapsed orphan-last to $1/3$.
- Canonical-form normalization (`phase3_embedding/canonical_form.py`, 7/7 tests) localized the failure to LLM-emitted observation noise $\sigma$ rather than graph structure, and both tested $\sigma$-normalization rule families (PR-7 single-$c$ flooring and K context-dependent $z$-thresholding) failed held-out validation due to mismatch between LLM-declared tier labels and LLM-emitted encodings.
- Meanwhile, the BoxingGym anti-echo factorial ($n \approx 30$/cell) shifted scientist prose ($5/5$ regex tiers, $p_{\mathrm{adj}} \le 0.006$) but did not reliably improve novice predictive MAE (Dugong null; Peregrines Holm-adjusted $p = 0.064$).

**Takeaway from MEIS v1**: Attempting to realize Quine's core–periphery minimal-revision belief network through an *external discrete NL→PPL translation layer* introduces an insurmountable encoding-invariance bottleneck.

### 1.2 Architectural Pivot (`kv-cache-gemini`, Dec 2026 → MEIS v2)
Independently, the user developed a geometric and systems intuition (`md/kv_cache_gemini_dialogue.md` + Figures 1–3) starting from hub-and-spoke logistics ("don't scan every remote town point-to-point in KV cache") and connecting to hierarchical meta-learning:
1. **Concentric Circles (`fig1_concentric_circles.png`)**: An inner small circle (meta-policy / core beliefs) and outer large circle (execution policy / fine KV cache) linked by radial coupling spokes. Under fixed step size $\eta$, an update on the inner radius $r$ sweeps angular span $\Delta\phi = \eta / r$, giving an $R/r$ global leverage on the outer circle — which simultaneously makes **low-frequency / event-gated core stability** a mathematical necessity against noise amplification.
2. **Continuous Gradient Sphere (`fig2_gradient_sphere.png`)**: Generalizing discrete rings into a continuous radial spectrum of timescales $\tau_1 < \dots < \tau_S$ (analogous to hyperbolic Poincaré geometry / RG flow).
3. **Multi-Objective / MAML Gradient Geometry (`fig3_maml_meta_learning.png`)**: Clarifying when adaptation gradients can diverge from a shared meta-hub vs. when genuine objective conflicts require explicit conditioning (deferred to a clean follow-up once the core dynamics work).

Gemini Web Turn 4 proposed a first-draft `Surprise-Modulated Concentric Layer`. Our pre-implementation audit (`md/kv_cache_literature_and_math_audit.md`) uncovered **major literature overlaps** (especially Titans `2501.00663`, Nested Learning/CMS `2512.24695`, and Dec 2026's Native Sparse DeltaNet `2612.30355`) AND **6 concrete mathematical/engineering bugs** in Turn 4's draft formulas.

**MEIS v2 (`Concentric-KV` / `ReMapKV`)** fixes all 6 bugs cleanly and combines **Track A (Primary Systems/Architecture Thesis)** with **Track B (Unified MEIS v2 Epistemic Diagnostic Corollary)**:
- **Primary Thesis (Option A)**: *Zero-cache-invalidation belief-conditioned query transport over frozen sparse KV caches*, driven by a *two-signal event-driven concentric core–periphery memory* that stays frozen in clock time during routine context yet instantly re-indexes frozen outer KV retrieval after mid-context premise flips and non-literal alias updates.
- **Unified Epistemic Corollary (Option B)**: The same concentric shell displacement defines a **translation-free, differentiable Neural Minimal Embedding Distance** $D_{\text{neural}}(h, \mathcal{M}) = \sum_s w_s \|\Delta M^{(s)}(h)\|_F^2$, testing whether the learned Quinean core–periphery dynamics naturally separate consistent facts, peripheral novel details, and core contradictions *without* any external LLM→PyMC translator.

---

## 2. Precise Competitive Positioning (2024–2026 Literature — Zero Bare Name-Drops)

Every baseline/competitor below is contrasted by exact mechanism, verified arXiv link, and concrete limitation that MEIS v2 targets:

1. **Titans** (Behrouz et al., Jan 2025 · `https://arxiv.org/abs/2501.00663`): Deep MLP fast-weight memory updated by associative loss gradient surprise + momentum + scalar weight decay, combined with sliding-window attention (MAC/MAG/MAL). *Limitation*: Single memory timescale; weight decay acts on clock steps; fast memory and attention interact only via prepended context or output gating — **cannot remap frozen sparse outer KV routing after a premise flip**.
2. **MIRAS** (`https://arxiv.org/abs/2504.13173`) & **ATLAS** (`https://arxiv.org/abs/2505.23735`) (Behrouz et al., 2025): General taxonomy of attentional bias / retention / online optimization (MIRAS) and sliding-window Omega-rule high-capacity memorization (ATLAS). *Limitation*: Focus on improving dense fast-weight capacity in isolation rather than dynamically transporting queries over an exact frozen outer sparse KV store.
3. **Nested Learning / HOPE / Continuum Memory Systems (CMS)** (Behrouz et al., NeurIPS 2025 · `https://arxiv.org/abs/2512.24695`): Spectrum of memory modules updating at distinct temporal frequencies coupled with self-modifying fast weights. *Limitation*: CMS updates slower levels on **fixed periodic clock schedules** ($t \bmod C^{(\ell)} = 0$), so long boring spans still overwrite slow states on schedule while abrupt premise flips dilute across period $C^{(\ell)}$; no query-side outer KV remapping.
4. **Gated DeltaNet** (Yang et al., ICLR 2025 · `https://arxiv.org/abs/2412.06464`) & **2026 DeltaNet extensions** — **GDN-2** (`https://arxiv.org/abs/2605.22791`, channel-wise decoupled erase/write), **Q-Delta** (`https://arxiv.org/abs/2606.08804`, query-aware residual state evolution), **Kalman Delta Networks** (`https://arxiv.org/abs/2609.07816`, uncertainty-weighted Kalman state propagation), **Dual DeltaNet** (`https://arxiv.org/abs/2610.38578`, value-side address reorganization): Input-gated delta-rule linear attention with exact chunkwise WY parallelism. *Limitation*: Fixed finite recurrent capacity loses verbatim long-range needle fidelity; Kalman Delta inspires our familiarity/precision term, but none modulates an outer frozen sparse KV cache.
5. **Native Sparse DeltaNet (NSD)** (Dec 2026 · `https://arxiv.org/abs/2612.30355`), **Sparse Delta Memory** (`https://arxiv.org/abs/2607.07386`), and **FwPKM** (Sakana AI, Jan 2026 · `https://arxiv.org/abs/2601.00671`): Hardware-aligned 4 KiB paged sparse delta memory separating frozen pretrained table $M_0$ from a zero-decay copy-on-write session table $\Delta S_t$ gated by local prediction residuals (NSD), or TTT updates over sparse PKM slots (FwPKM). *Limitation*: Flat 2-tier table without concentric core–periphery consolidation/conditioning, and replaces KV attention rather than zero-invalidation query transport over frozen KV blocks.
6. **DeepSeek NSA** (`https://arxiv.org/abs/2502.11089`) & **MoBA** (`https://arxiv.org/abs/2502.13189`): Trainable hierarchical sparse attention (compressed coarse branch + top-$K$ fine blocks + local sliding window). *Limitation*: Historical block keys are **frozen and static**; when a late premise flip redefines an entity/rule without lexical overlap (NoLiMa / LongMemEval knowledge update), static $q_t^\top \bar{k}_b$ routes to obsolete blocks or misses the renamed target entirely.
7. **Quest** (`https://arxiv.org/abs/2406.10774`), **RetrievalAttention** (`https://arxiv.org/abs/2409.10516`), & **SIEVE** (`https://arxiv.org/abs/2612.40324`): Inference-time KV page routing via coordinate-wise min/max envelopes (Quest), ANN index (RetrievalAttention), or distribution-level query-induced clustering (SIEVE). *Limitation*: Even SIEVE's metric is fixed to the offline query distribution rather than updated online at test time by in-context belief state; we specifically leverage **Quest's axis-aligned min/max envelope** because its upper bound remains mathematically exact under arbitrary test-time query transport $\tilde{q}_t$!
8. **Log-Linear Attention** (Guo et al., Jun 2025 · `https://arxiv.org/abs/2506.04761`), **MesaNet** (von Oswald et al., Jun 2025 · `https://arxiv.org/abs/2506.05233`), & **H-Net** (`https://arxiv.org/abs/2507.07955`): Position-based Fenwick-tree multi-scale states (Log-Linear), exact per-step ridge-regression CG solver (MesaNet), and learned byte-level dynamic chunking (H-Net). *Limitation*: None addresses event-driven belief-revision core protection or dynamic outer KV query transport.

**Critical Must-Beat Iso-Compute Baseline**: `Parallel GDN + NSA` (identical parameter count, identical FLOPs, identical sparse top-$K$ budget, identical local window, where fast-weight Gated DeltaNet and NSA run in parallel and fuse **only at output** with NO inner-to-outer query transport and NO concentric event-driven core). Beating `Parallel GDN + NSA` directly isolates our exact architectural delta!

---

## 3. Revised Architecture: All 6 Turn-4 Bugs Rigorously Fixed

Below is the complete single-layer, per-head specification (head dimension $d_h$; total $H$ heads; chunk size $C \in \{16, 32\}$; outer block size $B = C$ or $2C$; local sliding window $W \ge 2C$, e.g., $W = 128$). We instantiate the clean **2-shell concentric core–periphery hierarchy** ($s=1$: Fast Periphery / Protective Belt $M^{(1)}$; $s=2$: Slow Core / Hard Core $M^{(2)}$) coupled with **Shell 0: Frozen Outer Block KV Cache**, noting the recursion generalizes directly to $S \ge 2$ shells for ablations.

### 3.1 Input Projections & Signed Unit Keys (Fixes Bug 5: Multi-Token Clauses + Positive-Orthant Collapse)
Given hidden states $X \in \mathbb{R}^{L \times d}$:
1. Apply a causal **1D Depthwise Short Convolution** (`kernel_size = 4`, identical to Gated DeltaNet / Titans) before projecting keys and values so multi-token phrases ("is no longer on Red; transferred to Blue") are locally fused:
   $$\hat{X} = \text{DepthwiseConv1D}_{\text{causal}}(X)$$
2. Project RoPE-free semantic vectors $q_t, k_t, v_t \in \mathbb{R}^{d_h}$ per head.
3. Construct **signed, zero-centered unit-norm belief keys & values** (NO `SiLU` before L2 norm, eliminating positive-orthant angular collapse!):
   $$\tilde{k}_t = \frac{\text{RMSNorm}(k_t)}{\|\text{RMSNorm}(k_t)\|_2 + \epsilon} \in \mathbb{S}^{d_h-1}, \qquad \bar{v}_t = \frac{\text{RMSNorm}(v_t)}{\|\text{RMSNorm}(v_t)\|_2 + \epsilon} \in \mathbb{S}^{d_h-1}$$
   *(Unnormalized $k_t^{\text{rope}} = \text{RoPE}(k_t, t)$ and $v_t$ are stored unchanged in the frozen outer KV cache.)*

### 3.2 Chunk-Synchronized State Semantics (Fixes Bug 3: Zero Train–Inference Mismatch)
Partition the sequence into chunks $c = 1, 2, \dots, \lceil L/C \rceil$, where chunk $c$ spans token indices $\mathcal{T}_c = \{(c-1)C + 1, \dots, cC\}$.
- **Strict Train–Inference Equivalence**: During chunk $c$, all queries $t \in \mathcal{T}_c$ read from the **completed prior-chunk inner state** $\mathcal{M}_{c-1} = (M_{c-1}^{(1)}, M_{c-1}^{(2)})$. Every intra-chunk causal dependency for $t \in \mathcal{T}_c$ is handled with **exact softmax attention** by the local sliding window $\mathcal{W}_t$ ($W \ge 2C$).
- Inner belief states $\mathcal{M}_{c-1} \to \mathcal{M}_c$ update **strictly at chunk boundaries** using the exact same chunk-aggregated equations in both training and inference. This eliminates chunk-64 train–inference overshooting while keeping GPU matmul utilization high!

### 3.3 Two-Signal Epistemic Event Detector (Fixes Bug 1: Breaks Cold-Start Deadlock & Separates Novelty vs. Contradiction)
At the end of chunk $c$, for each token $t \in \mathcal{T}_c$ and shell $s \in \{1, 2\}$, query shell $s$ with $\tilde{k}_t$:
$$\hat{v}_t^{(s)} = M_{c-1}^{(s)} \tilde{k}_t \in \mathbb{R}^{d_h}$$
Because both $\tilde{k}_t$ and $\bar{v}_t$ have unit L2 norm and spectral norm of $M_{c-1}^{(s)}$ is bounded (see §3.5), $\|\hat{v}_t^{(s)}\|_2$ measures **prior belief precision / familiarity** on key direction $\tilde{k}_t$:
1. **Prior Familiarity / Precision** (strictly in $[0, 1]$):
   $$f_t^{(s)} = \min\!\big(1,\; \|\hat{v}_t^{(s)}\|_2\big) \in [0, 1]$$
2. **Novelty** (unvisited key direction):
   $$n_t^{(s)} = 1 - f_t^{(s)} \in [0, 1]$$
3. **Directional Conflict / Contradiction** (confident existing belief actively opposed — captures BOTH orthogonal categorical re-binding $\cos \approx 0 \implies \delta \approx 0.5$ AND antipodal negation $\cos \approx -1 \implies \delta \approx 1.0$, while staying $\approx 0$ on BOTH confirmed facts AND cold-start distractors!):
   $$\delta_t^{(s)} = f_t^{(s)} \cdot \frac{1 - \cos(\hat{v}_t^{(s)}, \bar{v}_t)}{2} \in [0, 1], \qquad \cos(\hat{v}, \bar{v}) = \frac{\langle \hat{v}, \bar{v} \rangle}{\|\hat{v}\|_2 + \epsilon}$$
4. **Chunk-Level Momentum & Learned Salience** (fixes multi-token premise flips):
   Aggregate conflict across chunk $c$ via soft-max pooling (so one contradicting clause in a 32-token chunk is not diluted by 25 filler tokens!) and smooth with a fast causal momentum $m_c^{(s)}$:
   $$\bar{\delta}_c^{(s)} = \text{LogSumExpPool}_{t \in \mathcal{T}_c}\!\big(\delta_t^{(s)}\big), \qquad m_c^{(s)} = \mu_s m_{c-1}^{(s)} + (1 - \mu_s)\bar{\delta}_c^{(s)}$$
   Also compute a learned **salience gate** $u_t = \sigma(w_u^\top \hat{x}_t + b_u) \in (0, 1)$ identifying structural/rule-defining statements even on first encounter.

### 3.4 Concentric Bidirectional Coupling — Restoring Fig. 1's Four Orange Spokes (Fixes Bug 6a + Bug 1 Cold-Start Entry)
Unlike Turn 4's decoupled parallel matrices, Core $M^{(2)}$ and Periphery $M^{(1)}$ are coupled along **both radial directions**:

#### (a) Periphery $M^{(1)}$ Update (Fast Protective Belt — Absorbs Novelty & Local Updates)
Per-token periphery write gate opens on **novelty OR conflict**:
$$g_t^{(1)} = \sigma\!\Big(\beta_1 \big(w_{n1} n_t^{(1)} + w_{\delta 1} \delta_t^{(1)} - \theta_1\big)\Big) \in (0, 1), \qquad \alpha_t^{(1)} = \eta_1 g_t^{(1)}$$
Chunk-level **WY-parallelized Event-Gated Delta Rule** (zero clock-time decay when $g_t^{(1)} \approx 0$):
Let $K_c = [\tilde{k}_t]_{t \in \mathcal{T}_c} \in \mathbb{R}^{d_h \times C}$, $V_c = [\bar{v}_t]_{t \in \mathcal{T}_c} \in \mathbb{R}^{d_h \times C}$, and $A_c^{(1)} = \text{diag}(\alpha_t^{(1)})$. Using the exact damped block-Householder / normalized chunk Delta step:
$$M_c^{(1)} = M_{c-1}^{(1)} \Big(I - K_c \Gamma_c^{(1)} K_c^\top\Big)\Big(1 - \lambda_1 \bar{\alpha}_c^{(1)}\Big) + V_c \Gamma_c^{(1)} K_c^\top$$
where $\Gamma_c^{(1)} = \big((A_c^{(1)})^{-1} + \text{strict-lower}(K_c^\top K_c)\big)^{-1}$ (standard WY factor of exact sequential Householder Delta steps within chunk $c$, computed via a $C \times C$ triangular solve with $C \in \{16, 32\}$ — fast and numerically exact!) and $\bar{\alpha}_c^{(1)} = \frac{1}{C}\sum_{t \in \mathcal{T}_c} \alpha_t^{(1)}$.
*(Spectral Stability Guarantee: Because each elementary step has $\alpha_t^{(1)} \in [0, \eta_1]$ with $\eta_1 \le 1$ and $\|\tilde{k}_t\|_2 = 1$, every transition factor $(I - \alpha_t^{(1)} \tilde{k}_t \tilde{k}_t^\top)$ has eigenvalues in $[1-\eta_1, 1] \subseteq [0, 1]$ — strictly contractive with zero divergence!)*

#### (b) Core $M^{(2)}$ Update (Event-Frozen Hard Core — Dual-Channel Entry: Conflict Revision + Bottom-Up Consolidation)
Core $M^{(2)}$ updates **ONLY** through two principled epistemic channels (breaking the cold-start deadlock without letting boring distractors flood the core!):
1. **Channel 1 — Conflict Revision Gate (Fast Core Overwrite on Premise Flip)**:
   $$g_t^{\text{rev}} = \sigma\!\Big(\beta_2 \big(\max(\delta_t^{(2)}, m_c^{(2)}) - \theta_{\text{rev}}\big)\Big), \qquad \theta_{\text{rev}} \approx 0.35$$
   *(Unlocks immediately when an existing core belief is contradicted either orthogonally $\delta \approx 0.5$ or antipodally $\delta \approx 1.0$; stays $\approx 0$ on cold-start distractors where $f_t^{(2)} \approx 0 \implies \delta_t^{(2)} \approx 0$!)*
2. **Channel 2 — Bottom-Up Consolidation Gate (Periphery → Core Promotion, Fixing Cold-Start Deadlock!)**:
   Track a lightweight per-head **query-access trace** $R_c \in \mathbb{R}^{d_h \times d_h}$ (or per-token utility $a_t = \sigma(w_a^\top [\hat{x}_t;\, f_t^{(1)};\, u_t])$ measuring whether a binding held in Periphery $M^{(1)}$ is salient/repeatedly re-queried and uncontradicted):
   $$g_t^{\text{cons}} = u_t \cdot \sigma\!\Big(\beta_c \big(f_t^{(1)}(1 - \delta_t^{(1)}) - \theta_{\text{cons}}\big)\Big) \cdot \big(1 - f_t^{(2)}\big)$$
   *(Interpretation: a binding enters Periphery first; if it is structurally salient or persists uncontradicted in Periphery and is not yet in Core, it consolidates inward from $M^{(1)}$ into Core $M^{(2)}$! Boring one-off noise has low salience $u_t$ and low persistence, so it stays in Periphery and never pollutes Core.)*
   Additionally, for **first-encounter high-salience rules** (so a rule stated once at token 10 can enter Core immediately when marked salient by context), we allow $g_t^{\text{sal}} = u_t^{\text{core}} \cdot n_t^{(2)}$ gated by a strict sparsity budget ($\mathbb{E}[g^{(2)}] \in [0.02, 0.08]$, see §3.6), OR run a pure-consolidation ablation comparing `Salience + Conflict` vs. `Consolidation + Conflict`!
3. **Combined Event-Frozen Core Delta Rule**:
   $$\alpha_t^{(2)} = \eta_2 \cdot \min\!\big(1,\; g_t^{\text{rev}} + \zeta_{\text{cons}} g_t^{\text{cons}}\big)$$
   $$M_c^{(2)} = M_{c-1}^{(2)} \Big(I - K_c \Gamma_c^{(2)} K_c^\top\Big)\Big(1 - \lambda_2 \bar{\alpha}_c^{(2)}\Big) + V_c^{\text{core}} \Gamma_c^{(2)} K_c^\top$$
   where $V_c^{\text{core}}$ uses $\bar{v}_t$ on revision steps and consolidated periphery value $M_c^{(1)}\tilde{k}_t$ on consolidation steps, and $\lambda_2 \ll \lambda_1$ (even $\lambda_2 = 0$ on pure event-frozen ablation!). During boring spans, $\alpha_t^{(2)} \approx 0 \implies M_c^{(2)} \equiv M_{c-1}^{(2)}$ (**exact clock-time freeze!**).

#### (c) Top-Down Conditioning (Core → Periphery → Outer KV — Completing the Orange Spokes!)
Given query $q_t$ during chunk $c$ (reading completed state $\mathcal{M}_{c-1}$):
1. **Core-to-Periphery Top-Down Query Transport**:
   First query the Hard Core $M_{c-1}^{(2)}$ to obtain core-level re-interpretation (e.g., mapping a renamed faction/rule to its canonical latent frame), then use that core-conditioned query to read Periphery $M_{c-1}^{(1)}$:
   $$\hat{q}_t = \frac{\text{RMSNorm}(q_t)}{\|\text{RMSNorm}(q_t)\|_2 + \epsilon}, \qquad r_t^{\text{core}} = M_{c-1}^{(2)} \hat{q}_t$$
   $$\hat{q}_t^{(1)} = \text{L2Norm}\!\big(\hat{q}_t + \gamma_{2\to 1} P_{2\to 1} r_t^{\text{core}}\big), \qquad r_t^{\text{peri}} = M_{c-1}^{(1)} \hat{q}_t^{(1)}$$
   *(Look at what happens when Core $M^{(2)}$ flips at token 8,000: $\gamma_{2\to 1} P_{2\to 1} r_t^{\text{core}}$ immediately re-routes reads inside Periphery $M^{(1)}$ without touching $M^{(1)}$'s old entries!)*
2. **Decoupled Inner Value Readout vs. Outer Query Transport (Fixes Bug 2)**:
   - **Inner readout** (value branch): $o_t^{\text{inner}} = P_V^{\text{core}} r_t^{\text{core}} + P_V^{\text{peri}} r_t^{\text{peri}}$.
   - **Outer Query Transport** (dedicated key-space remapping projection $P_Q$, decoupled from value readout $P_V$!):
     $$\tilde{q}_t = q_t + \gamma_q \cdot \sigma(w_q^\top x_t) \odot \Big(P_Q^{\text{core}} r_t^{\text{core}} + P_Q^{\text{peri}} r_t^{\text{peri}}\Big)$$
     *(Optionally support 2-hop composition $\tilde{q}_t^{(2)}$ in ablations for multi-hop alias chains `C → B → A`, still $O(d_h^2)$!)*

### 3.5 Zero-Cache-Invalidation Outer Routing + Differentiable Gradient Path (Fixes Bug 2 + Bug 6b)
Every completed historical outer block $b$ (containing $B$ tokens) stores **once, frozen forever**:
- Full RoPE keys & values $(K_b^{\text{rope}}, V_b)$ (can be offloaded to host RAM / paged HBM).
- **RoPE-free Quest Min/Max Key Envelope** $(k_b^{\min}, k_b^{\max}) \in \mathbb{R}^{d_h} \times \mathbb{R}^{d_h}$, where $k_{b,j}^{\min} = \min_{i \in b} k_{i,j}$, $k_{b,j}^{\max} = \max_{i \in b} k_{i,j}$.
- **RoPE-free Compressed Block Summary** $(\bar{k}_b, \bar{v}_b)$ (via a lightweight learned block-compression MLP, following DeepSeek NSA `2502.11089`).

At query step $t$ (using transported query $\tilde{q}_t$):
1. **Exact Zero-Invalidation Envelope Score (Proposition 1)**:
   $$r_{t,b}^{\text{env}} = \frac{1}{\sqrt{d_h}} \sum_{j=1}^{d_h} \max\!\big(\tilde{q}_{t,j} k_{b,j}^{\min},\; \tilde{q}_{t,j} k_{b,j}^{\max}\big) \;\ge\; \max_{i \in b} \frac{\tilde{q}_t^\top k_i}{\sqrt{d_h}}$$
   *Proof (1 line)*: For every $i \in b$ and coordinate $j$, $k_{b,j}^{\min} \le k_{i,j} \le k_{b,j}^{\max}$; hence $\tilde{q}_{t,j} k_{i,j} \le \max(\tilde{q}_{t,j} k_{b,j}^{\min}, \tilde{q}_{t,j} k_{b,j}^{\max})$ regardless of the sign of $\tilde{q}_{t,j}$. Summing over $j$ yields the exact upper bound for **any** dynamically transported $\tilde{q}_t$ with **zero updates to any frozen block**. $\square$
2. **Differentiable Coarse Branch (Fixes Bug 6b: End-to-End Gradients Into $P_Q, M^{(1)}, M^{(2)}$!)**:
   Compute exact differentiable attention over all frozen block summaries using the **same transported query $\tilde{q}_t$**:
   $$p_{t}^{\text{coarse}} = \text{softmax}_b\!\left(\frac{\tilde{q}_t^\top \bar{k}_b}{\sqrt{d_h}}\right), \qquad o_t^{\text{coarse}} = \sum_{b < b(t)} p_{t,b}^{\text{coarse}}\, \bar{v}_b$$
3. **Fine Top-$K$ Block Selection & Sparse Attention**:
   Combine coarse logits and exact envelope upper bound $s_{t,b}^{\text{route}} = \frac{\tilde{q}_t^\top \bar{k}_b}{\sqrt{d_h}} + \omega_{\text{env}} r_{t,b}^{\text{env}}$ (ablating pure envelope vs. pure coarse vs. hybrid!) to pick Top-$K$ remote blocks $\mathcal{B}_t$ (disjoint from local window $\mathcal{W}_t$).
   Apply RoPE at position $t$ to $\tilde{q}_t$ and run FlashAttention over $\mathcal{B}_t$ (fine remote branch) and over $\mathcal{W}_t$ (local sliding window branch — note: we explicitly ablate **RoPE vs. NoPE** on the remote sparse branch $\mathcal{B}_t$!):
   $$o_t^{\text{fine}} = \text{Attention}\!\big(\text{RoPE}(\tilde{q}_t, t),\; K_{\mathcal{B}_t}^{\text{rope}},\; V_{\mathcal{B}_t}\big), \qquad o_t^{\text{local}} = \text{Attention}\!\big(\text{RoPE}(q_t, t),\; K_{\mathcal{W}_t}^{\text{rope}},\; V_{\mathcal{W}_t}\big)$$
4. **Sufficiency-Gated 4-Branch Fusion**:
   Let $H_t^{\text{coarse}} = -\sum_b p_{t,b}^{\text{coarse}} \log p_{t,b}^{\text{coarse}}$ be the coarse routing entropy. Compute branch gates $\rho_t = \text{softmax}(W_\rho [x_t;\, f_t^{(2)};\, \bar{\delta}_{c-1}^{(2)};\, H_t^{\text{coarse}}]) \in \Delta^3$:
   $$o_t = \rho_{t,1}\, o_t^{\text{inner}} + \rho_{t,2}\, o_t^{\text{coarse}} + \rho_{t,3}\, o_t^{\text{fine}} + \rho_{t,4}\, o_t^{\text{local}}$$

### 3.6 Anti-Starvation & Anti-Collapse Training Losses (Fixes Bug 4)
Total training loss $\mathcal{L} = \mathcal{L}_{\text{LM}} + \lambda_{\text{aux}} (\mathcal{L}_{\text{aux}}^{(1)} + \mathcal{L}_{\text{aux}}^{(2)}) + \lambda_{\text{rate}} \mathcal{L}_{\text{budget}}$:
1. **Stochastic Shell & Outer Dropout**: During training, independently mask Periphery $M^{(1)}$ ($p=0.20$) and Fine Remote KV ($p=0.25$) on random layers/steps so Core $M^{(2)}$ and Coarse Query Transport MUST carry real predictive load.
2. **Horizon-Separated Per-Shell Auxiliary Losses** (prevents fast-shell free-riding!):
   - Periphery predicts immediate next-chunk associations: $\mathcal{L}_{\text{aux}}^{(1)} = \sum_c \frac{1}{C} \sum_{t \in \mathcal{T}_{c+1}} \|M_c^{(1)}\tilde{k}_t - \text{sg}(\bar{v}_t)\|_2^2$.
   - Core predicts **delayed multi-chunk associations** ($H \in \{4, 8, 16\}$ chunks ahead, weighted by familiarity/salience): $\mathcal{L}_{\text{aux}}^{(2)} = \sum_c \frac{1}{C} \sum_{t \in \mathcal{T}_{c+H}} \|M_c^{(2)}\tilde{k}_t - \text{sg}(\bar{v}_t)\|_2^2$.
3. **Gate Budget & Temperature Annealing**: Anneal $\beta_2$ linearly from $1.0 \to 8.0$ over the first 20% of steps, with a soft hinge penalty keeping mean Core write rate $\bar{g}^{(2)} \in [0.02, 0.10]$ (preventing both $0\%$ death and $100\%$ flooding).

---

## 4. Unified MEIS v2 Epistemic Corollary (Option B Integration)

Given a trained `Concentric-KV` model with current state $\mathcal{M}_c = (M_c^{(1)}, M_c^{(2)})$ after reading context $\mathcal{D}$, feed a candidate claim/hypothesis chunk $h$ (without committing it permanently) and measure its **shell-weighted Frobenius state displacement**:
$$D_{\text{neural}}(h, \mathcal{M}_c) \;=\; w_1 \|\Delta M^{(1)}(h)\|_F^2 \;+\; w_2 \|\Delta M^{(2)}(h)\|_F^2, \qquad w_2 \gg w_1 \text{ (e.g., } w_2 / w_1 = (R/r)^2 \text{ or calibrated on dev)}$$
**Why this cleanly unifies MEIS v1 and MEIS v2 without hand-coded $\sigma$**:
- **Consistent / In-Vocabulary Claim**: $f_t \approx 1, \cos \approx 1 \implies g^{(1)} \approx 0, g^{(2)} \approx 0 \implies D_{\text{neural}} \approx 0$.
- **Peripheral / Novel Detail (or Irrelevant Distractor)**: $f_t \approx 0 \implies$ absorbed lightly in $M^{(1)}$, Core frozen ($g^{(2)} \approx 0$) $\implies$ small $w_1 \|\Delta M^{(1)}\|_F^2$.
- **Core Premise Contradiction**: $f_t^{(2)} \approx 1, \delta_t^{(2)} \gg \theta_{\text{rev}} \implies$ unlocks Core $M^{(2)}$ $\implies$ large $w_2 \|\Delta M^{(2)}\|_F^2$.

**Crucial Design Discipline Question for GPT Web Review**:
Should Option B ($D_{\text{neural}}$ coherence evaluation) be kept inside the SAME paper as a tight **Section 5 Diagnostic Corollary** (proving that the learned Quinean core–periphery mechanism doubles as a translation-free coherence probe solving MEIS v1's impossibility), OR would including Option B dilute focus for a top ML conference (NeurIPS/ICML) systems/architecture reviewer? We explicitly ask GPT Web (`6.3 Astra Pro`) to give a hard ruling on this!

---

## 5. Dual-Regime Experimental Plan & Hard Falsification Gates

### Regime 1: Controlled From-Scratch Lab (20M–125M Params, Single/Multi-GPU)
**Purpose**: Cleanest possible causal isolation of every mechanism with zero pretrained-backbone confounds.

1. **Benchmark Suite (Exact Verbatim Benchmarks + Custom Diagnostic Suite)**:
   - **Suite 1A — Premise-Flip & Alias-Remapping State Tracking (4K → 32K tokens, Synthetic Controlled)**:
     - Early context (tokens 1–512) establishes $N$ entity–attribute–rule bindings stored in frozen outer blocks; middle context (tokens 512–14K) injects realistic distractor text plus **sparse mid-context premise flips & entity/faction renamings** (1-hop and 2-hop alias chains `NewName -> OldName -> EarlyFact`, explicitly zero lexical overlap between final query and early fact block!); final query tests post-flip retrieval & reasoning.
     - *Why this is the killer diagnostic*: Pure linear RNNs / GDN hit state-capacity limits when $N$ is large (e.g., 64–256 detailed bindings); pure sparse KV (NSA / MoBA / Quest) fails because early blocks contain `OldName`, not `NewName`; **`Parallel GDN + NSA` (output fusion only) fails when the answer requires verbatim fine detail from the early block indexed only via the new alias!** Only **Belief-Conditioned Query Transport** solves high-$N$ + zero-lexical-overlap alias flips in $O(1)$ cache invalidation!
   - **Suite 1B — BABILong** (`https://arxiv.org/abs/2406.10149`, tasks QA1–QA5: single/multi-supporting facts, 2-hop/3-hop chains, argument relations embedded in PG-19 distractors from 4K to 32K).
   - **Suite 1C — RULER Variable Tracking & Multi-Key NIAH** (`https://arxiv.org/abs/2404.06654`, official NVIDIA/RULER synthetic tasks at 4K–32K).
   - **Suite 1D — Option B Diagnostic Probe**: Zero-shot evaluation of $D_{\text{neural}}(h, \mathcal{M})$ separating `{Consistent, Peripheral-Novel, Irrelevant-Orphan, Core-Contradiction}` claims appended to Suite 1A contexts (AUROC & Kendall's $\tau$ — zero supervised coherence training!).

2. **Iso-Parameter / Iso-FLOP Baselines (All Trained Identically)**:
   - `Full Softmax Transformer` (oracle upper bound at 4K–8K; OOM/quadratic reference)
   - `Sliding-Window Transformer` (lower bound)
   - `Gated DeltaNet` (`arXiv:2412.06464`)
   - `Titans-MAG` (`arXiv:2501.00663`, single-depth surprise + momentum + clock decay)
   - `CMS-2 (Fixed-Clock Nested Memory)` (`arXiv:2512.24695` style, periodic slow update vs. our event-driven freeze!)
   - `DeepSeek NSA` (`arXiv:2502.11089`, static outer block routing)
   - **`Parallel GDN + NSA (No Query Transport)`** — **THE LOAD-BEARING ABLATION** (identical parameter count, identical sparse Top-$K$ budget, identical local window, but outer query is raw $q_t$ instead of transported $\tilde{q}_t$!)

3. **Targeted Component Ablations**:
   - Remove Query Transport ($\gamma_q = 0$)
   - Replace Two-Signal $(\text{Familiarity } f_t, \text{Conflict } \delta_t)$ with Turn-4 Naive Surprise $s_t$ (demonstrate cold-start deadlock!)
   - Replace Event-Frozen Core with Fixed-Clock Decay (CMS-style)
   - Remove Quest Envelope (mean-pool $\bar{k}_b$ only)
   - Remove Differentiable Coarse Branch $o_t^{\text{coarse}}$
   - Remove Bottom-Up Consolidation / Top-Down Spokes (decoupled parallel shells)
   - RoPE vs. NoPE on the remote sparse branch $\mathcal{B}_t$

### Regime 2: Real-Language Validation via Lightweight Mid-Training / Adapter Plug-In (1.5B–3B Backbone)
**Purpose**: Avoid the "toy synthetic only" rejection without burning 1000+ GPU-hours pretraining an LLM from scratch.
- Take an open pretrained 1.5B–3B model (e.g., `Qwen2.5-1.5B/3B` or `Llama-3.2-3B`), freeze base FFN/embeddings (or use LoRA), and graft the lightweight **Concentric Query-Transport + Quest-Envelope Sparse Router** onto selected long-context attention layers (e.g., 1/4 or 1/2 of layers) via short mid-training on long-context + knowledge-update trajectories.
- Evaluate on real natural-language benchmarks:
  - **NoLiMa** (`https://arxiv.org/abs/2502.05167`) — literal-match-free long-context retrieval (4K–32K).
  - **LongMemEval** (`https://arxiv.org/abs/2410.10813`, specifically the **Knowledge Updates** and **Multi-Session Reasoning** subsets, plus **LongMemEval-V2** `https://arxiv.org/abs/2605.12493` if publicly released).
  - **Option B Real-Language Probe**: Test whether $D_{\text{neural}}(h, \mathcal{M})$ flags `Knowledge-Update` turns vs. `Routine/Consistent` turns in LongMemEval dialogues (AUROC without a classifier!).

### Hard Falsification & Go/No-Go Gates (Before Scaling Compute!)
We enforce strict falsification gates (carrying forward MEIS v1's scientific discipline):
- **Gate 1 (Unit & Mathematical Sanity, Day 1)**: Exact train–inference equivalence error $< 10^{-5}$ between chunk-WY training forward and chunk-streaming inference; spectral norm stability over 32K tokens; Quest envelope upper-bound violation rate strictly $0.00\%$ across 10,000 random transported queries $\tilde{q}_t$.
- **Gate 2 (Regime 1 Toy Kill-Switch, Days 2–4)**: On 16K **Premise-Flip & Alias-Remapping (high-$N$ bindings, zero lexical overlap)**:
  1. `Concentric-KV` MUST beat iso-compute `Parallel GDN + NSA (No Query Transport)` by **$\ge +15$ percentage points** (and beat `Titans-MAG`, `CMS-2`, and `NSA` by $\ge +10$ pp);
  2. Core gate telemetry MUST show sharp event selectivity: median $g^{(2)}$ during distractor chunks $< 0.05$ vs. median $g^{(2)}$ on premise-flip chunks $> 0.50$ ($\ge 10\times$ contrast ratio);
  3. Zero-shot Option B probe $D_{\text{neural}}$ achieves AUROC $\ge 0.85$ separating core-contradiction from consistent/distractor claims.
  - **STOP Rule**: If Gate 2 fails (e.g., `Parallel GDN + NSA` ties `Concentric-KV` because residual connections across multiple layers already perform multi-hop query rewriting implicitly!), **STOP immediately and diagnose** — multi-layer residual multi-hop attention is the single biggest scientific threat to our single-layer query-transport thesis and MUST be tested first!
- **Gate 3 (Regime 2 Pretrained Plug-In, Week 2)**: Only proceed to Regime 2 if Gate 2 passes cleanly; require statistically significant improvement over base backbone + Quest/NSA sparse routing on NoLiMa and LongMemEval Knowledge Updates at equal KV-read budget (plus wall-clock decode latency & HBM benchmark at 32K–128K).

---

## 6. Explicit Questions for Adversarial Review (`GPT 6.3 Astra Pro max`)

We specifically ask the reviewer to attack and rule on:
1. **The Multi-Layer Residual Threat**: In a multi-layer Transformer hybrid (e.g., Layer $L$ runs Gated DeltaNet and writes the resolved alias into the residual stream $x^{(L+1)}$, then Layer $L+1$ runs NSA with standard $q^{(L+1)}$!), doesn't **interleaved `GDN → NSA` across adjacent layers** already emulate inner-to-outer query transport for free? When (if ever) is *intra-layer* explicit Query Transport $\tilde{q}_t = q_t + \gamma P_Q M_t \hat{q}_t$ strictly superior to *inter-layer* interleaved `GDN + NSA`?
2. **Mathematical Tightness of the 6 Bug Fixes**: Are there any remaining flaws, numerical instabilities, gradient deadlocks, or hidden assumptions in §3.1–§3.6 (specifically: the two-signal $(f_t, \delta_t)$ familiarity/conflict decomposition, the bottom-up consolidation channel, Chunk-Synchronized WY exactness, Quest envelope compatibility with RoPE-free $\tilde{q}_t$, and RoPE vs. NoPE on remote sparse attention)?
3. **Novelty & Differentiation vs. 2025–2026 Frontier**: Given Titans (`2501.00663`), Nested Learning/CMS (`2512.24695`), Gated DeltaNet (`2412.06464`), Kalman Delta Networks (`2609.07816`), Native Sparse DeltaNet (`2612.30355`), DeepSeek NSA (`2502.11089`), and SIEVE (`2612.40324`), what is the sharpest, truly bullet-proof novelty positioning?
4. **Scope Ruling on Option A + Option B Together**: Should Option B ($D_{\text{neural}}$ as a neural-native successor to MEIS v1's Quinean coherence score) be integrated as a Section 5 diagnostic corollary in the same paper, or cut to keep Option A laser-focused for NeurIPS/ICML?
5. **Missing Killer Baseline or Failure Mode**: What single ablation or failure case (e.g., high-collision key space, multi-entity core capacity overflow, Regime-2 pretrained key-space misalignment) is most likely to break this design first, and how should we redesign Gate 2 to catch it on Day 1?
