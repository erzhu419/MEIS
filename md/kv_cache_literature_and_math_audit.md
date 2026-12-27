# Literature Audit & Mathematical Critique: Concentric Surprise-Modulated KV Routing (from `kv-cache-gemini`)

**Date**: 2026-12-27  
**Source Dialogue Archived**: [md/kv_cache_gemini_dialogue.md](kv_cache_gemini_dialogue.md) (4-turn Gemini Web `Neon 高` dialogue + 3 user-provided figures in `md/assets/kv_cache_gemini/`).  
**Related Historical Context**: MEIS v1 (`master@aeec2c0`, [md/SESSION_2026-04-25_to_2026-04-26.md](SESSION_2026-04-25_to_2026-04-26.md), [md/MEIS_plan.md](MEIS_plan.md)).

---

## 1. Verified Competitive Literature Landscape (2024–2026)

Every competing paper below was verified via web search for exact arXiv identifiers, mechanisms, and overlap boundaries (zero bare name-drops).

### 1.1 Test-Time Memorization, Surprise Gating & Multi-Timescale Fast Weights

1. **Titans: Learning to Memorize at Test Time** — Behrouz, Zhong, Mirrokni (Google Research, Jan 2025) · `https://arxiv.org/abs/2501.00663`
   - *Mechanism*: Introduces a neural long-term memory (deep MLP fast weights) updated at test time via gradient descent on an associative memory loss $\ell(M_{t-1}; k_t, v_t) = \|M_{t-1}(k_t) - v_t\|_2^2$, with a **surprise metric** defined as the loss gradient, **past-surprise momentum** (to bridge multi-token events), and adaptive **weight decay** (forgetting gate). Integrates with sliding-window attention via MAC (Memory as Context), MAG (Memory as Gate), and MAL (Memory as Layer).
   - *Overlap & Limitation vs. Our Idea*: **HIGH overlap on surprise metric.** Turn 4's $s_t = \|v_t - \bar{M}_{t-1}\tilde{k}_t\|_2 / \|v_t\|_2$ is mathematically a normalized special case of Titans' linear-memory gradient surprise, *minus* Titans' momentum and 1D short-conv. However, Titans uses a *single* memory timescale (no concentric radial hierarchy), applies clock-step weight decay rather than event-frozen deep shells, and **never uses $M_t$ to dynamically re-metric a frozen sparse outer KV cache**.

2. **MIRAS: It's All Connected — A Journey Through Test-Time Memorization, Attentional Bias, Retention, and Online Optimization** — Behrouz et al. (Apr 2025) · `https://arxiv.org/abs/2504.13173`
   - *Mechanism*: Unifies Transformers, linear RNNs, and Titans as associative memories parameterized by 4 choices: memory architecture, attentional bias loss (beyond $L_2$), retention regularization (forgetting), and online optimizer.
   - *Overlap & Limitation*: Establishes the theoretical taxonomy any fast-weight paper must position itself inside; does not formulate event-frozen concentric radial shells or inner-to-outer KV routing metric remapping.

3. **ATLAS: Learning to Optimally Memorize the Context at Test Time** — Behrouz et al. (May 2025) · `https://arxiv.org/abs/2505.23735`
   - *Mechanism*: Extends Titans from single-token online updates to sliding-window / Omega-rule multi-token context optimization with higher-capacity memory and Muon-like second-order updates.
   - *Overlap & Limitation*: Addresses memory capacity and multi-token memorization inside the fast weight itself, without sparse outer KV routing or dynamic query-metric warping over frozen KV caches.

4. **Nested Learning: The Illusion of Deep Learning Architectures (HOPE & Continuum Memory Systems, CMS)** — Behrouz, Razaviyayn, Zhong, Mirrokni (NeurIPS 2025) · `https://arxiv.org/abs/2512.24695`
   - *Mechanism*: Refames architectures and optimizers as nested multi-level optimization loops. Introduces the **Continuum Memory System (CMS)** — a spectrum of memory modules updating at distinct temporal frequencies (analogous to brain waves) — and **HOPE**, a self-modifying continual-learning architecture combining Titans-style memory with CMS.
   - *Overlap & Limitation vs. Our Idea*: **CRITICAL overlap on the "multi-timescale / continuous-gradient-sphere" intuition (Fig. 2).** Any claim of "multi-timescale continuum memory" as standalone novelty will be rejected against CMS/HOPE. **Key distinction**: CMS schedules deeper levels by *fixed clock-time frequencies* (periodic chunk intervals $C^{(\ell)}$), meaning long boring spans still overwrite slow memories on schedule while sudden premise flips wait or dilute; it does NOT use *event-driven surprise-thresholded radial penetration with clock-time freeze*, nor does it couple inner memory to *zero-cache-invalidation outer sparse KV remapping*.

5. **Gated DeltaNet** — Yang, Kautz, Hatamizadeh (ICLR 2025) · `https://arxiv.org/abs/2412.06464` (and **Gated DeltaNet-2**, May 2026 · `https://arxiv.org/abs/2605.22791`; **Q-Delta**, Jun 2026 · `https://arxiv.org/abs/2606.08804`; **Kalman Delta Networks**, Sep 2026 · `https://arxiv.org/abs/2609.07816`; **Dual DeltaNet**, Oct 2026 · `https://arxiv.org/abs/2610.38578`)
   - *Mechanism*: Combines exponential decay gating ($\alpha_t$) with the Householder/Delta overwrite rule ($I - \beta_t k_t k_t^\top$) and chunkwise WY parallel training. Later 2026 extensions decouple erase/write gates channel-wise (GDN-2), incorporate query-aware residuals (Q-Delta), track state uncertainty via Kalman filtering (Kalman Delta Networks), and reorganize value-side addresses (Dual DeltaNet).
   - *Overlap & Limitation*: Standard GDN computes gates $\alpha_t, \beta_t$ directly from input $x_t$ (not from prediction residuals against $M_{t-1}$), which enables exact chunkwise WY parallelism; Kalman Delta Networks is particularly relevant as a principled alternative to ad-hoc scalar surprise because it propagates **state uncertainty** (distinguishing unvisited keys from contradicted confident keys!). None of these remaps a frozen outer sparse KV cache.

6. **Native Sparse DeltaNet (NSD)** — (Dec 2026) · `https://arxiv.org/abs/2612.30355` (and **Sparse Delta Memory (SDM)**, Jul 2026 · `https://arxiv.org/abs/2607.07386`; **FwPKM**, Sakana AI, Jan 2026 · `https://arxiv.org/abs/2601.00671`)
   - *Mechanism*: NSD scales recurrent delta-rule state via hardware-aligned 4 KiB matrix pages and separates a read-only pretrained table $M_0$ from a **zero-decay copy-on-write session table $\Delta S_t$ gated by local prediction residuals**, achieving large RULER gains at 64K with flat GPU memory up to 10M tokens. FwPKM applies TTT-style sparse slot updates to Product Key Memory.
   - *Overlap & Limitation*: **HIGH overlap on zero-decay + prediction-residual gating!** Must be cited and directly contrasted: NSD maintains a flat 2-tier (pretrained $M_0$ + flat paged session $\Delta S_t$) sparse recurrent state rather than a concentric core-periphery hierarchy, and operates as a standalone recurrent replacement rather than dynamically re-indexing a frozen outer KV cache.

7. **Log-Linear Attention** — Guo et al. (Jun 2025) · `https://arxiv.org/abs/2506.04761` & **MesaNet** — von Oswald et al. (Jun 2025) · `https://arxiv.org/abs/2506.05233`
   - *Mechanism*: Log-Linear Attention replaces fixed-size linear-RNN state with a Fenwick-tree hierarchy of $O(\log L)$ hidden states (multi-scale by sequence position, not by semantic surprise). MesaNet solves an exact in-context ridge-regression loss per step via fast conjugate gradient inside a chunkwise-parallel Mesa layer.
   - *Overlap & Limitation*: Log-Linear is position-based hierarchical decay (not event-driven belief revision); MesaNet optimizes static in-context regression rather than non-stationary premise-flip belief revision or outer KV modulation.

### 1.2 Hardware-Aligned Sparse KV Routing & Query-Induced Metrics

8. **DeepSeek NSA (Native Sparse Attention)** — Yuan et al. (Feb 2025) · `https://arxiv.org/abs/2502.11089` & **MoBA (Mixture of Block Attention)** — Lu et al. (Feb 2025) · `https://arxiv.org/abs/2502.13189`
   - *Mechanism*: End-to-end trainable sparse attention combining (1) coarse compressed block branch, (2) fine top-$K$ block selection reusing coarse attention scores (making routing trainable!), and (3) local sliding window. MoBA routes queries to KV blocks via an MoE-style top-$K$ gate.
   - *Overlap & Limitation*: Provides the standard outer block-routing scaffold. Crucially, both NSA and MoBA use **static, frozen historical block keys** scored against an unmodulated $q_t$: when a late premise flip redefines an alias/rule or contradicts an early fact, static block routing cannot redirect $q_t$ to the relevant earlier block without lexical overlap.

9. **Quest** — Tang et al. (ICML 2024) · `https://arxiv.org/abs/2406.10774`, **RetrievalAttention** — Liu et al. (2024) · `https://arxiv.org/abs/2409.10516`, and **SIEVE** — (Dec 2026) · `https://arxiv.org/abs/2612.40324`
   - *Mechanism*: Inference-time KV page routing. Quest bounds max dot-product per KV page via element-wise min/max key envelopes; RetrievalAttention builds an ANN index over CPU-offloaded KV; SIEVE clusters KV keys in a *query-induced metric space* learned from the query distribution.
   - *Overlap & Limitation*: Even SIEVE's query-induced metric is fixed/distribution-level rather than **test-time state-modulated** after in-context belief updates. Crucially, **Quest's element-wise min/max envelope bound remains mathematically exact for ANY dynamically transformed query $\tilde{q}_t$**, giving us a provable zero-reindexing upper-bound router!

10. **H-Net (Dynamic Chunking)** — Hwang et al. (Jul 2025) · `https://arxiv.org/abs/2507.07955`
    - *Mechanism*: End-to-end learned content-dependent dynamic chunking for hierarchical byte-level sequence modeling.
    - *Overlap & Limitation*: Addresses boundary segmentation, not belief-revision surprise gating or outer KV metric modulation.

### 1.3 Relevant Evaluation Benchmarks (Beyond Toy NIAH)

- **NoLiMa** — Modarressi et al. (Feb 2025) · `https://arxiv.org/abs/2502.05167`: Long-context retrieval with **zero literal lexical overlap** (directly tests latent semantic remapping!).
- **LongMemEval** — Wu et al. (ICLR 2025) · `https://arxiv.org/abs/2410.10813` (and **LongMemEval-V2**, May 2026 · `https://arxiv.org/abs/2605.12493`): Multi-session interactive memory with explicit **Knowledge Updates (belief revision)** and temporal reasoning.
- **BABILong** — Kuratov et al. (NeurIPS 2024) · `https://arxiv.org/abs/2406.10149`: Long-context multi-hop state tracking & fact chaining embedded in PG-19 books up to millions of tokens.

---

## 2. Six Concrete Mathematical & Engineering Bugs in Turn 4's Draft Equations

Gemini Web's Turn 4 (`Surprise-Modulated Concentric Layer`) has 6 substantive technical flaws that MUST be resolved before implementation or external review:

### Bug 1 (FATAL): Cold-Start Deadlock & Novelty-vs-Contradiction Conflation in $s_t$
- Turn 4 defines $s_t = \|v_t - \bar{M}_{t-1}\tilde{k}_t\|_2 / (\|v_t\|_2 + \epsilon)$ and claims $s_t \in [0, 2]$ separates redundancy ($0$), novel facts ($1$), and premise flips ($2$).
- **Fails twice**:
  1. $\|\bar{M}_{t-1}\tilde{k}_t\|_2$ is not unit-normalized, so $s_t$ is **unbounded above**, not in $[0, 2]$.
  2. **Cold-Start Deadlock**: At $t=1$ ($M_0 = 0$), $\hat{v}_t = 0 \implies s_t \equiv 1.0$ for EVERY unseen key — whether a foundational premise (*"Rule: Red = Go"*) or a useless distractor (*"The rain fell"*). If deep-core threshold $\theta_S > 1.0$ blocks distractors from polluting $M^{(S)}$, then **no foundational premise can ever enter $M^{(S)}$ in the first place!** And once $M^{(S)}$ remains empty, a later contradiction ALSO yields $\hat{v}_t = 0 \implies s_t = 1.0 < \theta_S$. The deep core is permanently deadlocked!
- **Required Fix**: Decompose epistemic surprise into two orthogonal signals (aligned with Kalman Delta Networks `arXiv:2609.07816`):
  - **Prior Confidence / Familiarity** $f_t = \text{clip}(\|\hat{v}_t\|_2 / (\|v_t\|_2 + \epsilon))$ (or explicit key-coverage trace $c_t = \tilde{k}_t^\top C_{t-1} \tilde{k}_t$): tells whether the network *already held a belief* about $\tilde{k}_t$.
  - **Directional Conflict** $\delta_t^{\text{conflict}} = f_t \cdot \frac{1 - \cos(\hat{v}_t, v_t)}{2}$: high ONLY when an existing confident belief is actively contradicted (unlocks deep-core overwrite immediately!).
  - **First-Time Core Entry (Bottom-Up Consolidation / Salience)**: A *novel* foundational rule enters the deep core either via a learned salience/structural-role gate $u_t(x_t)$ OR via **bottom-up consolidation** (facts that persist / are repeatedly retrieved from fast/mid shells promote inward to the core).

### Bug 2 (HIGH): Type / Space Sloppiness in $\tilde{q}_t = (I + \gamma_q P_Q M_t) q_t$ & Single-Matrix Objective Conflict
- In Turn 4, $M_t \approx \sum v_i \tilde{k}_i^\top$ maps $\mathcal{K} \to \mathcal{V}$. Calling $G_t = I + \gamma_q M_t^\top P_Q^\top$ a "Riemannian metric tensor" is mathematically inaccurate (it is neither symmetric nor positive definite!).
- What $\tilde{q}_t = q_t + \gamma_q P_Q (M_t \tilde{q}_t)$ *actually* does is **Latent Associative Query Rewriting / Multi-Hop Key Remapping**: query $q_t$ looks up an updated alias/state $M_t \tilde{q}_t \in \mathcal{V}$, projects it back into $\mathcal{K}$ via $P_Q$, and shifts the retrieval query in key space.
- **Hidden conflict**: Forcing one single $M_t$ to simultaneously serve (a) direct output value prediction $o_t^{\text{inner}}$ AND (b) key-to-key query remapping creates objective tension. Furthermore, if $\tilde{q}_t$ is transformed *before* RoPE, the outer block router MUST guarantee **zero false negatives under arbitrary $\tilde{q}_t$** (mean-pooling $\bar{k}_b$ dilutes needles!).
- **Required Fix**:
  - Name the mechanism accurately: **Test-Time Belief-Conditioned Query Remapping (Associative Query Transport)**, not "Riemannian metric tensor" (unless explicitly parameterized as SPD $G_t = I + \gamma B_t^\top B_t$).
  - Pair it with **Quest-style RoPE-free min/max key envelopes** $(k_b^{\min}, k_b^{\max})$ per frozen block $b$: $\hat{r}_{t,b} = \sum_j \max(\tilde{q}_{t,j} k_{b,j}^{\min},\, \tilde{q}_{t,j} k_{b,j}^{\max})$ gives a **provable upper bound on $\max_{i \in b} \tilde{q}_t^\top k_i$ for ANY dynamically remapped $\tilde{q}_t$ with ZERO re-indexing of frozen blocks!**

### Bug 3 (FATAL): Chunk-64 Parallel Approximation Causes Train–Inference Mismatch & Intra-Chunk Overshooting
- Turn 4 proposes freezing $M_{[c]}^{(s)}$ at chunk start ($C=64$) to compute all $s_t, g_t^{(s)}$ in parallel inside a chunk, while running exact token-by-token updates at inference.
- **Fails**: Because $g_t^{(s)}$ depends on $M_{t-1}$ (nonlinear state feedback, unlike Gated DeltaNet where gates depend only on $x_t$), a novel/contradictory pattern appearing early in a 64-token chunk is NOT updated in $M_{[c]}$ for the rest of the chunk — causing repeated high surprise on all remaining tokens of that chunk during training, diverging sharply from inference!
- **Required Fix**: Make train and inference **100% mathematically identical** via **Chunk-Synchronized Outer-Window / Inner-Consolidation** (following LaCT / mini-batch TTT): the local sliding window $\mathcal{W}_t$ ($W \ge 2C$) already handles all intra-chunk dependencies with exact full attention; the inner belief state $M$ updates **strictly at chunk boundaries** (e.g., $C = 16$ or $32$) using chunk-aggregated residuals! This makes WY / parallel training 100% EXACT with zero train–inference mismatch.

### Bug 4 (HIGH): Deep-Shell Gradient Starvation & Auxiliary-Loss Free-Riding
- With sharp $\beta$ and large $\theta_S$, $g_t^{(S)} \approx 0$ on $>99\%$ of normal tokens $\implies$ $M^{(S)}$ receives near-zero gradient during early training, so $W_\pi$ learns $w_{t,S} \to 0$ (permanent deep-shell collapse).
- Moreover, Turn 4's $\mathcal{L}_{\text{aux}} = \sum_t \|\bar{M}_{t-1}\tilde{k}_t - \text{sg}(v_t)\|_2^2$ only constrains the *sum* $\bar{M}$, letting fast shell $M^{(1)}$ free-ride and absorb all gradient while $M^{(S)}$ stays dead.
- **Required Fix**: (i) **Per-shell multi-horizon / multi-scale supervision** (e.g., slow shells predict further-horizon or segment-level summary states, or use random shell-dropout / stochastic depth where fast shells are masked so deep shells MUST carry long-horizon state); (ii) smooth temperature annealing on $\beta$ and load-balancing/utilization regularizer on shell gates.

### Bug 5 (MEDIUM–HIGH): Single-Token Instantaneous Surprise Misses Multi-Token Propositions + Positive-Orthant Key Collapse
- Natural-language premise flips span 5–30 tokens; instantaneous token-level $s_t$ misses phrase-level contradictions. Titans (`arXiv:2501.00663`) showed **short 1D conv + surprise momentum** are load-bearing.
- $\tilde{k}_t = \text{SiLU}(k_t)/\|\text{SiLU}(k_t)\|_2$ pushes all keys into the **positive orthant**, destroying pairwise key orthogonality and severely limiting Delta-Rule storage capacity.
- **Required Fix**: Use **zero-centered / signed L2-normalized keys** (e.g. `L2Norm(ShortConv(k_t))` with RMSNorm/tanh or unrestricted L2 norm, as in modern DeltaNet / GDN) + **chunk/phrase-level surprise pooling or surprise momentum**.

### Bug 6 (HIGH): Missing Inter-Shell Coupling ("Missing Orange Spokes" of Fig. 1) & Non-Differentiable Top-$K$ Block Routing
- Turn 4's $S$ shells $M^{(1)}, \dots, M^{(S)}$ are **completely decoupled parallel matrices** combined only at readout by a flat weighted sum. It completely drops the user's Fig. 1 insight ("inner circle generates/conditions outer circle; bottom-up promotion + top-down conditioning").
- Furthermore, Turn 4's Top-$K$ block selection $\mathcal{B}_t$ has **zero gradient path** back into $P_Q$ and $M_t$, so the network has NO training signal teaching $M_t$ how to remap $\tilde{q}_t$ to pick the right outer blocks!
- **Required Fix**:
  1. **Differentiable Routing Signal (NSA-style)**: Compute coarse attention over compressed block values $o_t^{\text{coarse}} = \text{Attention}(\tilde{q}_t, \bar{K}_{\text{blocks}}, \bar{V}_{\text{blocks}})$ using the **exact same remapped query $\tilde{q}_t$** that scores Top-$K$ block selection — now gradients flow cleanly end-to-end into $P_Q$ and $M_t$!
  2. **Explicit Inter-Shell Coupling (The Orange Spokes)**:
     - *Top-Down Conditioning*: Deep core $M^{(S)}$ conditions the query/write projection of outer shells (and outer KV routing), so refreshing the core instantly re-interprets the periphery.
     - *Bottom-Up Consolidation*: Fast shell entries that survive across chunks / get queried repeatedly promote into slower shells (preventing cold-start deadlock without letting transient noise into the core!).

---

## 3. Where the Genuine, Defensible Novelty Delta Sits

After stripping away everything already owned by Titans (`2501.00663`), Nested Learning/CMS (`2512.24695`), Gated DeltaNet (`2412.06464`), Native Sparse DeltaNet (`2612.30355`), DeepSeek NSA (`2502.11089`), and SIEVE (`2612.40324`), the **two genuinely high-leverage, defensible innovations** are:

1. **Test-Time Belief-Conditioned Query Remapping Over Frozen Sparse KV Caches (Zero Cache Invalidation)**:
   - Existing hybrids (Titans, NSA+GDN, NSD) combine fast weights and sparse KV *additively at output* — leaving frozen KV retrieval blind to mid-context premise flips and non-literal alias updates (NoLiMa / LongMemEval knowledge-update failure mode).
   - Coupling an $O(d_h^2)$ fast-weight belief operator $M_t$ to **dynamically transport the query $\tilde{q}_t$** before **both** Quest-envelope coarse routing (exact upper bound, zero KV re-indexing) and fine sparse attention — trained end-to-end via a shared differentiable coarse-value branch — directly attacks a concrete, measurable failure mode that *neither* pure linear RNNs (capacity bottleneck) *nor* pure sparse attention (static-key blindness to premise flips) can solve alone!

2. **Two-Signal Epistemic Event-Driven Concentric Hierarchy (Continuous Quinean Core–Periphery Web of Belief)**:
   - Fixes Nested Learning CMS's fixed-clock forgetting/delay and Titans' single-timescale flat memory by separating **Familiarity/Precision** vs. **Directional Conflict** (breaking the cold-start deadlock) with **event-frozen deep core + bottom-up consolidation + top-down conditioning**.
   - **Direct Bridge to MEIS**: Provides a differentiable, translation-free **Minimal Embedding Distance** $D_{\text{neural}}(h, M) = \sum_s \lambda_s \|\Delta M^{(s)}(h)\|_F^2$ (weighting core displacement exponentially above periphery absorption), directly overcoming the LLM→PyMC encoding-invariance impossibility proved in MEIS v1.

---

## 4. Concrete Architecture Redesign & Project Scope Options (Decision Gate Before Full Plan & GPT Web Review)

| Option | Core Scope & Positioning | Strengths | Main Risks / Cost |
|---|---|---|---|
| **Option A (Recommended): Focused Architecture Paper — Belief-Remapped Sparse KV (`ReMapKV` / `Concentric-KV`)** | Focus tightly on **Zero-Cache-Invalidation Belief-Conditioned Query Remapping + Two-Signal Event-Driven 2-Shell Hierarchy (Core + Periphery + Frozen Outer KV)**. Fix all 6 Turn-4 bugs. Dual-regime evaluation: (1) Controlled from-scratch 20M–125M models on synthetic **Premise-Flip & Alias-Remapping State Tracking (4K–32K)** + BABILong; (2) **Lightweight Mid-Training / Adapter Plug-in** on a pretrained 1.5B–3B model tested on real **NoLiMa** & **LongMemEval (Knowledge Update)**. | Crispest novelty delta against Titans/CMS/NSA/NSD; every component directly falsifiable; Regime 2 enables real-language NoLiMa/LongMemEval results without massive pretraining compute. | Requires clean ablation proving Query-Remapping beats *Parallel GDN + NSA (additive output only)* at equal FLOPs/params. |
| **Option B: Unified `MEIS v2` (Neural-Native Quinean Web of Belief + Differentiable Coherence Score $D_{\text{neural}}$)** | Keep Option A's fixed architecture AND explicitly connect back to MEIS v1: evaluate both (a) long-context premise-flip / NoLiMa retrieval AND (b) whether shell-weighted displacement $D_{\text{neural}}(h, M)$ ranks in-vocab < minor-revision < core-contradiction coherently without LLM→PyMC translation. | Preserves the entire intellectual arc from MEIS v1 (`Claude_comment.md` → `MEIS_plan.md` → v1 impossibility → v2 neural-native solution); deeply original epistemology + architecture bridge. | Broader thesis means reviewers from both *efficient LLM systems* and *epistemic/cognitive modeling* will scrutinize it; needs tight narrative discipline so it doesn't feel split into two papers (the exact trap MEIS v1 fell into!). |
| **Option C: Pure Minimal Mechanism Study (Toy-to-Medium From-Scratch Only)** | Keep scope strictly to Option A's Regime 1 (from-scratch 10M–125M models on synthetic Premise-Flip, Alias-Remapping, Associative Recall with Overwrites, BABILong) + exact math theory of Quest-envelope invariance under dynamic $\tilde{q}_t$. | Fastest falsification cycle (days, single GPU); zero pretrained-backbone grafting confounds. | Harder to clear top-tier main-track bar without at least one real-language long-context benchmark (NoLiMa / LongMemEval / RULER). |
