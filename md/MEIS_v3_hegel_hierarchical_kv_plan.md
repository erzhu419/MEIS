# MEIS v3: Asymmetric Hegelian Wormhole-Tree KV Cache (`meis-v3-hegel-kv`)

**Status**: Proposed Master Plan — Submitted for Innovation-First Co-Design Review (`6.3 Astra Pro` Max)  
**Date**: 2026-12-29  
**Repository**: `https://github.com/erzhu419/MEIS`  
**Active Branch**: `meis-v3-hegel-kv` (branched cleanly from `meis-v2-concentric-kv @ a16b4eaff26c890cbc15c8a8a55b874a6cba1e50`)  
**Inspiration Repository**: `https://github.com/erzhu419/Assumption-Agent` (`feat/hegel-2d-hybrid @ 60ccfe5b4ed5f7c991e60fafd3db139d23230287`)

---

## 0. Provenance, Reusable Code Inventory & Intellectual Evolution Arc

### 0.1 Verified Local & Remote Code Anchors
- **Active Repository (`MEIS`)**: `https://github.com/erzhu419/MEIS`, branch `meis-v3-hegel-kv`, starting commit `a16b4eaff26c890cbc15c8a8a55b874a6cba1e50`.
  - All frozen v2 files (`remapkv/*`) and in-flight Stage D sealed evaluation runs (`remapkv/runs/regime2_stageD/`, remote cluster jobs `t243593–t243597` on 4× RTX 3080 Ti) remain **100% untouched**.
  - **Reusable Verified Primitives & Baselines (imported read-only)**:
    - `remapkv/core.py`: zero-gate-safe upper-triangular WY delta-rule recurrence (`mode_w_chunk_wy`), Frobenius ball projection (`frobenius_project`), Cholesky/diagonal key-support Gram (`gram_support_cholesky`, `admission_signals`), signed normalization (`signed_norm`).
    - `remapkv/phase2_models.py`: native single-state `ReMapKV` (`A4`), `laNSA` (`A2`), residual remap (`A3`), slot resolver (`A7`), and `gdn_chunk_wy`.
    - `remapkv/triton_scans.py`: fast Triton fused scan kernels.
    - `remapkv/phase2_benchmark.py`: 15-slice raw-token counterfactual benchmark substrate (`4K` & `16K`, including `global_rule_compatible`, `global_rule_incompatible_perm`, `global_rule_plus_local_churn`, `two_hop_chain`, `quoted_hypothetical_rejected`, `intra_chunk_double_flip`).
    - `remapkv/regime2/kvbind_router.py`, `kvbind_runner.py`, `kvbind_eval_gates.py`: frozen `Qwen2.5-1.5B-Instruct` dual-stream `[h12 control, h0 lexical identity]` NoPE causal local `W=16` binding router (`97.92%` 4K J4 / `94.79%` X-All3; `97.92%` 16K zero-shot J4 / `95.83%` X-All3; paired delta-rule `a4_wy` beats additive `a4_additive` by `+45.8 pp` X-All3 at 16K-ZS; `exchangeable-only` 16K double-zero-shot `x_both = 98.96%`).
- **Source Inspiration Repository (`Hegel Machine 2D Hybrid`)**: `https://github.com/erzhu419/Assumption-Agent`, branch `feat/hegel-2d-hybrid`, pushed SHA `60ccfe5b4ed5f7c991e60fafd3db139d23230287` (61-page camera-ready monograph at `Hegel Machine/paper/hegel_unified_2d/main.pdf`, formal definitions in `sections/02_framework_unified.tex`, genesis sparks in `ORIGIN_GENESIS.md`).
  - **Four Hegel-2D Mechanisms Being Adapted from Symbolic Discovery into Continuous Tensor KV Operations**:
    1. **Living Theory Tree + Operational *Aufhebung*** (`m11_*`): uneven hierarchical decomposition where simple/stable/superseded nodes stay as zero-call limiting cases while contested/complex regimes split deeper.
    2. **Generalized Wormholes ($\mathcal{W}_t$)**: typed cross-branch structural morphisms featuring variable-role routing ($u_w(x) = \mathrm{diag}(s_w) P_w x + t_{0,w}$), covariant affine pushforward ($(\mathcal{T}_w f_a)(x) = A_w f_a(u_w(x)) + b_w$), pulled-back scope guard ($g_w^{\mathrm{eff}}$), and **non-transitive Lipschitz error composition** ($\varepsilon_{\mathrm{total}} = \sum_{j=1}^k (\prod_{m=j+1}^k L_m)\varepsilon_j$).
    3. **Dynamic Revision Blanket ($B_{\mathrm{edit}} \subseteq B_{\mathrm{verify}} \subseteq B_{\mathrm{inspect}}$, Prop. 2)** & **Versioned Premise Interface ($\operatorname{dep}(k)$)**: exact decoupling cuts ($\delta_w = 0$) plus Lipschitz slack cuts ($\delta_w \le \mathrm{slack}(w)$) confining updates to the minimal affected subgraph without disturbing unrelated cached subtrees.
    4. **Vertical Contract Maintenance (`m13_*`, Thms. 1–2)**: Crossed Calibration precision dominance boundary ($r = s_T/s_X < 1/\sqrt{3}$ and misspecification bound $b_X^2 < \sigma^2/s_T^2 - 3\sigma^2/s_X^2$), Sufficient Margin-Based Decision Renewal ($m_{aj} > \rho_{aj} + B'_{aj}$, single-update break-even $\eta_{\mathrm{ren}} > c_{\mathrm{chk}}/c_{\mathrm{reb}}$), 4-stage vertical trigger (passive challenger -> collision bound -> decision-relevant identifiability $\ker(J_H) \subseteq \ker(D)$ -> NVOI/EVSI), Page-CUSUM persistent shift detection, and Support-Anchored Extrapolation Guard.

### 0.2 Original User Conception & Evolution Arc
1. **Genesis (`md/kv_cache_gemini_dialogue.md`, Turns 1–4 + 3 diagrams)**:
   - *Turn 1*: Express-delivery-hub / motion-capture-joint intuition — decompose a monolithic long-context KV structure into **multi-level meta nodes and detail nodes** to **shrink the maximum indivisible matrix block length** processed per step.
   - *Turn 2*: Connect hierarchical meta nodes to **causal abstraction / sufficient mediators (d-separation)** and **counterfactual interchange interventions** ($\operatorname{do}(M_{\mathrm{host}} \leftarrow M_{\mathrm{donor}})$), noting the difference between *mechanism-driven* and *goal-driven* abstraction.
   - *Turn 3 (3 user diagrams)*: **Fig. 1** Concentric Circles (inner small circle meta-policy sweeping larger arc per fixed step -> outer execution leverage); **Fig. 2** Continuous Gradient Sphere (continuous timescale spectrum / PDE / Poincaré hyperbolic disk where capacity grows exponentially toward the boundary); **Fig. 3** MAML multi-task gradient conflict (when competing objectives fight, treat as multi-objective Pareto optimization).
   - *Turn 4*: Concrete surprise-gated radial penetration + event-driven delta-rule + immutable outer KV + query-side dynamic metric modulation.
2. **MEIS v2.1 (`md/MEIS_v2_1_remapkv_plan.md`)**:
   - Deliberately narrowed scope to a **single-shell flat-page (`B=64`/`16`) engine (`A4`)** solving *address revision over pre-chunked immutable KV*. That succeeded strongly in BOTH Regime 1 (`GATE2_CONFIRMED_PASS` under residual contention: `+5.02 / +7.35 pp` vs `A3`, `+9.01 / +17.36 pp` vs `laNSA`, `0.0000%` local flip across `20,480` swaps) and Regime 2 (`CausalKVBind-W16`: `97.92%` 4K & 16K-ZS J4, `95.83%` 16K-ZS X-All3).
   - However, **all 5 core hierarchical / geometric / multi-goal ambitions were explicitly deferred**:
     1. Multi-shell concentric hierarchy (`>=2` shells, `A6` Core+Periphery)
     2. Dynamic semantic boundary chunking & multi-level tree index (`O(log L)` drill-down shrinking max indivisible block)
     3. Surprise-gated cross-layer radial penetration writing
     4. Continuous gradient sphere / Poincaré-ball hyperbolic geometry & continuous timescale spectrum
     5. Multi-objective Pareto hypernetwork / goal-driven multi-view routing
3. **MEIS v3 Breakthrough Synthesis (This Plan)**:
   - Return directly to the original ambition: **transform a monolithic KV cache matrix into an uneven, asymmetric, hierarchically split tree with BOTH vertical causal abstractions and horizontal cross-branch typed wormholes** (inspired by `hegel-2d-hybrid`).
   - Systematically evaluate a **5 × 2 Parallel Exploration Matrix**: for every single one of the 5 unbuilt modules, build and benchmark **both** its clean **Pre-Hegel (`M{k}_vanilla`)** form **and** its **Hegel-2D-upgraded (`M{k}_hegel`)** form on a shared 6-regime benchmark arena (`R1–R6`), then synthesize the empirically winning pieces into **`M6_HegelTreeKV_Unified`**!

---

## 1. Prior Art & Baseline Positioning (2024–2026 Verified Landscape)

Every baseline and related paper cited below is grounded in its exact mechanism and limitation relative to our 5 × 2 asymmetric wormhole-tree framework:

| Work | Verified Link | Core Mechanism & Concrete Contrast vs. MEIS v3 |
| :--- | :--- | :--- |
| **TreeKV** (He et al., 2025) | `https://arxiv.org/abs/2501.04987` | Training-free wavelet-inspired tree KV eviction maintaining a fixed "left-sparse, right-dense" temporal distribution for 16× cache reduction. *Contrast*: purely temporal eviction with zero dynamic semantic splitting, zero cross-branch lateral wormholes, zero test-time revision remapping, and zero goal-conditioned early stopping. |
| **H-Net** (2025) | `https://arxiv.org/abs/2507.07955` | End-to-end hierarchical sequence model using learned content-dependent dynamic chunking to replace rigid tokenization across text, code, and DNA. *Contrast*: vertical-only encoder-decoder pooling without immutable KV sparse page routing, lateral cross-branch morphisms, or localized revision blankets. |
| **HieraSparse** (Wang & Wang, 2026) | `https://arxiv.org/abs/2604.16864` | Hierarchical semi-structured sparse KV attention designed around GPU sparse tensor cores to accelerate prefill and decode. *Contrast*: hardware-oriented static structural sparsity lacking semantic surprise-driven asymmetric tree depth, typed cross-branch wormholes, or editable state remapping. |
| **HiLS-Attention** (Hu et al., 2026) | `https://arxiv.org/abs/2607.02980` | Hierarchical Landmark Sparse Attention aligning chunk selection directly with LM loss for ultra-long context extrapolation. *Contrast*: uniform chunking and vertical landmark scoring without uneven semantic depth, lateral wormhole transport, margin-certified early termination, or premise-dependency invalidation. |
| **DeepSeek NSA** (2025) & **MoBA** (2025) | `https://arxiv.org/abs/2502.11089`, `https://arxiv.org/abs/2502.13189` | Native 3-branch sparse attention (compressed + selected + sliding) and mean-pooled block MoE routing over uniform fixed-size blocks. *Contrast*: flat 1-level uniform block indexing, static similarity lookup unable to remap frozen blocks after premise revisions, and zero cross-branch intermediate links. |
| **laNSA** (He & Garner, 2025) & **Gated DeltaNet** (2024) | `https://arxiv.org/abs/2510.20787`, `https://arxiv.org/abs/2412.06464` | 1:1 interleaved recurrent Gated DeltaNet + NSA sparse attention. *Contrast*: single-timescale flat residual transport vulnerable to residual contention and passive token-clock decay; no asymmetric tree decomposition or typed lateral wormholes. |
| **Titans** (2025) & **Nested Learning / CMS / HOPE** (2025) | `https://arxiv.org/abs/2501.00663`, `https://arxiv.org/abs/2512.24695` | Surprise-gradient test-time neural memory (Titans) and Continuum Memory Systems updating at periodic multi-frequency schedules (HOPE). *Contrast*: scalar/periodic updates fold context into weights rather than organizing an immutable token KV archive into an uneven asymmetric tree with scope guards, CUSUM/margin triggers, and lateral wormholes. |
| **Integral DeltaNet**, **SDG**, & **Native Sparse DeltaNet (NSD)** (2026) | `https://arxiv.org/abs/2611.32063`, `https://arxiv.org/abs/2611.26637`, `https://arxiv.org/abs/2612.30355` | Fast+integrated delta states, chunk-boundary state-dependent gating, and 4 KiB paged session delta memory. *Contrast*: flat recurrent or paged memory without uneven semantic tree depth, *Aufhebung* limiting-case retention, or non-transitive lateral wormhole transport. |
| **Hypformer** (Yang et al., 2024), **HELM** (He et al., 2025), **BusemannFormer** (Yao et al., 2026), & **Hyperbolic Attention Networks** (Gulcehre et al., 2018) | `https://arxiv.org/abs/2407.01290`, `https://arxiv.org/abs/2505.24722`, `https://arxiv.org/abs/2611.27167`, `https://arxiv.org/abs/1805.09786` | Lorentz/Poincaré hyperbolic transformers, Mixture-of-Curvature LLMs, and horospherical Busemann attention exploiting exponential tree volume. *Contrast*: pure geodesic hyperbolic geometry suffers from the origin-congestion bottleneck when distant branches interact; none pair hyperbolic hierarchy with non-geodesic lateral typed wormholes, precision-calibrated transport bounds, or immutable KV routing. |
| **Pareto Hypernetworks** (Navon et al., 2020; Lin et al., 2020) | `https://arxiv.org/abs/2010.04104`, `https://arxiv.org/abs/2010.06313` | Preference-vector-conditioned hypernetworks generating trade-off parameters along multi-objective Pareto fronts. *Contrast*: weight-level multi-task scalarization lacking per-view KV premise-dependency contracts (`dep(k)`), goal-adaptive early drill-down stopping, or selective per-view invalidation. |
| **Recurrent Address Construction** (Zeng et al., 2026) & **Compute, Commit, Retrieve** (2026) | `https://arxiv.org/abs/2611.01909`, `https://arxiv.org/abs/2612.23920` | Establish residual query formation in hybrid LLMs and prefill-commitment confounds, motivating our strict counterfactual interchange ($\operatorname{do}(\text{state}_{\mathrm{host}} \leftarrow \text{state}_{\mathrm{donor}})$) and zero-rewrite KV protocols. |

---

## 2. Shared Unified Interface & 6-Regime Benchmark Arena (`hegelkv/`)

### 2.1 GPU-Aligned Half-Structured Asymmetric Tree Principle
Arbitrary irregular token spans destroy GPU memory coalescing. Every hierarchical/asymmetric module in `hegelkv/` obeys the **half-structured asymmetric tree constraint**:
- **Atomic Leaf Micro-Pages**: Fixed small hardware-aligned unit $B_{\min} = 16$ tokens (native 4K/16K) or $B_{\min} = 32$ tokens (Regime-2 frozen Qwen `R6`).
- **Uneven, Asymmetric Internal Spans**: Adjacent atomic leaves merge upward *only* where redundancy/stability permits (up to max span $4, 8, 16, 32$ micro-pages = `64–512` tokens per shallow summary node!), while high-surprise / contested / revision-bearing regions remain split down to depth $D_{\max}$ ($B_{\min}$).
- **Primary Structural Efficiency Metric — `max_indivisible_block_len`**: Measured as the maximum contiguous token/node block length scored or attended in any *single indivisible softmax/matmul kernel* per query step (target: `4×–16×` reduction vs. flat `B0` at matched or higher accuracy!).

### 2.2 Locked Common Module Interface (`hegelkv/interface.py`)
All 10 experimental variants (`M1–M5` × `{vanilla, hegel}`), both baselines (`B0_FlatSingleLayer`, `B1_UniformSymTree`), and `M6_HegelTreeKV_Unified` implement `HegelKVModule`:
```python
@dataclass
class Telemetry:
    max_indivisible_block_len: float   # largest indivisible attention/routing matmul span
    mean_tokens_read: float            # effective tokens read per query
    mean_nodes_visited: float          # tree + wormhole nodes visited per query
    early_stop_rate: float             # fraction of queries answered without full leaf drill-down
    depth_min: float                   # min active node depth
    depth_mean: float                  # mean active node depth
    depth_max: float                   # max active node depth
    depth_std: float                   # > 0 proves genuine uneven/asymmetric structure!
    wormhole_hops_active: float        # mean lateral wormhole transitions fired per query
    wormhole_hops_truncated: float     # hops halted by non-transitive Lipschitz/error guard
    blanket_touched_frac: float        # fraction of nodes/subtrees touched on revision update
    write_rate: float                  # fraction of tokens triggering inner/tree state writes
    extra: dict[str, float]            # module-specific diagnostics (e.g. curvature, margin, cusum)

@dataclass
class ForwardResult:
    logits: Tensor                     # [B, Q, V] answer/copy logits
    route_logits: Tensor | None        # [B, Q, P] leaf/node routing distribution (for L_route & diag)
    aux_loss: Tensor                   # scalar differentiable module auxiliary loss
    telemetry: Telemetry
    state_snapshot: Any                # detached handle for do(host <- donor) interchange!
```
Required methods:
- `forward(tokens, query_positions, *, goal_vec=None, state_override=None, return_snapshot=False) -> ForwardResult`
- `compute_interchange(host_tokens, donor_tokens, query_positions, *, mode="state") -> dict[str, Tensor]` (separating **state/wormhole swap** from **prefill KV swap** to prevent `Compute, Commit, Retrieve` confounds!).

### 2.3 Unified 6-Regime Benchmark Arena (`hegelkv/bench_suite.py`)
Train strictly at **4K** (`4,096` tokens, micro-page `B_min=16`, up to `256` micro-pages); evaluate on **4K fresh dev** AND **16K zero-shot length extrapolation** (`16,384` tokens, up to `1,024` micro-pages; `>= 512` paired counterfactual episodes per regime slice; 2 seeds for overnight screening, 3–5 seeds for Wave-3 winners):

1. **`R1_UnevenDensity` (Dynamic Chunking & Asymmetric Tree Proof)**:
   - 85% low-entropy redundant stretches (`256–1,024` tokens repeating calm schema/boilerplate) interleaved with 15% dense high-surprise binding & exception bursts (`32–96` tokens).
   - Paired queries probe both coarse macro facts inside long calm spans (should **early-stop** at shallow merged nodes!) and sharp needle details inside dense bursts (must drill down to atomic `B_min=16` leaves!).
   - *Tests*: `max_indivisible_block_len` reduction, `depth_std > 0`, `early_stop_rate`, accuracy.
2. **`R2_GlobalPlusChurn` (Multi-Shell Retention & Trigger Selectivity Proof)**:
   - Builds directly on `remapkv/phase2_benchmark.py`'s toughest slices: slow global rule flips + `200` noisy high-frequency local entity updates + **quoted/hypothetical/rejected non-binding distractors** + **intra-chunk double flips** ($A \to B \to A$) + **unrelated collateral probes**.
   - *Tests*: rule accuracy, local-churn accuracy, false-write rate on distractors, `D_collateral`, and **token-clock invariance** (inserting calm filler must not decay core rule!).
3. **`R3_CrossBranchWormhole` (Lateral Wormhole & Revision Blanket Proof)**:
   - Context contains 4 distant branches (`A, B, C, D` separated by `1,000–4,000` tokens):
     - **Compatible analogy**: Branch `A` defines a structural relation schema; Branch `B` uses **disjoint entity/variable names + role permutation + affine scaling** sharing the same latent graph; Branch `C` introduces a late premise revision affecting `A` (and thus `B` via the structural morphism!).
     - **2-hop transitive composition** (`A -> B -> E`) **and** **excess-noise multi-hop chain** (where Lipschitz bound must *truncate* unreliable >2-hop transfer!).
     - **False-analogy negative control**: Branch `F` shares surface lexical overlap with `A` but has opposite causal polarity / broken calibration (must be **rejected/quarantined**, not blindly bridged!).
     - **Unlinked Branch `D`**: serves as Revision Blanket collateral check (target: `0.0%` flip!).
   - *Tests*: cross-branch compositional accuracy, 2-hop transfer, false-analogy rejection rate, `blanket_touched_frac`, `D_collateral` on `D`.
4. **`R4_DepthAndScale` (3-Level Hierarchy & `O(log L)` Scaling Proof)**:
   - 3-level nested taxonomy: Root Macro Policies -> Mid-Level Context Subtrees -> Atomic Leaf Payloads.
   - Queries arrive at all 3 levels (Level-0 root, Level-1 mid, Level-2 leaf) with **4K -> 16K zero-shot scaling** (`4×` more leaves, deeper tree!).
   - *Tests*: 4K->16K degradation, `mean_nodes_visited` scaling ratio (`16K / 4K` should be near-logarithmic, NOT `4×`!), hyperbolic hierarchy separation (`M4`).
5. **`R5_MultiGoalConflict` (Goal-Driven Multi-View Conflict Proof)**:
   - Identical long context queried simultaneously under 3 **genuinely conflicting** goals parameterized by preference vector $\lambda \in \Delta^2$:
     - `G0 (Exact Verbatim Detail)`: requires atomic leaf precision (`B_min=16`), penalized by abstraction.
     - `G1 (Macro Invariant Summary)`: requires broad global pattern across calm + dense sections (favors shallow merged nodes).
     - `G2 (Exception / Override Audit)`: requires locating *only* overridden rules & conflicts while ignoring normal bindings (also flips when a targeted override is revised — testing `dep(k)` selective view invalidation!).
   - *Tests*: per-goal accuracy, Pareto hypervolume / worst-goal floor, adaptive drill-down depth gap (`depth(G0) >> depth(G1)`), and selective invalidation of `G2` without corrupting `G0`/`G1`!
6. **`R6_FrozenQwenCanary` (Wave-3 Real Pretrained LLM Bridge)**:
   - Plugs the top Wave-2/Wave-3 winners over frozen `Qwen2.5-1.5B-Instruct` dual-stream `[h12, h0]` immutable prefix KV (reusing `remapkv/regime2/` cached format + zero historical KV modification).

---

## 3. Complete 5 × 2 Experimental Matrix (`M1–M5` × `{Vanilla, Hegel}`) + `B0/B1` + `M6`

Every pair isolates **(a) whether the original MEIS concept works standalone (`vanilla` vs. `B0/B1`)** and **(b) whether Hegel-2D upgrades deliver a genuine extra jump (`hegel` vs. `vanilla`)**. All modules share the same backbone width, parameter-budget class (logged explicitly), training optimizer, and exact `L_task + λ_r L_route + λ_e L_event` loss template (plus module-specific `aux_loss`).

### Baselines
- **`B0_FlatSingleLayer`**: Single-shell flat-page `ReMapKV A4` wrapper (`B=16` micro-pages, flat scoring over all `L/16` pages — inherits v2's verified core engine).
- **`B1_UniformSymTree`**: Balanced uniform binary/4-ary tree over fixed `B=16` leaves (depth identically `ceil(log_4 P)` everywhere, bottom-up mean-pooled summaries, pure top-down beam-`K` routing, no lateral wormholes, no early-stop, no dynamic splitting).

### Pair M1 — Multi-Shell Concentric Hierarchy (Ref: Fig. 1, Gate 3 `A6`)
- **`M1_vanilla` (`ConcentricTwoShell`)**: Periphery delta state $M^{(1)}$ (fast) + Core delta state $M^{(2)}$ (slow) with bounded top-down conditioning $z_t = \hat{q}_t + \gamma_{2\to 1}\tanh(P_{2\to 1} r_t^{(2)})$ and safe norm floor $\epsilon_{\mathrm{floor}} = 0.25$ (closing v2.1's Jacobian concern). Uses fixed dual-rate write gates.
- **`M1_hegel` (`AufhebungShells`)**: Upgrades `M1_vanilla` with:
  1. **Limiting-case preservation (*Aufhebung*)**: When `M^{(2)}` updates on a global rule revision, the superseded state $M^{(2)}_{\mathrm{old}}$ is archived into a tiny ring of `K_lim = 4` zero-cost read-only limiting-case slots (addressed via scope guard vectors $g_k$), allowing **re-emerging old regimes** to close in 1 hop without destructive rewrites!
  2. **Revision Blanket & Margin Renewal (Thm. 2)**: Shell writes compute a dependency-masked delta update touching only addresses with positive key alignment $|k^\top \hat{q}| > \tau_b$, and cached readouts whose rival margin satisfies $m_{aj} > \rho_{aj} + B'_{aj}$ skip recomputation and report `blanket_touched_frac`.

### Pair M2 — Asymmetric Dynamic Tree & Lateral Wormholes (**FLAGSHIP**)
- **`M2_vanilla` (`DynamicVertTree`)**: H-Net-style learned boundary scorer $p_t^{\mathrm{split}} = \sigma(w^\top [h_t; h_t - h_{t-1}; \mathrm{cos}(h_t, h_{t-1})])$ groups atomic `B_min=16` micro-pages bottom-up into an **uneven, asymmetric multi-level tree** (max span up to `32` micro-pages in calm regions; unmerged leaves in dense/high-boundary regions). Vertical-only top-down beam routing (`K_beam=4`) shrinking `max_indivisible_block_len` strictly below `B0` and `B1`.
- **`M2_hegel` (`HegelWormholeTree`)**: Upgrades `M2_vanilla` with **all 4 core Hegel-2D pillars**:
  1. ***Aufhebung* Tree Merging**: Nodes carry `(summary_k, summary_v, scope_guard g_v, err_radius eps_v, version ver_v)`; calm homogeneous pairs collapse into shallow limiting-case nodes (preserving residual summary variance), while high-error/conflicting nodes refuse merging and split deeper!
  2. **Typed Lateral Generalized Wormholes ($\mathcal{W}_t$)**: At *intermediate* tree levels (NOT just leaves, NOT just root!), an online sparse bounded-degree (`d_max = 2–4` per node) wormhole builder links distant cross-branch nodes matching on **structural/role-invariant sketch** (excluding lexical token bias). Each wormhole edge $w: u \to v$ stores a lightweight factored **role-permutation/low-rank affine morphism**:
     $$\tilde{q}_v = \mathrm{diag}(s_w) P_w q_u + t_{0,w}, \qquad \text{value pushforward } \hat{v}_u = A_w v_v + b_w, \qquad g_w^{\mathrm{eff}} = g_v(\tilde{q}_v) \land g_u(q_u),$$
     coupled with a **Delta-rule editable binding** on the wormhole ledger so a revision in Branch `C` can rewrite/revoke wormhole weights *in-place* without modifying any historical leaf KV!
  3. **Non-Transitive Lipschitz Error Cutoff**: Multi-hop wormhole traversal accumulates $\varepsilon_{\mathrm{total}} = \sum_{j=1}^k (\prod_{m=j+1}^k \max(1, L_m)) \varepsilon_j$; any hop pushing $\varepsilon_{\mathrm{total}} > \tau_{\mathrm{target}}$ is **hard-truncated** (`wormhole_hops_truncated++`), preventing false-analogy cascading & dense graph blowup!
  4. **Scope-Guard Early Termination (Vertical Adequacy Cut)**: At each internal node, if the query falls inside $g_v$, top-1 vs top-2 margin exceeds $\rho_v + B'_v$, and predicted residual uncertainty $\hat{\sigma}_v < \tau_{\mathrm{stop}}$, routing **terminates at the intermediate node** (`early_stop_rate++`), reading ZERO child leaves!

### Pair M3 — Surprise-Gated Radial Penetration & Write/Trigger Control
- **`M3_vanilla` (`ScalarSurprisePen`)**: Implements Gemini Turn 4's exact radial penetration equations: dimensionless prediction residual $s_t = \|v_t - \hat{v}_t\|_2 / (\|v_t\|_2 + \epsilon) \in [0, 2]$ driving monotonic shell thresholds $\theta_s = \theta_0 + c\log(\tau_s/\tau_1)$, $g_t^{(s)} = \sigma(\beta(s_t - \theta_s))$ over event-driven delta updates.
- **`M3_hegel` (`FourStageCUSUMTrigger`)**: Replaces raw scalar surprise (vulnerable to one-off noisy churn & hypothetical distractors!) with Hegel-2D's **4-Stage Vertical Trigger**:
  1. *Stage 1 (Passive local explainability)*: local window linear/delta predictor explains residual -> suppress deep write!
  2. *Stage 2 (Collision / variance floor)*: compares residual to running noise scale so stochastic churn does not fire false global updates.
  3. *Stage 3 (Decision-relevant routing ambiguity)*: measures whether the current update flips the **top-1 vs top-2 routing margin** on active queries (approximating global action-set ambiguity $\bigcap_m \mathcal{A}_\epsilon(m) = \varnothing$ and local sensitivity $\ker(J_H) \subseteq \ker(D)$).
  4. *Stage 4 (Page-CUSUM + EVSI write gate)*: sequential Page-CUSUM accumulator $S_t = \max(0, S_{t-1} + z_t - \kappa)$ detects *persistent* shifts (rejecting isolated spikes), gated by expected future margin gain vs write-perturbation cost!

### Pair M4 — Continuous Gradient Sphere / Poincaré Hyperbolic Geometry (Ref: Fig. 2)
- **`M4_vanilla` (`PoincareHierarchy`)**: Embeds multi-level KV node keys/queries on a **Poincaré ball $\mathbb{B}_c^d$** (learnable curvature $c > 0$, safe radial clamping $\|x\| \le (1-\epsilon)/\sqrt{c}$, exact Möbius gyrovector distance / horospherical Busemann-inspired attention logits) + continuous **logarithmic timescale spectrum** ($\tau_1 < \dots < \tau_S$ continuous decay/retention rates approximating Fig. 2's PDE radial sphere).
- **`M4_hegel` (`PoincareWormholeBridge`)**: Directly solves hyperbolic geometry's biggest weakness (**origin-congestion bottleneck** when distant leaf branches must travel up through the origin!). Keeps hyperbolic Poincaré radial depth for the tree backbone (abstract rules near origin, dense atomic leaves near boundary), AND adds **non-geodesic tangent-space lateral wormhole bridges** (mapped via $\log_x^c$ / $\exp_y^c$ + affine role gauge) connecting distant boundary subtrees directly across chords, gated by a **continuous crossed-calibration precision proxy** inspired by Theorem 1 ($r_w = \sigma_{\mathrm{target}}/\sigma_{\mathrm{bridge}} < 1/\sqrt{3}$, falling back to local geodesic retrieval whenever chord noise/misspecification exceeds threshold!).

### Pair M5 — Multi-Objective Goal Conditioning / Pareto View Routing (Ref: Fig. 3)
- **`M5_vanilla` (`ParetoHyperRouter`)**: Preference-vector-conditioned **Pareto Hypernetwork** (Navon et al. `2010.04104`): takes goal preference $\lambda \in \Delta^2$ and emits low-rank FiLM/LoRA router weights adapting depth bias, shell weighting, and readout projection across the conflicting goals `(Exact Detail, Macro Invariant, Override Audit)`.
- **`M5_hegel` (`TypedViewContractRouter`)**: Replaces monolithic weight blending (which still suffers cross-goal interference!) with **Hegel-2D Typed View Contracts**: each goal $g$ owns an explicit lightweight `(ViewContract: scope_guard, depth_policy, readout_adapter, dep_mask)` binding to versioned subsets of the tree/wormhole premise ledger (`dep(k)`). Thus:
  - `G0` routes deep to atomic leaves and ignores macro summaries;
  - `G1` early-stops at shallow merged *Aufhebung* nodes;
  - `G2` reads *exclusively* delta-revision / exception nodes & active wormhole edges — so when an exception updates, **only `G2`'s cached view invalidates**, leaving `G0`/`G1` 100% intact (`blanket_touched_frac` isolation!).

### Synthesis Wave — `M6_HegelTreeKV_Unified`
After Wave 2 evaluates all 10 variants + `B0` + `B1` across `R1–R5`, `M6_HegelTreeKV_Unified` composes **only empirically validated winning mechanisms** (never kitchen-sinking losing modules!) into a single clean end-to-end architecture, tests ablations removing each piece, runs **counterfactual interchange audits**, and executes **`R6_FrozenQwenCanary`**.

---

## 4. Falsification Metrics & Keep/Upgrade/Prune Rubric

Every module reports **exact paired deltas** on frozen identical seeds and episodes:
1. **Pre-Hegel Standalone Gain**: $\Delta_{\mathrm{pre}}(k) = \mathrm{Score}(M_{k,\mathrm{vanilla}}) - \max(\mathrm{Score}(B_0), \mathrm{Score}(B_1))$.
2. **Hegel-2D Upgrade Gain**: $\Delta_{\mathrm{hegel}}(k) = \mathrm{Score}(M_{k,\mathrm{hegel}}) - \mathrm{Score}(M_{k,\mathrm{vanilla}})$.
3. **Structural Decomposition Gain**:
   - `block_shrink_ratio = max_indivisible_block_len(B0) / max_indivisible_block_len(M)` (want `>= 2×` minimum, target `4×–16×` on `R1`!).
   - `asymmetry_proof`: `depth_std > 0.25` on `R1_UnevenDensity` and `early_stop_rate >= 0.30` on calm/macro queries.
   - `wormhole_causality`: ablating wormhole edges at inference drops `R3` cross-branch accuracy sharply while keeping `D_collateral` on Branch `D` near `0%` and false-analogy rejection high (`>= 80%`).
   - `interchange_integrity`: swapping `state_snapshot` (`do(host <- donor)`) flips target query prediction while preserving unrelated probes (ruling out memorization/prefill-commitment shortcuts).
4. **Decision Rubric**:
   - **Promote to `M6`**: Either `Δ_pre` OR `Δ_hegel` improves primary regime accuracy by `>= +3 pp` OR achieves `>= 2×` `max_indivisible_block_len` reduction at `< 1 pp` accuracy loss, with zero cheating/leakage.
   - **Keep as Standalone Discovery / Negative Result**: Clearly log any module that fails to beat `B0`/`B1` or `vanilla` (honest science — never hide flat or negative pairs!).

---

## 5. 10-Hour Parallel Execution Blueprint (`21:45 → 08:00`)

### Wave 0 (Now — ~22:15): Co-Design Review & Foundation Setup
- Fresh innovation-first `6.3 Astra Pro` (max) review on `meis-v3-hegel-kv-gpt` (this plan + `kv_cache_gemini_dialogue.md` + `ORIGIN_GENESIS.md`).
- Harvest finished Stage D sealed `test` (`t243593–t243597`) on `meis-v2-concentric-kv` separately so v2 closes cleanly.

### Wave 1 (~22:15 → 23:15): Shared Core + All 10 Parallel Codex Writers (`gpt-6.3-astra @ ultra`)
- **Live Codex Pool Headroom Verified**: `erzhu419-gmail` (`77%` free), `erzhu419-me` (`89%` free), `zl701465` (`12%` free, 1 single-flight slot) -> router natively admits **`10–11` concurrent heavy (`ultra`) jobs** (with `15%/job` headroom reserve) across isolated git worktrees!
- Build `hegelkv/interface.py` + `hegelkv/bench_suite.py` + `hegelkv/runner.py` + `B0/B1` first (1–2 fast Codex workers or parallel disjoint files), commit base SHA `V3_BASE`.
- Spawn **10 parallel isolated git worktrees** (`wt_m1_v`, `wt_m1_h`, ..., `wt_m5_v`, `wt_m5_h`) — each writer has a strict 2-file whitelist (`hegelkv/modules/<slug>.py` + `hegelkv/tests/test_<slug>.py`) so merging all 10 back is **guaranteed zero-conflict**!
- Include mandatory unit-test contract in every worker (shape checks, gradient flow, zero-NaN, counterfactual interchange API, `depth_std` asymmetry sanity where applicable, CPU micro-smoke `< 15s`).

### Wave 2 (~23:15 → 03:30): Multi-GPU Parallel 5 × 2 Matrix Sweep (`R1–R5`, `4K` train + `4K`/`16K-ZS` eval)
- Merge all 10 verified modules, run fast Tier-L Codex `read-only` anti-cheating & leakage audit, push `meis-v3-hegel-kv`.
- Dispatch 2-seed screening matrix (`12 arms × 2 seeds = 24 runs`, prioritized by GPT Web's highest-upside ranking!) across ALL available GPUs via `scheduler.py submit-jsonl`:
  - `jtl110gpu` (2× 3080 Ti) + `jtl110gpu2` (2× 3080 Ti) + `jtl311linux` (2× Turing) + `local` (1 GPU) = **6–7 GPUs in parallel** (auto-scaled VRAM/batch sizing for Turing `sm_75`).
- Mid-night checkpoint (~01:30–02:30): check early curves, prune dead/collapsed runs, send first real `5 × 2` scoreboard to `meis-v3-hegel-kv-gpt` for breakthrough analysis!

### Wave 3 (~03:30 → 07:30): `M6_HegelTreeKV_Unified` Synthesis + `R6` Frozen Qwen Canary + 3-Seed Confirmation
- Combine winning components into `M6_HegelTreeKV_Unified` via Codex `ultra` + build ablation pack (leave-one-module-out) + run `R6_FrozenQwenCanary` (`Qwen2.5-1.5B` `[h12, h0]` immutable prefix KV!).
- Dispatch full confirmation runs before 07:30 so all Codex quota before the 08:00 reset drives concrete verified code, audits, and discoveries!
