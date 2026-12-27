05_plan_fidelity_and_integrity_audit(20261227-181940).md文档01_codex_forensic_audit(1).md文档

Please respond strictly in **English**.

**Turn-7 Milestone Review — Official 120-Shard 5-Seed Gate-2 Confirmation (`GATE2_CONFIRMED_PASS` on `residual_contention`, `GATE2_CONFIRMED_STOP` on `standard_revision`) + 12-Shard 3-Seed 4,500-Step 16K Convergence Sensitivity + Independent Tier-1 Codex Forensic Audit**

- **Repository / Branch / Pushed HEAD**: `https://github.com/erzhu419/MEIS` · branch `meis-v2-concentric-kv` · archive commit `0067d73bbdd24d712baf34a122b9aed6770c7d2e` (Turn-7 audit & dossier commit pushed at `HEAD`; zero Python diffs since Turn-6 freeze `534f19c`; frozen `remapkv/phase2_benchmark.py` SHA-256 unchanged `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`; zero tracked diff across all 747 frozen MEIS v1 files).
- **Attached Documents**:
  1. `05_plan_fidelity_and_integrity_audit.md` — full Turn-7 plan-fidelity matrix disclosing all 7 P1 caveats upfront, complete 5-seed 4K + 16K confirmation tables, 3-seed + matched-reader 2-seed 4,500-step 16K convergence sensitivity, error decomposition, active state-swap local interference CIs, stress tables, and 4 concrete next-stage decision questions.
  2. `01_codex_forensic_audit.md` — independent read-only `gpt-6.3-astra @ ultra` Tier-1 forensic audit reconciling all `120/120` confirmation shards + `12/12` sensitivity shards (`360,000 + 54,000` training steps, `245,760 + 24,576` decoded primary outcomes, `0/132` Triton fallbacks, sorted 132-shard SHA-256 manifest digest `df8fd76a5a2b3017edc58cbbdfc10dc9051d75c1be86f45657592b7e69a58b44`) → **`PASS WITH DISCLOSED CAVEATS (P0 = 0, P1 = 7, P2 = 2)`**.

### Headline Results Since Turn-6 (`seeds 21–25`, locked 3,000 steps, `B=4`, `2,048` primary / `1,024` dev / `256` stress pairs/seed):
1. **Preregistered Conditional Endpoint (`residual_contention`, `C1B η=1`) → `GATE2_CONFIRMED_PASS`** (Quality Route PASS at BOTH lengths; `efficiency_route = False`; `min_local = 99.805%` at 4K & `99.902%` at 16K; `A4` wins `30/30` contention paired comparisons):
   - **4K**: `A4 = 94.219%` (`100.00%` copy, `5/5` strict plateau, `UnDeg = -0.283 pp`, `NuisTot = 0.0756`) vs `A3 89.199%` (**`+5.020 pp [+2.958, +7.082]`**, `514` vs `512` net pairs required — disclosed as P1-02; `RER 46.47%`), `A2 85.205%` (**`+9.014 pp [+6.726, +11.302]`**), `A7 77.188%` (**`+17.031 pp [+8.203, +25.860]`**).
   - **16K**: `A4 = 92.549%` (`99.9684%` copy, `5/5` strict plateau, `loc = 100.00%`, `UnDeg = -0.332 pp`, `NuisTot = 0.0822`, `0 / 20,480` directional state-swap local flips, nominal paired `local_kl_swap` strictly `< 0` vs all 3 baselines: `-0.001186 [-0.002009, -0.000363]` vs A3, `-0.005066` vs A2, `-0.014987` vs A7) vs `A3 85.195%` (**`+7.354 pp [+5.496, +9.211]`**, `RER 49.67%`), `A2 75.186%` (**`+17.363 pp [+9.917, +24.810]`**), `A7 76.621%` (**`+15.928 pp [+3.871, +27.985]`**).
2. **Unconditional Endpoint (`standard_revision`, `C1 η=0`) → `GATE2_CONFIRMED_STOP`** (preserved transparently; `A4` wins `30/30` paired comparisons — `+2.080 pp` vs `A3` at 4K, `+2.520 pp` vs `A3` at 16K, `+5.811 pp` vs `A2` at 16K — below `+5 pp` vs `A3`).
3. **Separate 12-Shard 3-Seed 4,500-Step 16K Convergence Sensitivity (`seeds 11–13`, `C1B η=1`, `12/12` strict plateau, `0/12` fallbacks)**:
   - `A4 = 96.745%` (`0/6,144` stale errors, `NuisTot = 0.0626`) vs `A7 94.369%` (`+2.376 pp [-1.190, +5.942]`, `RER 42.20%`), `A3 93.115%` (`+3.630 pp [+1.445, +5.814]`, `RER 52.72%`), `A2 89.437%` (`+7.308 pp [+4.568, +10.048]`, `RER 69.18%`). Matched-reader 2-seed (`s11, s12`) `A4−A3` narrows from `+9.229 pp → +3.198 pp` (substantial baseline recovery; asymptotic superiority NOT claimed).
4. **All 7 P1 Caveats Disclosed Upfront**: P1-01 non-primary RNG reuse across lengths; P1-02 narrow `+2` net-pair 4K threshold margin; P1-03 `A4` inactive primary post-fork KV swap; P1-04 `sens4500 seed 13` reader mismatch; P1-05 `seed 25` RTX 2080 placement & 4-seed 16K `A7` CI `[-0.127, +34.282]`; P1-06 incomplete telemetry (`58/120` shards) & bulk GPU packing excluding all Efficiency claims; P1-07 `2` ordinary / `19` strict confirmation plateau failures at 3,000 steps.

### Requested Decisions
Please provide a sharp adversarial Turn-7 ruling covering the 4 questions in Section 4 of `05_plan_fidelity_and_integrity_audit.md`:
1. Formal ratification of Conditional-Scope `GATE2_CONFIRMED_PASS` (fixed-budget Quality Route, zero efficiency claims) and exact release scope.
2. Recommended sequencing among **Path A (fast mechanism pack → Regime 2 pretrained 1.5B–3B adapter first, Gate 3 conditional)**, **Path B (compositional positive control + Gate 3 `A6` before Regime 2)**, and **Path C (direct Regime 2 immediately)** — with concrete trade-offs.
3. Exact technical blueprint, **RoPE vs. NoPE query-adapter placement**, ATTUNER/control parity, and preregistered Stage-0 kill-switch for **Regime 2 (1.5B–3B pretrained LLM on NoLiMa `2502.05167` & LongMemEval `2410.10813`)**.
4. Whether to skip synthetic inference-only latency re-timing and reserve all efficiency/Amdahl profiling for Regime 2.

# Turn-7 adversarial ruling — ReMapKV v2.1.1

## Executive verdict

**GO — Ratify the conditional-scope GATE2_CONFIRMED_PASS. Select Path A. Release single-state Regime 2 Stage 0 immediately, alongside the post-confirmation mechanism experiments. Defer A6 training.**

| Decision | Ruling |
| --- | --- |
| Conditional Gate 2, C1B η=1 | **CONFIRMED PASS** |
| Standard Gate 2, C1 η=0 | **Preserve CONFIRMED STOP**, with timing qualification |
| Fixed-budget architectural advantage | **Supported within conditional scope** |
| Asymptotic superiority | **Unestablished** |
| Efficiency superiority | **Unassessed** |
| Post-confirmation mechanism pack | **GO** |
| Regime 2 single-state adapter | **GO — Stage 0** |
| Gate 3 two-shell A6 | **Eligible, execution deferred** |
| Synthetic latency re-timing | **SKIP** |

The scientific priority has changed. You have sufficient evidence that the single-state architecture deserves a pretrained transfer experiment. The largest remaining threat is whether its advantage survives pretrained representations, rotary positional geometry, and a properly matched query-only adapter.

---

# 1. Formal Gate-2 ratification

## 1.1 Independent verification

I inspected both attachments, the [pre-confirmation decision record](https://github.com/erzhu419/MEIS/blob/bb0ebbaf845ca4f688d2db5f164e40555b117e9b/workflow/03_diagnosis/batch_004_turn5_pilot_4k_16k/04_triage_decision.md), the [archived experiment](https://github.com/erzhu419/MEIS/tree/0067d73bbdd24d712baf34a122b9aed6770c7d2e/remapkv/runs/phase2_gate2), and pushed HEAD [2fa4cc2](https://github.com/erzhu419/MEIS/commit/2fa4cc2aadf9e9e30f0b570eeea07514a45bd0db).

I independently retrieved and parsed all five complete merged ledgers, excluding the duplicate seed-12 intermediate snapshot.

| Verification | Result |
| --- | --- |
| Attachment contents match pushed Git blobs | 2/2 |
| Complete experimental runs parsed | 132/132 |
| Training records counted | 414,000 |
| Primary outcome digits independently decoded | 270,336 |
| Recorded Triton fallbacks | 0 |
| A3/A4 initial-state matching | PASS |
| Frozen benchmark SHA-256 | Matches |
| Raw-shard manifest SHA-256 | Matches |
| Frozen gate2() decision replay | PASS |

I also replayed the [frozen decision implementation](https://github.com/erzhu419/MEIS/blob/534f19cdfea78f80d54723f393537bdb5232516c/remapkv/phase2_experiment.py#L982-L1138) after removing latency evidence.

I did not independently rerun CUDA training or access the untracked original raw shards. Their reconciliation remains supported by the supplied [forensic audit](https://github.com/erzhu419/MEIS/blob/2fa4cc2aadf9e9e30f0b570eeea07514a45bd0db/workflow/03_diagnosis/batch_005_turn6_confirm_5seed/01_codex_forensic_audit.md).

**No additional P0 blocker identified.**

## 1.2 The conditional victory is legitimate

The critical distinction is that the conditional endpoint was recorded before inspecting confirmation seeds 21–25.

| Endpoint | 4K A4−A3 | 16K A4−A3 | Quality Route |
| --- | --- | --- | --- |
| Standard | +2.080 pp | +2.520 pp | FAIL |
| Contention | **+5.020 pp** | **+7.354 pp** | **PASS** |

The conditional result satisfies the original intersection rule against every eligible competitor at both lengths, including the collateral, resource and local-validity requirements.

The 4K result deserves unusually prominent disclosure:

$$
\Delta_{4K,A3}
=\frac{908-394}{10240}\times100
=5.01953125\text{ pp}.
$$

Two fewer net successes would still pass. Three fewer would fail.

The registered criterion requires a point estimate of at least five percentage points and a confidence lower bound above zero. Both hold. The evidence remains insufficient to establish that the population advantage exceeds five points at 4K.

**Do not retroactively strengthen or weaken the decision rule.**

### Important software-status qualification

My replay reproduced the auditor's finding.

| Endpoint | Archived timing retained | Timing removed |
| --- | --- | --- |
| Contention | GATE2_CONFIRMED_PASS | GATE2_CONFIRMED_PASS |
| Standard | GATE2_CONFIRMED_STOP | PILOT_3SEED_PRELIMINARY |

Preserve the archived standard STOP. Scientifically, report **standard Quality Route failure and unassessed Efficiency Route**.

The implementation requires measured latency to declare definitive failure of both routes. That distinction matters in the paper.

## 1.3 New finding — The conditional advantage survives a direct interaction test

I independently computed the paired cross-protocol interaction against A3:

$$
I_{s,L}
=
(Y_{4}-Y_{3})_{\mathrm{C1B},\eta=1,s,L}
-
(Y_{4}-Y_{3})_{\mathrm{C1},\eta=0,s,L}.
$$

| Length | Mean interaction | Paired 95% CI |
| --- | --- | --- |
| 4K | **+2.939 pp** | **[+0.385, +5.494]** |
| 16K | **+4.834 pp** | **[+3.371, +6.297]** |

Both nominal intervals exclude zero.

This is considerably stronger evidence for **condition-dependent architectural advantage** than simply observing that one endpoint passes and another fails.

However, the protocols jointly change reader calibration, warmup duration, local learning rate, input condition and auxiliary supervision. Consequently, this interaction cannot establish that residual contention itself causes the improvement.

The decisive missing comparison remains:

$$
\boxed{
\mathrm{C1B},\eta=1
\quad\text{versus}\quad
\mathrm{C1B},\eta=0
}
$$

with everything else identical.

## 1.4 New finding — Most of the advantage concerns general routing reliability

I reconstructed an exact, mutually exclusive decomposition of paired failures from the archived page-hit marginals and paired outcome digits.

Each cell below represents the reduction in failure counts achieved by A4 relative to A3.

| Failure category | 4K contention | 16K contention |
| --- | --- | --- |
| Only control-world page missed | **307** | **393** |
| Only revision-world page missed | 171 | 261 |
| Both worlds missed their pages | 30 | 95 |
| Both pages correct, payload copying failed | 6 | 4 |
| **Total net paired advantage** | **514** | **753** |

At 16K, control-only failures account for **52.2%** of the net improvement. Copy failures account for approximately **0.53%**.

Meanwhile, the revision-world marginal error difference against A3 comprises four fewer stale-page errors and 352 fewer other-page errors.

These are differences between aggregate failure counts. They do not identify individual examples causally corrected by the mechanism.

**This changes the recommended paper narrative.** The strongest demonstrated mechanism is reliable address discrimination under editable recurrent memory, with reduced interference. A narrow story centered exclusively on suppressing stale beliefs would substantially mischaracterize the evidence.

## 1.5 The seven P1 caveats remain binding

I accept the forensic audit's classification, with three particularly important consequences.

- **Hardware deviation.** Seed 25 is admissible under the paired quality analysis because every arm within that seed used matched hardware. The homogeneous four-seed 16K A7 interval crosses zero. Preserve both analyses and keep seed 25 in the official result.
- **Convergence.** Only one of five 16K contention A3 runs satisfies both strict plateau intervals. The matched-reader sensitivity narrows A4−A3 from +9.229 to +3.198 pp. A7 becomes the strongest mean competitor at 4,500 steps, with an interval including zero.
- **Mechanistic intervention.** The primary A4 post-fork KV swap has zero active fraction. Its zero effect establishes a structural property of that intervention. The active recurrent-state swap supplies the substantive evidence.

At 16K, the active state-swap result is genuinely encouraging. At 4K, A4 has four local flips against A3's three, and their KL-difference interval includes zero.

Keep the remaining disclosures intact, including shared non-primary RNG starts, threshold fragility, seed-13 reader mismatch and incomplete occupancy telemetry.

---

# 2. Recommended sequencing

## Ranking — A > C > B

| Path | Scientific value | Principal risk | Ruling |
| --- | --- | --- | --- |
| **A. Mechanism pack → pretrained adapter** | Resolves attribution threats and tests transfer promptly | Small additional experimental burden | **SELECT** |
| C. Direct pretrained adapter | Fastest test of external validity | Ambiguous interpretation if gains disappear | Acceptable fallback |
| B. Compositional control → A6 → pretrained adapter | Develops the original concentric hypothesis | Additional complexity built on an unsolved capability | Defer |

## 2.1 Path A — Exact mechanism pack

Time-box this work to approximately one experimental day. Begin the pretrained harness in parallel.

### M1 — Matched deadzone control

Run A2-DZ on both lengths under C1B η=1, initially using the three existing pilot seeds.

Replace only the write gate:

$$
\beta_t^{DZ}
=
\operatorname{clip}
\left(
\frac{\sigma(\ell_t)-0.4}{0.6},0,1
\right).
$$

Retain GDN's original decay, projections, event supervision, initialization and optimizer.

A zero write gate still permits GDN state decay. Report this distinction explicitly.

If A2-DZ closes at least 75% of the original A4−A2 gap, substantially reduce claims attributing that comparison to editable-state geometry. The independent A4−A3 comparison remains the central architectural evidence.

### M2 — Margin decomposition

Use saved checkpoints wherever available. For each moved-target example calculate:

$$
m_{\rm stale}=s_g-s_{\rm stale},
\qquad
m_{\rm other}=s_g-\max_{j\notin\{g,\rm stale\}}s_j.
$$

Report paired distributions, negative-margin frequency, lower-tail quantiles, and changes under correction removal and state interchange.

Use the full remote-page set. Gold labels enter metric computation only.

**Prediction:** A4's strongest advantage against A3 will appear in the lower tail of $m_{\rm other}$.

### M3 — Clean-context auxiliary control

The previous centered-VA experiment used already-shifted residual contexts and averaged them before applying a nonlinear query transformation.

Replace that diagnostic with the actual per-example displacement:

$$
d_{i,b}=F_Q(x_i+v_b)-F_Q(x_i),
$$

where $x_i$ is captured before recurrent residual injection.

Evaluate the same lexical objective and candidate set. Preserve gradients through $F_Q$.

### M4 — The highest-value additional ablation

Run matched A3/A4 under C1B η=0 at both lengths, retaining the identical local-probe task and calibration.

This directly tests whether activating local supervision changes the architectural gap.

**If only two mechanism experiments fit the budget, prioritize M4 and M1.**

None of these experiments should reopen or overwrite the sealed confirmation.

## 2.2 Gate 3 release conditions

The conditional PASS makes Gate 3 eligible. I would defer A6 training because the current compositional benchmark has an effective floor.

At 16K, A4 achieves zero paired successes on the two-hop and correlated-key suites, and zero all-payload successes on the three global-rule suites.

That establishes a missing capability. Its cause remains unidentified.

Before launching A6, require a staged positive control on a separately versioned benchmark:

1. Explicit intermediate-binding supervision establishes that the reader can solve the composition.
2. A non-oracle model reaches at least 70% paired accuracy without churn.
3. Adding local churn produces a reproducible degradation of at least 10 pp.

Then compare A6 against resource-matched A4 and matched-plasticity periodic A5, retaining the no-salience ablation.

Preserve the original Gate 3 contract of **≥3 pp on the preregistered composite or ≥30% relative collateral-error reduction at matched revision accuracy**, against both competitors.

---

# 3. Regime 2 — Exact technical blueprint

## 3.1 Backbone selection

**Start with Qwen2.5-1.5B-Instruct.**

Its published configuration specifies 28 layers, hidden width 1,536, 12 query heads, two KV heads, head dimension 128 and a 32,768-position context limit. [huggingface.co](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/raw/main/config.json?utm_source=chatgpt.com)

The theoretical BF16 KV allocation at batch one and 16K is:

$$
2(28)(16384)(2)(128)(2)
=448\ \mathrm{MiB}.
$$

This makes a frozen-backbone experiment plausible on your 3080 Ti machines. Actual training memory will depend on retained activations, attention implementation and auxiliary losses.

Use the 3080 Ti devices for the primary experiment. Reserve the older devices for independent debugging and exploratory runs.

Defer 3B until Stage 0 passes.

## 3.2 Critical RoPE ruling

**Inject the correction immediately after the pretrained query projection, before native query normalization and RoPE.**

Let $h_{\ell,t}$ denote the original projection input.

$$
q^0_{\ell,t}=W^Q_\ell h_{\ell,t}+b^Q_\ell,
$$

$$
\Delta q_{\ell,t}
=
\gamma_{\ell,t}P_\ell M_{t^-}\hat q_{\ell,t},
$$

$$
\boxed{
\tilde q_{\ell,t}
=
R_t\,N_Q(q^0_{\ell,t}+\Delta q_{\ell,t})
}
$$

Preserve the original cached key:

$$
k_{\ell,j}^{\rm cache}
=
R_jN_K(W^K_\ell h_{\ell,j}+b^K_\ell).
$$

Here $N_Q,N_K$ are the backbone's native normalization operations, or identity where absent.

For a head without query normalization, the exact incremental attention score is

$$
\Delta s_{t,j}
=
\frac{
\Delta q_t^\top R_t^\top R_j k_j^0
}{\sqrt{d_h}}.
$$

The corresponding routing-leverage identity becomes

$$
\boxed{
\Delta m_{g,b}
=
\frac{
\Delta q_t^\top R_t^\top
(R_g k_g^0-R_b k_b^0)
}{\sqrt{d_h}}
}
$$

conditional on the original query input and cached keys.

This retains the leverage argument in the pretrained model's actual positional geometry.

| Placement | Ruling |
| --- | --- |
| Pre-normalization, pre-RoPE correction | **Primary** |
| Post-RoPE addition of $R_t\Delta q_t$ | Equivalent when query normalization is identity |
| Post-RoPE addition of unrotated $\Delta q_t$ | Reject |
| Dedicated NoPE heads | Secondary ablation only |
| Separate semantic retrieval index | Separate architecture with charged metadata and computation |

There is a genuine transfer risk here. A content-derived correction that works perfectly in NoPE space may become position-sensitive through $R_t^\top R_j$.

Stratify every initial result by retrieval distance and absolute query position. Include a position-translation test that preserves content and relative separation, with native position IDs shifted consistently.

## 3.3 Minimal executable architecture

My proposed Stage-0 configuration is as follows.

| Component | Initial specification |
| --- | --- |
| Backbone | Frozen Qwen2.5-1.5B-Instruct |
| State | One shared $32\times32$ FP32 associative state plus support statistics |
| Writer input | Frozen layer-12 pre-question representations |
| Write schedule | Fixed 32-token blocks, with final partial block flushed |
| Adapted layers | Zero-based layers 12, 16, 20, 24 |
| Remote page size | 64 tokens |
| Remote selection | Four pages per KV group |
| Local window | 512 tokens |
| Adaptation scope | Uncached question and generated tokens |
| Initialization | Zero output projection, nonzero read/write factors |

The layer and budget choices are prospective experimental defaults.

Construct the prefix once with the frozen backbone. Build $M$ causally from the observed history using learned admission. No answer labels, evidence IDs, future question tokens or oracle update indicators may enter writes.

Freeze the completed state for the first QA experiment.

### Cache immutability contract

Hash the original prefix KV before and after adaptation, including every layer.

Allow newly appended online KV to evolve normally. Earlier query interventions can change subsequent layers' online hidden states and KV.

This distinction is essential. Frozen model weights alone cannot guarantee historical cache immutability.

### Routing contract

Use one native rotary score space for both page routing and fine attention.

For initial correctness verification, define:

$$
s_{h,j}
=
\frac{\tilde q_{t,h}^{\top}k^{\rm cache}_{j,g(h)}}{\sqrt{d_h}},
$$

$$
S_{g,b}
=
\max_{\substack{h:g(h)=g\\j\in b}}s_{h,j}.
$$

Select the top four pages per KV group, deduplicate local overlap, and normalize attention jointly over selected remote and local tokens.

The exact maximum requires scanning cached keys. Treat it as a diagnostic implementation. A deployable sparse index can follow after quality transfer succeeds.

Keep GQA grouping identical across competitors.

## 3.4 ATTUNER is the decisive external baseline

The verified ATTUNER v3 method uses low-rank query updates in every Transformer layer, before native normalization and RoPE. It adapts online tokens against independently constructed artifact caches and distills a full-prefill teacher using response-distribution KL. [arxiv.org](https://arxiv.org/html/2609.36722v3?utm_source=chatgpt.com)

You therefore need **two distinct ATTUNER comparisons**.

| Arm | Purpose |
| --- | --- |
| Frozen dense backbone | Native reference |
| Frozen fixed-budget sparse reader | Sparse-budget cost |
| ATTUNER-style matched Q-LoRA | Static query adaptation under identical cache, layers and supervision |
| Faithful ATTUNER protocol | Independent artifact caches, all-layer query adaptation, full-prefill teacher |
| Recurrent residual adapter | Matched A3 architectural threat |
| GDN residual adapter | Matched alternative recurrent mechanism |
| Single-state ReMapKV | Proposed model |
| ReMapKV with shuffled or zero state | State-dependence diagnostic |

For the matched comparison, equalize trainable parameter counts and estimated adapter computation within ±8%, remote page budget, adapted layers, training tokens, optimization opportunities and teacher supervision.

The residual baseline must actually inject into a shared residual stream with downstream consumers. A residual transformation consumed exclusively by $W_Q$ can collapse into a reparameterized query adapter.

### Hidden optimization trap

A frozen dense teacher and zero-initialized dense student with identical contiguous prefix KV produce identical distributions.

Consequently,

$$
\nabla_\phi D_{\mathrm{KL}}
(p_{\rm teacher}\|p_{\rm student})=0
$$

at initialization.

Use shared answer supervision and, where appropriate, dense-teacher distillation:

$$
\mathcal L=
\mathcal L_{\rm answer}
+\lambda_{\rm KL}\mathcal L_{\rm KL}
+\lambda_{\rm route}\mathcal L_{\rm route}.
$$

Apply routing supervision uniformly to comparable sparse readers. Use differentiable pre-selection page scores for that loss, since hard top-$K$ membership supplies no useful selection gradient.

Retain ATTUNER's original objective separately in its faithful protocol.

---

# 4. Regime 2 Stage-0 kill-switch

These are **new prospective screening criteria**. Freeze them before observing results.

## 4.1 Stage 0A — Controlled natural-language transfer

Construct natural-language counterfactual pairs with:

- Identical immutable archives containing both candidate records and randomized answer payloads.
- A subsequent update that changes the valid pointer without repeating either payload.
- Identical question wording across both worlds.
- Balanced record order, update recency, paraphrases, sham updates and unrelated questions.
- Held-out entities, templates and payloads.

This preserves the scientific intervention while removing dependence on the Phase-II symbolic grammar.

### Locked pilot budget

| Field | Proposed lock |
| --- | --- |
| Model | Qwen2.5-1.5B-Instruct |
| Training seeds | Three fresh seeds |
| Lengths | 4K and 16K |
| Training | 1,500 optimizer steps, effective batch four |
| Primary evaluation | 1,024 held-out pairs per seed and length |
| Decoding | Greedy, identical answer budget |
| Selection | Fixed final checkpoint |
| Primary metric | Exact answer in both counterfactual worlds |

Use a separate development panel for implementation debugging.

### Hard decision rules

| Check | GO requirement |
| --- | --- |
| Original prefix KV mutation | Exactly zero |
| Zero-adapter reference equivalence | Numerically verified before training |
| Oracle-evidence reader competence | ≥85% paired accuracy |
| Competitive baseline headroom | ≥5 pp below ceiling |
| A4 advantage at 16K | ≥3 pp against each matched competitive adapter |
| Statistical direction | Positive paired seed-level 95% lower bound at 16K |
| A4 advantage at 4K | Nonnegative against every matched competitor |
| Unrelated-query degradation | ≤2 pp |
| State dependence | Shuffling state removes ≥50% of the observed advantage |
| Evidence dependence | Removing both payloads before prefill reduces answers to near chance |

For the state test, swap matched donor states while keeping host KV fixed. Also regenerate archive KV with exchanged random payloads while holding pointer-state information fixed. Answers should track the selected evidence.

**STOP scaling** if the matched Q-LoRA or residual adapter absorbs the advantage, or if the benefit survives state destruction.

If the reader fails its oracle competence test or the benchmark lacks headroom, classify the experiment as diagnostically inadequate and repair it before making an architectural decision.

## 4.2 Stage 0B — Actual benchmark transfer

### NoLiMa

Use NoLiMa as an associative retrieval and retention test.

Its official evaluation accepts answers containing the correct character name, and its normalized base score uses the short-context 250/500/1K evaluations. [arxiv.org](https://arxiv.org/html/2502.05167v1?utm_source=chatgpt.com)

Report raw 4K and 16K accuracy, short-context base performance and a stricter single-answer extraction diagnostic.

Keep benchmark instances out of training and model selection.

### LongMemEval

LongMemEval should carry the principal external knowledge-update claim.

The official _S benchmark contains 500 questions and approximately 115K Llama tokens per history. Its oracle version includes only evidence sessions. [GitHub](https://github.com/xiaowu0162/LongMemEval?utm_source=chatgpt.com)

A 32K backbone cannot consume that full history natively.

Use an identical, frozen, label-blind history-selection pipeline across arms, preserving chronological order within the selected context. Report full-history retrieval coverage and end-to-end QA including selection failures.

Exclude has_answer, answer_session_ids, question categories and gold answers from model inputs.

**Critical evaluator loophole:** LongMemEval's official knowledge-update judge can accept an answer containing previous information alongside the required updated answer. [GitHub](https://github.com/xiaowu0162/LongMemEval/blob/main/src/evaluation/evaluate_qa.py?utm_source=chatgpt.com)

Retain the official score and add blinded adjudication of whether obsolete information is incorrectly asserted as current.

Preregister:

- Knowledge-update QA as the primary external endpoint.
- Stale-as-current error rate as a mechanistic endpoint.
- Overall QA, abstention and NoLiMa as preservation endpoints.
- Paired question-level uncertainty alongside training-seed uncertainty.

Require a positive knowledge-update result against the strongest matched adapter, reduced stale-as-current errors, and no greater than two-point overall or NoLiMa regression before escalating to 3B.

A statistically inconclusive external result remains inconclusive. Do not pool unrelated benchmark categories to manufacture significance.

---

# 5. Synthetic latency and efficiency

**Skip synthetic inference-only re-timing.**

It cannot strengthen the already established Quality Route, resolve the convergence question or establish pretrained deployment value.

Preserve the existing Triton results as training-engineering evidence. Exclude synthetic inference-efficiency claims.

For Regime 2, measure under exclusive GPU occupancy:

- Cold and warm time-to-first-token.
- Prefill, state construction, page scoring and gathering separately.
- Per-token decode latency and end-to-end request latency.
- Peak memory, persistent KV, state and metadata bytes.
- Actual memory traffic and index construction overhead.
- Batch-one and batched throughput.

Report the realized speedup against the appropriate dense and sparse controls alongside

$$
S_{\rm end}
=
\frac{1}{(1-p)+p/s+\epsilon},
$$

where $p$ is the baseline runtime fraction accelerated, $s$ its local speedup, and $\epsilon$ the added adapter overhead relative to baseline runtime.

The theoretical zero-overhead ceiling remains $1/(1-p)$.

A quality-positive, latency-neutral result would still constitute a credible research outcome.

---

# Final Senior Area Chair assessment

The strongest defensible contribution currently is:

> Dedicated recurrent query transport improves fixed-budget retrieval reliability over immutable evidence when a jointly calibrated reader must preserve concurrent local functionality.

Your strongest evidence is the matched A4−A3 comparison, the newly quantified cross-protocol interaction, the active state intervention and the reduction in ordinary address-selection errors.

Your largest remaining vulnerability is that a pretrained Transformer with static query adaptation may already implement sufficient address resolution through its existing representations.

That is precisely the experiment worth funding next.

**Final authorization:**

- **GO** — Conditional Gate 2 ratification.
- **GO** — Time-boxed mechanism pack.
- **GO** — Single-state pretrained Regime 2 Stage 0.
- **DEFER** — Two-shell A6 and 3B scaling.
- **SKIP** — Synthetic inference re-timing.

Before external release, durably archive the 132 original shards and retained model checkpoints alongside the checksum manifest, and explicitly identify the duplicate seed-12 snapshot.

**Proceed with Path A. The next decisive milestone is pretrained transfer against a genuinely competitive static query adapter.**

ChatGPT 可能会出错。请核查重要信息。
