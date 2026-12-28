05_plan_fidelity_and_integrity_audit(20261228-001201).md文档06_track1_mech_pack_summary.md文档

Please respond strictly in **English**.

**Turn-8 Milestone Review (Path A Track 1 Complete + Regime 2 Stage 0A v4.1 Pretrained `Qwen2.5-1.5B-Instruct` Canary Diagnosis)**

- **Repository / Branch / Pushed HEAD**: `https://github.com/erzhu419/MEIS` · branch `meis-v2-concentric-kv` · pushed HEAD `597f970587c09cad7e2596a85cf2e8626ca8c45b` (all Track 1 `M1–M4` ledgers, Stage 0A v4.1 audited code `8c433e1`, official 32-pair pretrained verification JSON, and all 12 4-arm 4K/16K pretrained canary JSONs are pushed to GitHub).
- **Attached Dossiers**:
  1. `05_plan_fidelity_and_integrity_audit.md` — full Path A Plan-Fidelity audit, Track 1 `M1–M4` ledgers, Stage 0A v4.1 engineering/pretrained verification (`100% @ 4K / 93.75% @ 16K` oracle, `805/805` CUDA tests, `P0=0`), 4K (`250` & `600` steps) + 16K (`350` steps) 4-arm pretrained canary tables, and the **constant-`M` collapse** diagnosis (`zero_state_delta = +45.3 pp @ 4K / +34.4 pp @ 16K`, YET `state_shuffle_delta = +1.56 pp @ 4K / 0.00 pp @ 16K`!).
  2. `06_track1_mech_pack_summary.md` — compact standalone Track 1 summary (`M4 +9.51 pp @ 16K η=0`, `M1 A2-DZ` closes only `7.2%–22.1%`, `M2` 80/80 confirmation checkpoint lower-tail $m_{\text{other}}$ confirmation, `M3` `CVA-clean 48.42%`).

### What We Need From You in Turn-8
Please act as our ruthless yet constructive Senior Area Chair and Solution Architect:

1. **Track 1 (`M1–M4`) Sign-Off**: Confirm whether all four Turn-7 Phase-II attribution threats are now closed cleanly for the manuscript, and flag any subtle residual caveat we must disclose.
2. **Audit Our Two Stage 0A Good-Drift Adaptations**: (a) Page-0 Attention Sink free + all-28-layer sparse routing & factorized adapters (`0.24%` param / `0.26%` online FLOP / `0.54%` recurrent request FLOP parity), empirically required because frozen `Qwen2.5-1.5B` collapsed to `0%–10%` oracle under 4-layer sparse; (b) `lambda_kl = 0.0` default because frozen `dense_frozen` scored only `3%–34%` on indirect revisions.
3. **Root-Cause Diagnosis & ≥2 Concrete Solution Paths for Regime 2 Constant-`M` Collapse**:
   - We deliberately PAUSED before burning 14h on the locked 24-shard Stage 0A pilot because our 4K (`600` steps) and 16K (`350` steps) real pretrained canaries showed static `attuner_qlora` beating `remapkv` (`64.1%` vs `56.2%` @ 4K; `40.6%` vs `34.4%` @ 16K) AND `remapkv` suffering **constant-`M` collapse** (`zero_d = +45.3/+34.4 pp` vs `shuf_d = +1.56/0.00 pp`), alongside universal `unrelated` accuracy collapse (`95% → 9–33%`).
   - Evaluate our three hypothesized causes — **(1)** update directives currently sit 100% inside `local_window = 512` (so frozen 28L Qwen2.5 hands static `attuner_qlora` the resolved slot directly via dense local attention!), **(2)** `BLOCK = 32` mean-pooling from frozen layer 12 blends official+rejected notices and single-path `_Read` forces `M` to carry static query calibration instead of dynamic revisions, and **(3)** no unrelated-preservation mixture during training.
   - Give us **≥2 concrete, falsifiable next-step options** (explicitly contrasting: **Option A** Remote out-of-window updates in Stage 0A + sharper writer/static+state reader decomposition + preservation training; **Option B** Local-window preservation-constrained Pareto frontier; **Option C** Direct Stage 0B LongMemEval/NoLiMa test vs principled stop-loss criteria for frozen-1.5B transfer) and issue an explicit recommendation with exact canary kill-switches before we launch the next experiment!

# Turn-8 adversarial ruling — ReMapKV v2.1.1

## Executive verdict

**CONDITIONAL GO — Select Option A with a substantially revised diagnostic protocol. Keep the 24-shard pilot, Stage 0B, 3B scaling and Gate 3 on HOLD.**

Pausing before the 14-hour pilot was the correct decision.

However, my independent inspection uncovered **two material reporting errors in Track 1 and three additional experimental confounds in Stage 0A**. The most consequential discovery is that the 16K M4 experiment preserves the retrieval advantage while losing essentially all local-probe competence.

| Component | Ruling |
| --- | --- |
| Previously ratified conditional Gate 2 | **PASS preserved** |
| Track 1 experimental execution | Complete |
| Track 1 manuscript attribution | **Requires correction** |
| Page-0 sink and all-layer adaptation | Accept with qualifications |
| Default $\lambda_{\mathrm{KL}}=0$ | Accept |
| Constant-$M$ diagnosis | Plausible, unproven |
| Existing Stage 0A v4.1 pilot | **Do not launch** |
| Revised remote-update canary | **GO after specified fixes** |
| Direct Stage 0B | Defer |

I inspected both attachments, verified that their Git blobs match [pushed HEAD 597f970](https://github.com/erzhu419/MEIS/commit/597f970587c09cad7e2596a85cf2e8626ca8c45b), parsed all 15 mechanism training runs, all 80 margin-replay records, the original comparison ledgers, all 12 pretrained canary JSONs and the verification JSON, and reviewed the relevant implementation.

I did not independently rerun the GPU training or CUDA tests.

---

# 1. Track 1 — Important corrections before manuscript sign-off

## 1.1 M4 — A material discrepancy in the dossier

**The reported M4 local accuracies are incorrect.**

I decoded the primary outcomes directly from the [16K M4 ledger](https://github.com/erzhu419/MEIS/blob/597f970587c09cad7e2596a85cf2e8626ca8c45b/remapkv/runs/phase2_gate2/turn7_mech_pack/M4_c1b_eta0_lr0.15_16384_3seed.json).

| 16K C1B η=0 | Dossier | Recomputed ledger |
| --- | --- | --- |
| A4 paired accuracy | 92.72% | **92.72%** |
| A3 paired accuracy | 83.22% | **83.22%** |
| A4−A3 | +9.51 pp | **+9.505 pp** |
| A4 local accuracy | 99.64% | **1.497%** |
| A3 local accuracy | 99.22% | **1.807%** |
| A4 nuisance mass | 0.0706 | **0.1306** |
| A3 nuisance mass | 0.2477 | **0.2482** |
| η=1 comparison gap | +10.14 pp | **+8.870 pp** |

The actual seed-level paired accuracies are:

- A4 — [93.213%, 93.457%, 91.504%]
- A3 — [84.814%, 84.668%, 80.176%]

The 4K B4 ledger exhibits the same phenomenon. Local accuracy is **1.660% A4 and 1.709% A3**, effectively chance.

The interaction itself survives:

$$
I_{\eta}
=
\Delta_{\eta=1}-\Delta_{\eta=0}
=
-0.635\text{ pp},
\qquad
CI_{95}=[-10.528,+9.258].
$$

### Revised scientific interpretation

M4 establishes that **continued local supervision is unnecessary for the observed retrieval separation after C1B initialization**.

It simultaneously demonstrates that both architectures can lose the calibrated local capability when that supervision disappears.

C1B itself included local supervision during [reader warmup](https://github.com/erzhu419/MEIS/blob/597f970587c09cad7e2596a85cf2e8626ca8c45b/remapkv/phase2_experiment.py#L1418-L1456). Furthermore, the wide interaction interval cannot establish equivalence between η settings.

**Withdraw the claim that M4 directly predicts successful pretrained transfer.**

Indeed, M4 now provides an important antecedent to the Stage 0A preservation collapse.

## 1.2 M1 — Deadzone threat substantially reduced

The principal numbers reproduce correctly.

| Length | Gap closed | Remaining A4−A2-DZ |
| --- | --- | --- |
| 4K | 22.12% | +7.161 pp |
| 16K | 7.23% | +12.956 pp |

The observed outcomes fail the proposed 75% closure criterion.

However, I additionally calculated the direct threshold contrast:

$$
T=(Y_{\rm DZ}-Y_{A2})
-0.75(Y_{A4}-Y_{A2}).
$$

At 16K:

$$
T=-9.46\text{ pp},
\qquad CI_{95}=[-27.17,+8.24].
$$

The small sample leaves substantial statistical uncertainty.

**Ruling:** The simple deadzone explanation is weakened. The remaining gap cannot yet be uniquely assigned to exact-no-op memory, state geometry or dedicated query transport.

## 1.3 M2 — The strongest mechanism result survives

I independently aggregated all 80 replay records and calculated paired seed-level intervals for the nonpositive distractor-margin rate.

| Panel | A4−A3 difference in $P(m_{\rm other}\leq0)$ | Nominal 95% CI |
| --- | --- | --- |
| 4K standard | −0.664 pp | [−0.981, −0.347] |
| 16K standard | −1.201 pp | [−2.000, −0.402] |
| 4K contention | −1.914 pp | [−2.997, −0.831] |
| 16K contention | **−3.457 pp** | **[−4.705, −2.209]** |

This is strong corroboration of the lower-tail prediction.

Two corrections are required.

First, the [margin implementation](https://github.com/erzhu419/MEIS/blob/597f970587c09cad7e2596a85cf2e8626ca8c45b/remapkv/scripts/eval_margin_decomposition.py#L37-L64) measures <= 0. The reported quantiles are averages of seed-specific quantiles.

Second, the 16K contention no_correction results differ from the dossier:

| Arm | Mean $m_{\rm other}$ | Nonpositive rate |
| --- | --- | --- |
| A4 | −1.263 | 99.87% |
| A3 | −1.941 | 99.80% |
| A2 | −1.202 | 99.83% |
| A7 | −0.905 | 99.82% |

Almost every example fails without correction. Raw margin magnitude also depends on logit scale.

**Retain the lower-tail reliability finding. Withdraw the inference that this establishes a cleaner underlying A4 reader.**

## 1.4 M3 — Narrow closure only

The clean-context formula is correctly implemented in [the auxiliary loss](https://github.com/erzhu419/MEIS/blob/597f970587c09cad7e2596a85cf2e8626ca8c45b/remapkv/phase2_experiment.py#L145-L174).

The 48.42% outcome reproduces.

However, the 4K seed-13 reader mismatch also affects **M3 and M4's comparison with the original η=1 pilot**, beyond the disclosed M1 mismatch.

Restricting M3 to matched-reader seeds 11–12 changes the estimated degradation from −41.62 pp to **−22.56 pp**.

That remains damaging, but the catastrophic seed-13 result materially influences the headline.

M3 eliminates this particular auxiliary-loss rescue. Broader auxiliary-supervision explanations remain possible.

### Track 1 final disposition

**Sign off on experimental completion. Correct the manuscript before signing off on attribution.**

The original Gate-2 confirmation remains valid. These corrections concern subsequent diagnostic interpretation.

---

# 2. Stage 0A — Audit of the two architectural adaptations

## 2.1 Page-0 sink and all-28-layer adaptation

**ACCEPT.**

Keeping the sink visible, retaining native pre-RoPE query adaptation and using all 28 layers are reasonable engineering decisions.

The all-layer design also follows ATTUNER's placement more closely. ATTUNER adapts online queries throughout the Transformer while preserving cached artifact KV. [arxiv.org](https://arxiv.org/html/2609.36722v3?utm_source=chatgpt.com)

Three qualifications are necessary.

### A. The oracle experiment does not identify copy-head distribution

The [layer implementation](https://github.com/erzhu419/MEIS/blob/597f970587c09cad7e2596a85cf2e8626ca8c45b/remapkv/regime2/rope_adapter.py#L712-L740) leaves unadapted layers dense.

Consequently, the four-layer oracle experiment also changes the number of layers receiving forced-gold evidence. Its failure establishes that the tested four-layer configuration is insufficient.

It cannot establish that indispensable copying heads occupy all 28 layers.

### B. Resource parity has three separate meanings

Your parameter and online-adapter operation matching are excellent.

The complete adapter workload remains different.

| Nominal adapter FLOPs, 32 online tokens | 4K | 16K |
| --- | --- | --- |
| Static Q-LoRA | 44.04M | 44.04M |
| ReMapKV | 53.82M | 83.49M |
| ReMapKV overhead | **+22.2%** | **+89.6%** |

The 0.54% figure compares recurrent adapters only, consistent with the [resource checker](https://github.com/erzhu419/MEIS/blob/597f970587c09cad7e2596a85cf2e8626ca8c45b/remapkv/regime2/stage0a_runner.py#L110-L126).

The additional operations are small relative to full backbone computation. Report them separately, especially when reducing writer block size.

### C. A residual-control input confound remains

residual_recurrent and gdn_residual feed raw $x$ into _Read. ReMapKV and static Q-LoRA receive normalized $x$.

For the next matched comparison, give every adapter the same frozen normalized input:

$$
z_\ell=\operatorname{RMSNorm}_\ell(x_\ell).
$$

Then distinguish the intervention sites:

$$
\begin{aligned}
\text{Residual:}\quad &x'_\ell=x_\ell+D_\ell(z_\ell,M),\\
\text{Query:}\quad &q'_\ell=W_Qz_\ell+D_\ell(z_\ell,M).
\end{aligned}
$$

Retain native normalization after residual injection.

This removes an avoidable conditioning difference.

## 2.2 Disabling dense-teacher KL

**ACCEPT for target revision examples.**

A weak frozen teacher can actively discourage the desired revision behavior.

However, the current system is a matched **ATTUNER-style Q-LoRA baseline**. The original method uses independent artifact caches and full-prefill distribution distillation. Preserve this distinction in the manuscript. [arxiv.org](https://arxiv.org/html/2609.36722v3?utm_source=chatgpt.com)

Use supervised ground-truth training for preservation as well. Introduce preservation KL only after measuring whether the frozen teacher is actually competent on those queries.

---

# 3. Root-cause diagnosis — Constant $M$ remains unproven

## 3.1 The current intervention metric cannot prove constant state

This is the central mathematical correction.

From the [evaluation code](https://github.com/erzhu419/MEIS/blob/597f970587c09cad7e2596a85cf2e8626ca8c45b/remapkv/regime2/stage0a_runner.py#L349-L410), state_shuffle_delta is calculated as

$$
D_{\rm shuffle}
=
\frac1N\sum_i(Y_i-Y_i^{\rm swap}).
$$

It measures net paired-accuracy change.

| Canary | Original paired successes | Shuffled paired successes | Zero-state successes |
| --- | --- | --- | --- |
| 4K, 600 steps | 36/64 | 35/64 | 7/64 |
| 16K, 350 steps | 11/32 | 11/32 | 0/32 |

At 16K, two sets of eleven successful pairs could be entirely disjoint while producing the reported zero delta.

**The archived JSON cannot establish that zero predictions changed.**

Moreover, _Read contains a completely state-dependent correction. Setting $M=0$ removes the trained correction by construction. Recovery of sparse-frozen performance is expected.

The demonstrated phenomenon is:

> The trained adapter is important, while exchanging matched counterfactual states produces little net accuracy degradation.

At least four explanations remain compatible.

| Explanation | Diagnostic signature |
| --- | --- |
| Globally constant state | Low state variance across unrelated histories |
| Archive-specific state, revision-insensitive | High cross-history variance, low within-pair variance |
| Revision-sensitive state, reader ignores differences | Large $\Delta M$, small projected correction |
| Revision-sensitive correction, downstream redundancy | Large correction differences, similar routing or answers |

## 3.2 Mandatory diagnostic before another training run

For host representation $x$, the [current readout](https://github.com/erzhu419/MEIS/blob/597f970587c09cad7e2596a85cf2e8626ca8c45b/remapkv/regime2/rope_adapter.py#L470-L489) admits an exact fixed-input contrast:

$$
\Delta q_{\ell}^{C-R}
=
\gamma_\ell(x)O_\ell F_\ell
(M_C-M_R)p_\ell(x).
$$

Measure the following on saved checkpoints, or instrument the next canary if weights were not retained:

1. Within-pair versus cross-history $\|\Delta M\|_F$.
2. Writer admission on confirmed, rejected and filler blocks.
3. $\|\Delta M\|_F$ immediately after the directive and at query time.
4. Projected correction difference before and after BF16 addition.
5. Top-$K$ page-set changes and first-answer-token logit changes.
6. Actual greedy prediction flips, paired gains, paired losses and donor-answer redirection.
7. Replacement by a fixed training-set mean state and by a cross-history donor.

The most informative new intervention is:

$$
M_i\leftarrow\bar M_{\rm train}.
$$

If this preserves nearly all performance, the static-calibration explanation becomes substantially stronger.

## 3.3 Ruling on your three hypotheses

| Hypothesis | Ruling |
| --- | --- |
| Local-window accessibility supplies a shortcut | **Highly plausible** |
| BLOCK=32 destroys important directive information | **Plausible, requires measurement** |
| Single-path readout encourages common calibration | **Strong mathematical motivation** |
| Missing preservation supervision causes forgetting | **Highly plausible, consistent with M4** |
| A single 32×32 state is fundamentally inadequate | **Unsupported** |

There is no compelling capacity impossibility for remembering one of three active slots.

There is, however, a potential **retention problem**.

For identical subsequent delta writes in the two worlds,

$$
\Delta M_{t+1}
=
\Delta M_t(I-\alpha_t k_tk_t^\top).
$$

For unit keys,

$$
\|\Delta M_{t+1}\|_F^2
=
\|\Delta M_t\|_F^2-
\alpha_t(2-\alpha_t)\|\Delta M_tk_t\|_2^2.
$$

Therefore, subsequent filler writes can erase precisely the counterfactual distinction you need.

Moving directives farther away may make ReMapKV worse if admission remains indiscriminate. The identity assumes shared subsequent keys, values and gates. Actual contextualized states can introduce additional differences.

---

# 4. Three additional blockers before the next pilot

## P0-A — The canary panel is structurally unbalanced

This is independently reproducible from the [panel seed assignment](https://github.com/erzhu419/MEIS/blob/597f970587c09cad7e2596a85cf2e8626ca8c45b/remapkv/regime2/stage0a_runner.py#L269-L279) and [benchmark factor allocation](https://github.com/erzhu419/MEIS/blob/597f970587c09cad7e2596a85cf2e8626ca8c45b/remapkv/regime2/stage0a_benchmark.py#L200-L222).

$$
(99\times100000+16384)\bmod256=224.
$$

The 32-pair 16K canary covers design cells 224–255.

**Every example uses:**

- Gamma as the revision slot.
- Beta as the rejected slot in both worlds.
- The same rejected-notice template.

The 64-pair 4K canary covers cells 224–255 and 0–31, perfectly correlating three experimental factors.

The static lead comprises five pairs at 4K and two pairs at 16K. These remain useful exploratory observations.

Replace contiguous small panels with a balanced fractional factorial design or a complete 256-pair cycle. Randomize training presentation order independently of design-cell allocation.

## P0-B — The benchmark still permits semantic shortcuts

The repository's [independent v4.1 re-audit](https://github.com/erzhu419/MEIS/blob/597f970587c09cad7e2596a85cf2e8626ca8c45b/workflow/03_diagnosis/batch_006_r03_code/14_codex_regime2_v4_1_reaudit.md#L39-L58) explicitly returned **FAIL, P0=0, P1=5, P2=1**. Subsequent [triage downgraded those findings](https://github.com/erzhu419/MEIS/blob/597f970587c09cad7e2596a85cf2e8626ca8c45b/workflow/03_diagnosis/batch_006_r03_code/14_triage_v4_1.md#L15-L20).

I disagree with downgrading the semantic shortcut.

I independently extracted the word counts:

| Split | Confirmed notices | Rejected notices |
| --- | --- | --- |
| Train | 9, 17 | 12, 13 |
| Dev | 11, 17 | 13, 14 |
| Test | 8, 17 | 11, 13 |

Selecting the notice maximizing $|\text{word count}-13|$ identifies every confirmed directive in these templates.

There is no evidence yet that Qwen exploits this exact rule. Its existence compromises semantic attribution.

Additionally, the benchmark permanently assigns Alpha to control and Delta to the unrelated entity. The unrelated entity has only one relevant archive record.

**Required repairs:**

- Randomize slot roles independently.
- Cross confirmed and rejected semantics with matched surface lengths.
- Add unchanged multi-slot preservation queries.
- Include a genuinely superseded prior official binding.

The last point is particularly important. The current initial notice lists candidate slots. It does not establish an earlier confirmed active binding. The task principally measures authoritative selection among competing notices.

## P0-C — The route objective conflicts with remote-update retrieval

The current [training loss](https://github.com/erzhu419/MEIS/blob/597f970587c09cad7e2596a85cf2e8626ca8c45b/remapkv/regime2/stage0a_runner.py#L31-L48) pushes the same gold archive page at every adapted layer, KV group and answer position.

It also includes sink and local pages in its softmax, although [actual top-$K$ selection](https://github.com/erzhu419/MEIS/blob/597f970587c09cad7e2596a85cf2e8626ca8c45b/remapkv/regime2/rope_adapter.py#L211-L245) excludes them.

After moving the update remotely, this objective would penalize retrieving the update page itself.

It could artificially handicap the static baseline and manufacture the desired ReMapKV advantage.

**Fix this before Option A.**

Use a late-layer, eligible-remote-only top-$K$ inclusion loss:

$$
\mathcal L_{\rm route}
=
\frac{1}{|\mathcal J|}
\sum_{\ell,g,t\in\mathcal J}
\left[
\mu+S^{(-b^*)}_{\ell,g,t,(K)}
-S_{\ell,g,t,b^*}
\right]_+,
$$

where $S^{(-b^*)}_{(K)}$ is the $K$-th largest eligible competing score.

Initially use the final eight layers and $\mu=0.25$. Leave earlier layers free to retrieve directives. Include an answer-only ablation.

---

# 5. Recommended solutions and experiment authorization

## Option A — Remote updates with explicit static/dynamic decomposition

**Rank 1. Recommended.**

### A1. Remote benchmark construction

Place the complete directive page after the relevant candidate records, with at least 1,024 intervening tokens before the question.

Use matched near and far conditions, identical underlying records, randomized directive order, balanced slot identities and position strata.

### Does this create a genuine information barrier?

**No.**

Two facts prevent that conclusion:

1. Dense causal prefix prefill allows subsequent cached representations to encode earlier directives.
2. The online reader selects four remote pages independently per layer, KV group and token.

At 28 layers and two KV groups, that permits up to **224 page selections per online token**, including repeated selections.

A static adapter can retrieve the directive in one layer and the selected archive record in a later layer.

That is precisely the competitive comparison you want.

Add a separate causal diagnostic in which all historical KV outside the aligned directive page are held identical across worlds, including downstream filler KV. Then mask the directive page from online remote retrieval.

Under those controlled conditions, the static model receives identical inputs across worlds. With different required answers, deterministic paired success is necessarily zero.

Use this as an information-path sanity test only. Preserve ordinary dense-prefill remote updates as the primary comparison.

### A2. Use three oracle diagnostics

| Oracle | Visible remote pages | Purpose |
| --- | --- | --- |
| Copy oracle | Gold archive page | Verifies copying capability |
| Assisted oracle | Directive, gold and two distractors | Verifies joint attention compatibility |
| **Composition oracle** | Directive and all three candidate pages | Tests whether Qwen can resolve the binding without revealing the correct page |

Page zero and local tokens remain available in all cases.

The composition oracle is the most scientifically useful new diagnostic. Ensure its candidate-page set is identical across both worlds.

### A3. Writer and reader

Retain the 32×32 state and frozen layer-12 source.

My first writer ablation would use **learned attention pooling within 32-token blocks**, preserving the original number of state transitions:

$$
w_{bi}=
\operatorname{softmax}_{i\in b}
(a^\top\operatorname{RMSNorm}(h_i)),
\qquad
z_b=\sum_{i\in b}w_{bi}h_i.
$$

Compare against BLOCK=8 if the directive signal remains inadequate.

BLOCK=8 quadruples writer transitions. Under the current accounting, 16K ReMapKV adapter work would rise to approximately 202M FLOPs per request, versus 44M for static Q-LoRA.

For the reader, replace the pure-state bottleneck with:

$$
u_\ell=A_\ell z_\ell,
$$

$$
\boxed{
\Delta q_\ell =
B_\ell\left[
u_\ell+
\beta_\ell\sigma(g_\ell^\top z_\ell)
F_\ell M\,\operatorname{norm}(T_\ell u_\ell)
\right].
}
$$

Use the existing rank-seven projection factors. Initialize $B_\ell=0$, with nonzero internal projections and a fixed initial dynamic scale.

This adds a direct calibration path without requiring a second full adapter.

Crucially, $M=0$ now leaves a trained static pathway intact. The zero-state intervention becomes considerably more informative.

### A4. Preservation objective

Use identical training examples and objectives across arms.

I recommend 75% target queries and 25% unrelated preservation queries, balanced across worlds.

$$
\mathcal L=
0.75\mathcal L_{\rm revision}
+0.25\mathcal L_{\rm preserve}
+0.5\mathcal L_{\rm route}.
$$

Keep target KL disabled.

Use ground-truth preservation answers initially. Add teacher KL only on verified competent preservation examples as a separate experiment.

---

## Option B — Local-window preservation-constrained comparison

**Rank 2. Scientifically defensible.**

A static query adapter may be sufficient when notices remain locally available. It could nevertheless produce greater collateral damage during adaptation.

The current evidence is insufficient to establish that advantage. The 250-step comparison and 600-step comparison change both learning rate and training duration.

More importantly, the reported 95% unrelated accuracy comes from the early trained ReMapKV canary. The verification JSON does not establish a frozen unrelated baseline.

Measure that baseline first.

Construct a matched frontier over preservation weights:

$$
\lambda_{\rm preserve}\in\{0.25,0.5,1.0\}.
$$

Compare the maximum achieved revision accuracy subject to:

$$
\min(A_{\rm unrelated}^{C},
A_{\rm unrelated}^{R})\geq90\%.
$$

Require identical tuning budgets across architectures.

A reproducible advantage here supports a stronger preservation claim even if unconstrained static Q-LoRA remains competitive.

## Option C — Direct Stage 0B

**Rank 3. Defer.**

LongMemEval introduces another retrieval and context-selection problem, with the _S histories averaging roughly 115K Llama tokens. NoLiMa evaluates nonliteral retrieval ability. [GitHub](https://github.com/xiaowu0162/LongMemEval?utm_source=chatgpt.com)

Neither will cleanly diagnose an unresolved state-use failure.

Proceed there after establishing identifiable dynamic memory use under controlled natural-language conditions.

---

# 6. Exact next canary and kill-switches

## 6.1 First experimental authorization

Run a time-boxed 4K screening experiment across four GPUs.

| Arm | Configuration |
| --- | --- |
| C0 | Static Q-LoRA, rank 8 |
| C1 | Original pure-state ReMapKV, BLOCK=32 |
| C2 | Static + dynamic ReMapKV, BLOCK=32 mean pooling |
| C3 | Static + dynamic ReMapKV, BLOCK=32 learned pooling |

All four receive the revised remote benchmark, corrected routing objective and preservation mixture.

| Setting | Lock |
| --- | --- |
| Training | 250 steps |
| Effective batch | Four worlds |
| LR | $10^{-3}$ |
| Evaluation | 64 balanced development pairs |
| Seed | Fresh diagnostic seed |
| Precision | Existing BF16 configuration |
| Selection | Fixed final checkpoint |

Treat 15 minutes as a scheduling target. The revised evaluation cost has not yet been measured.

This is an engineering screen. Restore residual and GDN competitors before making comparative scientific claims.

## 6.2 Replace the inadequate preservation gate

The current implementation computes:

$$
D_{\rm unrelated}=100(A_C-A_R).
$$

Your 16K ReMapKV has:

$$
100(0.3125-0.46875)=-15.625\text{ pp}.
$$

This passes the existing $\leq2$ pp condition despite severe forgetting.

Require all three:

$$
\begin{aligned}
\min(A_C,A_R)&\geq0.90,\\
|A_C-A_R|&\leq0.02,\\
A_{\rm frozen}-\min(A_C,A_R)&\leq0.02.
\end{aligned}
$$

Use an independently measured frozen preservation reference. Apply the strict criteria to adequately sized pilot panels.

## 6.3 Correct the state-use gate

The [current gate](https://github.com/erzhu419/MEIS/blob/597f970587c09cad7e2596a85cf2e8626ca8c45b/remapkv/regime2/stage0a_runner.py#L689-L713) requires shuffle degradation to remove half the advantage over the strongest competitor.

When that advantage is nonpositive, its state criterion passes automatically.

For the revised architecture define:

$$
D_{\rm dyn}=Y_{\rm full}-Y_{M=0},
$$

$$
D_{\rm cf}=Y_{\rm full}-Y_{\rm paired\ swap}.
$$

Require positive state benefit independently of competitor ranking.

### Proposed prospective screening thresholds

| Metric | 250-step 4K screen | 600-step 4K / 16K follow-up |
| --- | --- | --- |
| Copy oracle | ≥85% | ≥85% |
| Composition oracle | ≥60% | ≥70% |
| Dynamic-state benefit | ≥3 pp | ≥5 pp |
| Counterfactual shuffle cost | ≥3 pp | ≥5 pp and ≥50% of dynamic benefit |
| Actual donor-state prediction changes | ≥10% | ≥15% |
| Unrelated accuracy, both worlds | ≥80% | ≥90% |
| Gap versus static Q-LoRA | ≥−5 pp | ≥0 pp at 4K, ≥+3 pp at 16K |
| Evidence-removed accuracy | ≤1% | ≤1% |
| Prefix mutation | Zero | Zero |

These are proposed new development gates. They require prospective registration.

For the second screen, use two fresh seeds and balanced 256-pair panels. Restore GDN and matched recurrent residual controls.

For the eventual 24-shard pilot, preserve the original three-seed comparative confidence requirements and strengthen preservation and state-use requirements as above.

## 6.4 Honest stop-loss

**Stop frozen-1.5B transfer development in its present form** if, after the corrected benchmark and two-seed follow-up:

- Both hybrid readouts remain effectively interchangeable with training-mean state or shuffled state.
- Dynamic-state benefit remains below two points at both lengths.
- Static Q-LoRA wins at matched preservation and eligible resource budgets.
- The composition oracle succeeds, excluding reader incompetence as the dominant explanation.

If the composition oracle fails, diagnose the task and reader before rejecting the architecture.

If state dependence becomes strong but static Q-LoRA remains superior, report an honest negative transfer result. The synthetic Gate-2 paper remains viable within its demonstrated scope.

---

# Final Senior Area Chair assessment

The most important discovery in Turn 8 is the parallel between M4 and Stage 0A.

In both regimes, optimizing successful remote retrieval can coexist with the destruction of an independently valuable capability.

That suggests a potentially stronger research question:

> Can editable recurrent query transport improve counterfactual retrieval while preserving the pretrained reader's existing functionality under a fixed adaptation budget?

This is sharper, more falsifiable and harder for a static adapter to dismiss than another unconstrained retrieval leaderboard.

**Final authorization**

- **GO** — Correct the Track 1 reporting discrepancies.
- **GO** — Instrument actual state dependence and repair the benchmark.
- **GO** — Run the four-arm Option A screening experiment.
- **HOLD** — Existing 24-shard pilot.
- **HOLD** — Stage 0B, 3B scaling and A6.

One final provenance correction: core.py changed relative to Turn 7 through the opt-in GDN deadzone helper. Its original default behavior remains intact. Describe it as unchanged during the Regime 2 implementation window.

**Do not abandon pretrained transfer yet. You have identified a serious diagnostic failure, but the available experiments have not established a fundamental architectural failure.**

ChatGPT 可能会出错。请核查重要信息。
