19_optionA_screen_diagnosis_turn9.md文档18_codex_regime2_v5_1_audit.md文档

Please respond strictly in **English**.

**Turn-9 Milestone Review — Regime 2 Stage 0A v5.1 (Turn-8 Option A 4-Arm 4K Screening Diagnosis & Strategic Fork)**

- **Repository / Branch / Pushed HEAD**: `https://github.com/erzhu419/MEIS` · branch `meis-v2-concentric-kv` · pushed HEAD `d60f5e7b340acdc0a1b119d552165a0a1a35a0ed` (code commit `852b7a8`, Track 1 manuscript corrections committed in `fa27cda`, official 64-pair 4K verify JSON, all 4 screening JSONs, and read-only audit/triage reports all pushed to GitHub).
- **Attached Files**:
  1. `19_optionA_screen_diagnosis_turn9.md` — full Stage 0A v5.1 build/audit summary, rendered `seed 77` 4K `dev` pair-0 excerpt, complete 4-arm 4K screening table (`C0..C3`, 250 steps, `B=4`, `lr=1e-3`, `preserve=0.25`, `seed 77`, 64 balanced dev pairs) scored against every Turn-8 §6.3 kill-switch and §3.2 state-dependence diagnostic, and 3 concrete strategic paths.
  2. `18_codex_regime2_v5_1_audit.md` — independent read-only Codex `gpt-6.3-astra @ ultra` audit of `8c433e1..852b7a8` (mechanical/math/routing/diagnostic checks PASS; `P0-1` `"and"` lexical cue + `P1-1..4` transparently logged as screen-only exemptions and mandatory v5.2 prerequisites).

### Headline Result & Smoking-Gun Telemetry
- **Preservation & late-layer routing worked**: `unrelated` accuracy jumped from `9%–33%` (v4.1) to `92.2%/93.8%` (`C0`), `90.6%/89.1%` (`C2`), and `87.5%/87.5%` (`C3`), while headline `both_worlds_exact` jumped from `3.1%` (frozen) to `64.1%–70.3%` (`> composition_oracle = 59.4%` dev / `67.2%` test).
- **ALL 3 stateful arms FAILED every Turn-8 §6.3 dynamic state-use kill-switch**, with two smoking-gun causes directly measured by §3.2 telemetry:
  1. **`C2 (remapkv_hybrid)` & `C3 (remapkv_hybrid_attn)` — Permanent `deadzone_gate(tau=0.4)` Extinction**: `writer_admission_mean_{archive,directive,filler} = 0.0000000`, `mean_M_frob = 0.998 / 1.000` (only constant sink Block 0 wrote!), `within_pair_delta_M = 0.0`, `cross_history_delta_M = 0.0`, `paired_swap_pred_flips = 0/128`, `mean_state_delta = 0.00 pp`, and `C3 (M=0)` actually rose to `73.44%` (`D_dyn = -3.125 pp`).
  2. **`C1 (remapkv` pure-state) — Constant-`M` (`M = M_mean`) Equilibrium Despite Open Writer & `73.2%` Retention**: writer stayed open (`arch=0.697, dir=0.700, fill=0.406`, `||M||_F = 4.154`) and retained `73.2%` of post-directive `||ΔM||_F` to query time (`0.01059 -> 0.00753`, falsifying filler erasure!), YET `within_pair_delta_M_rel = 0.181%`, `mean_state_both_worlds_exact = 67.19% == 67.19%` (`mean_state_delta = 0.00 pp`), `cross_donor = 67.19%`, `D_cf = -1.56 pp`, `paired_swap_pred_flips = 2/128 (1.56%)`, `donor_redirects = 0/128`.
- **Structural Mechanism**: Confirming Turn-8 §5.A1, un-evicted 28-layer × 2-KV-group × `top_k=4` sparse KV attention (224 lookups/token) lets a static Q-LoRA adapter solve remote directives via 2-hop multi-layer sparse routing (`loss -> 0.002–0.007`), giving gradient descent zero incentive to compress counterfactual directives into recurrent state `M`.

### What We Need From You in Turn-9
1. **Audit our mechanistic attribution**: verify against pushed `d60f5e7` whether any subtle bug or alternative explanation was missed.
2. **Issue an explicit GO / STOP ruling across the 3 concrete paths in Section 3**:
   - **Path 1**: True information-barrier / **KV-evicted ephemeral update regime** (online sparse attention can only attend to immutable static archive KV + prior `init_page` + local window, while evicted update directives live ONLY in `M`, with Turn-8 §5.A1 causal filler-KV control) + deadzone-free (`tau=0` / smooth gate) `PrefixWriter` 15-min falsification probe first.
   - **Path 2**: Keep un-evicted KV, fix deadzone extinction, and push tighter `top_k=1` / `16K` / writer resolution.
   - **Path 3**: Invoke Turn-8 §6.4 **honest stop-loss** on frozen-1.5B pretrained transfer now (optionally preserving 1 clean v5.2 negative-transfer confirmation) and pivot remaining compute toward Gate 3 (`A6` two-shell concentric ReMapKV on native Phase II) or manuscript preparation.
3. **Exact Next-Step Spec & Kill-Switches**: Give exact protocol, anti-cheating guards, and whether v5.2 audit repairs (`P0-1`, `P1-1..4`) should precede or follow any Path-1 falsification probe.

# Turn-9 adversarial ruling — ReMapKV Stage 0A v5.1

## Executive verdict

**CONDITIONAL GO — Authorize Path 1 as a controlled mechanism falsification experiment, following the v5.2 repairs. Stop further optimization of the existing un-evicted architecture until this experiment resolves the strategic question.**

| Decision | Ruling |
| --- | --- |
| Phase I and conditional Gate 2 | **PASS preserved** |
| Track 1 manuscript corrections | **Accepted** |
| Stage 0A v5.1 engineering screen | **Informative negative result** |
| Dynamic recurrent state contribution | **Failed** |
| Permanent writer extinction attribution | Insufficient evidence |
| Path 1 — Information-isolated ephemeral updates | **GO after repairs** |
| Path 2 — Tighter un-evicted sparse routing | **HOLD** |
| Path 3 — Immediate termination of pretrained transfer | **Premature** |
| 24-shard pilot, Stage 0B, 3B scaling | **HOLD** |
| Gate 3 A6 | **DEFER** |

The central scientific question has changed. You now need to establish whether a learned recurrent state can **transport a genuinely necessary counterfactual binding into a frozen pretrained reader**.

One carefully controlled experiment can answer that feasibility question. It cannot establish an architectural advantage unless the competing methods receive equivalent access to the update information.

---

# 1. Independent audit and mechanistic attribution

I inspected both attachments, verified their Git blobs against [pushed HEAD d60f5e7](https://github.com/erzhu419/MEIS/commit/d60f5e7b340acdc0a1b119d552165a0a1a35a0ed), independently parsed all four [screening JSONs](https://github.com/erzhu419/MEIS/tree/d60f5e7b340acdc0a1b119d552165a0a1a35a0ed/remapkv/runs/regime2_stage0a/screen_v5_1_4k_s77) and the verification JSON, and reviewed the pinned benchmark, writer, reader, training and intervention implementations.

Both frozen-file hashes reproduce correctly. The [Track 1 corrections](https://github.com/erzhu419/MEIS/blob/d60f5e7b340acdc0a1b119d552165a0a1a35a0ed/workflow/03_diagnosis/batch_006_r03_code/06_track1_mech_pack_summary.md) address the material Turn-8 discrepancies.

I also independently executed the pinned benchmark's CPU tokenizer fixture to investigate additional shortcuts. I did not rerun pretrained CUDA training or independently inspect trained model weights.

## 1.1 The central negative result is genuine

The archived counts reconcile.

| Metric | C0 static | C1 pure | C2 hybrid | C3 hybrid-attention |
| --- | --- | --- | --- | --- |
| Paired correct | 41/64 | 43/64 | 45/64 | 45/64 |
| Zero-state correct | — | 2/64 | 44/64 | **47/64** |
| Counterfactual-state correct | — | 44/64 | 45/64 | 45/64 |
| Panel-mean state correct | — | 43/64 | 45/64 | 45/64 |
| Prediction flips | — | 2/128 | 0/128 | 0/128 |
| Donor redirects | — | **0/128** | **0/128** | **0/128** |

The learned dynamic state contributes no demonstrated beneficial counterfactual redirection in any arm.

One wording correction is necessary. C1 technically passes the numerical $D_{\rm dyn}$ threshold with +64.06 pp. Its pure-state architecture makes this intervention remove the entire adapter. Consequently, that result has little mechanistic specificity.

All three arms fail the **joint dynamic-state-use requirement**.

### Additional statistical finding

I reconstructed mutually exclusive failure categories from the published marginals.

| Failure category | C0 | C1 | C2 | C3 |
| --- | --- | --- | --- | --- |
| Control-only failure | 15 | 12 | 12 | 12 |
| Revision-only failure | 6 | 5 | 6 | 6 |
| Both worlds fail | 2 | 4 | 1 | 1 |

The four-pair C2/C3 improvement over C0 comes entirely from three fewer control-only failures and one fewer joint failure.

**There is no improvement in revision-only failure count.**

Even the most favorable possible pairing of the four net successes would yield a two-sided exact McNemar $p=0.125$. A one-seed development screen cannot establish superiority here.

Your refusal to attribute the headline advantage to dynamic memory is correct.

## 1.2 C2/C3 — Writer extinction is observed, but its origin remains unresolved

I agree with the following narrower conclusion:

> At the final evaluated checkpoint, C2 and C3 produce effectively constant recurrent matrices across the measured development panel, with zero admission on the monitored content regions.

I disagree with the stronger statement that only Block 0 wrote throughout training and that AdamW permanently killed the writer.

The [admission instrumentation](https://github.com/erzhu419/MEIS/blob/d60f5e7b340acdc0a1b119d552165a0a1a35a0ed/remapkv/regime2/stage0a_runner.py#L432-L462) excludes:

- Both 32-token blocks belonging to the 64-token sink page.
- Blocks covering the initial binding.

Therefore, the reported zero admissions do not uniquely identify Block 0.

The Frobenius norms near one are consistent with a single saturated rank-one write. They do not establish that history.

Furthermore, for

$$
\alpha(\ell)=
\max\left(0,\frac{\sigma(\ell)-0.4}{0.6}\right),
$$

the zero-gradient region begins at

$$
\ell\leq\operatorname{logit}(0.4)
=-0.405465.
$$

A closed candidate receives zero direct admission gradient. Shared writer parameters can still move through other examples and active blocks. Permanent extinction requires longitudinal evidence.

There is another optimization issue. The [readout initializes its output projection to zero](https://github.com/erzhu419/MEIS/blob/d60f5e7b340acdc0a1b119d552165a0a1a35a0ed/remapkv/regime2/rope_adapter.py#L549-L579). At initialization, the writer receives zero gradient through that projection. The static and dynamic pathways subsequently compete under very different optimization conditions.

**Mandatory instrumentation for v5.2:** record every block's pre-gate logit, admission, active fraction, writer gradient norm, static correction norm and dynamic correction norm at steps $0,1,5,10,25,50,100,250$.

## 1.3 C1 — Functionally static, mathematically nonconstant

The measured cross-history variation is approximately

$$
\frac{0.19256}{0.007528}=25.58
$$

times the within-pair variation.

C1 therefore carries appreciably more information about the overall history than about the particular binding revision.

It also produces nonzero projected differences and two prediction flips. Strict $M=M_{\rm mean}$ is false.

The defensible interpretation is **functional interchangeability for the current accuracy endpoint**, accompanied by insufficient revision-sensitive information.

### Filler erasure remains partially unresolved

The reported 73.23% retention is the mean of per-pair ratios. The ratio of means is approximately 71.09%. Both are legitimate but distinct summaries.

More importantly, the [causal suffix prefill](https://github.com/erzhu419/MEIS/blob/d60f5e7b340acdc0a1b119d552165a0a1a35a0ed/remapkv/regime2/rope_adapter.py#L789-L806) allows post-directive filler representations to encode the directive again.

Thus the measured final difference may include both retention and reinjection.

Run a common-future crossover:

$$
M_C^{\rm end}=F_{\rm common}(M_C^+),
\qquad
M_R^{\rm end}=F_{\rm common}(M_R^+),
$$

using identical post-directive writer inputs.

This measures survival of the originally written distinction more directly.

## 1.4 Static two-hop routing is plausible, not yet demonstrated

The 28-layer architecture certainly has enough routing opportunities.

However, the current telemetry cannot establish the specific sequence of early directive retrieval, residual resolution and late archive retrieval.

The [trace implementation](https://github.com/erzhu419/MEIS/blob/d60f5e7b340acdc0a1b119d552165a0a1a35a0ed/remapkv/regime2/stage0a_runner.py#L234-L257) records top-$K$ selections for the first answer prediction. C0 does not receive that trace.

Alternative explanations include:

1. Direct retrieval of the directive followed by archive lookup.
2. Reading directive information propagated into downstream filler KV.
3. Mixtures of direct and indirect retrieval across layers.
4. Exploitation of remaining benchmark regularities.

Also, last_train_loss is the final four-world minibatch loss, as implemented at [lines 355–381](https://github.com/erzhu419/MEIS/blob/d60f5e7b340acdc0a1b119d552165a0a1a35a0ed/remapkv/regime2/stage0a_runner.py#L355-L381). It establishes neither convergence nor the trajectory that produced gate extinction.

**Call this a static-sufficient equilibrium hypothesis.** Establish the actual retrieval pathway with intervention experiments.

---

# 2. Additional blockers discovered in v5.1

## P0-A — Fixing and alone will leave perfect shortcuts

I independently reproduced the reported lexical shortcut and found two additional deterministic rules using the pinned [F3a templates](https://github.com/erzhu419/MEIS/blob/d60f5e7b340acdc0a1b119d552165a0a1a35a0ed/remapkv/regime2/stage0a_benchmark.py#L119-L152).

Using the repository's TinyTokenizer fixture, seed 77, 4K:

| Single-world selection rule | Train | Dev | Test |
| --- | --- | --- | --- |
| Select according to presence of and | 64/64 | 64/64 | 64/64 |
| Select according to presence of active or valid | **64/64** | **64/64** | **64/64** |
| Select according to the position of now | **64/64** | **64/64** | **64/64** |

These rules require no understanding of confirmation versus rejection.

The regularities follow directly from the English templates. Native Qwen-tokenizer verification should be repeated after repair.

### Required replacement

Use structurally symmetric clauses, for example:

> Project Brass reviewed Locker Torrent and Locker Meteor. The first proposal was approved. The second proposal was rejected.

Independently randomize:

- Candidate mention order.
- Which candidate receives approval.
- Order of the approval/rejection statements.
- Relational wording and grammatical structure.

Include variants where rejection precedes approval with identical connective vocabulary and punctuation structure.

Run shortcut regression tests on anonymized vault mentions, lexical counts, punctuation, clause boundaries and function-word positions. Preserve meaningful authorization semantics.

## P0-B — The existing task permits a single global register

The [generator](https://github.com/erzhu419/MEIS/blob/d60f5e7b340acdc0a1b119d552165a0a1a35a0ed/remapkv/regime2/stage0a_benchmark.py#L315-L325) always places the target project first in the prior statement and updates only that project.

A model could learn:

$$
M\approx\text{the current replacement vault}.
$$

It could answer preservation queries by recognizing the other project.

Even successful Path-1 performance would initially establish single-update transport. Demonstrating associative revision requires at least two independently updated entities, randomized order, and queries to either entity.

Include that test before making a positive architectural claim.

## P1 — The original screen misses its own composition prerequisite

All four smoke JSONs report verified=false. The development composition oracle achieved $38/64$, while the registered 60% threshold requires $39/64$.

The separate test result of $43/64$ cannot substitute for the development result.

The screen remains a valuable engineering diagnosis. It cannot constitute the clean prospective falsification originally requested.

The trained adapters exceeding the frozen composition oracle is not paradoxical. Forced page selection evaluates a different, frozen reader and does not provide a mathematical upper bound.

---

# 3. The decisive mathematical issue with Path 1

## A true information barrier makes several proposed success metrics tautological

Let $X$ contain every decoder-visible input, including the historical KV, accessible indices, positions, masks and question.

Under exact eviction:

$$
X_C=X_R=X,\qquad a_C\neq a_R.
$$

For deterministic decoding, define

$$
p_C=f(X,M_C),\qquad p_R=f(X,M_R).
$$

### Proposition 1 — Static paired accuracy must equal zero

Any state-blind deterministic reader satisfies

$$
f(X)=p
$$

in both worlds. Therefore,

$$
\boxed{Y_{\rm static}=0.}
$$

The same result holds for zero state and any fixed mean state.

Consequently,

$$
\boxed{D_{\rm dyn}=Y_{\rm full}.}
$$

### Proposition 2 — State exchange necessarily exchanges predictions

Under identical decoder-visible inputs,

$$
p_{C\leftarrow R}=p_R,\qquad
p_{R\leftarrow C}=p_C.
$$

Thus

$$
D_{\rm cf}
=
Y_{\rm full}-Y_{\rm reversed},
$$

where $Y_{\rm reversed}$ counts pairs originally predicting both opposite-world answers.

Every correctly solved pair necessarily contributes two flips and two donor redirects.

Therefore,

$$
P(\mathrm{flip})\geq Y_{\rm full},
\qquad
P(\mathrm{redirect})\geq Y_{\rm full}.
$$

**These identities are excellent implementation invariants. They provide no independent evidence of architectural superiority.**

A Path-1 paper claiming victory simply because ReMapKV beats an information-deprived static Q-LoRA would be vulnerable to immediate rejection.

### Additional anti-leak invariant

There is also a useful training-loss check.

With distinct four-digit codes, consider their first differing digit. The teacher-forced prefixes are identical up to that position.

For a state-blind model,

$$
-\frac12(\log p_a+\log p_b)\geq\log2.
$$

Consequently, the four-token mean target loss satisfies

$$
\mathcal L_{\rm target}\geq\frac{\log2}{4}
\approx0.17329.
$$

Under the current 75/25 supervised mixture and nonnegative auxiliary losses:

$$
\boxed{
\mathcal L_{\rm total}\geq0.129965
}
$$

for an equally weighted, complete paired batch with identical visible inputs and deterministic state-blind computation.

A lower C0 loss under the exact eviction protocol should trigger immediate investigation.

---

# 4. Strategic paths — Explicit ruling

| Path | Ruling | Reason |
| --- | --- | --- |
| **1. Evicted ephemeral updates** | **GO — bounded feasibility experiment** | Highest information gain about the interface and writer |
| **2. Un-evicted, tighter routing** | **HOLD** | Cannot distinguish writer incapacity from continued static sufficiency |
| **3. Immediate pretrained termination** | **DEFER ONE EXPERIMENT** | The previous stop-loss conditions have not been fully exercised |

Reducing $K=4$ to $K=1$ still leaves 56 layer-group retrieval opportunities per online token. Dense causal prefill also remains available.

The strongest justification for Path 1 is causal identification. A realistic deployment niche would require additional evidence against practical storage alternatives.

---

# 5. Exact Path-1 protocol

## 5.1 Repair v5.2 first

**Complete all five P0/P1 repairs before the next interpreted experiment.**

| Finding | Required disposition |
| --- | --- |
| P0-1 lexical shortcuts | Expand repair to the three independently demonstrated rules |
| P1-1 archive-half bias | Randomize layouts without forced opposite halves |
| P1-2 mean state | Fixed 32 training pairs, selected independently of evaluation |
| P1-3 screening evaluator | Dedicated gate, per-arm trained redaction, explicit competence checks |
| P1-4 resource metadata | Fail closed on missing or inconsistent recurrent request budgets |

Also add per-block admission telemetry covering the sink and initial binding.

The existing benchmark and JSONs should remain immutable. Introduce an explicitly versioned v5.2_evicted protocol.

## 5.2 Exact causal KV construction

The cleanest design uses two prefill branches.

### Branch A — Decoder-visible archive

Construct a common counterfactual-neutral prefix:

$$
X_{\rm safe}=[A,I,F_1,N,F_2],
$$

where:

- $A$ is the immutable archive.
- $I$ is the prior binding.
- $F_1,F_2$ are identical filler regions.
- $N$ replaces the complete directive page with neutral, equal-width content.

Prefill this prefix once.

Use its identical KV tensors for both worlds.

Allow online access to the sink, archive region, prior and local window. Exclude the directive page before page ranking, routing loss and fine attention.

Preserve original RoPE positions. Do not compact historical positions after eviction.

### Branch B — Writer observations

Construct:

$$
X_w^{\rm writer}
=
[A_{\rm redacted},I,F_1,U_w,F_2],
\qquad w\in\{C,R\}.
$$

Redact archive payload digits before writer prefill. Retain entity and vault identities.

The writer observes the genuine directive through frozen layer-12 representations. It receives no oracle event flags, target-page IDs, answer codes or question tokens.

For the primary isolation experiment, use identical neutral post-directive writer features in both worlds. This separates retained state from repeated contextual reinjection.

Discard the writer branch's KV after constructing $M_w$.

Decode using:

$$
\hat y_w=f(X_{\rm safe},M_w).
$$

This dual-prefill implementation is a causal diagnostic. Charge both passes if later reporting execution cost.

### Mandatory anti-cheating assertions

1. Identical decoder-visible KV hashes across worlds, including every layer.
2. Identical question token IDs, positions, masks and eligible page sets.
3. No actual directive KV entering page scores, fine attention or the online cache.
4. Fresh online KV for every intervention.
5. Zero paired success for C0, zero-state and fixed-state controls.
6. Exact exchange of generated predictions under paired-state interchange.
7. No original numeric payloads available to the writer.

Any violation produces INVALID, independently of accuracy.

## 5.3 Stronger evidence-dependence tests

The [current redaction experiment](https://github.com/erzhu419/MEIS/blob/d60f5e7b340acdc0a1b119d552165a0a1a35a0ed/remapkv/regime2/stage0a_runner.py#L582-L595) rebuilds the writer state after redaction.

Add two interventions with the original state held fixed:

- Remove archive payloads and require original-answer accuracy to collapse.
- Independently resample all archive codes and require the output to follow the new mapping.

The second test is particularly valuable. A memorized answer cannot pass a fresh random rebinding intervention reliably.

---

# 6. PrefixWriter repair — Minimal changes first

## 6.1 Smooth gate

**Use a smooth gate. Reject straight-through estimation for the first probe.**

A plain $\tau=0$ implementation is reasonable, although it changes the initial gate magnitude.

At zero logit, the original gate produces:

$$
\alpha_{\rm old}(0)=\frac{0.5-0.4}{0.6}=\frac16.
$$

A magnitude-matched smooth replacement is:

$$
\boxed{\alpha_{\rm smooth}(\ell)=\sigma(\ell-\log5).}
$$

This retains $\alpha(0)=1/6$ and provides nonzero mathematical derivatives throughout the finite-logit domain.

Apply it consistently in both the [Sherman–Morrison execution path](https://github.com/erzhu419/MEIS/blob/d60f5e7b340acdc0a1b119d552165a0a1a35a0ed/remapkv/regime2/rope_adapter.py#L371-L395) and Cholesky path.

Include gate configuration in CUDA Graph specialization or clear captured graphs when settings change.

Monitor numerical saturation explicitly.

## 6.2 Writer granularity

**Start with BLOCK=32.**

Changing block size simultaneously with information availability, gate shape and supervision would make causal interpretation unnecessarily difficult.

The escalation order should be:

1. BLOCK=32, matched smooth gate, end-to-end supervision.
2. BLOCK=8 if directive encoding remains weak.
3. Learned intra-block pooling if smaller blocks improve encoding but increase cost excessively.
4. Auxiliary writer supervision only as a separately labeled diagnostic upper bound.

Keep the existing hybrid query readout and native pre-RoPE placement.

Do not force state use through an artificial state-shuffle penalty. The information barrier already creates the necessary task incentive.

---

# 7. Exact next experiment authorization

## 7.1 Four-GPU factorial canary

Use the existing C2 hybrid architecture throughout this first factorial.

| Arm | Directive KV | Gate | Purpose |
| --- | --- | --- | --- |
| E0 | Retained | Original hard gate | Repaired benchmark reference |
| E1 | Retained | Smooth | Isolates gate repair |
| E2 | Evicted | Original hard gate | Isolates information necessity |
| **E3** | **Evicted** | **Smooth** | **Primary feasibility candidate** |

Also execute the inexpensive state-blind integrity controls.

| Setting | Lock |
| --- | --- |
| Backbone | Frozen Qwen2.5-1.5B-Instruct |
| Length | 4,096 |
| Training seed | 78 |
| Training | 250 steps |
| Effective batch | Four worlds |
| Learning rate | $10^{-3}$ |
| Routing | Last eight layers, eligible-page hinge, $K=4$ |
| Writer | Layer 12, BLOCK=32, $32\times32$ |
| Preservation weight | 0.25 |
| KL | 0 |
| Evaluation | 64 fresh balanced development pairs |
| Checkpoint | Fixed final step |

Treat 15 minutes as a scheduling target. Dual prefill and additional diagnostics may increase runtime.

The factorial answers a useful mechanistic question:

| Outcome | Interpretation |
| --- | --- |
| E1 and E3 acquire useful state | Hard gating was a major obstacle |
| Only E3 acquires useful state | Static accessibility and hard gating interact |
| E2 and E3 acquire useful state | Information necessity dominates |
| Neither evicted arm learns | Writer resolution, optimization or pretrained interface remains limiting |

## 7.2 Prospective feasibility kill-switches

These are new thresholds for the evicted-information experiment. Keep them separate from the original un-evicted Stage 0A gate.

| Metric | Required result |
| --- | --- |
| Accessible-directive copy oracle | ≥55/64 |
| Accessible-directive composition oracle | ≥39/64 |
| E3 paired exact accuracy | **≥26/64 (40.625%)** |
| E3 relative to retained E1 | ≥60% of E1 paired accuracy |
| Counterfactual shuffle cost | ≥13 net pairs |
| Actual donor redirects | ≥39/128 |
| Unrelated preservation | ≥52/64 in each world |
| Fixed-state paired accuracy | Exactly 0 |
| Prediction permutation under paired swap | 128/128 exact |
| Fixed-state archive redaction | ≤1/128 original answers |
| Fresh-payload rebinding | ≥85% of original paired accuracy |
| Historical KV mutation | Zero |

The two oracle checks are performed with directive access as independent competence diagnostics. They must not feed the evicted experimental arms.

The shuffle and redirect criteria are consistency checks under the exact barrier. Absolute paired accuracy and fresh-payload rebinding carry the substantive feasibility evidence.

### If E3 fails

Permit exactly one rescue experiment:

- BLOCK=8.
- Same smooth gate and architecture.
- Same data construction and training budget.
- One fresh diagnostic seed.
- Instrument directive admission, post-directive state separation and fixed-input query displacement.

Before declaring a scientific bottleneck, verify that the implementation can overfit a small controlled training panel and that an explicitly supplied correct binding can steer the reader.

If those controls fail, the experiment is diagnostically inadequate.

If those controls pass and both end-to-end evicted experiments fail, **stop investment in the present frozen-1.5B interface**.

That would establish a practical negative result under the evaluated optimization budget. It would not constitute an impossibility theorem.

---

# 8. What a successful Path 1 would still need to prove

The strongest reviewer objection to Path 1 is simple:

> Why store a learned 32×32 matrix when the system could retain the original update?

An 18-token notice requires approximately 72 bytes as int32 token IDs. Your FP32 $M$ alone consumes 4,096 bytes, and $M+G$ consumes 8,192 bytes.

Raw-token replay has a recomputation cost, but it is a serious competing design.

Before escalating to Stage 0B, require comparisons against:

1. **Static Q-LoRA plus retained update-token replay**, where raw retention is permitted.
2. **A learned fixed-width update-summary vector** with the same writer observations.
3. **Matched recurrent residual adaptation** with identical information access.
4. **Matched GDN memory** with identical information access.

Then introduce two or more independently updated projects, interleaved revisions, unrelated queries and increasing numbers of discarded updates.

The intended value proposition becomes substantially more compelling when fixed-size state summarizes a growing update stream.

For that follow-up, I would require at least two fresh seeds, 256 paired examples per length, and a positive advantage over the strongest equally informed learned-memory control before authorizing the full pilot.

---

# Final Senior Area Chair assessment

I would preserve the existing Phase-II manuscript trajectory while conducting Path 1.

The strongest established result remains that dedicated recurrent query transport improves fixed-budget retrieval reliability in the native, jointly calibrated synthetic architecture.

The pretrained screen reveals a potentially publishable boundary condition:

> When a pretrained sparse reader retains direct access to revision evidence, static query adaptation can achieve high retrieval accuracy while an additional recurrent state becomes functionally redundant.

A successful evicted-update experiment would complement that finding by identifying when recurrent transport becomes useful.

A failed experiment would justify a disciplined negative-transfer boundary and a manuscript pivot.

**Final authorization**

- **GO** — v5.2 audit repairs, including expanded lexical controls.
- **GO** — One four-arm information-availability × gate-shape factorial.
- **GO conditionally** — One BLOCK=8 rescue if necessary.
- **HOLD** — Path 2, the 24-shard pilot, Stage 0B and 3B scaling.
- **DEFER** — Gate 3 until a learnable compositional positive control exists.

**Do not spend another large training budget trying to persuade a model to use information it can already retrieve elsewhere. First determine whether it can transport that information when doing so is necessary.**

ChatGPT 可能会出错。请核查重要信息。
