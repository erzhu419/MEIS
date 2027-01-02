03_web_turn3_dossier.md文档02_w1b_scoreboard.md文档05_plan_fidelity_and_integrity_audit(20270102-103854).md文档

[Repository Context: Repo: [https://github.com/erzhu419/MEIS](https://github.com/erzhu419/MEIS) | branch: meis-v5-hegel-attention | commit: 34558f87fa3b6af5cce5cbb98c7a80e403519b0a | verified: https://github.com/erzhu419/MEIS/commit/34558f87fa3b6af5cce5cbb98c7a80e403519b0a]

[MEIS v5 — Turn 3 Delta Update on Canonical Thread meis-v5-hegel-attn-gpt]

Repository: https://github.com/erzhu419/MEIS
Branch: meis-v5-hegel-attention
Pushed HEAD (docs + forensic probe + all 12 dev eval JSONs): 34558f87fa3b6af5cce5cbb98c7a80e403519b0a (code HEAD unchanged at f719ec3).
Attached: 03_web_turn3_dossier.md (concise delta + diagnosis + proposed Week-1b-v2 micro-repair), 02_w1b_scoreboard.md (full [64,128,256,512] curves + routing/aliasing probe table), 05_plan_fidelity_and_integrity_audit.md (Turn-2 fidelity matrix + Tier-L Pass 1 PASS_P0_ZERO + honest failure disclosures). Raw probe JSON is committed at workflow/04_meis_v5_arch/w1b_pilot/04_w1b_routing_forensics.json.

Executive context: Week-1b completed cleanly in 0.7049 GPU-h (4.26x under the 3.0 GPU-h cap; 3 done, 0 failed). Week-1a copy collapse is cured (oracle_route=100.0% for both c4_rtr and direct_ptr; G0/G1=0.0; c4_rtr passes P1/P2/P5/P6/P7 with F1 isolated=56.2% vs nb_iso=11.7% [+44.5 pp over the 12.11% ceiling]; direct_ptr passes P1/P2/P5/P6/P7 with F2 M1-M6=100.0%).

Our read-only CUDA forensic probe (t246362) isolated two concrete architectural bottlenecks and falsified our forward Pass-1 F2 noise hypothesis:
1. 2-page bucket directory collapse (arms.py:441-452, q1(_pool_ids)): c4_rtr Pass-1 binding hit rate is ALREADY 100.0% (384/384 across F1 d1/d2/isolated) and t|bkt=100.0% on f1_isolated and f2_M4, yet bucket accuracy is stuck at 50.0/51.6/53.1/68.0% with p_gold=0.500-0.511 (f2_M4_no_binding gave identical 0.672/0.680, proving Pass-1 noise is NOT the primary M4 cause). Meanwhile f1_std t|bkt=31.3% (d1) / 37.9% (d2) is still climbing (std 0%->3.1%->17.2% from u128->u512).
2. Intra-header Conv1d(k=3) blindness (arms.py:245-257): in raw emitted aliasing header node C (len 11), clause-group IDs sit at positions 7 and 10 (distance=3), outside disjoint Conv1d(k=3) receptive fields before mean-pooling, leaving vC indistinguishable (c4_rtr 0.4517 vs 0.4543; direct_ptr 0.6960 vs 0.6849) and driving both F3 learned aliasing (~50%) and false NULL abstentions on typed_alias_s1 (27.3%/10.9%).

Please respond in English with a sharp, constructive ruling covering the 4 questions in Section 5 of 03_web_turn3_dossier.md:
1. Approve (or amend) the <= 1.0 GPU-h Week-1b-v2 micro-repair, specifically recommending the cleanest principled payload-blind page directory representation that scales O(N/B) and generalizes to semantic/arbitrary keys in Regime M.
2. Diagnose f1_std t|bkt=31.3%/37.9% (chain sum in _binding_vectors vs 512u horizon over 112 dynamic keys) and advise whether to isolate directory + intra-header attention first or also adjust _binding_vectors.
3. Recommend full_causal horizon (1024u vs 512u; currently tok_acc=23.0%, nll=3.0625 on f2_M1) and Week-1c handling of OOD multi-value ablations (force_k16 / payload_budget_2).
4. Issue the formal verdict line and concrete unlock criteria for Week-1c confirmation, confirming status of HOLD_12_SLOT_RERUN, REGIME_M_HOLD, and PAPER_OFF.

# MEIS v5 — Turn 3 ruling

**APPROVE_WEEK1B_V2_MICRO_REPAIR — RETAIN_C4 — HOLD_12_SLOT_RERUN — REGIME_M_HOLD — PAPER_OFF**

I approve the **≤1.0 GPU-h micro-repair**, with three architectural amendments and a prospective amendment to the dense-baseline gate.

I reviewed all three attachments, the [raw forensic probe](https://github.com/erzhu419/MEIS/blob/34558f87fa3b6af5cce5cbb98c7a80e403519b0a/workflow/04_meis_v5_arch/w1b_pilot/04_w1b_routing_forensics.json), the committed evaluation results, and the relevant implementation at 34558f8.

Week-1b establishes the first genuinely encouraging architectural result of MEIS v5. **Adaptive resolution is working under the isolated-access contract.** The 44.5 pp advantage over no_binding is substantial, and the simultaneous-access baseline behaves almost exactly as predicted.

However, I identified two additional architectural limitations that materially affect the next experiment.

---

## Q1. Approve the repair, with a normalized membership directory

### 1.1 The directory diagnosis is correct, with one qualification

The [current implementation](https://github.com/erzhu419/MEIS/blob/34558f87fa3b6af5cce5cbb98c7a80e403519b0a/meis_v5/arms.py#L435-L453) combines three problems.

- Mean-pooling eight small raw LM embeddings.
- Reusing q1 for both first-pass queries and directory keys.
- Scoring an unnormalized directory representation against a differently scaled conditional address.

The nearly uniform probabilities demonstrate insufficient discrimination. They do **not** establish that mean-pooling inherently destroys membership information.

Consider eight orthogonal unit key vectors. If the query equals one of them, their sum already contains a perfect membership signal.

### 1.2 Recommended implementation

Select a **normalized additive kernel directory**, with one 128-dimensional vector per page.

For public address $a_i$, page $P_j$, and conditional query $q_c$,

$$
\begin{aligned}
e_i &= \operatorname{normalize}(W_k\phi(a_i)),\\
s_j &= \frac{1}{\sqrt{|P_j|}}\sum_{i\in P_j}e_i,\\
u &= \operatorname{normalize}(W_q^{\mathrm{page}}q_c),\\
\ell_j &= \tau u^\top s_j,\\
p(j\mid q_c)&=\operatorname{softmax}_j(\ell_j).
\end{aligned}
$$

Lock the initial temperature at $\tau=16$, learnable within $[1,64]$.

Under orthogonal keys and an exactly aligned query, the correct-page margin is

$$
\Delta=\frac{16}{\sqrt{8}}=5.657,
$$

giving approximately **99.65%** correct-page probability against one disjoint competing page.

Python

`# Public address features only
key = F.normalize(page_key(public_features).float(), dim=-1)
summary = masked_sum(key, page_mask) / page_size.sqrt()

query = F.normalize(q_bucket(conditional).float(), dim=-1)
logits = log_tau.exp().clamp(1, 64) * (query @ summary.T)
chosen = logits.argmax()`

Do not apply another $1/\sqrt{128}$ factor after normalization.

| Directory candidate | Ruling |
| --- | --- |
| Normalized additive kernel | **SELECT for v2** |
| DeepSets MLP | Reserve if linear summaries fail |
| Learned-query multi-prototype summary | Promising Regime M extension |
| Coordinate-wise max pooling | Defer |
| Sorted integer intervals | Synthetic diagnostic only |
| Exact public membership | Diagnostic upper bound only |

This construction permits arbitrary learned semantic address encoders $\phi$. Its success on semantic text keys remains an empirical question.

**Complexity contract:** construct summaries once during causal ingestion in $O(Nd)$, store $O(Nd/B)$, and score them per query in $O(Nd/B)$. Rebuilding or sorting all keys on each query invalidates that serving-cost claim.

The current [text routing path](https://github.com/erzhu419/MEIS/blob/34558f87fa3b6af5cce5cbb98c7a80e403519b0a/meis_v5/arms.py#L611-L649) remains separate. Successful structured routing will therefore establish no automatic Regime M scalability result.

### 1.3 Preserve the existing gradient path

The existing [stagewise routing objective](https://github.com/erzhu419/MEIS/blob/34558f87fa3b6af5cce5cbb98c7a80e403519b0a/meis_v5/arms.py#L485-L525) already provides differentiable bucket supervision and auxiliary fine-ranking supervision on the gold page.

For bucket cross-entropy,

$$
\frac{\partial L_{\mathrm{page}}}{\partial \ell_j}
=p_j-\mathbf 1[j=j^*].
$$

The gradient exists even when the hard page choice is incorrect. The teacher-routed answer loss bypasses hard selection.

**Keep the existing loss weights.** Replace both inference scoring and the training-time recomputation at line 507 with the same differentiable scoring helper.

Log page margins, tie frequency, projection gradient norms and page accuracy. Include a balanced random re-partition probe to expose reliance on integer ordering.

### 1.4 Approve intra-header attention, but broaden the F3 diagnosis

Use one shared intra-header Transformer layer.

| Parameter | Locked value |
| --- | --- |
| Width | 128 |
| Heads | 4 × 32 |
| FFN | 256 |
| Activation | SiLU |
| Normalization | Pre-LN |
| Dropout | 0 |
| Position embeddings | Retain hdr_pos |
| Pooling | Masked mean + LayerNorm |

Bidirectional attention inside an already completed public header is permissible. Preserve strict padding masks and header isolation.

The convolution cannot directly compare positions 7 and 10 within one receptive field. Nevertheless, subsequent nonlinear pooling and relational layers mean that architectural impossibility has not been established.

**More importantly, aliasing alone cannot explain the learned F3 failure.**

I reconstructed the error counts from the committed [C4 results](https://github.com/erzhu419/MEIS/blob/34558f87fa3b6af5cce5cbb98c7a80e403519b0a/workflow/04_meis_v5_arch/w1b_pilot/results/c4_rtr_s501/c4_rtr_s501_result.json) and [direct-pointer results](https://github.com/erzhu419/MEIS/blob/34558f87fa3b6af5cce5cbb98c7a80e403519b0a/workflow/04_meis_v5_arch/w1b_pilot/results/direct_ptr_s501/direct_ptr_s501_result.json).

| Learned F3 errors | C4 | Direct |
| --- | --- | --- |
| Total, 2,688 events | 237 | 254 |
| Aliasing | 128 | 124 |
| Survival | 11 | 2 |
| Restoration | 0 | 0 |
| **Remaining errors** | **98** | **128** |

Even perfectly repairing those six aliasing, survival and restoration events, while leaving everything else unchanged, would cap joint accuracy at

$$
\begin{aligned}
C4&\leq1-\frac{\lceil98/15\rceil}{128}=94.53\%,\\
Direct&\leq1-\frac{\lceil128/15\rceil}{128}=92.97\%.
\end{aligned}
$$

Both remain below 95%.

Require per-case, per-step error decomposition, especially conflicting_scopes, and measure paired aliasing success.

Also separate false NULL decisions from validity classification. The typed reader already ranks the correct non-NULL record first on 128/128 aliasing-s1 examples. NULL subsequently vetoes 35 C4 and 14 direct-pointer answers.

Add a diagnostic that selects the sole host-authorized record whenever one exists. Keep the original learned-NULL policy for primary scoring.

### 1.5 Pass-1 hygiene

Approve the genuine-binding gate in both training and inference.

Preserve F3 relational header inspection. Record actual opened-header counts, since removing the first eight F2 headers entirely changes the information budget.

One forensic correction deserves explicit documentation. The M4 ablation produces equal aggregate EM and page accuracy, but its NLL changes from 3.276274 to 3.312423. The earlier hypothesis is substantially weakened, although the outputs are not identical.

---

## Q2. Freeze _binding_vectors for v2

**My diagnosis favors insufficiently learned conditional-address representations and limited training exposure. Chain summation remains a secondary hypothesis.**

There is a decisive observation in the [F1 generator](https://github.com/erzhu419/MEIS/blob/34558f87fa3b6af5cce5cbb98c7a80e403519b0a/meis_v5/benchmarks/f1_binding.py#L46-L67).

At depth one, the selected binding has no continuation link. Therefore,

$$
v_{\mathrm{d1}}=h_{\mathrm{root}}.
$$

Chain summation cannot explain the depth-one failure.

| Probe | Correct page | Correct terminal given page |
| --- | --- | --- |
| d1 | 64/128 | 20/64 |
| d2 | 66/128 | 25/66 |
| Isolated | 68/128 | 68/68 |

Additionally, [_binding_vectors](https://github.com/erzhu419/MEIS/blob/34558f87fa3b6af5cce5cbb98c7a80e403519b0a/meis_v5/arms.py#L283-L296) already follows public continuation links algorithmically. It sums contextualized header vectors containing scope, source, role, epoch and destination information.

The actual challenge is extracting a transferable destination address from this representation.

The 512-update pilot supplies 8,192 standard F1 training examples, approximately 73 winning examples per dynamic address on average. The rising learning curve makes undertraining plausible.

### Mandatory new diagnostic

Implement force_gold_page_only, retaining natural binding, ordinary eight-way terminal ranking and NULL competition.

oracle_route cannot substitute for this probe because it also forces the terminal.

Evaluate every family, including those previously routed to the wrong page.

| Diagnostic | Purpose |
| --- | --- |
| Natural route | End-to-end performance |
| Gold page only | Fine-ranking capacity |
| Gold page + existing sum | Reference |
| Gold page + final-link vector | Chain interference |
| Gold page + normalized path mean | Scale interference |
| Exact public destination lookup | Symbolic upper bound |

Require depth-one equality between the existing sum and final-link variants.

If fine ranking remains weak at both depths, the next repair should separate **binding selection features from destination-address features**. That is more principled than immediately replacing the sum.

---

## Q3. Dense horizon and multi-value ablations

### Dense baseline

**Run a fresh full_causal 1,024-update sensitivity experiment if canary pricing permits.** Retain the archived 512-update result as the compute-matched baseline.

The current 23% token accuracy is consistent with extremely low four-token EM. Under an illustrative independence approximation,

$$
0.23^4=0.28\%.
$$

The observed 0.8% EM is therefore unsurprising. The NLL trajectory justifies additional training without guaranteeing successful induction.

Use a fresh --lr-total-updates 1024 schedule. The [trainer](https://github.com/erzhu419/MEIS/blob/34558f87fa3b6af5cce5cbb98c7a80e403519b0a/meis_v5/train_week1b.py#L190-L205) correctly rejects changing the planned horizon after warmup.

### Multi-value ablations — architectural correction required

The force_k16 failure is more consequential than ordinary OOD exposure.

The [value encoder](https://github.com/erzhu419/MEIS/blob/34558f87fa3b6af5cce5cbb98c7a80e403519b0a/meis_v5/arms.py#L259-L274) independently encodes payload spans sharing the same canonical role. C4 and direct pointer discard the corresponding address and ranking information before multi-value cross-attention.

For a permutation matrix $\Pi$,

$$
\operatorname{Attn}(q,\Pi K,\Pi V)
=\operatorname{Attn}(q,K,V).
$$

Consequently, a forced-16 M7 key swap preserves the entire unordered payload set while changing the required answer. The current reader cannot distinguish that counterfactual through its value input.

**Mixed-$k$ training alone cannot solve this symmetry.**

My Week-1c contract is:

- Keep $k=1$ as the primary architecture.
- Preserve the current $k=2,16$ probes as disclosed OOD negative controls.
- Introduce a separate, matched multi-value experiment with per-record address information or learned routing priors.

For example,

$$
\alpha_{it}
=\operatorname{softmax}_{i,t}
\left(\frac{q^\top k_{it}}{\sqrt d}
+\log\pi_i\right),
$$

where $\pi_i$ comes exclusively from payload-blind routing.

Then evaluate shuffled presentation, deliberately misaligned priors, M7 responsiveness and conditional copying accuracy. Charge every additional inspected header and payload.

Do not introduce mixed-$k$ training into v2.

---

## Q4. Locked Week-1b-v2 execution contract

### Execution

YAML

`stage: week1b_v2
gpu_hour_cap: 1.0000
seed: 501
dev_seed: 202702
dev_families: 128
canary_updates: 96

arms:
  c4_rtr:
    updates: 512
    lr_total_updates: 512
    eval_steps: [64, 512]
  direct_ptr:
    updates: 512
    lr_total_updates: 512
    eval_steps: [64, 512]
  full_causal_sensitivity:
    updates: 1024
    lr_total_updates: 1024
    eval_steps: [64, 512, 1024]
    conditional_on_budget: true

preserve:
  - week1b_data_mixture
  - week1b_loss_weights
  - base240_codes
  - teacher_route_k1
  - binding_vectors
  - original_null_policy
  - header_and_payload_budgets
  - frozen_archives

changes:
  - normalized_additive_page_directory
  - shared_intra_header_attention
  - genuine_binding_gate

hardware:
  allowed: jtl110gpu
  exclude: node007
  peak_vram_gib_strict_upper: 10.8`

Use separate output directories and retain optimizer checkpoints through canary repricing.

### Budget

Using the historical charged-canary measurements, the proposed three-arm forecast is approximately **0.900 GPU-h**, including a 10% remaining-work margin and a 240 GPU-second reserve.

Use the following actual repricing rule in GPU-seconds:

$$
S_{\rm spent}
+1.10\sum_i[(U_i-96)t_{75,i}+r_iE_{64,i}]
+240\leq3600,
$$

where $r_i$ denotes remaining evaluation panels.

Replace the existing three-hour forecast guard. Enforce a cumulative allocation limit including diagnostic probes, evaluation and checkpoint overhead.

If repricing exceeds the cap, prioritize the two repaired readers and defer dense sensitivity.

### Graduation criteria

Retain the original P1–P7 definitions, with the following **prospective** amendments and additional controls.

| Gate | Required result |
| --- | --- |
| P1 | Both readers M1 ≥80% at 512u. Dense sensitivity M1 ≥80% at 1024u |
| P2 | Both readers controlled M4 ≥90% |
| P3 | C4 standard and reordered F1 each ≥50% |
| P4 | C4 isolated ≥70%, no-binding drop ≥20 pp |
| P5 | Both readers typed balanced ≥90%, zero closure, stale and collateral errors |
| P6 | Both readers learned balanced ≥75% |
| P7 | G0/G1 pass, valid telemetry, peak <10.8 GiB, total ≤1 GPU-h |
| V2-A | C4 page hit ≥90% on d1, d2, isolated and M4 |
| V2-B | Gold-page-only terminal accuracy ≥60% separately on d1 and d2 |
| V2-C | C4 natural M4 ≥90%, within 5 pp of direct |
| V2-D | Both readers learned paired alias accuracy ≥80%, typed alias-s1 false NULL ≤5% |
| V2-E | Both readers learned 21-event joint accuracy ≥25%, with full error decomposition |

The new V2 thresholds are prospective engineering graduation criteria.

V2-A and V2-B have a useful mathematical relationship. If $B$ denotes correct page selection and $T^*$ denotes successful fine selection under the forced correct page, then

$$
P(B\cap T^*)\geq P(B)+P(T^*)-1
\geq0.90+0.60-1=0.50.
$$

This gives a concrete route toward P3 without assuming independence.

The original dense P1@512 remains recorded as **FAIL**. A successful 1,024-update sensitivity run establishes baseline competence under the amended horizon only.

### Decision after v2

| Outcome | Action |
| --- | --- |
| Directory succeeds, gold-page ranking fails | Repair destination-address representation |
| Sorted pages succeed, randomized pages collapse | Investigate ordering shortcuts before semantic transfer |
| Aliasing succeeds, learned joint remains weak | Repair scope resolution and broader revision processing |
| Readers succeed, dense remains below P1 | Hold full confirmation and investigate baseline induction |
| All graduation criteria pass | Approve preparation of a separately reviewed Week-1c matched confirmation matrix |

Week-1c must restore the ordinary sparse and differential controls. The current zero M5−M4 gap leaves G4 uninformative.

---

## Final assessment

The most promising research direction remains **adaptive, payload-blind address resolution followed by validity-controlled selective reading**.

Week-1b has established that this mechanism can operate successfully under a restricted access contract. Week-1b-v2 should establish whether the mechanism can sustain accurate dynamic addressing and compositional revision beyond that isolated setting.

**APPROVE_WEEK1B_V2_MICRO_REPAIR ≤1.0 GPU-h**

**HOLD_12_SLOT_RERUN — REGIME_M_HOLD — PAPER_OFF**

No repository files were modified and no GPU jobs were launched during this review.

ChatGPT 可能会出错。请核查重要信息。
