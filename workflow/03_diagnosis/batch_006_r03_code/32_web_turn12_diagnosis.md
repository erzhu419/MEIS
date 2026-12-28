32_stageB2_latch_canary_and_turn12_closure.md文档

Please respond strictly in **English**.

**Turn-12 Milestone Closure & Ruling Request — Stage B Repair Canary #2 (`Causal Subject Key-Latch`) Forensic Post-Mortem & Turn-11 §7 Stop-Loss / Paper-Framing Sign-Off**

- **Repository / Branch / Pushed HEAD**: `https://github.com/erzhu419/MEIS` · branch `meis-v2-concentric-kv` · pushed HEAD `c72a203d0d0bfe07f7115a783a1dd044d7116e13` (on top of Stage A `e945d6e` and Stage B Canary #1 + Latch Repair `766cc2f`).
- **Attached Dossier**: `workflow/03_diagnosis/batch_006_r03_code/32_stageB2_latch_canary_and_turn12_closure.md` (full verified tables, SHA-256 provenance across both GPU runs, 4-cut state margins, latch telemetry, and per-example JSONL `R2` crossed-update LAST-vs-FIRST forensic audit).
- **Integrity Verification**: All 5 frozen files (`core.py`, `phase2_benchmark.py`, `rope_adapter.py`, `stage0a_benchmark.py`, `stage0a_runner.py`) verified bit-for-bit unchanged; `prefix_kv_immutable = True`; sealed `test` split remains **0% exposed**.

### Delta Since Turn-11 (`CONDITIONAL GO`)
1. **Stage A (`e945d6e`)**: Isolated `nope_router.py` + `nope_router_runner.py` + `test_nope_router.py` (`107/107` tests) passed independent read-only Codex Tier-L audit + fix + delta re-audit (`P0=0, P1=0`).
2. **Stage B0 Prompt Oracle (`766cc2f`)**: Original `18.75%` / Turn-11 neutral `34.38%` @ 4K (`100/101` errors `"1234"`), `9.38%` @ 16K (`83/89` errors `"1234"`) -> locked `--reader-mode copy` per Turn-11 §5.2 (`<95%`).
3. **Stage B Canary #1 (`seed 81`, `--no-key-latch`, `init_bias=-4.5`, `766cc2f`)**: `a4_wy` reached `66.4%` @ 4K / `59.4%` @ 16K-ZS (`0.0 pp` filler drop `M_I->M_B` & `M_D->M_F`), but collapsed to `unrelated=12.5%`, `J4=0.0%`, `crossed_both=0.0%`; `a4_innov` & `a2_gdn` dead-gate stalled (`0.0%`); `query_blind` hit `45.3%` (`J4=0.0%`).
4. **One Permitted Repair (`766cc2f`, `151/151` CUDA+CPU tests)** + **Stage B Repair Canary #2 (`c72a203`, `seed 81`, `--key-latch`, `init_bias=-3.0`, `sparse_warmup=250`)**:
   - **Verdict: `STAGE B REPAIR #2 FAILED` -> Turn-11 §7 Hard Stop-Loss Activated (zero open-ended sweeps, zero Stage C/D compute burn).**
   - `a4_wy` reached `59.4%` @ 4K and **`75.0% (24/32)` @ 16K-ZS** (`68.8%` `copy_gen`, `81.2%` genuine redirect, `90.9%` rebind retention, `0.0 pp` filler loss over 16K); `a4_innov` escaped the dead-gate plateau (`33.6%` @ 4K, `40.6%` @ 16K) and learned the **exact intended latch profile** (`latch_project=0.411`, `latch_vault=9.87e-8`); `query_blind` hit `57.8%` @ 4K / `46.9%` @ 16K; `a2_gdn (b=9.5)` stayed stalled (`0.0%`, best `5.5%`).
   - **YET EVERY LEARNED ARM STILL COLLAPSED TO `J4 = 0.0% (0/128)` AND `crossed_both = 0.0% (0/64)` AT BOTH 4K & 16K**:
     - Per-example JSONL audit proves **rank-1 single-slot overwrite collapse** across every arm: `p_nat == p_unrel` on `93.0%–99.2%` of pairs; `p0 == p1 == p2` on `93.4%–99.2%` of crossed queries; `M_I` retrieves strictly the second-listed entity on `init_page` (`96.9%–99.2%`); on crossed updates `a4_wy` hits **`p0(LAST) = 72.1%` vs `p0(FIRST) = 0.0%`** and **`p1(LAST) = 75.0%` vs `p1(FIRST) = 0.0%`**; `unrel | target_right = 0.0%–3.9%`; training `ma100_ce = 0.78–0.82` matches `query_blind = 0.778`.
     - Retroactively, this also downgrades Probe 4c (`57.8%` @ 4K / `40.6%` @ 16K, `unrelated = 27%–32%`) to single-slot evidence only (not proven multi-entity associative addressing).

### Three Concrete Decisions Requested
1. **Formal Stop-Loss & Code-Hub Closure**: Do you ratify closing the Regime 2 `NoPEPageRouter` preservation-repair line now (per Turn-11 §7) and declaring `code_stage_complete` to hand off to `paper-writing-relay`?
2. **Immediate Paper Handoff vs. One Tiny (`<15 min`) Frozen-Feature Geometry Check**: Should we close Code Hub immediately on our current irrefutable Stage B ledger, OR run at most one tiny non-sweep geometry diagnostic on the frozen layer-12 cache (e.g., raw entity-noun cosine similarity & `q_pool` boilerplate concentration) before locking the wording of the Regime 2 boundary section?
3. **Top-Venue Paper Framing & Mandatory Claim Boundaries**: Please stress-test our proposed two-regime manuscript framing (Centerpiece: ratified Native Co-Trained Phase II 5-seed `residual_contention` + `M1–M4`, Quality/Mechanism scope only; Pretrained Boundary Chapter: two-level diagnostic progression on frozen `Qwen2.5-1.5B-Instruct` isolating frozen-backbone entity-key orthogonalization — rather than filler forgetting or KV immutability — as the remaining barrier) and enumerate exact claim boundaries / mandatory disclosures for our `Claims-Evidence Matrix`.

# Turn-12 Senior Area Chair Ruling

## Executive verdict

**STOP the Regime 2 preservation-repair line. APPROVE code_stage_complete. Transition immediately to paper-writing-relay.**

| Decision | Ruling |
| --- | --- |
| Turn-11 §7 stop-loss | **Formally ratified** |
| Third preservation repair | **NO-GO** |
| Stage C/D confirmation | **NO-GO** |
| Optional frozen-feature geometry probe | **SKIP** |
| Stage 0B LongMemEval / NoLiMa | **CLOSED for this paper** |
| Gate 3 A6 | **HOLD** |
| Native Phase II centerpiece | **RETAIN** |
| Pretrained boundary section | **RETAIN with mandatory corrections** |
| Literal rank-one collapse claim | **REJECT** |
| Frozen entity-key orthogonalization as the isolated cause | **REJECT** |
| Manuscript preparation | **GO immediately** |

The strongest new scientific finding is that **high counterfactual revision accuracy can coexist with almost complete failure of entity-selective retrieval**. Your crossed-update challenge, joint endpoint and query-blind control expose a failure that conventional paired revision metrics would have concealed.

That is more valuable than another incremental architectural repair.

### Independent verification scope

I inspected [HEAD c72a203](https://github.com/erzhu419/MEIS/commit/c72a203d0d0bfe07f7115a783a1dd044d7116e13), the Stage A/B implementation, all four training summaries, both prompt-oracle summaries, the audit and triage documents, and the [committed Turn-12 dossier](https://github.com/erzhu419/MEIS/blob/c72a203d0d0bfe07f7115a783a1dd044d7116e13/workflow/03_diagnosis/batch_006_r03_code/32_stageB2_latch_canary_and_turn12_closure.md).

The uploaded 32_stageB2_latch_canary_and_turn12_closure.md was unavailable. I used its GitHub counterpart. Please retry the upload if the attachment differs from that version.

I independently reproduced all five frozen-file SHA-256 hashes. I also verified the shared cache, validation, presentation-order and copy-reader hash agreement across all four reports. I did not rerun GPU training.

Two provenance issues require correction before submission, detailed below.

---

# 1. Formal stop-loss ratification

## 1.1 The continuation criteria failed decisively

Against the original [Turn-11 Stage B continuation criteria](https://github.com/erzhu419/MEIS/blob/c72a203d0d0bfe07f7115a783a1dd044d7116e13/workflow/03_diagnosis/batch_006_r03_code/26_web_turn11_diagnosis.md#L685-L696):

| Criterion | Required | WY Canary #1 | WY Repair #2 |
| --- | --- | --- | --- |
| 4K target paired exact | ≥60% | 66.41% | **59.38%** |
| Unrelated control | ≥70% | 17.97% | **28.13%** |
| Unrelated revision | ≥70% | 7.03% | **22.66%** |
| Joint four-answer accuracy | ≥45% | **0%** | **0%** |
| Conditional rerouted rebinding | ≥85% | 100% | 98.68% |
| Genuine donor redirects | ≥50% | 79.69% | 75.00% |
| Fixed-state paired accuracy | 0% | 0% | 0% |
| Prediction exchange | 100% | 100% | 100% |

The decisive failure is the complete absence of joint success.

I independently checked the archived final and retained best-validation checkpoints. The exchangeable and crossed failures survive checkpoint selection.

| Evaluation | 4K | 16K |
| --- | --- | --- |
| Exchangeable J4 | **0/128** | **0/32** |
| Crossed both-target quartet | **0/64** | **0/16** |

These denominators require particular care in the manuscript. Your headline currently implies 128 pairs and 64 quartets at both lengths.

There is also one legitimate exception: repaired WY achieves **1/128 joint success on the legacy 4K protocol**.

Sources: [Canary #1](https://github.com/erzhu419/MEIS/blob/c72a203d0d0bfe07f7115a783a1dd044d7116e13/remapkv/runs/regime2_stage0a/turn11_stageB_s81/b1_remapkv/stageB_s81_b1_remapkv.json), [Repair #2](https://github.com/erzhu419/MEIS/blob/c72a203d0d0bfe07f7115a783a1dd044d7116e13/remapkv/runs/regime2_stage0a/turn11_stageB_s81_repair2_latch/b1_remapkv_latch/stageB2_s81_b1_remapkv_latch.json).

**No reasonable interpretation of the registered continuation criteria authorizes another preservation sweep.**

---

# 2. Forensic post-mortem — what actually collapsed?

## 2.1 A stronger mathematical diagnostic already exists in your ledger

This is my most important additional finding.

Suppose a router is exactly query-independent within a given world. Let its page probability distribution be $\pi$, with distinct target and unrelated gold pages $t\neq u$.

Your [actual training objective](https://github.com/erzhu419/MEIS/blob/c72a203d0d0bfe07f7115a783a1dd044d7116e13/remapkv/regime2/nope_router_runner.py#L602-L613) gives equal weight to these two queries.

Consequently,

$$
\mathcal L_{\mathrm{blind}}
=-\frac12\log \pi_t-\frac12\log\pi_u.
$$

Since $\pi_t+\pi_u\leq1$,

$$
\pi_t\pi_u\leq\frac14,
$$

and therefore

$$
\boxed{\mathcal L_{\mathrm{blind}}\geq\log2
\approx0.693147.}
$$

An exactly query-independent top-1 router also satisfies

$$
\boxed{A_{\mathrm{balanced}}\leq50\%.}
$$

These bounds require no assumptions about hidden-state rank, key orthogonality or memory dimension.

### Applying the accuracy bound

I reconstructed the following counts directly from the archived summaries.

| Repair #2, 4K | Target directional hits | Unrelated directional hits | Balanced routing accuracy |
| --- | --- | --- | --- |
| A4 WY | 192/256 | 65/256 | **257/512 = 50.20%** |
| A4 Innovation | 151/256 | 72/256 | 43.55% |
| Query-blind | 190/256 | 55/256 | 47.85% |
| Exact GDN | 20/256 | 14/256 | 6.64% |

At 16K, repaired WY achieves

$$
\frac{52+9}{128}=47.66\%
$$

despite its impressive 75% target paired accuracy.

**The 4K WY result exceeds the exact query-blind ceiling by precisely one directional answer.**

This establishes two important facts simultaneously:

- The learned router exhibits nearly query-independent aggregate behavior.
- Its final behavior cannot be exactly query-independent everywhere.

### Applying the CE bound

I additionally checked all 2,000 recorded training minibatches per arm.

| Repair #2 | Final ma100_ce | Minibatches below $\log2$ | Minimum CE |
| --- | --- | --- | --- |
| A4 WY | 0.7829 | **34/2,000** | **0.61631** |
| A4 Innovation | 0.8232 | 0/2,000 | 0.71887 |
| Query-blind | 0.7782 | 0/2,000 | 0.70689 |
| Exact GDN | 2.7073 | 0/2,000 | 1.90918 |

For WY, **13 of the final 100 minibatches** fall below the bound.

The minimum occurs at [step 1698](https://github.com/erzhu419/MEIS/blob/c72a203d0d0bfe07f7115a783a1dd044d7116e13/remapkv/runs/regime2_stage0a/turn11_stageB_s81_repair2_latch/b1_remapkv_latch/stageB2_s81_b1_remapkv_latch.json#L24206-L24209).

This directly falsifies the strongest version of your claim that training became permanently trapped in an exactly query-blind solution.

**Recommended manuscript contribution:** Include the two elementary bounds as a diagnostic proposition, followed by the observed near-ceiling behavior and occasional violations of exact blindness.

This is a sharper result than raw cosine measurements.

---

## 2.2 “Rank-one overwrite collapse” exceeds the evidence

The observed page collisions are highly informative. They do not identify the rank of $M$.

Consider a full-rank memory $M=I_d$, with distinct queries

$$
q_i=\frac{e_1+\epsilon e_i}
{\|e_1+\epsilon e_i\|}.
$$

Suppose the archive contains an address strongly aligned with $e_1$. Every query can select the same page despite $M$ having full rank.

Conversely, failure can arise from:

- Poor query differentiation.
- Highly correlated entity write keys.
- Loss of previously written associations.
- A dominant common direction in the value space.
- Misalignment between stored values and archive addresses.
- Reader or page-ranking dynamics.

Your present observations cannot distinguish these mechanisms.

Furthermore, **orthogonality is sufficient for simple interference-free associative storage, but it is not necessary**. Distinct linearly independent keys can support exact associations through an appropriate dual representation.

### Approved terminology

| Proposed wording | Ruling |
| --- | --- |
| Rank-one memory collapse | Withdraw |
| Permanent query-blind optimization attractor | Withdraw |
| Single-slot-like retrieval behavior | Approve |
| Strong recency-dominated routing | Approve with order and distance qualification |
| Failure of robust entity-conditioned retrieval | Approve |
| Frozen feature geometry as a possible contributing factor | Approve |
| Frozen feature geometry as the identified root cause | Withdraw |

---

## 2.3 Your initial-binding forensic interpretation contains a logical gap

The dossier reports $63/128$ unrelated initial hits and $64/128$ target-initial hits, summing to $127/128$.

This establishes that the prediction selected one of the two initial vaults on 99.2% of examples.

It does **not** establish that it selected the second-listed vault on 99.2% of examples.

The [state-cut implementation](https://github.com/erzhu419/MEIS/blob/c72a203d0d0bfe07f7115a783a1dd044d7116e13/remapkv/regime2/nope_router_runner.py#L759-L792) evaluates the unrelated query at $M_I$. The required statistic is

$$
A_{\rm second}
=
\frac1N\sum_i
\mathbf 1
\left[
p_i(M_I,q_U)=p_{\text{second-listed},i}
\right].
$$

Recover the actual initial ordering from the deterministic generator using each example's seed and index.

Until that cross-tabulation is available, retain the **initial-vault concentration** finding and remove the exact second-listed percentage.

---

## 2.4 The crossed-update result is compelling, with one remaining confound

I reproduced the deterministic 4K assignment of 34 quartets with P0 last and 30 with P1 last.

Your reported WY results reconcile arithmetically with the aggregate ledger.

| Updated project | Presented last | Presented first |
| --- | --- | --- |
| P0 | 49/68 = 72.06% | 0/60 |
| P1 | 45/60 = 75.00% | 0/68 |
| Combined | **94/128 = 73.44%** | **0/128** |

These are paired outcomes clustered within 64 quartets. They are not 256 independent observations.

The important qualification is that the last directive is also physically closer to the query. The [crossed generator](https://github.com/erzhu419/MEIS/blob/c72a203d0d0bfe07f7115a783a1dd044d7116e13/remapkv/regime2/nope_router_runner.py#L225-L245) additionally changes the number of projects, update count, archive record count and candidate structure.

Therefore, report:

> Crossed-update performance exhibited a pronounced preference for the later, nearer directive, with no successful paired retrieval of the earlier directive in the reported WY panel.

This is strong evidence of a recency-dominated failure under the crossed protocol. Pure overwrite dynamics remain a hypothesis.

---

## 2.5 “Zero filler drift” requires narrower language

For repaired WY:

| Length | $M_I$ | $M_B$ | $M_D$ | $M_F$ |
| --- | --- | --- | --- | --- |
| 4K | 49.22% | 49.22% | 25.39% | 25.39% |
| 16K | 50.00% | 50.00% | 14.06% | 14.06% |

The observed aggregate unrelated-accuracy changes are concentrated around the directive.

Nevertheless, equal aggregate accuracy permits offsetting prediction changes. The margins do change slightly across filler intervals.

More interestingly, at 4K the mean unrelated margin **improves** from approximately $-1.99$ to $-0.89$ across the directive despite the accuracy decline. This already demonstrates why a single mean margin cannot characterize the failure.

The defensible conclusion is:

> WY exhibited no measurable net decline in unrelated top-1 accuracy across the evaluated filler intervals. The largest observed accuracy loss occurred across the update interval.

Avoid claims of zero representational drift, complete absence of forgetting or elimination of filler interference.

---

## 2.6 The latch learned selective rates, with no demonstrated successful binding

The innovation arm's project/vault admission separation is an interesting positive diagnostic.

However, the effective contribution of project token $i$ to the later latch state at token $t$ is approximately

$$
w_{i\rightarrow t}
=
\lambda_i
\prod_{j=i+1}^{t}(1-\lambda_j).
$$

A high average project rate and nearly zero vault rate do not establish that the relevant project vector survived the intervening words.

The repair also simultaneously changed:

- Latch architecture.
- Initial admission bias.
- Sparsity warmup.
- Best-checkpoint tie-breaking.

The successful escape from the innovation arm's low-performance plateau cannot be attributed uniquely to the latch.

Describe the result as **learned token-role-dependent latch activation without successful joint retrieval**.

For the exact GDN arm, use “stalled under the tested optimization configuration.” Its nonzero final read norms make literal dead-gate extinction insufficiently established.

---

# 3. Should you run the optional 15-minute geometry diagnostic?

## Ruling — SKIP

I would close Code Hub immediately.

The proposed measurements have limited power to resolve the central causal question.

| Possible observation | Remaining ambiguity |
| --- | --- |
| High raw entity cosine | The trainable projections could still recover discriminative features |
| Low raw entity cosine | The learned query pool or writer could discard available information |
| High trained-query cosine | Does not distinguish optimizer behavior from representational limitations |
| Boilerplate-dominated attention | Attention mass alone cannot establish the contribution of each hidden vector |
| Low effective memory rank | Does not identify the cause of rank reduction |

The existing CE-bound analysis already provides a more direct functional characterization of query dependence.

Moreover, the committed [runner persistence code](https://github.com/erzhu419/MEIS/blob/c72a203d0d0bfe07f7115a783a1dd044d7116e13/remapkv/regime2/nope_router_runner.py#L1254-L1274) saves summaries and example records. I could not establish that reusable checkpoints or extracted feature caches are available from the pinned repository.

**No new GPU experiment is necessary for the appropriately narrowed manuscript.**

---

# 4. Mandatory scientific-integrity corrections

There are two material provenance discrepancies.

## P1-01 — The independent Stage A re-audit did not return PASS

The committed [independent delta re-audit](https://github.com/erzhu419/MEIS/blob/c72a203d0d0bfe07f7115a783a1dd044d7116e13/workflow/03_diagnosis/batch_006_r03_code/30_codex_stageA_delta_reaudit.md#L57-L67) explicitly records:

- FAIL
- P0 = 1
- P1 = 1

The subsequent [project triage](https://github.com/erzhu419/MEIS/blob/c72a203d0d0bfe07f7115a783a1dd044d7116e13/workflow/03_diagnosis/batch_006_r03_code/30_triage_stageA_pass.md) downgraded the remaining findings.

They concern an order-only predictor's finite-panel imbalance and an 8.2% CUDA slowdown following the numerical-stability repair.

I accept the project's decision to proceed with diagnostic experiments. Neither issue invalidates the observed negative result.

The correct provenance statement is:

> The independent re-audit verified the principal correctness repairs. Project triage subsequently accepted two residual findings concerning finite-panel ordering imbalance and computational overhead.

Do not attribute the final zero-finding verdict to the independent auditor.

## P1-02 — Per-example JSONLs are absent from the pinned archive

The four training summaries contain example filenames, counts and SHA-256 digests. All four corresponding GitHub paths returned 404 during my inspection.

For example, the repair summary references:

stageB2_s81_b1_remapkv_latch_examples.jsonl

with digest beginning 11f8bbca102e.

The aggregate results are available and independently checkable. The detailed page-coincidence and LAST/FIRST tables remain dossier-reported findings.

Before submission:

- Archive the existing JSONLs under their recorded hashes.
- Preserve a deterministic offline script producing the conditional and order-stratified tables.
- Verify the repaired initial-order statistic described above.
- Document any unavailable records and limit claims accordingly.

This is manuscript evidence packaging. It does not require reopening training.

### Additional disclosure — sealed test terminology

The new router reports are development-only. However, the earlier [seed-78 test oracle verification](https://github.com/erzhu419/MEIS/blob/c72a203d0d0bfe07f7115a783a1dd044d7116e13/remapkv/runs/regime2_stage0a/verify_v5_2_1_4k_s78/test/verify_4k_s78_test_64p.json#L204-L219) recorded test-distribution results.

Use **“No Stage B router evaluation on the held-out test split.”** Remove the project-wide “zero test exposure” claim.

---

# 5. Top-venue manuscript framing

## 5.1 Recommended central thesis

I would retain the working title:

**ReMapKV: Selective Address Revision over Immutable Evidence under Residual Contention**

The central question should be:

> When does a dedicated recurrent address pathway improve selective revision, and which evaluations distinguish genuine entity-specific retrieval from a query-insensitive revision shortcut?

This gives the two regimes a coherent relationship.

The native experiments establish a positive architectural result. The pretrained experiments establish a limitation of transfer and reveal a weakness of the evaluation methodology itself.

I would allocate approximately 70–75% of the empirical main text to the native result and 25–30% to the pretrained boundary.

## 5.2 Mandatory Claims–Evidence Matrix

### Regime 1 — Native co-trained architecture

| Claim | Disposition | Required evidence or qualification |
| --- | --- | --- |
| Fixed-budget advantage under residual contention | **APPROVE** | Five seeds, 3,000 steps, both lengths |
| A4 versus A3 at 4K | **APPROVE** | +5.020 pp [2.958, 7.082], two net pairs above the threshold |
| A4 versus A3 at 16K | **APPROVE** | +7.354 pp [5.496, 9.211] |
| Native 16K zero-shot extrapolation | **REJECT** | Native 16K models were separately trained |
| Standard revision ties A3 | **REJECT** | Positive +2.080/+2.520 pp differences with positive intervals, below the registered +5 pp requirement |
| Reduced interference with local predictions | **APPROVE** | Active state-swap flips of 4/20,480 at 4K and 0/20,480 at 16K |
| Exact local functional invariance | **REJECT** | Nonzero KL remains measurable |
| Active primary post-fork KV intervention | **REJECT** | A4's primary intervention-active fraction is zero |
| Lower-tail distractor-margin improvement | **APPROVE** | M2 at 16K, −3.457 pp [−4.705, −2.209] |
| Deadzone fully explains gain | **REJECT** | M1 weakens this explanation, residual uncertainty remains |
| Continued local supervision unnecessary for local capability | **REJECT** | M4 shows local competence collapses without continued supervision |
| Asymptotic superiority | **REJECT** | Separate 4,500-step sensitivity shows substantial baseline recovery |
| Inference efficiency advantage | **REJECT** | No clean matched latency confirmation |

The native confirmation comprises **120 total shards**, calculated as five seeds × six arms × two lengths × two regimes.

The [native 16K ledger](https://github.com/erzhu419/MEIS/blob/c72a203d0d0bfe07f7115a783a1dd044d7116e13/remapkv/runs/phase2_gate2/turn6_confirm/confirm_residual_contention_eta1_16384_5seed.json#L1-L55) explicitly records 16,384-token training and 3,000 optimization steps.

Retain the [original seven confirmation caveats](https://github.com/erzhu419/MEIS/blob/c72a203d0d0bfe07f7115a783a1dd044d7116e13/workflow/03_diagnosis/batch_005_turn6_confirm_5seed/05_plan_fidelity_and_integrity_audit.md#L22-L35) and the [corrected M1–M4 interpretations](https://github.com/erzhu419/MEIS/blob/c72a203d0d0bfe07f7115a783a1dd044d7116e13/workflow/03_diagnosis/batch_006_r03_code/06_track1_mech_pack_summary.md).

### Regime 2 — Frozen pretrained boundary

| Claim | Disposition | Required evidence or qualification |
| --- | --- | --- |
| Tested pre-RoPE evicted adaptation configurations failed | **APPROVE** | Specify configurations, information access and optimization budgets |
| All frozen-backbone adaptation fails | **REJECT** | Retained-KV and dedicated-router experiments contradict this |
| Dedicated router enables state-mediated target retrieval | **APPROVE** | Single-seed, synthetic development evidence |
| 4K-trained WY achieves 75% at 16K | **APPROVE** | Route accuracy 24/32 |
| 75% end-to-end pretrained accuracy | **REJECT** | Shared-copy generation 22/32, zero-edit generation 6/32 |
| 81.25% genuine redirection at 16K | **APPROVE with endpoint** | Route 52/64, copy generation 50/64 |
| 90.9% payload rebinding | **APPROVE with denominator** | Conditional shared-copy retention 20/22 |
| Generalized multi-entity associative revision | **REJECT** | Exchangeable joint and crossed-update failure |
| Recency-dominated retrieval | **QUALIFIED** | Report positional confounding and restore row-level provenance |
| Zero filler forgetting | **REJECT** | Restrict to net unrelated top-1 accuracy changes |
| Rank-one latent state | **REJECT** | No spectral identification |
| Innovation latch successfully binds subjects | **REJECT** | Role-dependent gating observed, binding competence absent |
| Superiority over properly tuned GDN | **REJECT** | Single development configuration with optimization failure |
| Joint key-space co-training is necessary | **REJECT** | Native and pretrained regimes differ on multiple dimensions |
| Probe 4c establishes associative transfer | **DOWNGRADE** | Exploratory target-revision capability with unresolved shortcut susceptibility |

---

# 6. The strongest likely reviewer attack

A hostile reviewer could write:

> The pretrained experiment demonstrates that the synthetic revision benchmark can be solved partially by remembering the latest approved value. Why should the native positive results be interpreted as entity-specific associative memory rather than another benchmark-specific shortcut?

This is the most important question for manuscript preparation.

Answer it using existing native evidence concerning:

- Address factorization and randomized payloads.
- Multiple competing bindings.
- Counterfactual interventions and collateral effects.
- Unrelated-query preservation.
- Lower-tail routing margins.
- Strong residual and recurrent controls.
- Explicitly disclosed unsolved compositional stress tests.

Do not transfer the native conclusion beyond the validated task family.

The pretrained chapter should make clear that **counterfactual sensitivity is necessary but insufficient evidence of selective associative revision.** A constant-query reader can react correctly to changed history while ignoring which entity the user requested.

This distinction is the intellectually strongest contribution of your final experimental phase.

---

# 7. Recommended manuscript-ready boundary paragraph

> On frozen Qwen2.5-1.5B-Instruct, a dedicated semantic page router trained at 4K achieved 75.0% paired target routing and 68.8% paired generation with a shared copy adapter on 32 development pairs at 16K. However, the same checkpoint achieved no joint target-and-preservation successes and no complete crossed-update successes. A query-blind control retained substantial target revision accuracy, revealing that counterfactual sensitivity alone can overestimate entity-selective retrieval. State-cut diagnostics localized the largest observed loss of unrelated top-1 accuracy to the update interval. These findings establish a limitation of the evaluated frozen-backbone configurations and motivate more discriminating tests of associative revision.

---

# 8. Final authorization

YAML

`code_stage_complete: APPROVED
next_phase: paper-writing-relay

regime_1:
  residual_contention: GATE2_CONFIRMED_PASS
  standard_revision: GATE2_CONFIRMED_STOP
  scope: fixed_budget_quality_and_mechanism
  efficiency_claims: EXCLUDED

regime_2:
  pre_rope_adapter_line: CLOSED
  nope_router_preservation_repair: STOP
  additional_geometry_probe: SKIP
  third_canary: NO_GO
  stage_C_D: CLOSED
  stage_0B: CLOSED_FOR_CURRENT_PAPER
  evidence_class: exploratory_transfer_boundary

manuscript_hygiene:
  restore_existing_jsonl_provenance: REQUIRED_FOR_ROW_LEVEL_CLAIMS
  correct_independent_audit_attribution: REQUIRED
  correct_native_16k_training_description: REQUIRED
  correct_initial_order_statistic: REQUIRED
  distinguish_route_copy_frozen_endpoints: REQUIRED

mechanistic_claims:
  query_blind_accuracy_and_ce_bounds: APPROVED
  single_slot_like_behavior: APPROVED_WITH_QUALIFICATIONS
  literal_rank_one_collapse: REJECTED
  frozen_feature_causal_identification: REJECTED
  structural_cotraining_necessity: REJECTED`

**Final SAC assessment:** You have reached a defensible experimental stopping point. The positive native result and the negative pretrained boundary can coexist in a coherent, rigorous submission.

The paper's strongest framing is the combination of a validated architectural advantage under controlled residual contention and a demonstration that apparently successful memory revision can conceal a failure of entity selectivity.

That is a substantially more credible scientific contribution than claiming to have identified the unique geometric cause of frozen-backbone transfer failure.

ChatGPT 可能会出错。请核查重要信息。
