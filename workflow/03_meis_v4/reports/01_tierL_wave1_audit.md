VERDICT: FAIL_P0_OPEN

**One blocking experimental unfairness was confirmed in Track 3A.** The reported 98.63% accuracy is reproducible, but the matched baselines are structurally prevented from answering the paired regime-return task correctly. I also found a deterministic, training-free solution achieving 100% across all three evaluation lengths.

I found no evidence of deliberate result fabrication, direct target leakage, frozen-boundary violations, or extra physical page purchases.

## Audit scope and verification

- Audited all 13 specified implementation, runner, and test files, plus the relevant frozen dependencies.
- Audited HEAD `0a9749bcd4dd` against `744ff24`.
- **Frozen boundary PASS.** `git diff --stat 744ff24..HEAD` contains 23 changed files, exclusively additions under `hegelkv/v4/`, the four Wave 1 test files, and `workflow/03_meis_v4/`. The protected-path diff contains **zero files**.
- **71 CPU tests passed, 15 CUDA tests skipped.** Three filesystem-writing Track 1 smoke tests were excluded under the read-only requirement. Their corresponding training and evaluation paths were exercised separately in memory.
- Additional verification included 400-step CPU training reproductions, independent recurrence comparisons, adversarial input perturbations, FP16/BF16 probes, and Triton CPU-interpreter execution.
- CUDA hardware was unavailable. GPU timing, compiled-kernel behavior, and actual PCIe transfers remain unverified dynamically.

**No files were edited.**

File references below are relative to `hegelkv/` unless otherwise indicated.

---

# P0 — Blocking findings

## P0-1. Track 3A gives the ring-enabled models exclusive access to the decisive query cue

**Evidence**

- `v4/track3a_pde_multishell.py:116–135`
- `v4/track3a_pde_multishell.py:210–227`
- `v4/track3a_pde_multishell.py:423–458`
- `v4/track3a_pde_multishell.py:472–491`
- `tests/test_v4_track3a.py:296–304`
- `v4/run_track3a.py:116–130`

The generator constructs matched `regime_return_aufhebung` and `stay_in_b` episodes. Their only token difference is the final scope cue at position `-9`. All four correct answers differ.

The encoder then behaves as follows.

1. `_pack_writes()` removes the entire final ten-token suffix.
2. The readout receives only the four probe keys.
3. The final scope cue enters `_event_scan()` through `query_scope`.
4. `query_scope` is consumed exclusively inside `if ring is not None`.
5. The periodic baseline never receives the final scope cue at all.

Consequently, `a4_single_shell`, `cms_periodic_clock`, and `pde_4shell_no_aufhebung` cannot distinguish the paired episodes, regardless of training duration, parameter quality, or memory capacity.

### Independent reproduction

I generated 16 matched pairs at 4K with seed 0. All 64 paired target positions differed.

| Arm | Maximum absolute logit difference between returning to A and staying in B |
|---|---:|
| `a4_single_shell` | **0.0** |
| `cms_periodic_clock` | **0.0** |
| `pde_4shell_no_aufhebung` | **0.0** |
| `pde_4shell_aufhebung` | 10.3097 |
| `pde_8shell_aufhebung` | 10.2442 |

The no-ring arms therefore have a mathematical ceiling of **50% on the paired regime slices**.

With the default 256-episode evaluation, 43 episodes are allocated to each regime slice. Even perfect performance everywhere else gives a maximum overall accuracy of

\[
1-\frac{43}{256}=\boxed{83.203125\%}.
\]

The observed baseline results approach precisely this ceiling.

**Why this blocks acceptance**

The experiment confounds archive capability with access to the information required to select the answer. The resulting accuracy advantage cannot establish that archived multi-shell memory is responsible for the improvement.

**Required fix**

Give every arm an identical scope-conditioned query encoder and readout. Supply the final cue through that shared pathway, independently of whether an archive exists. Keep the ring as the sole additional memory mechanism.

Add a regression test establishing that every baseline can represent distinct predictions for the paired inputs. Repeat the matched training experiments before accepting the Aufhebung contribution.

---

# P1 — Substantive findings

## P1-1. Track 3A stress benchmark admits a trivial exact streaming solution

**Evidence**

- `v4/track3a_pde_multishell.py:41–44,56–69`
- `v4/track3a_pde_multishell.py:83–135`
- `v4/track3a_pde_multishell.py:210–247`
- `v4/track3a_pde_multishell.py:330–354,375–387,474–491`

The benchmark contains several strong structural shortcuts.

- Global facts are repeated consistently.
- Local updates are explicitly prevented from repeating their immediately preceding value for the same key.
- Global and ordinary local keys are disjoint.
- No-salience global keys receive exactly three matching observations and one contradiction.
- No-salience distractors receive four distinct values.
- Filler is removed by the hand-coded binding parser.
- Value embeddings are tied directly to output classification prototypes.
- The deepest shell receives an explicit majority-vote initialization.

Three consistent observations among four guarantee that at least two adjacent observations of that key agree.

I implemented an independent streaming predictor using only public tokens.

- Maintain the latest value per key.
- Whenever consecutive observations of a key agree, remember their value under the current scope and key.
- At query time, return the confirmed scoped value when available, otherwise return the latest value.

No training, target access, slice IDs, neural projections, or PDE recurrence were used.

| Evaluation length | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| 4K | 1024/1024 | 1024/1024 | 1024/1024 |
| 16K | 1024/1024 | 1024/1024 | 1024/1024 |
| 32K | 1024/1024 | 1024/1024 | 1024/1024 |

**Total accuracy was 9,216/9,216.**

A separate single-attention-pass diagnostic over parsed public bindings also achieved 100% at all three lengths using key matching, scope preference, and different recency weighting depending on whether the prefix contained `RULE` tokens.

These are diagnostic baselines. They establish task simplicity without establishing equal memory cost.

### Reproduction of the builder's result

I reran the original training and evaluation functions in memory using seed 0, 400 steps, default dimensions, and 256 evaluation episodes.

| Arm | Overall 4K | Global | Local | Return A | Stay B | No salience | Unrelated |
|---|---:|---:|---:|---:|---:|---:|---:|
| Aufhebung, **0 steps** | 85.55% | 100% | 15.70% | 100% | 100% | 100% | 98.21% |
| Aufhebung, 400 steps | **98.63%** | 100% | 92.44% | 99.42% | 100% | 100% | 100% |
| Single shell, 400 steps | 81.64% | 99.42% | 98.84% | 0% | 99.42% | 94.64% | 98.21% |
| Four shells without ring, 400 steps | 82.32% | 100% | 94.77% | 2.91% | 97.09% | 100% | 100% |
| No salience, 400 steps | 97.95% | 100% | 88.37% | 99.42% | 100% | 100% | 99.40% |

The trained Aufhebung model also reproduced **98.44% at 16K and 98.54% at 32K**.

Most of the reported capability is already present at initialization. Training primarily improves local churn performance.

**Recommendation**

Introduce repeated distractor confirmations, overlapping key populations, genuine local repeats, intermittent contradictions, randomized confirmation frequencies, ambiguous majority patterns, and multiple regime changes. Include resource-matched lookup, associative-memory, and attention baselines.

## P1-2. Track 3A archive snapshots bypass the Frobenius projection

**Evidence**

- `v4/track3a_pde_multishell.py:180–192`
- `v4/track3a_pde_multishell.py:438–456`
- `tests/test_v4_track3a.py:130–144`
- `../remapkv/core.py:226–231`

The committed WY state is projected through `frobenius_project()`. The archive snapshot is reconstructed separately from the unprojected error columns.

```python
departing = state[:, -1] + (error[:, -1] * before) @ keys.mT
ring = ring.archive(departing, codes[scope], flip)
```

That reconstructed matrix can exceed `b_max` and subsequently replace the bounded active core.

Using the test's existing prefix-before-conflict construction, I reproduced the following.

| Configured `b_max` | Normal committed norm | Restored archive norm |
|---:|---:|---:|
| 0.0 | 0.0000 | **0.6337** |
| 0.1 | 0.1000 | **0.6550** |
| 0.5 | 0.5000 | **0.8173** |

The default radius of 16 did not trigger this failure in the tested scene.

**Recommendation**

Apply the same Frobenius projection to the chronological prefix snapshot before archiving it. Preserve exact inactive-state behavior. Add small-radius archive and restoration tests.

## P1-3. Track 1 R6 reports an enabled `o_inner` that its execution path never uses

**Evidence**

- `v4/run_track1.py:158–159,196–207,298–310,323–335`
- `v4/track1_asym_portal.py:302–348`
- `executor.py:2255–2275`
- `r6_qwen_adapter.py:681–697`

R6 uses `forward_preencoded()`, which directly invokes the frozen base executor's `_route()` with a no-op payload reader. It returns zero answer logits.

The custom `SufficientEarlyStopExecutor._route()` and macro readout are bypassed. R6 also explicitly skips sufficiency loss.

Nevertheless, the report can contain `use_o_inner=True` and nonzero `outer_dropout_p`.

Additionally, the last training-step auxiliary CE is copied into each evaluation-length cell. Its origin is disclosed at the report level, but downstream aggregation could misinterpret it as evaluation CE.

**Recommendation**

Report effective R6 capabilities separately from configured arm flags. Mark R6 as route-only and keep `last_aux_ce` exclusively in training diagnostics.

## P1-4. Track 1's warm portal arm receives zero portal-enabled training under the default R6 schedule

**Evidence**

- `v4/track1_asym_portal.py:59–64,365–366`
- `v4/run_track1.py:35–36,64,173–179,196–215,222`

The default R6 schedule consists of 800 iterations. The warm arm also defaults to 800 portal warmup iterations.

Therefore, the portal is disabled throughout training and enabled immediately before evaluation.

The separate 150-step routing warmup is implemented correctly. I instrumented a synthetic 151-step run and confirmed exactly 150 frontend-only iterations followed by the first routing call on iteration 151.

A secondary issue is that warmup counters advance on attempted iterations even when FP16 GradScaler skips an optimizer update.

**Recommendation**

Require an explicit evaluation-only designation for schedules with no portal-enabled training. Otherwise choose a shorter portal warmup. Count successful optimizer updates and report skipped AMP steps.

## P1-5. Track 1 sham permutation also changes the routing score distribution

**Evidence**

- `v4/track1_asym_portal.py:132–138,178–182`
- `quotient/equivalence.py:111–123,161–176`

The sham intervention genuinely permutes eligible peers. It subsequently recomputes their similarities and sigmoid weights.

Consequently, sham changes both connectivity and the additive `log(peer_weight)` routing penalty.

An independent paired 4K R3 OOD probe changed all 864 live donor assignments. Mean log weight fell from approximately −0.065 to −2.875.

A sham that substantially suppresses hop selection provides a weaker causal control for connectivity.

**Recommendation**

Add a second sham intervention that permutes donors while preserving the original per-recipient weights. Report realized hop rates and purchases for both sham variants.

## P1-6. Track 2 RoPE algebra is correct, but the advertised numerical parity tolerance fails on realistic frequencies

**Evidence**

- `v4/track2_recompress.py:29–52`
- `tests/test_v4_track2.py:55–76`

`rotate_half()` and the rotation sign are correct. The implementation computes

\[
R(p_{\mathrm{new}}-p_{\mathrm{old}})R(p_{\mathrm{old}})k
=R(p_{\mathrm{new}})k
\]

in exact arithmetic, using FP32 trigonometric computation.

The supplied test deliberately uses dyadic inverse frequencies and small-amplitude keys. That removes a significant source of realistic FP32 phase error.

I reproduced the discrepancy using installed Qwen2 rotary functions, \(\theta=10^6\), dimension 128, seed 31, and positions `15744…15807 → 64…127`.

| Precision | Test threshold | Observed maximum absolute error |
|---|---:|---:|
| FP32 | 0.00001 | **0.00218678** |
| BF16 | 0.01 | **0.03125** |

The implementation remains mathematically sound. The current test overstates numerical equivalence for real long-context inputs.

**Recommendation**

Add direct Qwen2 oracle tests at realistic coordinates, frequencies, and activation scales. Compose the actual old and new phasors when tighter FP32 parity is required. Account explicitly for irreversible BF16 cache quantization.

## P1-7. Track 2 Triton decode permits future-token exposure when a multi-query online tail is supplied

**Evidence**

- `v4/track2_triton_offload.py:47–53,115–125,149–179`
- `tests/test_v4_track2.py:348–365`

The kernel accepts `[1,H,Q,D]` queries while every query sees all fixed KV entries. There is no causal triangular mask for an online block.

The PyTorch reference shares the same behavior, so reference parity cannot detect this issue.

A Triton CPU-interpreter counterexample with two queries and zero keys reproduced it. Changing only the second online value from 0 to 2 changed the first query's output from 0 to 1.

The supplied systems benchmark uses single-query decoding against historical KV, so this does **not** demonstrate future leakage in its reported benchmark workload.

**Recommendation**

Require `Q == 1` whenever fixed KV includes an online tail, or accept explicit tail coordinates and implement causal masking. Test against independent per-query prefix references.

## P1-8. Track 2 saved-route provenance is insufficient for an anti-cheating audit

**Evidence**

- `v4/run_track2.py:46–65,86–96,165–196`
- `sota_bench/run_t5_matrix.py:407–418,443–447`
- `tests/test_v4_track2.py:223–238`

The replay loader accepts bare detail rows. Missing dataset split and seed metadata are defaulted, and prefix/question digests are verified only when present.

Any eligible page can therefore be supplied as a purported learned `b1_symtree` or `m4_vanilla` selection, including the gold page.

I found no evidence that the supplied implementation actually fabricated learned routes. The validation contract is insufficient to exclude that possibility.

**Recommendation**

Require complete writer manifests, dataset split and seed, matching prefix/question hashes, checkpoint provenance, and full pair/world coverage. Reject incomplete learned-route records.

## P1-9. Track 2 recompression peak VRAM is contaminated by earlier evaluations

**Evidence**

- `v4/track2_recompress.py:286–313`
- `v4/run_track2.py:181–209`
- `sota_bench/metrics.py:69–70`

The recompression engine reads `torch.cuda.max_memory_allocated()` without resetting the peak for each method and policy. A previous higher-memory run can determine subsequent methods' reported peak.

The separate systems benchmark correctly resets peaks after warmup.

**Recommendation**

Synchronize and reset peak statistics at consistent per-method boundaries. Report prefill allocation, decode peak, and incremental decode memory separately.

## P1-10. Track 3B's geometry is first-order stable but fails the claimed \(C^\infty\) property

**Evidence**

- `v4/track3b_moe_curvature.py:27–57`
- `tests/test_v4_track3b.py:51–100`

Three mechanisms prevent global smoothness.

1. `project_ball_smooth()` uses a hard radial clamp.
2. `expmap0_smooth()` and `poincare_distance_smooth()` splice finite Taylor polynomials to transcendental functions at a hard threshold.
3. The distance uses an ordinary vector norm at coincident points.

Independent FP64 probes produced the following.

- At \(c=1\), projection slope changed from 1 to approximately 0 across radius 0.9999.
- For \(v=[2]\), the third curvature derivative of the exponential map changed from 0 immediately below the switch to 125 at the switch.
- At \(x=y=0,\ c=0\), the first distance derivative was finite, while double backward produced NaN.

The ordinary first-order training gradients remained finite in the tested cases, including the requested zero-curvature and near-switch cases.

**Recommendation**

Describe the present implementation as Taylor-stabilized first-order geometry. If genuine smoothness is required, use smooth saturation and a smooth transition between representations. Implement squared distance directly through squared chord length where possible, and test higher derivatives.

---

# P2 — Minor findings and limitations

| Finding | Evidence | Recommended correction |
|---|---|---|
| Track 1 accepts unsupported real-R6 `ood` evaluation. | `v4/run_track1.py:51,108–112`, `r6_qwen_adapter.py:119`, `../remapkv/regime2/stage0a_benchmark.py:352–353` | Reject that combination before training. |
| Track 1 substitutes zero physical-edge flips when replay is unavailable. | `v4/run_track1.py:270–272`, `executor.py:2058–2061` | Report unavailable metrics as null. |
| The protected-files test checks the working tree against HEAD, so it cannot detect already-committed boundary violations. | `tests/test_v4_track1.py:352–359` | Add the explicit baseline-to-HEAD protected-path comparison. |
| Track 2 validates only the final prefix coordinate when accepting recompression. Custom interior positions can pass. | `v4/track2_recompress.py:268–270`, `sota_bench/sparse_qwen.py:579–586` | Preserve and validate the complete prefill coordinate convention. |
| Forced-page methods can retrieve pages even with `top_k=0`. I reproduced one selected page in every tiny-model layer. | `v4/run_track2.py:91–104`, `sota_bench/sparse_qwen.py:400,416–419` | Report effective forced-page budgets separately or enforce the requested cap. |
| Triton narrows accepted int64 page slots to int32 before checking bounds. Slot \(2^{32}\) became slot zero in the interpreter. | `v4/track2_triton_offload.py:55–57,128–133` | Validate before narrowing or require int32 indices. |
| The PyTorch decode reference applies unconditional `nan_to_num()` after softmax, concealing invalid finite-input assumptions. | `v4/track2_triton_offload.py:169–172` | Handle fully masked rows explicitly and reject unexpected nonfinite scores. |
| The 3A filler-drift statistic simultaneously varies filler length and churn frequency. The runner documents this limitation. | `v4/run_track3a.py:1–5,191–193`, `v4/track3a_pde_multishell.py:66–69` | Add a matched-write, filler-only evaluation. |
| Track 3B's 128-bit sketch stores 128 FP32 probabilities, consuming 512 bytes per node. `effective_bits` measures probability mass. | `v4/track3b_moe_curvature.py:306–310,343–345,369–375` | Label soft channels, probability mass, and physical storage separately. |

---

# Mandatory checks that passed

## Track 1 — RC5, privacy, and physical portals

**RC5 normalization passes.** `v4/track1_asym_portal.py:80–90` supplies normalized child keys and stores `parent.route = parent.key` for both semantic and directory merges. The frozen implementation recomputes key and fact radii against the resulting parent at `modules/m2_hegel.py:160–173,196,214`. The disabled branch delegates directly to the frozen implementation.

The normalization retains the inherited numerical floor, so exactly zero descriptors remain zero.

**Macro privacy passes.** `executor.py:909–920,1132–1156` masks private embeddings and incomplete pages before public indexing. `v4/track1_asym_portal.py:92–105` projects only those redacted pages and uses FP64 prefix reductions. `r6_qwen_adapter.py:253–269` redacts payloads before contextualization.

Private-byte and future-token perturbation tests passed at `tests/test_v4_track1.py:116–159`.

**Label blindness and evaluation dropout pass.** `v4/track1_asym_portal.py:302–348` constructs the internal answer from public features. Label-dependent CE, containment checks, and dropout sampling occur exclusively in the training loss at `v4/run_track1.py:119–143`.

The evaluation and zero-leaf-read tests passed at `tests/test_v4_track1.py:275–310`.

**Pure physical portals pass.** `v4/track1_asym_portal.py:42–57,143–150,178–197` removes legacy gauge modules, emits zero-error unit-Lipschitz physical edges, and supplies no vertical peer override. The reported zero override rate at line 78 is consistent with the actual candidate construction. The sham genuinely permutes peers, subject to P1-5.

**Native evaluation splits pass.** Default R1 test, R3 OOD, and R6 dev splits are configured at `v4/run_track1.py:29–37`. Training and evaluation use separate draws at lines 182–189 and 237–258. R3 branch mapping and paired physical-edge replay agree with `bench_suite.py:614–621` and `train_eval.py:690–710,814–830`.

## Track 2 — Recompression, kernel parity, and offload integrity

**Prefix immutability passes.** `v4/track2_recompress.py:121–143,162–209` gathers selected KV into separate tensors and maintains private online state. Prefix digest checks passed for all policies.

**Ragged packing and online causality pass in the recompression engine.** Lines 70–95 deduplicate and chronologically sort pages using actual valid counts. Lines 194–200 mask future online tokens and invalid remote slots.

Additional suffix perturbations across all three policies and five routing methods produced exactly zero change in preceding logits. Empty and narrow-beam route tests also passed.

**Triton numerical structure passes the interpreter checks.** `v4/track2_triton_offload.py:37–71,115–125` implements FP32 online softmax, safe leading masked blocks, zero-mass handling, and the correct GQA grouping. Each program owns a distinct output row.

For the tested FP32 shapes, maximum decode error against the PyTorch reference was \(2.39\times10^{-7}\). No ordinary-slot out-of-bounds access or conflicting output store was identified.

**Hierarchical beam routing passes the interpreter checks.** `v4/track2_triton_offload.py:100–112,227–248` matches `sota_bench/sparse_qwen.py:81–121`. Independent checks up to 1,024 pages produced identical selected pages and node counts, including forced partial-tail groups returning `[valid_page, -1, -1, -1]`.

**Offload accounting passes static inspection.**

- Pinned host allocations and bounded GPU caches are separate at `v4/track2_triton_offload.py:318–331`.
- Actual host copies and per-layer initialization occur at lines 343–361.
- Distinct-request accounting, protected eviction, and byte counting occur at lines 367–388.
- Transfer-stream ordering and compute-stream waits occur at lines 392–399.
- Temporary full GPU layers are released at lines 503–515.
- Cold invalidation occurs before every token at lines 521–523.
- CUDA synchronization precedes elapsed-time reporting at lines 436–446 and 545–570.

For the configured workload fitting the cache, cold decoding genuinely misses each distinct requested page. I found no fake sleeps or resident-page substitution.

The 75% and 90% workloads deliberately encode temporal locality through correlated queries and key features at lines 456–479 and 503–510. Their measured counters remain meaningful as synthetic attention benchmarks. They cannot independently establish end-to-end real-model decoding throughput.

## Track 3A — Recurrence, no-salience enforcement, and archive isolation

**WY recurrence passes.** `v4/track3a_pde_multishell.py:167–192` correctly implements the upper-triangular fixed-gate solve and applies the prescribed pre-chunk damping.

Independent sequential comparisons produced:

| Precision | Maximum absolute error | Bitwise zero-gate freeze |
|---|---:|---|
| FP64 | \(7.77\times10^{-16}\) | PASS |
| FP32 | \(4.17\times10^{-7}\) | PASS |

Active committed matrices respected the Frobenius bound. Archived intermediate snapshots remain subject to P1-2.

**No direct label leakage found.** `v4/track3a_pde_multishell.py:138–156,472–491` keeps targets and slice IDs outside the forward path. Changing all four Regime A values while preserving the cue changed all 64 corresponding predictions in an additional untrained-model probe.

**The ring genuinely stores and recalls information.** Disabling it after the reproduced 400-step training run reduced return-A accuracy from 99.42% to 0%, while stay-B remained at 100%.

The final cue alone cannot encode the four random answer values. The experiment exercises recovery of four bindings from one archived matrix. It provides no meaningful stress test of the four-slot archive capacity.

**No-salience enforcement passes.** Lines 352–354 and 366–387 eliminate the surface embedding contribution when `no_salience=True`. The no-salience generator at lines 91–102 randomizes observation order, uses identical verbs, and matches key frequencies. I found no direct within-slice global/local position or token-range shortcut. The deterministic confirmation shortcut remains.

**Archive isolation passes.** Lines 266–294 and 439–456 update each row independently. Replacing all other batch rows left the retained row's logits and telemetry bitwise identical. No future-step archive contamination was established.

## Track 3B — Bloom privacy, budget fairness, and hypervolume

**Bloom redaction passes.** `v4/track3b_moe_curvature.py:298–310` restricts the learned embedding table to public vocabulary and masks private IDs before lookup. Lines 317–337 mask incomplete leaves before directory pooling.

The implementation uses differentiable maximum pooling, avoiding soft-OR logarithmic singularities. Private substitutions and future-token perturbations preserved the relevant sketch bitwise.

**Physical budget fairness passes.** `v4/track3b_moe_curvature.py:222–265,279–282` reserves DETAIL capacity by reducing available resources. The inherited planner enforces the shared group minimum at `modules/m5_hegel.py:193–211,294–320`. The executor deduplicates physical charges at `executor.py:1455–1466,1518–1528`.

An additional 960 group-level checks across preferences, arms, and resource ceilings found no overpurchase.

**HV₂ falsifier passes.** `v4/run_track3b.py:34–44,196–217` exhaustively evaluates all \(\binom{7}{2}=21\) pairs from the standard seven-point front, using identical held-out scenes. The frozen hypervolume implementation at `metrics.py:115–130` computes exact origin-anchored box unions.

Independent inclusion–exclusion comparisons on 100 random fronts agreed within \(10^{-14}\).

**Numerical safety.** CPU FP32 and FP16/BF16 autocast probes across the audited model families produced finite ordinary training gradients. The higher-order curvature failure and masked-softmax diagnostic weakness remain as reported above.

---

# Final audit summary

| Track | Leakage | Math/Parity | Honesty | P0 Count |
|---|---|---|---|---:|
| 1 | Public redaction and label blindness pass | RC5 and physical portals pass | R6 reporting, warmup and sham caveats | 0 |
| 2 | Recompression causal, multi-query Triton tail risk | Correct RoPE algebra, realistic tolerance failure, interpreter parity passes | Offload accounting structurally sound, GPU verification pending | 0 |
| 3A | No direct labels, **exclusive cue access in ring arms** | WY passes, archive bound violation | **Unfair matched baselines and trivial exact solution** | **1** |
| 3B | Bloom redaction passes | First gradients finite, \(C^\infty\) claim fails | Shared physical cap and exact HV₂ pass | 0 |