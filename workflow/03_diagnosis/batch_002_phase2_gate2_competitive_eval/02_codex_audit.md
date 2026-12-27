# Batch 002 — Tier-L forensic audit

**VERDICT — FAIL**  
**P0 = 3 · P1 = 5 · Live 4K/16K pilot BLOCKED**

The implementation passes its existing tests, and the recurrent mathematics checks out. Three experimental-design defects currently prevent a defensible Gate 2 comparison.

The most serious finding is a **modality-blind solver that achieved 100% accuracy across 32,768 evaluated queries**.

## 1. P0 — Blocking findings

### P0-01 — Payload leakage into archive addresses

`remapkv/phase2_benchmark.py:122–125` places payload bytes at page offsets 4–7. The reader subsequently pools **all 16 contextual token representations** into each page address.

`remapkv/phase2_models.py:347–352,456–475`

I changed exactly one payload byte in an otherwise identical 4K episode, using model seed 0 and episode seed 17.

| Arm | Changed page addresses / 128 | Maximum routing-logit change |
|---|---:|---:|
| A0 | 9 | 0.02197 |
| A1 | 9 | 0.02197 |
| A2 | 128 | 0.13838 |
| A3 | 128 | 0.03684 |
| A4 | 1 | 0.04830 |
| A7 | 118 | 0.03753 |

All six arms fail the requested payload-independence invariant. Contextualization also propagates earlier payloads into subsequent page summaries.

The generator itself emits zero payload-byte tokens after the archive. However, recurrent processing consumes the complete archive, leaving another potential payload pathway.

The locked plan explicitly specifies address-only summaries for Phase I and restores contextual processing in Phase II (`md/MEIS_v2_1_remapkv_plan.md:120,142–143`). The stricter Phase II isolation requirement in this audit is therefore material.

**Required correction:** Construct a byte-independent address pathway and verify invariance under arbitrary payload replacement. Masking byte positions only at final pooling is insufficient.

### P0-02 — Primary benchmark admits perfect modality-blind shortcuts

The XOR encoding itself has balanced single-token marginals and no perfect affine separator. The episode construction defeats that protection.

`remapkv/phase2_benchmark.py:150–159,168–196`

Every primary episode contains:

1. Eight initial assertions and two invalid twins preserving the same assignment bodies.
2. The operative revision as exactly the eleventh binding clause.
3. Exclusively invalid subsequent clauses.

A deterministic solver can ignore both modality tokens, process only the first eleven clauses, retain the latest assignment per subject and relation, and retrieve its payload.

I reproduced this on the actual seed-0 validation schedule.

| Length | Regime | Correct pages and payloads |
|---|---|---:|
| 4K | Standard | 8,192/8,192 |
| 4K | Contention | 8,192/8,192 |
| 16K | Standard | 8,192/8,192 |
| 16K | Contention | 8,192/8,192 |

**A second shortcut is especially dangerous for Gate 2.** Selecting the most frequently mentioned composite record ID among binding clauses, while ignoring subject, modality and order, achieves:

- **98.78%** revision-target accuracy at 4K.
- **99.46%** revision-target accuracy at 16K.

These are standard-regime results over 2,048 pairs per length. Control accuracy is approximately zero.

Gate 2 currently evaluates revision payload accuracy as its primary comparison, allowing this asymmetric shortcut to contaminate its scientific interpretation.

`remapkv/phase2_experiment.py:316–350`

Additional modality concerns:

- An affine threshold can attain **75% balanced accuracy** on the uniform XOR modality pairs, despite perfect separation being impossible.
- `RULE_OPEN` occurs exclusively in affirmative rule clauses, creating a one-token positive cue in that subtask.
- `remapkv/tests/test_phase2.py:37–69` verifies nonseparability but misses these episode-level shortcuts.

**Required correction:** Randomize affirmative and invalid clause ordering, balance destination frequencies, introduce modality-only counterfactuals, and require modality-blind diagnostic solvers to fail.

### P0-03 — Counterfactual interventions are insufficiently identifying

The intervention implementations are separate, but the primary experimental distribution makes several effects indistinguishable.

| Intervention | Finding |
|---|---|
| `swap_recurrent_state` | Correctly uses donor memory with host probes. |
| `swap_address_correction` | Correctly substitutes donor correction. Identical host/donor probes make its effect coincide with state swapping on primary A3/A4 episodes. |
| `swap_post_fork_kv` | A4 has identical visible local KV across primary worlds. The intervention is necessarily vacuous there. |

The fork occurs more than 256 tokens before the final query. A4's residual path remains pointwise before local attention. Consequently, its visible local KV cannot contain the fork difference in the primary two-block configuration.

The KV exchange also includes the current query token's own KV, mixing historical commitment with live query-time computation.

`remapkv/phase2_benchmark.py:171–178,213–217`  
`remapkv/phase2_models.py:91–108,224–230,294–298,466–470,505–517`

Both smoke files confirm the degeneracy.

- `smoke_standard_revision_route_only_4096.json:1036–1070,1343–1377`
- `smoke_residual_contention_route_only_4096.json:1094–1128,1419–1453`

The existing positive-control test deliberately changes visible suffix and probe tokens. The distant-fork test explicitly expects A4's null KV effect.

`remapkv/tests/test_phase2.py:241–249,308–322`

The [Compute, Commit, Retrieve paper](https://arxiv.org/abs/2612.23920) isolates prefill-derived memory contributions before querying. The present protocol cannot fully establish that distinction.

**Required correction:** Separate historical KV from current-token KV, introduce independently varying probe and commitment positive controls, and report whether each intervention actually changes its intended causal input.

## 2. P1 — Major findings

| ID | Finding | Evidence |
|---|---|---|
| P1-01 | A2 and A7 have severe initial long-range gradient attenuation. Their competitive strength remains unestablished. | `phase2_models.py:87–89,131–148,188–195` |
| P1-02 | The four-byte copying task lacks a demonstrated positive-control learning curve within the proposed budget. | `phase2_models.py:338–367,429`; `phase2_experiment.py:61–80,431–450` |
| P1-03 | Default cached prefill silently drops an archive page when prefilling all but the final token. | `phase2_models.py:449,471–475,533–545` |
| P1-04 | Gate logic can issue `PASS_16K` or `STOP` on an underpowered pilot without enforcing five-seed confirmation or previous 4K evidence. | `phase2_experiment.py:324,355–359,441–456` |
| P1-05 | The complete preregistered stress and binding-identifiability protocol remains incomplete. | `phase2_benchmark.py:27–31,213–219`; `phase2_experiment.py:93–119,228–241`; plan `:103,145–157` |

For P1-04, I reproduced `PASS_16K` using the existing synthetic three-seed fixture with only 512 evaluation pairs. The locked plan specifies at least 2,048 fresh pairs and five confirmation seeds (`md/MEIS_v2_1_remapkv_plan.md:140,200–204`).

P1-05 includes missing dedicated object-only training pairs, offset/lag sweeps, two-hop chains, correlated-binding stress, global-rule-plus-churn evaluation and unseen syntactic templates. The seven implemented slices constitute partial coverage.

## 3. Arm fairness and mathematical integrity

### Resource parity

I independently recomputed the profiles and matched both smoke JSONs.

| Arm | Parameters | Matrix state bytes | Topology | Assessment |
|---|---:|---:|---|---|
| A0 | 539,008 | 0 | Local → sparse | PASS |
| A1 | 606,509 | 16,384 | Local → parallel GDN+sparse | Qualified |
| A2 | 540,973 | 16,384 | GDN → sparse | P1 risk |
| A3 | 541,090 | 32,768 | Editable residual → sparse | PASS |
| A4 | 541,090 | 32,768 | Editable side-channel → sparse | PASS |
| A7 | 556,933 | 32,768 | Slots → sparse | P1 risk |

Standard-revision configuration, FP32.

- Eligible serial-arm parameter spread is **2.95%**, within ±8%.
- All-six spread is **12.52%**, driven by A1's additional parallel branch. The serial eligibility check excludes A0/A1.
- Eligible serial arms have exactly one recurrent and one sparse stage.
- All arms use identical logical remote traffic of 81,920 bytes at 4K and 278,528 bytes at 16K.
- All six receive identical `route_only` supervision. No event loss enters the default objective.

`remapkv/phase2_models.py:422–438,548–611`  
`remapkv/phase2_experiment.py:28–40,68–72,325–338`

### A2 — Genuine GDN recurrence with consequential implementation variants

**Recurrence PASS. Baseline-strength certification WITHHELD.**

The implementation correctly contains causal depthwise convolution, signed L2-normalized queries and keys, exponential input-dependent decay, sigmoid delta steps, chronological upper-triangular WY and the shared Block-2 reader.

`remapkv/phase2_models.py:34–54,165–195,465–491`

The 1:1 topology follows [laNSA §3.2](https://arxiv.org/pdf/2510.20787).

There are meaningful differences from [Gated DeltaNet §3.4 and Figure 1](https://arxiv.org/pdf/2412.06464):

- Shared convolution before QKV projection, with an additional lag feature.
- Decay and write projections consume the convolved context.
- Scalar sigmoid output gating replaces the paper's projected SiLU output gate.

These variants deserve explicit baseline validation. I found no inverted triangular recurrence.

### A3 versus A4 — PASS

Both share identical `(M,G)` storage, Cholesky support, innovation statistic, admission MLP, normalized projections, update equations, correction capacity and initialization.

The intended injection difference is implemented at `phase2_models.py:465–466,489–491`.

The existing exact state-dictionary comparison is valid (`test_phase2.py:209–214`).

### A7 — Capacity and differentiability PASS

A7 consumes raw embeddings, performs learned soft slot assignment, differentiable chronological overwrites and soft attention retrieval.

`phase2_models.py:131–148,188–202`

With 32 slots and head dimension 32:

\[
2S_{\rm slots}d_h=2d_h^2=2,048
\]

This matches A4's matrix-state capacity exactly. Its retention behavior remains problematic.

## 4. Critical gradient and trainability audit

### Deadzone — Actual threshold is 0.4

The implementation explicitly overrides the core default of 0.5.

- `remapkv/core.py:177–196`
- `remapkv/phase2_models.py:105–125`

I tested the actual first training pairs for seeds 0, 1 and 2 at both lengths, using the full default model and `route_only` objective.

| Diagnostic | Observed result |
|---|---|
| Actual `tau=0.4` closed token-head gates | 0–0.1343% |
| Closed labeled event gates | 0% |
| Admission MLP gradients | Finite, nonzero |
| Incoming \(M\) gradients | Finite, nonzero |
| \(P_Q,W_a,W_b\) equivalent projection gradients | Finite, nonzero |
| Hypothetical `tau=0.5` closed gates | 44.21–98.88% |

At hypothetical `tau=0.5`, seed 1 closed **every labeled event gate** at both lengths.

Therefore, the implemented threshold avoids the suspected initialization failure on the tested seeds. Closed gates still have zero direct admission gradient under `route_only`. Near-universal initial admission also creates substantial distractor-writing pressure.

### Long-range gradient asymmetry — P1-01

On the actual first 16K training pair for seed 0, the fork was 3,979 tokens from the sequence end.

I measured the gradient norm at the edited clause's second record-ID position, with respect to its QKV projection output.

| Arm | Gradient norm |
|---|---:|
| A2 | \(6.50\times10^{-20}\) |
| A3 | \(3.19\times10^{-5}\) |
| A4 | \(4.36\times10^{-5}\) |
| A7 | \(4.75\times10^{-21}\) |

A7 additionally produced identical paired routing logits on all three initial 16K probes.

These measurements establish a serious initialization handicap. They do not prove that optimization cannot recover. A2 and A7 need matched retention and short-to-long-lag learning diagnostics before competitive results can support an architectural claim.

### WY numerical verification — PASS on actual configurations

Independent CPU FP32 comparisons against chronological tokenwise updates, including backward propagation:

| Mixer | Length | Maximum routing-logit error | Relative memory-gradient error |
|---|---:|---:|---:|
| A2 GDN | 4K | \(4.25\times10^{-7}\) | \(4.30\times10^{-7}\) |
| A2 GDN | 16K | \(6.41\times10^{-7}\) | \(5.06\times10^{-7}\) |
| A4 Mode W | 4K | \(1.19\times10^{-7}\) | \(3.99\times10^{-7}\) |
| A4 Mode W | 16K | \(2.38\times10^{-7}\) | \(3.93\times10^{-7}\) |

One numerical edge case deserves monitoring. Artificially forcing GDN decay to its \(10^{-6}\) floor produced approximately 3.36% relative error in the raw decay gradient through the log-prefix calculation. The corresponding log-decay gradient remained small. I found no comparable failure on actual initialization.

### Structural learnability — Feasible, budget unproven

The lagged convolution extends the effective receptive field from four to seven tokens. At the second record-ID component, it can access both modality tokens, opener, subject, relation and both ID components.

`phase2_models.py:71–75,91–99`  
`phase2_benchmark.py:135–141`

The four attention heads and learned within-page roles provide a plausible four-byte copying mechanism.

However, hard `argmax` page selection prevents payload loss from differentiating through page choice. At chance routing, the default 1,000-step schedule provides approximately 35 correctly selected query examples at 4K and nine at 16K.

I found no structural impossibility. Successful learning within the proposed budget remains unverified. An oracle-page copying positive control is warranted.

## 5. Causality, caching and frozen integrity

| Check | Result |
|---|---|
| New Phase II tests | **39/39 PASS** |
| Complete available CPU suite | **114 passed, 2 CUDA-only skipped** |
| Future-token perturbation, all six arms, 4K/16K | **PASS**, bitwise invariant |
| Explicit-page cached decoding, 17 steps across boundaries | **PASS**, maximum absolute error \(1.20\times10^{-6}\) |
| Default cached prefill | **FAIL**, 127/128 and 511/512 pages |
| Batch 001 tracked files against `25597d1` | **PASS** |
| Frozen v1 files against `aeec2c0` | **PASS**, 741 file hashes matched |
| Prohibited HOLD components | **PASS**, none implemented |

The deployed profiling path supplies `num_pages` explicitly, avoiding the default-cache defect.

`remapkv/phase2_models.py:449,533–545`  
`remapkv/phase2_experiment.py:260`  
`remapkv/tests/test_phase2.py:448–459`

Both CUDA smoke JSONs are internally consistent. Each contains one seed, two optimization steps, 16 primary evaluation pairs, zero exact payload accuracy across all six arms and the correct `HOLD` disposition.

- `remapkv/runs/phase2_gate2/smoke_standard_revision_route_only_4096.json:16–31,1846–1849`
- `remapkv/runs/phase2_gate2/smoke_residual_contention_route_only_4096.json:16–31,1954–1957`

CUDA was unavailable in this audit sandbox. I used CPU in-memory probes, suppressing temporary-file-dependent PyTorch initialization where necessary while preserving the checkpoint calculations. I did not rerun CUDA training.

## 6. Required re-audit conditions

Before authorizing the sweep:

1. Eliminate payload-dependent routing metadata and verify payload-swap invariance.
2. Remove clause-order and destination-frequency shortcuts.
3. Establish independently identifying historical-KV, recurrent-state and correction interventions.
4. Demonstrate positive-control copying and competitive long-range retention for A2/A7.
5. Correct archive-boundary inference and separate exploratory pilot decisions from formal confirmation.

**No files were modified. No pilot was launched.** The scientific Gate 2 outcome remains undecided.

```json
{
  "audit": "Batch_002_Tier_L",
  "baseline_commit": "25597d1",
  "verdict": "FAIL",
  "p0_count": 3,
  "p1_count": 5,
  "phase2_tests_passed": 39,
  "full_suite_passed": 114,
  "full_suite_cuda_skipped": 2,
  "frozen_integrity": "PASS",
  "hold_guard": "PASS",
  "gate2_status": "HOLD",
  "authorize_live_multi_seed_pilot": false,
  "authorize_4k": false,
  "authorize_16k": false,
  "authorize_gate3": false,
  "authorize_regime2": false,
  "next_action": "REMEDIATE_AND_REAUDIT",
  "files_modified": 0
}
```