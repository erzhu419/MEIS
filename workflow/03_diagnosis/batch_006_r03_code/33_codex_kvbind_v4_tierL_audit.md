# Tier-L forensic audit — CausalKVBind-W16

## Verdict: `PASS_P0_ZERO`

**No P0 cheating, future-token leakage, payload leakage, metric falsification, or fatal implementation defect was found in the four supplied batches.**

I independently checked all **4,032 JSONL rows across 56 evaluation panels**, regenerated the evaluation layouts and answers, verified ledger hashes, and executed in-memory causality and isolation tests.

The routing breakthrough is supported. Important qualifications concern baseline strength, checkpoint selection, generation accuracy, and experimental provenance.

**No files were modified.**

### Evidence references

All paths below are relative to `/home/erzhu419/mine_code/MEIS`.

- `F` — [pilot_causal_kvbind_full.py](remapkv/runs/regime2_stage0a/option2b_dualstream_pilots/scripts/pilot_causal_kvbind_full.py)
- `D` — [pilot_dualstream_crossed.py](remapkv/runs/regime2_stage0a/option2b_dualstream_pilots/scripts/pilot_dualstream_crossed.py)
- `N` — [remapkv/regime2/nope_router.py](remapkv/regime2/nope_router.py)
- `R` — [remapkv/regime2/nope_router_runner.py](remapkv/regime2/nope_router_runner.py)
- `B1–B4` — the corresponding JSON and JSONL files under [kvbind_stageBplus_s81_v4](remapkv/runs/regime2_stage0a/option2b_dualstream_pilots/kvbind_stageBplus_s81_v4/).

---

## 1. P0 — Integrity and anti-cheating checks

### Frozen files — PASS

Branch `meis-v2-concentric-kv`, HEAD `f015118a36d5d780f75a4a75d18810189093334f`.

`git status --short` returned 38 untracked entries and zero tracked modifications. Both pilot scripts and all eight audited artifacts are untracked.

All five SHA-256 values match HEAD and the recorded freeze in `workflow/03_diagnosis/batch_006_r03_code/32_triage_turn12_code_stage_complete.md:58–62`.

| Frozen file | Verified SHA-256 |
|---|---|
| `remapkv/core.py` | `11373479b67647baf5dd66e9df61fb89da8685125703c4def9e31afe3605ae76` |
| `remapkv/phase2_benchmark.py` | `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98` |
| `remapkv/regime2/rope_adapter.py` | `a806360fac1b2e386d20c93296e8a0383fc29210950eff8ec9a44d87c3a70215` |
| `remapkv/regime2/stage0a_benchmark.py` | `c2ac3348fbaa227cf96cbc0c90f7dd5aa570af3969a4404589d0f08d45658c18` |
| `remapkv/regime2/stage0a_runner.py` | `56e7a96fce7ac452b26a1acb6b677aad6ac1649b5eabf0d0d6e3bcc24a5704f6` |

### Sealed split — PASS within audited scope

- `F:658` restricts evaluation to `dev`.
- `D:275–309` constructs 400 exchangeable and 400 crossed training documents, plus 16 pair and 8 crossed validation documents.
- `R:492–525` calibrates the separate copy reader exclusively on `train`.
- **4,032/4,032 ledger rows are `dev`.** Every reconstructed entity, gold page, original answer, and fresh answer matched the dev generator.
- The three vocabulary manifests have disjoint token-ID populations of 344 train, 79 dev and 82 test tokens.

`R:139–184` constructs test vocabulary metadata for disjointness checking. I found zero test-example training or evaluation in the audited execution paths.

### Causality and redaction — PASS

| Component | Evidence | Result |
|---|---|---|
| `_bind` | `F:81–97` | Left padding, width-16 unfolding, invalid-position masking. Direct window exactly `[t−15,t]`. |
| `_scan` | `F:99–146` | Partial chunks replay only `[start,cut)`. Continuing recurrence remains independent. |
| `build_state` | `N:308–312` | Dispatches to the overridden causal scan. |
| `build_state_with_cuts` | `F:148–154` | Returns prefix snapshots. Full-history alpha is diagnostic only. |
| Archive addresses | `F:181–183,284–298` | Frozen `W_addr` processes neutral archive embeddings. Prior processes neutral hidden states. |
| Page scoring | `F:185–210` | State-dependent similarity plus learned prior. No gold-page argument. |
| Writer `h₀` | `D:155–177` | Four X tokens replace every payload. All overlapping four-token windows checked. |
| Writer `h₁₂` | `rope_adapter.py:916–967`, `R:923–985` | Separate `0000`-redacted causal prefill. |
| Neutral archive | `D:180–193,227–272`, `stage0a_benchmark.py:524–541` | Entire directive pages replaced before host prefill. |
| Frozen backbone | `stage0a_runner.py:127–144`, `rope_adapter.py:822–837` | `requires_grad_(False).eval()` enforced. |
| Immutable KV | `R:446–453`, `F:508–528,550–572` | Full prefix SHA-256 checked before and after evaluation. |

**Independent execution tests passed.** All seven arms exhibited zero change in earlier snapshots under suffix perturbation, exact final-state replay, and correct W16 boundaries. Tiny Qwen pair and crossed tests also confirmed that payload replacement leaves both writer streams unchanged and directive exchange leaves the neutral archive and decoder KV unchanged.

One distinction matters. `R:759–785` evaluates the causal snapshots against the complete neutral archive. These are retrospective state probes. Their page scores can use neutral archive content following the cut.

### Objective and projection integrity — PASS

`F:156–161,291–332` computes \(L_{\mathrm{qdiv}}\) exclusively from the Gram matrix of the two or three normalized question vectors. No entity indices, token-role annotations or gold pages enter that term. Routing cross-entropy remains explicitly supervised.

`F:63–64,436–470` freezes `W_ent` and `W_addr`, copies the master initialization, and verifies exact equality of both projections after training and in selected checkpoints.

---

## 2. P1 — Important findings

### P1.1 — The page prior ranks individual records

**The claim that `page_prior` only distinguishes records from filler is too strong.**

I reconstructed every archive layout using `R:218–291` and `stage0a_benchmark.py:249–343`.

| Control | 4K individual target hits | 16K individual target hits |
|---|---:|---:|
| WY best, zero state | 19/256 | 5/128 |
| Innov best, zero state | 21/256 | 5/128 |
| `c0_static` final, natural | 17/256 | 4/128 |
| `query_blind` final, natural | 15/256 | 4/128 |
| Uniform record reference | 6.25% | 3.125% |

Both selected A4 zero-state routers chose archive records in **128/128 and 64/64** documents. Innov additionally preferred the earliest record in 83/128 and 33/64 documents.

The prior therefore exhibits within-archive preferences. There is no convincing evidence of a useful gold-page shortcut.

Crucially, paired zero-state accuracy is structurally zero because the same prediction cannot satisfy two different gold pages. `c0_static` retains `static_q`, while `query_blind` retains dynamic memory. Neither independently isolates the prior.

Evidence includes `F:163–207`, `R:678–694`, B1 JSON lines 50335–50351 and B2 JSON lines 49880–49896.

### P1.2 — Explicit `a3_residual` fairness assessment

**No dimensional or dispatch bug found. The baseline has a substantial optimization disadvantage.**

`F:156–176` implements

\[
r=W_{\mathrm{addr}}\mathrm{RMSNorm}
\left(h_{\mathrm{pooled}}+\mathrm{res\_up}(M\hat q)\right).
\]

- `pooled` is a learned weighted combination of normalized question `h₀` embeddings.
- `res_up` correctly maps \(64\rightarrow1536\).
- `N:214–218` initializes `res_up` to zero.

My independent gradient probe confirmed zero initial routing-loss gradient into \(M\), followed by nonzero gradient after updating `res_up`. The path is trainable.

The final 4K mean read norm was **18.57 for A3 versus 1.82 for WY**. A3's selected zero-memory checkpoint retrieved the initialization page in **127/128** 4K and **61/64** 16K cases.

This matches the intended residual formulation in `workflow/03_diagnosis/batch_006_r03_code/27_neon_stageA_nope_router_prompt.md:69–75`.

**Recommendation:** disclose the disadvantage and test scaled residual injection, nonzero initialization and read normalization before claiming residual architectures intrinsically fail.

### P1.3 — Explicit `slot_memory` fairness assessment

**No EMA ordering bug found. Severe slot-discrimination weakness confirmed.**

`N:220–233` and `F:168–171` divide normalized key similarities by \(\sqrt{64}=8\) during both writing and reading.

Consequently, logits lie within ±0.125. With eight slots, even the theoretical maximum individual softmax weight is only **15.50%**, against 12.50% uniform.

My independent sequential EMA comparison matched the implementation within \(2.23\times10^{-16}\).

The resulting behavior strongly supports recency-driven overwrite.

| Slot diagnostic | 4K | 16K |
|---|---:|---:|
| Target paired | 100% | 98.44% |
| Unrelated | 0% | 0% |
| Unrelated at `M_I` | 50.00% | 46.88% |
| Unrelated at `M_B` | 50.78% | 53.13% |
| Unrelated at `M_D` | 10.16% | 7.03% |
| Unrelated at `M_F` | 0% | 0% |
| All three crossed predictions identical | 256/256 | 128/128 |
| Prediction matches latest directive's gold | 255/256 | 125/128 |

B2 JSON lines 33646–33733, 33840–33874, 33922–33937 and 34019–34053.

The slot router effectively answers every question with the latest update. It also has 1,024 readable state scalars versus 4,096 for the matrix arms.

The implementation follows the specified baseline at `27_neon_stageA_nope_router_prompt.md:65`. A temperature-adjusted, capacity-matched slot comparison is warranted.

### P1.4 — Routing and generation must be reported separately

The headline corresponds to validation-selected A4 checkpoints at **step 1000**, with training ending at step 1200.

Independently recomputed results follow. Each cell reports J4 / crossed-all3 percentages.

| Selected arm | 4K routing | 16K routing | 16K copy generation | 16K frozen generation |
|---|---:|---:|---:|---:|
| `a4_wy` | 97.66 / 95.31 | 98.44 / 96.88 | 79.69 / 81.25 | 12.50 / 34.38 |
| `a4_innov` | 98.44 / 93.75 | 98.44 / 96.88 | 79.69 / 78.13 | 12.50 / 31.25 |
| `a2_gdn` 9.5 | 97.66 / 98.44 | 98.44 / 100 | 79.69 / 81.25 | 12.50 / 34.38 |
| `a2_gdn` 11.5 | 98.44 / 95.31 | 98.44 / 100 | 79.69 / 81.25 | 12.50 / 34.38 |

Evidence includes B1 JSON lines 17151, 17427, 17606, 17785, 33840, 34116, 34295 and 34474. B3 lines 17149, 17425, 17604 and 17783. B4 lines 16955, 17149, 17231 and 17328.

At 4K, selected A4 copy generation matches routing. Frozen generation reaches only **8.59% J4 / 14.06% all3**.

The backbone is frozen, but the copy endpoint includes a separately trained stateless adapter with 60 supervised calibration steps (`R:492–525`).

**GDN is competitive and achieves stronger crossed results.** These batches support the causal binding architecture without establishing unique ReMapKV superiority.

### P1.5 — Experimental provenance

All four reports declare cache hits. The referenced production cache and model directory are unavailable locally. The original production forward passes and live KV tensors therefore could not be independently regenerated.

The recorded shared initialization agrees across all batches. Local reconstruction using the reported PyTorch version produced a different digest, with the digest also changing across CPU thread settings. This remains an unresolved reproducibility caveat.

Additionally, **all 288 distinct v4 dev documents also occur in v3**, verified by matching prefix hashes. The 16K result qualifies as zero-shot length transfer under 4K-only training. It is a previously observed development panel.

---

## 3. Arm symmetry — PASS with disclosed exceptions

All eight fitted configurations share the following recorded SHA-256 values.

| Field | Matching digest prefix |
|---|---|
| `shared_init_sha256` | `472afc66cd828024` |
| `cache_sha256` | `999bbb010fbf7292` |
| `validation_sha256` | `0bf4566e5908d590` |
| `copy_reader_sha256` | `1b813917c83da712` |
| `presentation_order_sha256` | `03f308e3dde33388` |
| `cache_features_sha256` | `7c42f574cab8a148` |
| `validation_features_sha256` | `bf1df0c966c9466a` |

The full digest values agree. I independently reproduced the presentation-order hash from all 2,400 draws. Every training document appears exactly three times per arm.

`F:309–332,358–421,436–479` confirms shared AdamW, LR 0.001, 50-step warmup, cosine decay, gradient clipping, normalized binding and page-prior initialization.

The intended exceptions are static bypass of writing and sparsity, disabled diversity loss for static/blind, and GDN-specific decay biases.

Evidence includes B1 JSON lines 51284–51371, B2 lines 50829–50916, B3 lines 17904–17991 and B4 lines 17449–17536.

---

## 4. Raw metric ledger — PASS

### SHA-256 verification

| Batch | Rows | Actual `examples_sha256` |
|---|---:|---|
| B1 | 1,728 | `77fae0f9ba009f844e473c2528573c59b469117565af5a85b88a80d9f9d3d0a4` |
| B2 | 1,440 | `e3f1fdf3b1a0adc58a4c58d80043714a6d2ec1842c25afdd725c35db02da40f1` |
| B3 | 576 | `cd2b08d23aa5fc880b803d80dc34e53310ff02881a490ce8c667432f00ee5ff1` |
| B4 | 288 | `2f040228ad075cd7ea8190726369c67cb682cb2a97dc12a73d6c87ebcc6865ab` |

All match their reports at lines 51373, 50918, 17993 and 17538 respectively.

### Eight matched raw traces

| JSONL line | Arm / panel | Observed raw evidence |
|---|---|---|
| B1:2 | WY best 4K pair | Gold/native `[26,9]`, zero `[9,9]`, swap `[9,26]`, unrelated `[13,13]` |
| B2:3 | Slot 4K pair | Same gold/native, zero `[30,30]`, swap `[9,26]`, unrelated `[26,9]` |
| B1:770 | WY best 4K crossed | Routing 12/12, copy 12/12, frozen 10/12 |
| B2:643 | Slot 4K crossed | Predictions `[23,23,23]` twice, then `[18,18,18]` twice |
| B1:1154 | WY best 16K pair | Gold/native `[17,29]`, zero `[89,89]`, swap `[29,17]`, unrelated `[91,91]` |
| B2:963 | Slot 16K pair | Same native, unrelated changes from `[91,91]` at `M_B` to `[17,29]` at `M_F` |
| B1:1538 | WY best 16K crossed | Routing, copy and frozen all 12/12 |
| B2:1283 | Slot 16K crossed | Predictions `[114,114,114]` twice, then `[17,17,17]` twice |

Matched examples have identical neutral prefix digests across batches. All 56 panels report immutable KV. I also checked 11,728 distinct decoder requests for consistency across repeated records.

### Intervention corrections

| Selected A4 metric | WY 4K | Innov 4K | WY 16K | Innov 16K |
|---|---:|---:|---:|---:|
| Paired zero | 0% | 0% | 0% | 0% |
| Paired swap | 0% | 0% | 0% | 0% |
| Routing donor redirect | 100% | 100% | 100% | **99.22%** |
| Copy rebind retention | 128/128 | 128/128 | 51/54 | **50/53** |

Fixed-page and rerouted conditional retention agree. `R:678–725` confirms the denominators.

**B1 JSONL line 1342** explains Innov's exception. Gold `[53,106]`, native `[53,26]`, swapped `[26,53]`, rebound `[53,86]`. The incorrect second prediction changes under payload rebinding. Absolute payload-invariance of routing is therefore unsupported.

---

## 5. P2 — Minor findings

- **Numerical schedule drift.** Step 422 differs by \(1.08\times10^{-19}\) between B1/B2 and B3/B4. JSON lines 6695 versus 6693. Negligible.
- **Ledger provenance.** Prefix digests are recorded before evaluation, while after-evaluation equality is enforced by runtime assertions. Independent post-run KV rehashing requires the original tensors.
- **Artifact tracking.** Both scripts and v4 artifacts remain untracked. Archive their exact source and execution environment before confirmatory experiments.

## Final gate decision

**`PASS_P0_ZERO` — 0 fatal findings, 5 important caveats, 3 minor findings.**

The evidence supports a genuine high-accuracy causal routing result on the audited dev panels. The strongest remaining scientific risks are the weak slot and residual controls, competitive GDN performance, reused development panels, and the substantial 16K gap between successful routing and actual answer generation.