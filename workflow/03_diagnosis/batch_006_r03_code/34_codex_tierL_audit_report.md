# Independent Tier-L forensic audit

## 1. Verdict

**`FAIL_P0_FOUND` — HOLD Stage D authorization.**

The router mathematics and ordinary checkpoint execution are sound on the tested paths. The blocking issues concern sealed-test authorization and the gate aggregator’s ability to certify evidence produced outside the frozen protocol.

| Category | Result |
|---|---|
| Frozen assets | PASS — 5/5 exact SHA-256 matches |
| Tracked changes under `remapkv` | PASS — empty staged and unstaged diffs |
| Router mathematical fidelity | PASS with numerical caveats |
| P1-01 and P1-02 repairs | PASS |
| Checkpoint persistence and ordinary resume | PASS |
| Sealed-test authorization | **FAIL** |
| Gate evidence integrity | **FAIL** |
| GPU execution | PASS on substitute hardware, with limitations |
| New pytest suite | 17/17 passed |
| Regression suites | 102/102 passed |

**No repository files were modified. No sealed test documents were generated or evaluated.** Tests ran with the workspace mounted read-only and temporary outputs confined to disposable RAM-backed storage.

---

## 2. P0 findings

### P0-01 — Sealed evaluation can bypass the Stage D freeze contract

**Locations**

- `remapkv/regime2/kvbind_runner.py:147–159`
- `remapkv/regime2/kvbind_runner.py:168–199`
- `remapkv/regime2/kvbind_runner.py:735–770`
- `remapkv/regime2/kvbind_runner.py:1184–1233`

The CLI correctly rejects `--split test` in training modes, without the unlock flag, without a checkpoint directory, and with diagnostic best checkpoints.

However, `custom` evaluation can reach sealed-panel dispatch using an otherwise valid checkpoint from an arbitrary training configuration.

I reproduced this using a real one-step tiny training checkpoint. Execution was intercepted immediately before document generation.

```text
Sealed panel dispatch reached custom test smoke 7 tiny
[('a4_wy', 'final')] final step 1 examples 0
```

The runner verified the checkpoint successfully. It never required the complete set of 35 frozen primary checkpoints, the five prescribed Stage D seeds, successful Stage C continuation, or evidence of the required independent audit.

Turn-13 §6.4 explicitly requires the complete freeze before test access.

**Concrete fix:** Require `stageD_eval` for every sealed evaluation. Validate an independently frozen confirmation manifest containing all 35 final checkpoint digests, corresponding reader digests, evaluator and analysis hashes, metric contract, Stage C decision, and audit authorization before constructing the first test document.

Retain the existing per-file and post-evaluation verification.

### P0-02 — The aggregator can authorize altered training recipes and mislabeled seeds

**Locations**

- `remapkv/regime2/kvbind_eval_gates.py:280–312`
- `remapkv/regime2/kvbind_eval_gates.py:461–496`
- `remapkv/regime2/kvbind_eval_gates.py:567–582`
- `remapkv/regime2/kvbind_runner.py:82–88`

`_integrity()` checks only a subset of the prescribed configuration. It omits multiple architecture and optimization settings, including `d_state`, `d_bind`, `chunk_size`, `score_mode`, learning rate and query-diversity weight.

The gate also trusts `settings.seed` without reconciling it against training settings, cache identity, namespace seeds and document-generation seeds.

A full synthetic, in-memory readback through `gates.evaluate()` produced the following results.

| Synthetic evidence | Panels | Rows | Result |
|---|---:|---:|---|
| Stage C | 192 | 13,824 | PASS |
| Stage D | 180 | 25,920 | D1, D2 and D3 PASS |

The evidence contained altered architecture and optimization settings, contradictory seed metadata, missing namespace provenance and ledger generation seeds set to zero.

These were synthetic ledgers. No sealed documents were involved.

This permits confirmation of a materially different experiment even when all reported prediction metrics and ledger hashes reconcile.

**Concrete fix:** Independently enforce the complete locked recipe, exact preset, training settings, cache-key agreement, manifest identity and phase-specific RNG derivation. Recompute expected panel and rebind seeds from the declared experiment seed. Require agreement with the frozen confirmation manifest.

---

## 3. P1 findings

### P1-01 — D3 can certify superiority despite substantial unrelated-performance regression

**Location:** `remapkv/regime2/kvbind_eval_gates.py:541–555`

The superiority calculation correctly identifies the strongest recurrent comparator by mean target-paired accuracy and checks the positive paired lower confidence bound.

Its unrelated-preservation condition reuses absolute D1 thresholds. It never requires comparative preservation against GDN or the strongest comparator.

I reproduced this outcome with five identical synthetic seed results at both lengths.

| Metric | WY | GDN |
|---|---:|---:|
| Target paired | 100% | 93.75% |
| Unrelated, each world | 92.1875% | 100% |
| J4 | 92.1875% | 93.75% |
| Crossed-all3 | 100% | 100% |

```text
U vs GDN -0.078125 D3 PASS
```

Turn-13 §6.4 preserves unrelated performance as a superiority qualification. The referenced earlier standard in `26_web_turn11_diagnosis.md:797–798` explicitly required a positive unrelated advantage and lower bound against corrected GDN.

The harness leaves the comparative unrelated margin underspecified, which is why I classify this as P1.

**Fix:** Freeze the comparative unrelated criterion before confirmation and apply it separately to both worlds and lengths. Preserve the individual superiority and noninferiority decisions.

### P1-02 — Independent readback accepts impossible experimental interventions

**Locations:** `remapkv/regime2/kvbind_eval_gates.py:96–154,302–312`

The verifier recomputes outcomes against supplied labels, but insufficiently validates the experimental structure of those labels.

Synthetic readback accepted:

- Fresh answer IDs identical to the original answer IDs.
- Four crossed worlds with identical gold assignments.
- Missing evidence of the intended two independent crossed interventions.

These can produce perfect apparent rebinding or crossed accuracy without demonstrating the intended mechanism.

The actual generator enforces stronger semantics, including fresh-code exclusion at `remapkv/regime2/stage0a_benchmark.py:586–593`.

**Fix:** Validate fresh-answer disjointness, crossed 2×2 intervention topology, unchanged unrelated labels, eligible page ranges, directive exclusions and four-token answer lengths independently from the recorded metrics.

### P1-03 — The prescribed additive experiment does not share the WY initialization

**Locations:** `remapkv/regime2/kvbind_runner.py:92–115,729–746,776–777,1247–1250`

The additive router itself correctly shares every parameter with WY when initialized from the same master.

The prescribed `stageC_mech` experiment uses a different phase. Consequently, its master initialization, cache documents, presentation order, reader calibration and evaluation panels differ from the primary WY experiment.

Production-width initialization probe for seed 82 produced:

| Phase | Shared initialization SHA-256 prefix |
|---|---|
| `stageC_dev` | `2c52e2de927ed69b` |
| `stageC_mech` | `6ee684829875a3d1` |

Appending `a4_additive` to a completed training manifest through `--resume` also fails because the stored arm list must match exactly. I reproduced that rejection.

This follows the specified separate-phase preset, while preventing an identical-initialization paired additive comparison.

**Fix:** Include a paired WY control inside the mechanism phase, or explicitly reuse verified WY initialization, features, order and reader artifacts through a controlled diagnostic extension.

### P1-04 — Large custom GDN panels crash during quantile aggregation

**Locations:** `remapkv/regime2/kvbind_runner.py:459–464,499–504,1155–1174`

`_gamma_stats()` concatenates every token-level decay value and calls `torch.quantile()`.

The installed PyTorch implementation rejects inputs exceeding \(2^{24}\) elements.

Reproduced with 257 crossed 16K documents.

```text
RuntimeError: quantile() input tensor is too large
```

| 16K panel | Gamma values | Result |
|---|---:|---|
| Stage D, 128 pairs | 4,194,304 | Safe |
| Stage D, 64 quartets | 4,194,304 | Safe |
| Custom, 513 pairs | 16,809,984 | Crash |
| Custom, 257 quartets | 16,842,752 | Crash |

**Fix:** Use exact CPU order statistics with 64-bit indexing and linear interpolation. Preserve all requested documents.

There is **no silent 32-quartet cap** in the promoted runner.

### P1-05 — Model revision identity does not establish backbone weight identity

**Locations:** `remapkv/regime2/kvbind_runner.py:369–382,1252–1265`

The cache key implements the requested metadata hashes. However, the revision digest covers configuration, tokenizer configuration and the optional safetensors index. It does not cover the actual model weight contents.

Replacing a safetensors file while preserving its configuration and index permits stale feature reuse or evaluation with a different backbone.

The production-model check also verifies architecture rather than a pinned pretrained weight identity.

**Fix:** Bind the cache, training manifest and confirmation manifest to a verified immutable model revision and weight-file digests.

### P1-06 — Required diagnostics and gate activity are insufficiently verified

**Locations:** `remapkv/regime2/kvbind_eval_gates.py:336–363,466–496`

The aggregator checks diagnostic settings and clamp checkpoint identities. It does not validate the presence and completeness of the required decay trajectories, reader diagnostics, clamp intervention semantics or training history.

`writes_active` checks only the final validation `mean_alpha > 0`.

The synthetic full-study readback passed without the required reader and decay evidence.

**Fix:** Require the six prescribed training decay measurements, complete reader requests, correct clamp metadata, finite training history and an explicit gate-extinction criterion. Validate these before granting continuation.

---

## 4. P2 / informational notes

### P2 findings

| Location | Observation | Recommended action |
|---|---|---|
| `kvbind_router.py:149–155` | Gamma-one GDN uses FP64 internally while WY uses native FP32. A high-scale custom stress fixture exceeded the universal `1e-5` tolerance. | Add high-scale equivalence coverage or use the identical WY computation for the explicit one intervention. |
| `kvbind_router.py:184–189`, `kvbind_runner.py:491`, `nope_router.py:125` | Telemetry uses the prescribed `1e-12` floor. The actual recurrence floors decay at `1e-6`. | Report effective retention or a floor-hit count alongside raw telemetry. |
| `kvbind_runner.py:132,428–433` | Omitting `--cache-dir` gives in-memory caching. Literal `--cache-dir None` produces `PosixPath('None')`. | Document omission or normalize the literal sentinel. |
| `kvbind_runner.py:833–834` | `trainable_params` includes structurally inactive parameters, including `static_q` in WY. | Separate declared and effective trainable parameter counts. |
| `kvbind_runner.py:1144–1145,1181` | A 512-token smoke run uses the `4k` diagnostic label. | Include actual sequence length in every diagnostic summary. |
| `kvbind_eval_gates.py:388–400` | Any nonempty valid reference ledger directory is accepted as the s81 reference. | Verify the expected reference inventory and 288-document identity. |
| `kvbind_eval_gates.py:629–638` | A valid failed gate exits with process status zero. | Make automation inspect `passed`, or provide an explicit failure exit status. |
| `test_kvbind.py:593–619,715–749` | Boundary and tampering tests exist, but there is no complete positive multi-seed study test with adversarial protocol mutations. | Add full synthetic Stage C and D acceptance and rejection fixtures. |

### Router mathematical verification

The following checks passed.

| Arm or property | Verification |
|---|---|
| `a4_wy`, `a4_innov`, `a2_gdn`, `query_blind`, `c0_static` | Pilot replay, logits, states, input gradients and parameter gradients |
| A3 | Exact transpose initialization after shared copying, positive beta initialized to one, normalized injection, zero-state invariance |
| A3 telemetry | Independent numerical agreement within `1.79e-7` |
| Slots | Eight slots, independently trainable scales initialized to eight, correct clipping, no dimension divisor, chronological EMA |
| Additive | FP64 accumulation and chunk-boundary projection to 16, zero extra parameters |
| GDN | Native and both overrides, detached telemetry, override validation and causality |
| All eight arms | BF16 inputs, FP32 router outputs, finite gradients and zero-state invariance |

The default-scale gamma-one probes produced a worst observed discrepancy of `7.15e-7`.

The separate high-scale stress probe produced:

```text
Maximum state difference       4.544854e-07
Maximum logits difference      1.525879e-05
Maximum bind_qk gradient diff  2.235174e-05
```

Relevant implementation locations are `remapkv/regime2/kvbind_router.py:106–155,161–243,245–313,330–353`.

#### State accounting

At the production dimensions, all reported recurrent-state counts are correct.

| Arm | Readable | Auxiliary | Total |
|---|---:|---:|---:|
| WY | 4,096 | 0 | 4,096 |
| Innov | 4,096 | 4,096 | 8,192 |
| GDN | 4,096 | 0 | 4,096 |
| A3 | 4,096 | 0 | 4,096 |
| Slot memory | 1,024 | 0 | 1,024 |
| Query-blind | 4,096 | 0 | 4,096 |
| C0 | 0 | 0 | 0 |
| Additive | 4,096 | 0 | 4,096 |

### P1-01 and P1-02 historical repairs — verified

**Balanced routing:** `kvbind_runner.py:1105–1125,1171–1174` computes balanced accuracy from each checkpoint’s own rows and associates the correct SHA.

I ran an additional 1,000-step tiny CPU experiment with genuinely different selected and final checkpoints.

| Checkpoint | Step | Balanced accuracy | SHA prefix |
|---|---:|---:|---|
| Final | 1,000 | 6/40 = 15.0% | `0fb5fbb4cd2590b3` |
| Best | 250 | 7/40 = 17.5% | `67ba5373ecfed59d` |

Independent readback accepted both.

**Zero crossed validation:** `kvbind_runner.py:385–400,556–577,623–636` correctly handles empty crossed validation, records null crossed metrics and selects using J4 followed by negative CE. Training, checkpointing and evaluation completed successfully.

### Checkpoint and cache verification

The ordinary persistence implementation is sound.

- Atomic replacement at `kvbind_runner.py:222–233,659–664,846–855`.
- File and tensor verification at `:667–674`.
- Completed-arm verification and skipping at `:778–793`.
- Partial-resume feature identity checks at `:813–818`.
- Before-and-after evaluation verification of loaded modules, checkpoint files and manifest at `:1198–1203,1232–1241`.
- Cache key, metadata digest and feature tensor verification at `:369–382,415–456`.

The tests exercise real checkpoint corruption, altered tensor contents, post-load file changes, cache corruption and interrupted training.

The training generator constructs the vocabulary manifests for all splits at `nope_router_runner.py:138–184`. This includes test vocabulary metadata. Training and validation do not generate sealed test documents.

### GPU memory and BF16 safety

The requested RTX 3080 Ti was unavailable. I performed a bounded GPU execution check using the available RTX 4060 Laptop GPU with 8,188 MiB, a randomly initialized Qwen2 model matching the production architecture and 1,543,714,304 parameters, BF16 weights, SDPA and the official tokenizer.

| Operation | Peak allocated MiB |
|---|---:|
| Reader calibration, 4K and 16K | 4,510.60 |
| Router backward, all eight arms | 3,495.38 |
| 4K pair | 3,590.38 |
| 4K quartet | 3,626.73 |
| 16K pair | 5,400.71 |
| 16K quartet | 5,548.10 |

Peak reserved memory reached 6,362 MiB. Allocated memory returned to approximately 2,987 MiB after each evaluated document.

Each evaluation included all eight routers, both GDN clamps, frozen and copy generation, forced-gold teacher passes and prefix-KV audits.

I found no cumulative GPU retention defect.

- `kvbind_runner.py:1051–1102` confines the decode cache and hosts to a single document invocation. Explicit `cache_clear()` is unnecessary for this acyclic local lifetime.
- `:1088–1091` transfers detached decay observations to CPU.
- `:1133` disables evaluation autograd.
- `:691–696` retains only four teacher-forced logits positions.
- `:801–808,1095–1097,1137–1140` separates the optional calibrated reader from primary generation.

**Host RAM caveat:** Cold construction of the full 800-document training cache plus 24 validation documents requires at least approximately **18.33 GiB** for BF16 hidden features alone, before IDs, questions and runtime overhead. Disk caching still incurs the initial construction cost.

The GPU measurements support feasibility. They do not certify the actual pretrained checkpoint, a complete production study, or the requested 3080 Ti environment.

### GDN interval and tokenizer verification

All five interval definitions at `kvbind_runner.py:474–496` matched independent scalar calculations for pairs and crossed documents at 512, 4,096 and 16,384 tokens. Zero decay and empty intervals were also exercised. No off-by-one error or NaN was found.

The official [Qwen tokenizer](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/tokenizer.json) and [tokenizer configuration](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/tokenizer_config.json) were inspected in memory.

| Candidate | TinyTokenizer | Qwen2.5-1.5B-Instruct |
|---|---|---|
| EOS | Absent | 151645 |
| Digits | 48–57 | 15–24 |
| Single-token punctuation count | 8 | 10 |
| `-\n` | Multi-token | 6913 |
| `.\n` | Multi-token | 624 |

`kvbind_runner.py:859–869,883–905` correctly filters multi-token candidates, preserves token ID zero, excludes the gold fourth digit and returns null when no EOS candidate exists.

### Gate arithmetic

The following calculations match the harness.

- Stage C mean and every-seed floors, independently at both lengths.
- D1 mean floors, strict confidence-bound inequalities and retained individual-seed floors.
- D2 generation thresholds and conditional rebinding denominators.
- D3 target advantage of at least five percentage points, positive paired lower bound, and strict noninferiority bound above `-0.03`.
- Student-\(t\) critical values `2.776445` for five seeds and `4.302652729696142` for three.
- Document-level paired discordances and seed-level paired differences.

Relevant locations are `kvbind_eval_gates.py:41–50,209–246,403–458,513–564`.

Both GDN clamp arms correctly enter separate final-only groups. Declared additive rows also verify successfully. Including additive as an eighth primary arm correctly fails the locked seven-arm protocol check.

The actual Stage B+ v4 reference directory resolved to **288 distinct document hashes**. Cross-seed and reference-overlap rejection were exercised. Actual Stage C/D disjointness remains unverified because those production reports were not supplied.

---

## 5. Verification commands and outputs

### Frozen assets and collateral edits

```bash
git diff --name-only -- remapkv
git diff --cached --name-only -- remapkv
```

Both produced empty output.

```bash
sha256sum remapkv/core.py remapkv/phase2_benchmark.py \
  remapkv/regime2/{rope_adapter,stage0a_benchmark,stage0a_runner}.py
```

```text
11373479b67647baf5dd66e9df61fb89da8685125703c4def9e31afe3605ae76  remapkv/core.py
c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98  remapkv/phase2_benchmark.py
a806360fac1b2e386d20c93296e8a0383fc29210950eff8ec9a44d87c3a70215  remapkv/regime2/rope_adapter.py
c2ac3348fbaa227cf96cbc0c90f7dd5aa570af3969a4404589d0f08d45658c18  remapkv/regime2/stage0a_benchmark.py
56e7a96fce7ac452b26a1acb6b677aad6ac1649b5eabf0d0d6e3bcc24a5704f6  remapkv/regime2/stage0a_runner.py
```

**5/5 exact matches.**

The four audited files are untracked and total exactly 3,071 lines. The initial workspace also contained 291 untracked files under `remapkv/runs/` and a tracked modification to `workflow/ROADMAP.md`. Consequently, an absolute repository-wide claim that only four new files exist cannot be certified.

### New production tests

```bash
pytest -v remapkv/tests/test_kvbind.py
```

```text
collected 17 items
============================= 17 passed in 10.53s ==============================
```

### Regression tests

```bash
pytest -q remapkv/tests/test_gate0_math.py remapkv/tests/test_nope_router.py
```

```text
........................................................................ [ 70%]
..............................                                           [100%]
102 passed in 8.59s
```

Both suites ran with bytecode generation and pytest cache persistence disabled.

**Test-quality assessment:** The suite contains substantive numerical references, real forward/backward replay, actual corruption cases and end-to-end checkpoint roundtrips. Its main deficiency is missing adversarial coverage of complete-study authorization and experimental provenance.

---

**Final disposition:** The promoted router is technically promising, and both historical reporting defects are repaired. Resolve P0-01 and P0-02, together with the P1 findings affecting protocol validity and comparator fairness, before authorizing Stage D. Keep the sealed test locked.