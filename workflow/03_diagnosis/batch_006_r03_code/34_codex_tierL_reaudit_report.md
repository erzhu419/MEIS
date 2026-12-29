## 1. Verdict

**`FAIL_P0_FOUND` — HOLD Stage D authorization.**

Two P0 and two P1 findings remain open. The original CLI bypass is closed, and all 25 tests pass. Independent adversarial checks nevertheless reproduced acceptance of invalid authorization and experimental evidence.

**No repository files were modified. No sealed test documents were generated or evaluated.** All additional mutations were performed in memory using synthetic evidence.

## 2. Closure Table

File references below are relative to `remapkv/regime2/`, except `test_kvbind.py`, which resides in `remapkv/tests/`.

| Finding | Status | Verification and exact location |
|---|---|---|
| P0-01 | **OPEN** | CLI restrictions work at `kvbind_runner.py:157–167,203–204`. The freeze builder verifies all five directories at `kvbind_eval_gates.py:253–299`. Noncurrent checkpoint inventories remain replaceable at `kvbind_eval_gates.py:202–233`, `kvbind_runner.py:1255–1260,1277–1317`. |
| P0-02 | **OPEN** | Locked settings and ledger RNG checks work at `kvbind_eval_gates.py:44–51,104–166,576–590`. Contradictory training and cache evidence still passes at `:115–124,829–833,861–864,958–972`. |
| P1-01 | **CLOSED** | Strict comparative unrelated LCB above −0.02 for both worlds, both lengths and every tied leader, alongside absolute floors. `kvbind_eval_gates.py:713–741,927–954`. |
| P1-02 | **OPEN** | Four-token lengths, crossed topology and unchanged E2 are enforced. Fresh-answer disjointness and remote-page upper bounds remain incomplete. `kvbind_eval_gates.py:318–340,384–402`. |
| P1-03 | **CLOSED** | Paired WY/additive preset with shared initialization, cache, order, reader and evaluation documents. `kvbind_runner.py:114–115,835–836,860–891,905–907,1113–1149`. |
| P1-04 | **CLOSED** | CPU FP64 sorting and interpolated order statistics replace `torch.quantile`. `kvbind_runner.py:493–520`. |
| P1-05 | **CLOSED** | Actual weight and metadata contents are hashed and bound through cache, training and confirmation. `kvbind_runner.py:377–416,792–805,854–857,1255–1260`; `kvbind_eval_gates.py:275–277`. |
| P1-06 | **OPEN** | Six-step decay history, WY finite loss/CE/gradient history and activity floors work. Clamp equivalence and diagnostic completeness remain insufficient. `kvbind_eval_gates.py:752–845`. |

**Closure count — 4/8 CLOSED, 4/8 OPEN.**

## 3. Remaining Findings

### P0-01 — Five-seed freeze can still be bypassed

The runner validates the current seed against its physical checkpoints. For the other four seeds, it checks digest syntax and a checksum contained within the supplied manifest.

I exercised the actual `_evaluate()` path with serialized tiny-model fixtures and intercepted `_eval_panels` before document creation.

| Adversarial input | Observed result |
|---|---|
| `--preset custom --split test` with unlock and manifest | Rejected, exit 2 |
| Missing unlock or confirmation manifest | Rejected, exit 2 |
| Missing seed-95 final checkpoint entry | Rejected |
| Altered seed-91 WY digest with refreshed inventory checksum | Rejected |
| Altered seed-95 WY digest with refreshed inventory checksum | **Dispatch reached** |
| Seed-91 inventory duplicated into seeds 92–95 with refreshed checksum | **Dispatch reached** |

The last case requires only one distinct training inventory to satisfy the five-seed check.

Additionally, `kvbind_eval_gates.py:169–186` accepted an authorization JSON declaring `PASS_P0_ZERO` while its correctly hashed audit document stated `FAIL_P0_FOUND`.

**Required repair:** Establish an independently trusted confirmation-manifest identity or reverify all five physical inventories before sealed dispatch. Bind authorization to an authoritative audit decision.

### P0-02 — Contradictory training provenance still passes

All 27 locked configuration fields were independently checked across both stages. All **162/162** mutations were rejected across settings-only, training-settings-only and simultaneous mutations.

However, full synthetic readback through the actual `evaluate()` function produced these results.

| Mutation | Result |
|---|---|
| Altered `lr`, `d_bind` or `lambda_qdiv` in both settings records | FAIL |
| Altered Stage D `d_state` with confirmation supplied | D1/D2/D3 FAIL |
| Zeroed namespace or JSONL seed | Rejected |
| Incorrect or zeroed `rebind_seed`, with ledger hashes recomputed | Rejected |
| Incorrect cache-key seed with recomputed checksum | FAIL |
| All 1,200 recorded WY learning rates set to zero, confirmation supplied | **D1/D2/D3 PASS** |
| Recorded training-cache seed zero, confirmation supplied | **D1/D2/D3 PASS** |
| Incorrect generator and feature-builder hashes with recomputed cache-key checksum | **D1/D2/D3 PASS** |
| Incorrect common model digest without supplying confirmation manifest | **D1/D2/D3 PASS** |

The runner records actual training LR and cache-generation seeds at `kvbind_runner.py:420–421,446,633–671`. The evaluator does not reconcile those observations with the prescribed schedule and RNG derivation.

The optional confirmation-manifest behavior follows the narrower repair specification. It remains insufficient for the prior audit's stronger independent certification requirement.

**Required repair:** Reconcile actual training records, cache-generation metadata and implementation-derived cache identities. Require confirmation-manifest verification for authoritative Stage D certification.

### P1-02 — Impossible interventions remain admissible

Three separate full Stage C readbacks passed after recomputing the affected ledger hashes.

| Synthetic mutation | Gate result |
|---|---|
| Swap the two original target answers and label them fresh | **PASS** |
| Replace a 4K gold page with page 9999 across matching evidence | **PASS** |
| Replace an excluded directive page with page 9999 | **PASS** |

`kvbind_eval_gates.py:338–340` checks freshness against each corresponding original answer. The generator excludes the entire original codebook at `stage0a_benchmark.py:586–593`.

`kvbind_eval_gates.py:323–324` lacks the remote upper bound. Production reader settings require pages within `1..55` at 4K and `1..247` at 16K, subject to directive exclusions.

**Required repair:** Enforce disjointness against all available original answers and validate gold, predicted and excluded page ranges independently.

### P1-06 — Clamp semantics and diagnostic completeness remain incomplete

The initialization clamp currently permits:

```text
sigmoid(9.5)          = 0.9999251537724895
Distance from 1.0     = 0.0000748462275105
Acceptance tolerance  = 0.0001
```

Consequently, `kvbind_eval_gates.py:775–777` accepts the gamma-one intervention as the initialization clamp.

A full synthetic Stage C evaluation passed after replacing the initialization clamp with `gamma=1` throughout all four panels.

A separate full evaluation also passed with:

- Missing gamma quantiles and distribution statistics.
- Contradictory decay summaries containing `D=10` and `R=0.2`.
- Missing native GDN best-checkpoint telemetry.
- Missing reader digit probabilities, margins and correctness fields.
- Count-only `page_108` summaries.

The required six decay steps, missing training records, nonfinite CE, missing `page_108` and `mean_alpha=0.000499` were correctly rejected.

**Required repair:** Tighten clamp tolerance sufficiently to distinguish the interventions, validate override metadata, require complete telemetry fields, and reconcile reader summaries against their individual requests.

### Remaining P2 findings

| Location | Finding |
|---|---|
| `kvbind_router.py:149–155` | High-scale gamma-one numerical discrepancy persists. A custom CPU stress fixture produced a `bind_qk.weight` gradient difference of `1.04904e-5`, exceeding the universal `1e-5` tolerance. |
| `kvbind_runner.py:892–896` | Effective parameter accounting still includes inactive parameters in `query_blind` and `c0_static`. A small fixture reported 9,427 versus 7,315 connected parameters and 9,667 versus 3,425 respectively. |
| `kvbind_eval_gates.py:675–687` | The s81 reference validator accepted an unrelated two-document smoke ledger. The genuine reference contains 288 distinct document hashes. |

The previous cache sentinel, decay-floor reporting, diagnostic sequence-length, optional strict-exit and full synthetic-study test deficiencies have been addressed.

## 4. Verification Outputs

### Git integrity

```bash
git diff --name-only -- remapkv
git diff --cached --name-only -- remapkv
```

Both commands produced empty output.

The four audited files remain untracked. Their SHA-256 hashes were unchanged across this audit. Empty tracked diffs alone do not establish a clean workspace.

### Frozen assets

All five digests match the prior audit exactly.

```text
11373479b67647baf5dd66e9df61fb89da8685125703c4def9e31afe3605ae76  core.py
c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98  phase2_benchmark.py
a806360fac1b2e386d20c93296e8a0383fc29210950eff8ec9a44d87c3a70215  rope_adapter.py
c2ac3348fbaa227cf96cbc0c90f7dd5aa570af3969a4404589d0f08d45658c18  stage0a_benchmark.py
56e7a96fce7ac452b26a1acb6b677aad6ac1649b5eabf0d0d6e3bcc24a5704f6  stage0a_runner.py
```

**5/5 PASS.**

### Requested pytest suite

```bash
PYTHONDONTWRITEBYTECODE=1 pytest -v remapkv/tests/test_kvbind.py \
  -o cache_dir=/tmp/pytest_reaudit_cache
```

```text
platform linux -- Python 3.10.12, pytest-9.0.3
cachedir: /tmp/pytest_reaudit_cache
collected 25 items
============================= 25 passed in 29.05s ==============================
```

Exit status `0`. Temporary pytest artifacts were confined to `/tmp`.

### Additional independent verification

| Check | Result |
|---|---|
| Synthetic Stage C baseline | PASS — 192 panels, 13,824 rows |
| Synthetic Stage D baseline with confirmation | PASS — 180 panels, 25,920 rows |
| Locked configuration mutations | 162/162 rejected |
| D3 comparative boundary cases | 48/48 correct |
| `_gamma_stats`, 17,000,000 values | PASS |
| `_distribution`, 17,000,000 values | PASS — exact expected interpolated quantiles |
| Weight and metadata byte-mutation checks | PASS |
| Actual sealed documents generated | **0** |

The additional probes used synthetic evidence and CPU fixtures. Production pretrained checkpoints and real Stage C/D results were outside this verification.

**Final disposition: `FAIL_P0_FOUND`. Keep the sealed test locked pending resolution of P0-01, P0-02, P1-02 and P1-06.**