# Tier-L Forensic Audit — `exp/quotient-wormhole`

**Result: FAIL — 3 P0 defects, 2 P1 observations.**

The protected-path `git diff 6f627e5` returned exit code **0**, with zero diff across all specified paths. No files were modified.

I used read-only source inspection and isolated PyTorch probes. I did not import the excluded executor or vanilla implementation. Consequently, full end-to-end numerical parity remains unverified.

## P0 — Release blockers

### P0-1. Masked suffix width changes visible equivalence classes

**Location:** `hegelkv/quotient/equivalence.py:93–104,140–144`

Greedy matching uses `posting[:, i::self.K + 1]`. Its scheduling depends on global posting rank, which incorporates the allocated widths of preceding levels, including masked pages.

I reproduced this with the default partitioner, `degree=2`, `state_dim=16`, and 24 identical visible leaf inputs across both runs.

| Allocated leaves | Masked leaves | Parent 1 partner | Glued page ordinals |
|---:|---:|---:|---|
| 25 | 1 | 0 | 0–3 |
| 26 | 2 | 2 | 8–11 |

Parent IDs in this table are level-local. The visible parent keys and their posting order were unchanged.

This violates the strict visible-only partition requirement. It exposes suffix-width dependence, although I found no masked-content leakage at fixed width.

**Minimal fix:** Schedule greedy matching using level-local posting rank, `(rank - start) % (K + 1)`, preserving disjoint forward windows. Add a regression test that appends fully masked suffix pages and compares level-local peers and weights.

### P0-2. Reciprocal links can pay `log(w)` twice

**Location:** `hegelkv/quotient/m4_quotient.py:68–72,79–82,163–166,181–189,224–234`

In glued Case B, leaf \(u\) offers its equivalent leaf \(v\). The destination retains \(u\) as a scoring peer. The scorer can therefore produce

\[
s'_v=\max(s_v,\;s_u+\log w_{uv})+\log w_{uv}.
\]

The same failure occurs for reciprocal portal edges.

I reproduced both paths using the actual partitioner, proposal methods and quotient scoring logic with an isolated base scorer.

| Input | Value |
|---|---:|
| \(s_u\) | 0 |
| \(s_v\) | −1 |
| \(w_{uv}\) | 0.8 |
| Expected single toll | −0.223144 |
| Actual score | **−0.446287** |

Both weight contributions received gradients of approximately `1.25`.

**Minimal fix:** Carry the originating node or leaf ID for direct extra slots. Waive the inner `log(w)` when the winning peer is the reverse of the already charged link. Preserve distinct parent and child relationship penalties.

`hegelkv/tests/test_quotient_wormhole.py:209–223` misses this because the inner peer weights are all unity.

### P0-3. Per-length quotient rates are incorrectly aggregated

**Locations:**
- `hegelkv/quotient/equivalence.py:155`
- `hegelkv/quotient/m4_quotient.py:114–116,132–133`
- `hegelkv/train_eval.py:860–863,906–911,942`
- `hegelkv/r6_qwen_adapter.py:688–694,733`

The implementation averages ratios across indexing calls and evaluation batches without preserving their denominators.

I reproduced the discrepancy using the actual statistics helper.

| Metric | Batch 1 | Batch 2 | Reported | Correct pooled rate |
|---|---:|---:|---:|---:|
| Active rate | 6/8 | 0/2 | 0.375 | **0.600** |
| Override rate | 4/8 | 0/2 | 0.250 | **0.400** |

The reported values can depend on evaluation batch boundaries and diagnostic prefix splits.

I classify this as a measurement-contract P0 because the requested per-length rates must represent the evaluated population.

**Minimal fix:** Accumulate detached integer counts for active nodes, eligible nodes, overrides and valid candidates. Divide once per evaluation length and regime.

## Mandatory check results

| Check | Finding |
|---|---|
| Protected paths unchanged | **PASS** |
| Row-local centering and hashing | **PASS** at fixed allocated width |
| Masked payload and NaN exclusion | **PASS** in isolated forward/backward probes |
| Masked suffix-width invariance | **FAIL — P0-1** |
| Private payload or target access | No direct access found in quotient code |
| Inherited Poincaré parameters, `tq`, `aux` | **PASS structurally** through inheritance and `super().score()` |
| Unit-weight maximum and inflation | **PASS** mathematically, with no `+log 2` |
| `Kind.EDGE` guard | **PASS** — `logsigmoid(12) = −6.144193e−6` |
| Invalid and padded logarithms | **PASS** in isolated forward/backward probes |
| Single reciprocal-link toll | **FAIL — P0-2** |
| Reflexivity, symmetry, transitivity and disjointness | **PASS** for ordinary partitions |
| Maximum class size | **PASS** for positive configured degrees |
| Centered norm threshold | **PASS** for `centered_norm <= 1e-3` |
| Bounded candidate probing | **PASS** — eight probes per node |
| Dense `[N,U,U]` allocation | None observed through `U=1365` |
| R3 zero-padding safety | Added scoring masks are safe under zero-padding |
| R4/R6 active-frontier exclusion | **PASS** in isolated proposal probes |
| Glued Case B leaf ordinals | **PASS** under the balanced directory numbering contract |
| `_Directory` subclass compatibility | **PASS structurally** |
| Both automatic off-replay restoration paths | **PASS**, including injected replay exceptions |
| Off accuracy and `quotient_drop` arithmetic | **PASS** in the inspected diffs |
| Per-length active and override rates | **FAIL — P0-3** |
| Sham counts, level preservation and self-loop exclusion | **PASS** |

The probing stage is bounded by \(O(UK)\) for fixed embedding dimension. Posting construction additionally performs width-\(U\) sorts.

## P1 — Non-blocking observations

- **Valid sham weights can be clipped.** `hegelkv/quotient/m4_quotient.py:68,82` floors valid weights at `1e-6`. With `tau=0.9` and cosine `−1`, the actual sham weight is approximately `2.50e-7`. Its logarithm changes from `−15.2` to `−13.8155`, and the clamp suppresses its gradient. Use a dtype-appropriate positive minimum.
- **Duplicate inactive portal destinations remain possible.** `hegelkv/quotient/m4_quotient.py:181–189` excludes active frontier members, but two active members of a triangle can independently offer the same inactive third member. I reproduced this at proposal time. Downstream executor deduplication remains unverified.

## Verification boundaries

The supplied tests cover both quotient arms, R3/R4/R6, suffix substitution, gradient finiteness, checkpoint restoration and off-mode parity. Their presence does not establish that they currently pass.

Specifically, the `<1e-5` end-to-end vanilla reduction, actual executor `prepend`/`pack` behavior, `prepare_direct_frozen_space()` internals and complete existing-arm non-regression cannot be independently certified from the permitted source scope alone. The inspected diffs preserve existing arm dispatch, and both replay implementations restore `set_quotient_off(False)` in `finally`.

VERDICT: FAIL_P0_3