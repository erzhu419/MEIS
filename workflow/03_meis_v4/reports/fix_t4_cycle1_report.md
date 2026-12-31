# Track 4 Cycle 1 fixes

All 30 Track 4 CPU tests passed. Both native R4 smoke runs completed two optimizer steps, produced finite JSON and reported `ovr == 0.0`.

## Physical target accounting

The allocator now keeps the best feasible non-STOP path per request and physical node after computing `fits`. The stable ID sort preserves original path order for equal scores. Class reduction, switch counts and the reference top B use the same physical targets. STOP still competes as a separate purchase. Selected indices map back to the original slate, which retains every supervised offer and the pre-pruning width measurement.

The two [Wave 2 audit](02_tierL_wave2_audit.md) cases reproduced on CPU with the portal arm and the runner's default two training steps. Counts below are switches divided by contested classes.

| R4 seed | Length | Shared EDGE and CHILD target | Before | After | Peak width before and after |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 | 4096 | 212 | 52/97 | 52/89 | 23 |
| 4 | 16384 | 981 | 14/52 | 12/50 | 23 |

The first replay removed eight false contests. The second removed two false contests and both false switches. The focused test also covers an exact tie, a higher unaffordable score and a STOP at the same ID. It recorded zero contests, switches and duplicate classes. An independent CPU calculation matched the selected indices and all six allocation counters across 256 randomized rows.

## Sham and matched control

The sham moves recipient rows, weights and edge parameters together and relabels donor IDs with the same permutation within each row, level and degree. On the seed 1 R3 compact OOD-512 replay, reverse-weight mismatches fell from **288/720 to 0/720**. Tests verify class-size histograms, reciprocal membership, transitivity, equal reverse weights and gradients through the permuted weights.

`t4_contract_off_matched` shares the `t4_contract_only` builder, geometry and initialization, with `set_quotient_off(True)`. The two-parent test compares its full route trace with a manually disabled contract-only model. IDs, kinds, masks, scores, choices and costs match exactly. Both regimes exercise the new CLI arm.

## Verification

```sh
python3 -m pytest -q hegelkv/tests/test_v4_track4.py
python3 hegelkv/v4/run_track4.py --arm t4_contract_off_matched --regime r4 --device cpu --steps 2
python3 hegelkv/v4/run_track4.py --arm t4_contract_fiber_portal --regime r4 --device cpu --steps 2
```

Pytest reported **30 passed in 5.28s**. The CLI runs used one CPU thread, seed 1, length 512 and two pairs per batch. Each stdout report parsed and reserialized with `allow_nan=False`. Both the top-level and nested evaluation cells had zero overrides.

| Arm | Last loss | Peak width | Contraction rate | Switch rate | ovr |
| --- | ---: | ---: | ---: | ---: | ---: |
| `t4_contract_off_matched` | 11.295983 | 20 | 0 | 0 | 0.0 |
| `t4_contract_fiber_portal` | 11.306520 | 21 | 0.26 | 0.5 | 0.0 |

Neither short smoke run executed a hop. The controlled portal test separately verifies a live edge traversal. These CPU checks establish routing behavior and numerical stability. Full training and GPU performance remain unmeasured.

The full frozen-path diff against `744ff24` was empty. The auxiliary guard checks only the nine Wave 1 files present under `hegelkv/v4/` at `d308264`. A simulated tarball without `.git` triggered `pytest.skip` before any Git command. The change set contains only the Track 4 implementation, runner, tests and this report.
