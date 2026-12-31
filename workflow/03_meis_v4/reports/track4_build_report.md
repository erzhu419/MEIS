# Track 4 build report

The CPU suite passed all 24 tests, including two optimizer updates and held-out evaluation for each of the five arms on both benchmark regimes. The short runs establish routing behavior and numerical stability. They do not establish an accuracy improvement over the historical 19.14% glued result.

## Files

| Path | Purpose |
| --- | --- |
| `hegelkv/v4/track4_quotient_fiber.py` | Directory, class reduction, beam allocation, affine fiber, physical portals and arm builder |
| `hegelkv/v4/run_track4.py` | Matched training, separate evaluation and strict JSON output |
| `hegelkv/tests/test_v4_track4.py` | Deterministic CPU regressions and protected-path checks |
| `workflow/03_meis_v4/reports/track4_build_report.md` | Build decisions and verification results |

## Routing and supervision

`QuotientContractedDirectory` reuses the frozen directory and `EquivalencePartitioner`. The smallest physical node ID identifies each mutual singleton, pair or triangle within a row and level. The class ID tensor has a batch axis. The inherited `node_level` slot stays outside the fields subset by the executor during edits.

Each parent offers its original children in order. The executor joins all parents for each request before the allocator runs the FP32 `scatter_reduce_(amax)` with autocast disabled. The reduction covers every valid, affordable physical offer for each class. An absent sibling under an unvisited parent cannot redirect a slot. A live portal can explicitly offer another node. STOP retains its separate summary purchase semantics.

The allocator admits one winner per class, resolves equal scores by ascending physical ID, and resolves repeated paths to the same ID by offer order. It maps selected indices back into the untouched physical slate. This keeps the winning query update, parent, dependencies, children and page charge together. The training trace retains the scores of losing offers so a reachable gold member still contributes to route supervision. Later depths depend on the chosen beam, so losing a parent can still make its descendants unreachable.

The sham conjugates the graph by cycling the largest member of each clique among cliques of equal size on the same row and level. Original recipient weight slots and masks stay bitwise identical. A stratum containing only one clique cannot be rewired while retaining every node's degree. Quotient-off bypasses the class reduction, shared base and portals even when the bank already exists.

## Arms and measurements

| Arm | Behavior |
| --- | --- |
| `t4_glued_baseline` | Calls the unchanged `m4_quotient_glued` builder and trains under the same schedule |
| `t4_contract_only` | Hard class maximum over original Poincaré scores without a peer toll |
| `t4_contract_sham` | Same scorer and allocation with the weight-preserving permutation |
| `t4_contract_fiber` | Shared class base with a gated per-member tangent displacement |
| `t4_contract_fiber_portal` | Fiber plus live `Kind.EDGE` offers, with the physical link weight charged only on the edge |

The fiber uses the mean of the sorted class keys as its common base input. Separate query and ordered node-role projections produce rank-8 codes by default. Both use the displacement `sigmoid(g) * (A z + t)`. Zero initialization of `A` and `t` gives exactly the base chart at startup. The gate starts at `sigmoid(-2)` and can train once the displacement moves. Track 3B supplies the smooth exponential map and distance. The learnable curvature uses its nonnegative softplus parameterization. The learned projection can mix roles and has no explicit discrete permutation constraint.

| Metric | Denominator and interpretation |
| --- | --- |
| `quotient_active_rate` | Fraction of eligible indexed nodes with a peer |
| `class_contraction_rate` | Fraction of feasible non-STOP routing offers removed by the class reduction |
| `duplicate_class_prevented_rate` | Fraction of routing slots in the uncontracted feasible top B that would repeat a class |
| `argmax_switch_rate` | Fraction of contested classes where a peer strictly beats the lowest-ID offered member |
| `ovr` | Vertical peer score override rate. Contracted arms never replace a vertical score with a donor score |
| `hop_rate` | Executed physical hops per query |
| `j_rt` | Executor peak joint routing width before pruning |

Empty denominators yield zero. The glued control reports its original override counter and zero for the three contraction-specific measurements. Counters reset at each evaluation length.

## Verification

The following commands ran on CPU with bytecode and pytest cache writes disabled.

```sh
python3 -m pytest -q hegelkv/tests/test_v4_track4.py
python3 hegelkv/v4/run_track4.py --arm t4_contract_fiber_portal --regime r3_compact_ood --steps 2 --device cpu
```

Pytest reported **24 passed in 4.53s**. Tests compare the reduction with a brute-force oracle, check the gradient at tied maxima, exercise cross-parent purchases, and verify the losing gold leaf's gradient. They also cover partial edit batches, mutual sham classes, flat and positive curvature, gate and affine updates, physical edge removal and matched initial weights.

The CLI completed two AdamW steps with seed 1, two training pairs per step and two OOD evaluation pairs at length 512. Only the public batch entered the model. Training used the existing balanced span decoder and loss with route and event weights 1.0 and 0.2. R3 uses four page purchases and the compact OOD split. R4 uses one page purchase and the native test split. Evaluation used inference mode and separate sampler seeds. The JSON parsed and reserialized with `allow_nan=False`.

| Portal smoke measurement | Result |
| --- | --- |
| Accuracy over 48 queries | 0.166667 |
| B, D, E, F accuracy | 0, 1, 0, 0 |
| Causal contrast and copy spurious rate | -0.125 and 0.125 |
| Active, contracted, duplicate prevented, argmax switch | 0.277778, 0.142857, 0.05, 0.8 |
| Fiber gate and learned curvature | 0.119055 and 1.002491 |
| Joint routing peak, hops per query, vertical overrides | 20, 0, 0 |
| Parameters and peak VRAM bytes | 139466 and 0 |
| Training and evaluation time | 0.991 s and 0.059 s |

The 512-token smoke sample took no physical hop. A controlled scene took one edge to node 9 and purchased its leaf. Additional CPU runs with one training pair per step and one evaluation pair per length checked the portal arm at 4096 and 16384 tokens. R3 took 1.0 hop per query at both lengths and R4 took zero. All four cells had zero vertical overrides. Separate CPU FP16 and BF16 runs completed two training steps for the sham and portal arms on both regimes with finite JSON at lengths 512 and 4096. GPU behavior and full training accuracy remain unmeasured.

## Scope check

The frozen directories and named v3 files returned an empty `git diff --name-only 744ff24 -- <paths>`. Including the other v4 tracks in that comparison lists eight Wave 1 additions that predate this work. Their diff against the Track 4 branch point `d308264` is empty. The tests check both baselines. The commit is limited to the four files above and contains no checkpoints or run logs.
