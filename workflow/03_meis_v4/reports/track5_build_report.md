# Track 5 · Multi-head dynamic metric

Each metric arm swapped **128/128** Condition 10b pairs on a fresh CPU run. Both additive controls swapped **0/128**. The same results held when success also required both original pages in the control world.

## Comparison

The run used seed 419, 32 mixed training steps, batch size 8, 128 evaluation pairs per condition, length 512, 16 pages and full-width heads with $d_h=d=32$. Training excluded Condition 10b and the OOD condition. Each arm also passed all 128 pairs in both worlds on `global_rule_compatible` and `single_alias_flip`.

| Arm | Trainable parameters | 10b revision target accuracy | Both revised probes | All targets in both worlds | Mean metric rank |
|---|---:|---:|---:|---:|---:|
| `t5_rank1_single_head` | 3,333 | 50% | 0/128 | 0/128 | 0 |
| `t5_multihead_add_h4` | 16,652 | 50% | 0/128 | 0/128 | 0 |
| `t5_metric_tensor_h4` | 16,652 | 100% | 128/128 | 128/128 | 2.000 |
| `t5_metric_tensor_h8` | 33,044 | 100% | 128/128 | 128/128 | 2.000 |
| `t5_metric_tensor_h4_diag` | 16,652 | 100% | 128/128 | 128/128 | 2.000 |

The shared admission classifier has $16^2+3+1=260$ parameters. The single head adds $3d^2+1$ for three matrices and one gain. Each multi-head arm adds $H(4d^2+2)$ for four matrices and two gains per head. The Gram estimator has no trainable parameters. The four-head additive control uses the same trainable projections, states and gains as the full four-head metric. It feeds $\hat q$ into the extra projection. Only the metric arms use $q_{raw}$ there.

## Why both probes can swap

Write $S=12\sqrt d$, $u=r_1-r_0$, $g=p_1-p_0=u/\sqrt 2$. The raw probes are $S\ell$ and $S(\ell+u)$. For **any** common shift $c$, the two desired signed margins sum to

$$
  (S\ell+c)^Tg-(S(\ell+u)+c)^Tg=-S\sqrt 2 < 0.
$$

At least one fails. The real probes mix in different local aliases with weights 0.07 and 0.20. For an elementary additive write, the change in the page-1 versus page-0 gap factors as $\alpha\beta(g^TP_Q(v-Mk))(k^T\hat q_i)$. Both rule alignments are positive. From two correct initial pages, the two margins must move in opposite directions, which this factorization precludes. This argument assumes same-sign alignment.

The constructive test writes two independent directions with induced delta

$$
 A=-2(r_0r_0^T+r_1r_1^T).
$$

The singular values are 2 and 2 on the rule plane. The entropy rank is 2 and $(I+A)^2=I$. The ideal additive read changes from $Sr_0$ to $Sr_1$. The locator stays fixed while $u$ becomes $-u$, so the revised queries are $S(\ell+r_1)$ and $S(\ell+r_0)$. Both beat their paired rivals by $12/\sqrt 2$ after router scaling. The table measures actual top-1 retrieval against the entire shuffled archive with the benchmark mixtures and learned gates.

## Implementation and split

- `hegelkv/v4/track5_multihead_metric.py` uses the Phase I dataset rotations as fixed decoding buffers. The swap geometry is analytically initialized. Each group of four has page and abstract-symbol binding heads and two semantic heads. The public object table stores symbols after the page vectors. On an admitted symbol overwrite, the preceding binding and incoming value supply the two directions. The eight-head arm duplicates those roles in independent bases with divided initial gains.
- A shared quadratic surface classifier adds linear feedback from support, response and guarded directional innovation. The FP32 chunk scan uses Cholesky or diagonal support, the deadzone gate, chronological triangular solves and per-head Frobenius projection at radius 8. Writes at or after the read are masked. The old symbol read includes earlier writes in the same chunk. During seed-0 development, weak cross-key responses caused false control-world rebindings. Requiring a previous decoded response norm of at least 0.5 fixed this. Seed 419 was evaluated after that choice.
- `hegelkv/v4/run_track5.py` trains with page cross-entropy and class-balanced event loss. SGD uses 0.25 for admission and 0.0025 for geometry by default. Training seeds are even and evaluation seeds odd. The benchmark selects its OOD hemisphere and templates through `ood_aliases_templates`. For the other evaluation conditions the runner negates entity and relation frames and the corresponding chain alias vectors to enforce opposite hemispheres. Page addresses, rules, queries and targets are preserved.
- Forward accepts only `AddressInputs` and archive addresses. It ignores template and context. Both worlds have identical surface features even at the fork. Each world is processed independently. Two-hop routing predicts the intermediate alias. The evaluator selects detached revision-world write factors at the fork and takes an FP64 SVD of $\sum_h\gamma_hP_Q^{(h)}\Delta M^{(h)}W_Q^{(h)}$ before chunk clipping. Zero maps and additive-only arms have metric rank zero.
- Target and unrelated accuracy use the revision world. Paired success requires every target in both worlds. Recall counts positive revision forks with any open head and returns zero for an empty denominator. False writes count any open head among pre-read negatives in either world. Sparsity counts zero head gates across pre-read positions. Peak norm covers stored head states at chunk boundaries.

## Verification

```sh
python3 -m pytest -q hegelkv/tests/test_v4_track5.py
python3 hegelkv/v4/run_track5.py --arm t5_metric_tensor_h4 --steps 2 --eval-pairs 8 --seq-len 512 --num-pages 16 --device cpu
```

- **20 passed in 6.63s** in `hegelkv/tests/test_v4_track5.py`. Coverage includes the construction, label and payload mutation, read causality, deadzone bit preservation, projection, sequential parity, diagonal support, fork replay, SVD, finite gradients and all five two-step runs.
- The requested CLI emitted strict finite JSON for all nine conditions. On 10b the metric achieved 8/8 simultaneous and paired successes, rank 2.000, recall 1, false-write rate 0, write sparsity 0.986779 and peak norm 2.827261. The weakest condition was `correlated_keys` with 5/8 paired successes and 31/48 unrelated probes correct. The other eight conditions had perfect paired accuracy in this smoke.
- At length 4,096 with 128 pages, seed 94 and two training steps, the full four-head metric passed 16/16 paired 10b examples. Each additive control passed 0/16. These CPU checks used PyTorch 2.8.0. CUDA was unavailable.
- The protected original trees match `744ff24`. The sibling v4 files added subsequently match the branch point `d308264`. The four Track 5 files include this report. No checkpoints or run logs are included.
