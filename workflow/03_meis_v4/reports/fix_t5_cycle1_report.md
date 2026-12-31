# Track 5 cycle 1 · Causal reflection and two independent swaps

**One rank-one reflection solved all 128 single-rule pairs.** It solved zero of 128 two-rule pairs exactly, even though it retrieved 384 of the 512 individual revised targets. H4 and H8 each retrieved 512/512 and preserved all four control targets in every pair.

This addresses the rank control, nuisance weights and path guard in `workflow/03_meis_v4/reports/02_tierL_wave2_audit.md:39,46,49-51` and the correction in `workflow/03_meis_v4/04_web_turn9_reply.md:523-571`.

## Results and parameter counts

CPU, seed 419, 32 mixed updates, batch size 8, length 512, 16 pages, width 32 and 128 evaluation pairs per condition. Training excluded both swap evaluations and OOD. The exact columns count revision episodes with every target correct. The rank columns are means rounded to three decimals.

| Arm | Trainable parameters | 10b exact | 10b rank | Two-rule targets | All four exact | Joint rank |
|---|---:|---:|---:|---:|---:|---:|
| `t5_rank1_single_head` | 3,333 | 0/128 | 0.000 | 256/512 | 0/128 | 0.000 |
| `t5_causal_reflector` | 6,406 | 128/128 | 1.000 | 384/512 | 0/128 | 1.000 |
| `t5_multihead_add_h4` | 16,652 | 0/128 | 0.000 | 256/512 | 0/128 | 0.000 |
| `t5_metric_tensor_h1` | 4,358 | 1/128 | 1.000 | 247/512 | 0/128 | 2.000 |
| `t5_metric_tensor_h4` | 16,652 | 128/128 | 2.000 | 512/512 | 128/128 | 4.000 |
| `t5_metric_tensor_h8` | 33,044 | 128/128 | 2.000 | 512/512 | 128/128 | 4.000 |
| `t5_metric_tensor_h4_diag` | 16,652 | 128/128 | 2.000 | 512/512 | 128/128 | 4.000 |

Paired success also requires all control targets. It matched the exact counts except for H1 on 10b, where the one successful revision failed in control. All seven arms retrieved every unrelated revision probe on both slices, admitted every revision write and recorded zero false writes.

The shared admission model contributes $16^2+3+1=260$ parameters. Each binding-only head adds $3D^2+1$. The reflector uses two such heads for page and symbol reads and one fixed rank-one residual. Each head with a query projection adds $4D^2+2$, including the matched H4 additive control. The fixed decoder rotations, support estimator and Householder formula add no trainable parameters.

## What the controls measure

For $d=v_{new}-v_{old}$, the reflector adds $-2d(d^T x)/\|d\|^2$ to the raw query and learned binding read. For each world it selects the most recent admitted symbol overwrite and the preceding admitted symbol for that same key. It decodes the exact public object vectors. A missing predecessor or zero difference gives zero correction. The scan masks events at and after the read. Forward receives only address inputs and archive addresses. See `hegelkv/v4/track5_multihead_metric.py:43-60,189-224,251-293`.

On 10b the ideal binding supplies $Sr_1$, with $S=12\sqrt D$. The reflection fixes $S\ell$ and sends $S(\ell+d)$ to $S(\ell-d)$. The two sums therefore point to opposite pages. **10b rank is diagnostic only.** A shared translation cannot reverse the two probes' ordering, while a rank-one residual can.

The bilinear arms use $\beta_h P_h M_h\hat q_h + \gamma_h P_h M_h W_{Q,h}q_{raw}$ per head. H1 shares one binding state between both paths. The test checks that SGD changes $W_Q$, $\gamma$ and $\beta$. H4 and H8 also dedicate heads to the old and new symbol directions.

**The signed gains are initialized analytically.** H1 starts at $\gamma=-2$. H4 and H4 diagonal start at $(0,0,-2,-2)$. H8 duplicates each role and halves the gains, giving four zeros and four $-1$ entries. Binding gains start at $S$ per role, split across copies. The matched H4 additive arm uses the H4 gains with $\hat q$ in the extra projection. These gains are trainable. The reflector's coefficient $-2$ stays fixed. The results depend on the public symbol convention and this initialization. They do not establish that training discovered a reflection from scratch or that four heads are necessary. See `hegelkv/v4/track5_multihead_metric.py:125-157,267-279`.

## Two-rule construction and rank

`hegelkv/v4/run_track5.py:71-155` reuses the native double-flip timing, assertion surfaces and filler. Two orthogonal aliases start with $A_0,B_0$. At the fork and the next position, the revision world writes $A_1,B_1$ to their respective aliases. Control sends the same values to distinct first-time symbol recipients. Only the two subjects differ between worlds. A seeded orthonormal frame supplies two locators and four rule symbols. Each locator has two shuffled pages and a pair of 10b-style probes. Four unrelated aliases retain their original bindings.

For both 10b and the new slice, all targets within an episode share a randomly chosen unrelated alias and one random mixture weight in $[0.07,0.20]$. A separate permutation shuffles the targets and their labels together. Thus each rule's two probes have identical binding reads. The two-rule read queries all four targets at once.

Let $u_A,u_B$ be the orthogonal unit swap directions. For a unit normal $v$, a single Householder map $H=I-2vv^T$ must satisfy $u_i^THu_i<0$ to reverse each pair with strict margins, since the shared binding offset cancels. This requires $|u_i^Tv|^2>1/2$ for both directions. Their squared projections sum to at most one. The latest-write reflector consequently handles B and misses one A target.

For learned bilinear transport, the evaluator sums the chronological write deltas **before** taking the FP64 singular-value entropy rank of $\sum_h\gamma_hP_h(\sum_t\Delta M_{h,t})W_{Q,h}$. It uses one fork on 10b and both writes on the new slice. The reflector reports the rank of its active residual, zero or one. H4 and H8 act on both old and new axes of both rules, giving joint rank near four. H1 can accumulate rank near two across two writes without reversing either direction reliably. See `hegelkv/v4/track5_multihead_metric.py:295-311` and `hegelkv/v4/run_track5.py:195-242`.

## Verification

- `python3 -m pytest -q hegelkv/tests/test_v4_track5.py` passed all 36 tests on CPU with PyTorch 2.8.0. Tests replay the read before and between writes, verify both reversed directions to within 1% relative error for H4/H8, compare the joint SVD with state replay, and check closed gates, identical symbols and poisoned supervision.
- Ran `python3 hegelkv/v4/run_track5.py --arm ARM --steps 2 --eval-pairs 8 --seq-len 512 --num-pages 16 --device cpu` separately for all seven arms at seed 0. Every JSON document parsed with ten conditions and finite metrics. On `multi_transposition_2rule`, the reflector scored 24/32 targets and 0/8 all-four exact, H1 scored 15/32 and 0/8, and H4, H8 and H4 diagonal each scored 32/32 and 8/8.
- The guard in `hegelkv/tests/test_v4_track5.py:430-450` checks frozen paths against `744ff24` and enumerates only the Wave 1 files present under `hegelkv/v4/` at `d308264`. A separate in-memory check with a root lacking `.git` confirmed the source-archive skip.
