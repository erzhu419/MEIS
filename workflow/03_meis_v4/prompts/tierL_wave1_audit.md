# Tier-L Forensic Read-Only Audit — MEIS v4 Wave 1 (Tracks 1, 2, 3A, 3B)

You are performing a strict, independent **read-only** forensic code and anti-cheating audit of all MEIS v4 Wave 1 files under `hegelkv/v4/` and `hegelkv/tests/test_v4_*.py` in `/home/erzhu419/mine_code/MEIS/.meis_v4_wt`.
Respond strictly in **English**. Do NOT edit any files.

## Files Under Audit
- Track 1: `hegelkv/v4/track1_asym_portal.py`, `hegelkv/v4/run_track1.py`, `hegelkv/tests/test_v4_track1.py`
- Track 2: `hegelkv/v4/track2_recompress.py`, `hegelkv/v4/track2_triton_offload.py`, `hegelkv/v4/run_track2.py`, `hegelkv/tests/test_v4_track2.py`
- Track 3A: `hegelkv/v4/track3a_pde_multishell.py`, `hegelkv/v4/run_track3a.py`, `hegelkv/tests/test_v4_track3a.py`
- Track 3B: `hegelkv/v4/track3b_moe_curvature.py`, `hegelkv/v4/run_track3b.py`, `hegelkv/tests/test_v4_track3b.py`

## Mandatory Audit Checks (Report Concrete File:Line Evidence!)

### Global Checks
1. **Frozen Boundary Integrity**: Verify `git diff --stat 744ff24..HEAD` shows ZERO changes to `remapkv/`, `paper*/`, `phase*/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/`, `hegelkv/quotient/`, `hegelkv/sota_bench/`, `hegelkv/executor.py`, `hegelkv/train_eval.py`, `hegelkv/r6_qwen_adapter.py`.
2. **NaN/Inf & Uncaught Bugs**: Scan for division by zero, unguarded `log(0)`, `torch.where` NaN-gradient traps, AMP FP16/BF16 hazards, shape/device mismatch bugs, or silent exceptions.

### Track 1 Audit (`M2-RC5` + `o_inner` + Pure Quotient Portals)
1. Does `fix_rc5=True` genuinely fix recursive descriptor normalization at BOTH semantic and directory merges AND recompute `radius` consistently vs `fix_rc5=False`?
2. Is `macro_val` strictly redacted from private payload bytes (`>= syntax.NIBBLE`), future tokens, and target labels?
3. Is `forward()` 100% label-blind (ZERO target/slice leakage)? Does `outer_dropout_p` have strictly ZERO effect at `eval()`?
4. Are `portal_mode="pure"` physical portals strictly free of legacy `m2_hegel` toll/affine gauge edges, with `quotient_peer_valid` disabled (`ovr == 0.0`), and does `sham` properly permute peers?
5. In `run_track1.py` (`r1_early_stop`, `r3_compact`, `r6_v4`), are evaluation splits, metrics, and `r6_v4` warmup (`--route-warmup-steps 150`) honest and bug-free?

### Track 2 Audit (RoPE Position Recompression + Triton + CPU Offload)
1. Check `rotate_keys_delta` mathematical exactness vs Qwen2 `apply_rotary_pos_emb` (sign, `rotate_half`, FP32 computation, negative `delta_pos`, per-head broadcasting).
2. Does `RecompressedSparseQwenEngine` leave `PrefixState` completely immutable (zero in-place mutation)? Are `recomp_contiguous_all`, `recomp_remote_pack_to_tail`, and `recomp_head_adaptive` causal and exact with `< K` valid pages?
3. Check `triton_paged_gqa_decode`: online softmax numerical stability, masking of `-1` slots, GQA head grouping (`H_q // H_kv`), causal masking on online tail if any, and potential out-of-bounds reads or race conditions.
4. Check `triton_hiertree_beam_route`: parity with `_beam_search`, handling of partial trailing groups and `-inf` masks.
5. Check `OffloadedPagedKVStore` & `benchmark_systems`:
   - Are `lru_hits`, `lru_misses`, `pcie_bytes`, `pcie_ms`, `route_ms`, `attn_ms`, `total_ms` measured honestly with proper CUDA stream sync/events (NO fake sleeps, NO missing sync before timer stop, NO accidentally reusing resident GPU pages as "offloaded")?
   - Does `cold (0% hit)` genuinely evict/miss every requested page?

### Track 3A Audit (SPECIAL RED-FLAG SCRUTINY!)
**ALERT**: The Track 3A builder's 400-step CPU smoke of `pde_4shell_aufhebung` reported **`98.6%` overall, `100%` global, `99.4%` Regime A recovery, `100%` stay in B, `100%` unrelated** on the very first run!
Audit `track3a_pde_multishell.py` with EXTREME skepticism:
1. Check `R2_Gate3_Stress` (`sample_gate3_batch`) and the model encoder/readout:
   - Is there ANY label leak, position leak, token-ID shortcut, or trivial task flaw (e.g., can a 1-step attention/linear baseline or `a4_single_shell` also get 99% in 400 steps)?
   - In `regime_return_aufhebung`, does returning to `CUE_A` genuinely require recalling an archived multi-slot state across Regime B overwrites, or is Regime A directly readable from a trivial cue/embedding or bypass path?
   - In `no_salience_conflict`, can the model still distinguish global vs local from position, chunk index, or token IDs?
2. Check `chunk_wy_multishell_scan`: exact equivalence to sequential recurrence, bitwise zero-gate freeze when `alpha == 0`, FP64/FP32 dtype handling, and Frobenius bound.
3. Check `ContinuousRadialPDEMemory`: is `no_salience=True` strictly enforced (zero raw surface embedding into core gate logit)? Does `aufhebung` ring leak across batch rows or future steps?

### Track 3B Audit (Mixed Curvature + Multi-Center MoE + `NeuralBloomSketch`)
1. Check `project_ball_smooth`, `expmap0_smooth`, `poincare_distance_smooth` for true $C^\infty$ smoothness and zero NaN backward gradients at `c = 0.0` and near `u = 1e-3`.
2. Check `NeuralBloomSketch`: strict redaction of private tokens (`>= syntax.NIBBLE`) BEFORE embedding/projection, zero leakage into tree pooling, stable soft-OR math (no `log(0)`!).
3. Check `MultiCenterMoEViewRouter`: does `decouple_budget=True` genuinely avoid unfair extra physical page budget (must respect the SAME group resource cap!)? Is `HV_2` falsifier in `run_track3b.py` exact?

## Output Format
1. Start with verdict line: `VERDICT: PASS_P0_ZERO` or `VERDICT: FAIL_P0_OPEN`.
2. List findings grouped by severity (`P0` blocking bugs/leaks/cheats/unfairness, `P1` substantive risks/weaknesses, `P2` minor notes), each with exact `file:line`, mechanism, and concrete fix recommendation.
3. End with a crisp 1-table summary across all 4 tracks (`Track | Leakage | Math/Parity | Honesty | P0 Count`).
