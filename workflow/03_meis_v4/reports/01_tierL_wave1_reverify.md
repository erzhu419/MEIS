VERDICT: PASS_P0_ZERO

**P0-1 is resolved.** All six arms passed independent paired-cue probes before and after 400 training steps. Three substantive prior findings remain open, alongside one additional P1 scheduling issue.

Audited `meis-v4-deep-exploration` at `7f7bdf6`. File references below are relative to `hegelkv/` unless indicated otherwise.

| Finding | Status | File:Line Evidence |
|---|---|---|
| 3A P0-1 — Symmetric query-scope access | **FIXED** | `v4/track3a_pde_multishell.py:536–548` — shared scope-conditioned query precedes both execution branches. |
| 3A P0-1 — Majority-vote initialization | **FIXED** | `v4/track3a_pde_multishell.py:340–341` — every mixing bias starts at zero. |
| 3A-1 — Over-capacity churn | **FIXED** | `v4/track3a_pde_multishell.py:56–62,119–130` — observed 37–45, 96 and 96 distinct churn keys at 4K, 16K and 32K. |
| 3A-2 — Continuous neural evidence | **FIXED** | `v4/track3a_pde_multishell.py:226–229,374–406,468–481` — causal vector kernels, agreement, innovation and learnable thresholds. No integer binding-equality shortcut. |
| 3A-3 — Continuous archive trigger | **FIXED** | `v4/track3a_pde_multishell.py:408–423,485–500` — chronological core prediction, Gram support and directional conflict determine archival. |
| 3A P1-1 — Local repeats and original shortcut | **FIXED** | `v4/track3a_pde_multishell.py:93–115,123–129` — repeated distractors and 25% local repeats break the original exact predictor. |
| 3A P1-1 — Broader benchmark validity | **OPEN** | `v4/track3a_pde_multishell.py:56–69,85–115,131–149` — a modified training-free predictor still achieves 100%. |
| 3A P2 — Matched-write filler drift | **FIXED** | `v4/run_track3a.py:144–169,229–234` — identical 50 churn writes, timestamps, targets and probes. |
| 3A — Bitwise zero-gate freeze | **FIXED** | `v4/track3a_pde_multishell.py:203–207,503–507`, `tests/test_v4_track3a.py:66–93` — 1,000 inactive chunks passed. |
| 3A P1-2 — Archive Frobenius projection | **FIXED** | `v4/track3a_pde_multishell.py:495–500`, `tests/test_v4_track3a.py:157–186` — restored norms respected all three small radii. |
| T1 P1-3 — Honest R6 reporting | **FIXED** | `v4/run_track1.py:248–251,328–339,352–364` — effective `False`, `0.0`, `route_only`, isolated training CE. |
| T1 P1-4 — Default warmup and AMP accounting | **FIXED** | `v4/run_track1.py:102–107,190–195,229–240` — default 400/800 warmup, skipped updates retried. |
| T1 P1-5 — Weight-preserving sham | **FIXED** | `v4/track1_asym_portal.py:133–154,371–374` — 3,936/3,936 live donors changed with bitwise-identical pure weights. |
| T1 P2 — Unsupported OOD and unavailable flips | **FIXED** | `v4/run_track1.py:117–118,299–302` — OOD rejected and unavailable flips reported as `None`. |
| T1 P2 — Protected-files regression test | **OPEN** | `tests/test_v4_track1.py:442–448` — baseline comparison exists but incorrectly rejects 24 legitimate merged-track additions. |
| T2 P1-6 — Realistic Qwen2 RoPE parity | **OPEN** | `tests/test_v4_track2.py:80–99`, `v4/track2_recompress.py:45–55` — realistic frequencies added, actual Qwen2 FP32 tolerance still fails. |
| T2 P1-7 — Single-query causal guard | **FIXED** | `v4/track2_triton_offload.py:137–147,161–162,193` — both decoders reject `Q != 1`. |
| T2 P1-8 — Saved-route provenance | **OPEN** | `v4/run_track2.py:46–83,101–114,187–210` — dataset metadata and token digests verified, writer/checkpoint provenance remains unchecked. |
| T2 P1-9 — Per-generation VRAM accounting | **FIXED** | `v4/track2_recompress.py:285–291,305–306,331–333` — synchronization, resident allocation and peak reset per generation. Static verification only. |
| T2 P2 — Int64 bounds and nonfinite scores | **FIXED** | `v4/track2_triton_offload.py:55–62,129–134,166–185` — full-width bounds checks, explicit empty-row handling and visible nonfinite scores. |
| T2 P2 — Forced-page budget | **FIXED** | `v4/track2_recompress.py:115–120,329–330` — `top_k=0` retrieves zero pages. |
| T2 P2 — Interior prefill coordinates | **OPEN** | `v4/track2_recompress.py:282–284`, `sota_bench/sparse_qwen.py:579–586` — only the final prefix coordinate is validated. |
| Frozen v1/v2/v3 boundary | **FIXED** | `git diff --stat 744ff24..HEAD` — 29 permitted additions, **zero protected-path changes**. |

## Independent P0 reproduction

Minimum per-probe maximum absolute logit difference across 16 matched pairs at each of 4K, 16K and 32K, seed 0.

| Arm | Initialization | After 400 steps |
|---|---:|---:|
| `a4_single_shell` | 1.1572 | 0.4054 |
| `cms_periodic_clock` | 0.6508 | 0.4133 |
| `pde_4shell_no_aufhebung` | 0.8929 | 0.2844 |
| `pde_4shell_aufhebung` | 1.0298 | 1.7351 |
| `pde_8shell_aufhebung` | 0.5478 | 1.8674 |
| `pde_4shell_nosalience` | 1.0359 | 1.8482 |

All 2,304 comparisons exceeded `1e-4`. All logits were finite. Every paired input differed exclusively at token `-9`.

## Remaining and new P1 findings

**P1-1 — The benchmark still admits an exact streaming solution.** The original predictor scored 8,938/9,216. Adding one Boolean flag recording whether a `RULE` has appeared restores **9,216/9,216** across seeds 0–2 and all three lengths. Save adjacent confirmations only for `RULE` writes or before the first `RULE`, then prefer scoped confirmations over the latest value. The generator still separates ordinary rule and local keys, while the all-`SET` slice exclusively probes confirmed rules.

**P1-6 — Actual Qwen2 FP32 parity remains outside tolerance.** Using installed Qwen2 rotary functions with the prior seed and coordinates produced:

| Precision | Required | Observed maximum error |
|---|---:|---:|
| FP32 | `< 0.0001` | **0.00110328** |
| BF16 | `< 0.05` | 0.03125 |

The new test synthesizes both absolute phases in FP64. Production Qwen2 creates the original cache using FP32 phases. The delta correction improves accuracy but cannot recover that original phase error.

**P1-8 — Writer provenance remains unverified.** Strict replay accepted both gold pages of an in-memory R6 pair labeled `b1_symtree`, with valid dataset digests and no writer checkpoint evidence. The frozen producer already records checkpoint hashes at `sota_bench/run_t5_matrix.py:407–418,443–447`. Require and validate the corresponding writer manifest.

**New P1 — Short R6 schedules still permit evaluation-only portals.** `v4/run_track1.py:67,79–80,102–107,212–216,247` accepts the default two-step synthetic warm arm with portal warmup 1 and routing warmup 150. Instrumentation confirmed **zero training routing calls** despite `allow_eval_only_portal=False`. Setting routing warmup to zero produced one disabled and one enabled training call. The guard should account for both warmups.

## Verification summary

- **83 tests passed, 1 failed, 17 CUDA tests skipped.** The sole failure was the overrestrictive merged-branch boundary test.
- Three filesystem-writing Track 1 smoke tests were excluded. Their training and evaluation paths were exercised in memory.
- All five event-driven arms exhibited bitwise-identical matched-filler logits and clocks. The periodic control advanced as expected.
- All 32 archive recalls per tested radius respected `b_max ∈ {0.0, 0.1, 0.5}`.
- CUDA hardware was unavailable. GPU peak measurements and compiled Triton execution remain dynamically unverified.

**Final assessment — zero open P0 findings. Cycle 1 resolves the blocking cue asymmetry, while substantive P1 issues remain. No files were edited.**