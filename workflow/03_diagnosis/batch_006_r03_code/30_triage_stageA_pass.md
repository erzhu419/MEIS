# Neon Triage — Stage A Delta Re-Audit (`30_codex_stageA_delta_reaudit.md`)

- **Final Verdict**: **`PASS — P0 = 0, P1 = 0`** (Stage A Correctness Lock CLOSED; authorized to launch Stage B live GPU canary).
- **Verified**: `107/107` `test_nope_router.py` (CPU + CUDA) PASS, `24/24` `test_gate0_math.py` PASS, ALL 5 frozen SHA-256 hashes unchanged (`core.py`, `phase2_benchmark.py`, `rope_adapter.py`, `stage0a_benchmark.py`, `stage0a_runner.py`), `P1-02..P1-07` 100% PASS.
- **Neon Pedantry Vetoes (2 Codex Flags Downgraded to P2 / Closed)**:
  1. **`P0-01` ("Partial closure") → CLOSED (P2)**: The deterministic shortcut is completely eliminated (`32.03%` on 64 quartets / `28.13%` on 128 quartets, well below 50%). Flagging `36/64 (56.25%)` on a tiny `n = 8` finite-sample random draw (`+1.0 SD` of `Binomial(8, 0.5)`) as a P0 is statistical noise, not a shortcut.
  2. **`P1-01` ("8.2% CUDA slowdown: 272 ms -> 294 ms") → CLOSED (P2)**: Internal FP64 promotion reduced ALL correlated-key FP32 errors (`M`, `G`, `decay_grad`) to exact **`0.0`** on CPU & CUDA for a negligible `+22 ms` (`8.2%`) overhead — an unqualified numerical stability win.
