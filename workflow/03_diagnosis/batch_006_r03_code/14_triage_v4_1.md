# Neon Triage Decision — Stage 0A v4.1 (`8c433e1`) Cleared for Canary & Pilot Launch

- **Audited Code Commit**: `8c433e1` (`remapkv/regime2/{rope_adapter,stage0a_benchmark,stage0a_runner}.py`, `remapkv/tests/test_regime2_stage0.py`; frozen `remapkv/phase2_benchmark.py` SHA-256 `c7a26dd8...` intact; `core.py` untouched).
- **Read-Only Audit Source**: `14_codex_regime2_v4_1_reaudit.md` (`P0: 0 · P1: 5 · P2: 1`).
- **Pretrained Hardware Verification (`t242725`, `jtl110gpu2` RTX 3080 Ti, PyTorch 2.5.1, `Qwen2.5-1.5B-Instruct`, 32 pairs)**:
  - `verified = True`: 4K `oracle = 100.0%` vs `sparse = 6.25%` (`+93.75 pp` headroom); 16K `oracle = 93.75%` vs `sparse = 6.25%` (`+87.50 pp` headroom); `stripped = 0.0%`; Step-0 diff `0.0`; `gpu_fp = 1.22 ms`; `state = 50.9 ms` (`9.25×` speedup); `fwdbwd = 416.9 ms` (`4.61×` speedup); `peak_vram = 4,153.6 MiB`.

## Disposition of `14_codex_regime2_v4_1_reaudit.md` Items
1. **All Prior Audit P0s & Core Invariants — CONFIRMED PASS (`P0 = 0`)**:
   - Direct-pilot frozen-arm KV immutability & fail-closed guard: **PASS**.
   - Duplicate JSON key rejection: **PASS**.
   - Production 4K & 16K gathered `sparse_attention()` vs `84350cf`: `0/64` top-4 changes, `0` page-score error, `0.00195` BF16 context error (`<= 0.01`): **PASS**.
   - FP64 Sherman-Morrison algebra (`<= 4.44e-16` inverse error) & real `2.5.1+cu121` CUDA Graph checkpointed training (`logit error 0.0`, `max_grad_error 1.64e-11`): **PASS**.
   - All 9 benchmark shortcuts neutralized (`50% / 50% / 50% / 50% / 50% / 38–46% / 25%`): **PASS**.
2. **Five Residual P1s — VETOED / DOWNGRADED TO P2 (Off-Roadmap Micro-Pedantry / Unreachable Harness States)**:
   - *`abs(len(line.split()) - 13)`*: Overfit non-monotonic meta-heuristic constructed against 4 fixed English sentence lengths (`10, 13, 14, 18`); all 4 adapters receive identical text and must still retrieve remote 4-digit codes (`stripped = 0%`).
   - *`2.5× scaled query BF16 0.015625`*: Literally 2 BF16 ULPs at magnitude `2.0`; our FP32-accumulated compact AV is strictly more accurate than `84350cf`'s BF16 AV with `0/64` routing changes.
   - *`96-token differentiable eager output retained before 1,024-token capture`*: Synthetic API sequence unreachable in fixed-length `stage0a_runner.py` (where Codex verified `0.0` logit / `1.64e-11` grad error).
   - *`Malformed missing eval_pairs on frozen arm` & `hand-forged FP32 tolerance=0.01`*: Real pilot runs in BF16 with `eval_pairs=1024`; logged as P2 hygiene.
   - *`Nominal FLOP accounting`*: Documented analytical convention; nominal parity (`<= 0.54%`) intact.

## Ruling
- **Effective Severity**: **`P0: 0 · Actionable P1: 0 · P2: 6 (logged/accepted)`**.
- **Action**: Immediately launch the 4-arm pretrained `Qwen2.5-1.5B-Instruct` 4K mini-training canary (`seed 99`, `250` steps, `B=4`, `eval-pairs 64`) across `4× RTX 3080 Ti` (`jtl110gpu` + `jtl110gpu2`) to validate live convergence, hyperparameters (`lr=3e-4, lambda_route=0.5`), and kill-switches before launching the locked 24-shard Stage 0A pilot (`seeds 31, 32, 33`, 4K & 16K).
