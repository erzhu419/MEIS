# Fast Tier-L Independent Read-Only Code Audit — Regime 2 Stage 0A v2 (Page-0 Sink, 28L Sparse/Adapters, Clean Entities)

Please respond strictly in **English**.

Perform a focused independent **read-only** audit (`gpt-6.3-astra @ ultra`) of the latest commit on `/home/erzhu419/mine_code/MEIS` (branch `meis-v2-concentric-kv`) against `8e03d9d71763fdf7b3317cdfa92fba460802850a`:
1. **Frozen Assets & Whitelist**: Verify `remapkv/phase2_benchmark.py` SHA-256 unchanged (`c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`) and only the 4 Regime-2 Python files changed.
2. **Page-0 Attention Sink & All-28L Sparse/Adapter Fairness (`rope_adapter.py`)**:
   - Confirm page `0` is preserved uniformly across all sparse arms and excluded from `top_k` remote slots, and `oracle_evidence` isolates `{0, oracle_pages}` + `local_window` + causal online tokens.
   - Confirm all 28 layers participate uniformly in all 4 trainable arms (`attuner_qlora`, `residual_recurrent`, `gdn_residual`, `remapkv`), `trainable_params` & `online_adapter_flops_per_token` are within `±8%` across all 4 arms, and `total_request_adapter_flops` at 4K & 16K are within `±8%` across all 3 recurrent arms.
   - Confirm `residual_recurrent` and `gdn_residual` still inject into the shared residual stream BEFORE `input_layernorm`, and `remapkv`/`attuner_qlora` inject pre-norm pre-RoPE with Step-0 diff `0.0` and exact prefix KV SHA-256 immutability.
3. **Anti-Cheating, Leakage & Kill-Switch Integrity (`stage0a_benchmark.py`, `stage0a_runner.py`)**:
   - Confirm 115 entity names have disjoint Qwen subwords across `train/dev/test`, zero archive records land on page `0` or inside `local_window`, zero payload leakage in suffixes/questions, sham-update last-tag heuristic stays `<= 55%`, and `evaluate_stage0a_gate()` remains completely intact with `--merge-reports` unable to forge or bypass any kill-switch!

Return a crisp verdict (`PASS` or `FAIL`, `P0 / P1 / P2` counts).
