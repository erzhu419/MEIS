# Tier-L Read-Only Confirmation Recheck — Batch 002 (Post-Cycle-1 Remediation, Pre-Pilot Gate)

Please respond entirely in **English**. You are running in **`read-only` sandbox** (`--fresh`). Do NOT modify any files.

## Mission
Verify that ALL three P0 findings (`P0-01`, `P0-02`, `P0-03`) and ALL five P1 findings (`P1-01` through `P1-05`) from `workflow/03_diagnosis/batch_002_phase2_gate2_competitive_eval/02_codex_audit.md` are genuinely closed in `remapkv/phase2_*.py` and `remapkv/tests/test_phase2.py`, with ZERO newly introduced shortcuts, leakage, strawmen, or frozen-file edits — authorizing the live 4K multi-seed Phase II competitive pilot (`A0 / A1 / A2 laNSA / A3 / A4 ReMapKV / A7`).

## Focused Checklist
1. **`P0-01` (Exact Payload-Independence)**: Confirm `archive.addresses` and `route_logits` change by `0.0` under arbitrary payload-byte swaps across ALL 6 arms (`A0..A7`).
2. **`P0-02` (Zero Benchmark Shortcuts)**: Confirm randomized valid/invalid clause order before/after fork, balanced destination frequencies, `modality_only_counterfactual`, balanced `RULE_OPEN`, Gate 2 primary metric = `paired_both_correct`, and modality-blind + frequency solvers strictly fail (`0%` paired, `< 15%` revision).
3. **`P0-03` (Identifying Interventions)**: Confirm `swap_post_fork_kv` strictly excludes the current query token's self-KV (`fork <= pos < query_pos`), verify near-fork commitment + asymmetric-probe positive controls + exact swapped-input L2 diff logging.
4. **`P1-01` (Fair `A2 laNSA` & `A7` Retention & Gradient Parity)**: Confirm `A2` and `A7` long-range initialization fixes produce healthy 4K/16K gradients (`>= 1e-7`, comparable to `A3/A4`) with zero strawman handicap.
5. **`P1-02..P1-05`**: Verify oracle-page copying positive control (`100%`), short-context multi-arm positive control (`A2/A3/A4/A7` all learn `>= 98%`!), `L - 1` cached prefill retains all `128/128` & `512/512` pages, `gate2()` cleanly separates exploratory 3-seed pilot from formal 5-seed confirmation, and full stress slices are present.
6. **Scope & Frozen Integrity**: Confirm Batch 001 files clean against `25597d1`, frozen MEIS v1 untouched, and zero HOLD components.

Output a crisp final verdict (`PASS` / `FAIL`, exact `p0_count`, `p1_count`, and JSON disposition authorizing or blocking the live 4K multi-seed Phase II pilot).
