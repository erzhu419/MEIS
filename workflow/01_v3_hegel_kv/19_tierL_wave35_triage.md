# Neon Hub Triage — Tier-L Wave-3.5 Audit (`9c658c86`)

- **Audited Code SHA**: `9c658c869e9ba519018c4b1ea7d51a99ce3d7c99` (`meis-v3-hegel-kv`)
- **Audit Report**: `workflow/01_v3_hegel_kv/19_tierL_wave35_audit.md` (left pristine)
- **Decision**: **APPROVED FOR WAVE-3.5 CONFIRMATION LAUNCH (Option A)**

## Triage Ruling

| Finding | Severity in Audit | Neon Ruling | Rationale |
|---|---|---|---|
| `P0-1`: Mixed-precision routing drift (`executor.py:490-495,984,1395`) | P0 | **APPROVED INTENDED FIX (Non-Blocking)** | Zero leakage or cheating. Both local Scout 2 (`scout2_ablations_r2_p1.md` §1) and ChatGPT Web `6.3 Astra Pro` Turn 3 (`18_web_milestone2_reply.md` §2.1) explicitly mandated computing `_Trigger` projections and sigmoid products in FP32 to eliminate the Wave-2.5 FP16 sigmoid underflow confound across 2080 Ti vs 3080 Ti GPUs. All Wave-3.5 arms run uniformly on this locked FP32-trigger HEAD with `--amp fp16` (native) / `--amp bf16` (`R6-v2`). |
| P1: Pruned valid candidates counted as padding in aggregate telemetry | P1 | Deferred (non-blocking) | `joint_route_peak` itself is exact pre-pruning; routing and physical budgets unaffected. |
| P2: R6 legacy `weight_decay` default `0.0` vs AdamW `0.01` | P2 | Deferred (non-blocking) | Wave-3.5 `R6-v2` passes `--weight-decay 1e-4` explicitly. |
| P2: Sketch lookups on reopening omitted from read accounting | P2 | Deferred (non-blocking) | `--public-address-sketch` runs strictly as an isolated matched-arm variant (`P5_sketch`) separate from `P5_base`. |
| P2: M1 downcasts FP32 gates before mutation | P2 | Deferred (non-blocking) | `effective_write_rate_1e4` correctly excludes sub-threshold mutations. |

## Verified Clearances
- Frozen boundaries empty diff: `remapkv/`, `hegelkv/interface.py`, `hegelkv/__init__.py`.
- Leakage / anti-cheating: **ZERO** across all 11 changed `hegelkv/` files (`54/54` Wave-3.5 tests + `494` broader read-only tests + `500/500` CUDA suite passed).
- `physical_edge_drop`: `0` flips across `3,118` no-hop cases.
- `--public-address-sketch`: `13/13` arms invariant to private-byte permutations across `R1`/`R4`/`R5`.
