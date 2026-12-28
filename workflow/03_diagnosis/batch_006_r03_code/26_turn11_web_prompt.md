Please respond strictly in **English**.

**Turn-11 Milestone Breakthrough & Adversarial Audit — Option 2a Probes 1–4c (`NoPEPageRouter` on Frozen `Qwen2.5-1.5B-Instruct`)**

- **Repository / Branch / Pushed HEAD**: `https://github.com/erzhu419/MEIS` · branch `meis-v2-concentric-kv` · pushed HEAD `fc57b7c7dfd2705830eab300b08feba0c00e9492` (ZERO edits to `remapkv/core.py`, `remapkv/phase2_benchmark.py`, `remapkv/regime2/*.py`, or frozen MEIS v1; all 8 probe scripts and all raw probe JSONs archived under `remapkv/runs/regime2_stage0a/option2a_probes_s79/`).
- **Attached Dossier**: `26_turn11_option2a_nope_router_breakthrough.md` — full 4-arm converged ledger (`Probe 4c`), Probes 1–3 falsification summary, and 5 proactively flagged reviewer caveats.

### Headline Result (After User Opted to Probe Option 2a)
1. **Probes 1 & 3 Confirmed Pre-RoPE `top_k=4` Surgery Still Fails (`0–3.1%` OOD)**: Even with `W_K` LoRA + broad 274v + `rank=32` + saddle-free quasi-NoPE init, hard-`amax` `top_k=4` routing fails (`P1a..P1d`, `P3a..P3c`).
2. **Probes 2 & 2b Proved Token-Level Chunkwise WY Breaks the 4K Writer Bottleneck**: `core.mode_w_chunk_wy` (`C=64`) + RMSNorm + mild sparsity achieved `100% (4/4)` on full 4K evicted overfit (`loss=0.0003`, `7.5x` spontaneous selectivity).
3. **Probe 4c Breakthrough — Dedicated Layer-12 Shared-Subspace `NoPEPageRouter` (`top_k=1`, smooth `LogSumExp`, `d_state=64`, 2,000 steps on shared 800-pair RAM cache, 100% immutable prefix KV, unchanged unseen `dev` split, sealed `test`)**:
   - **4K OOD (`64` unseen `dev` pairs)**:
     - **`A4+ (ReMapKV + Innovation Admission)`**: **`57.81% (37/64)`** paired exact (`ctrl=70.3%/rev=71.9%`), **`59.38% (38/64, 102.7%)` fresh-payload rebinding**, **`71.09% (91/128)` donor redirects**, **`0.0%` zero / `0.0%` swap**, `18.75%` zero-edit frozen generation, `alpha_conf/rej = 0.665/0.0019 (350x)` with zero write supervision!
     - **`A4 (ReMapKV WY plain)`**: **`48.44% (31/64)`**, `45.31%` fresh rebinding (`93.5%`), `68.75%` donor redirects, `alpha_conf/filler = 0.662/0.00016 (4,138x)`.
     - **`A2 (Fair Slow-Decay GDN, b=7.5)`**: `31.25% (20/64)`, `32.81%` fresh rebinding, `50.00%` donor redirects (**`A4+` beats fair GDN by `+26.56 pp`**!).
     - **`C0 (Static)`**: **`0.00% (0/64)`**.
   - **Zero-Shot `4K -> 16K` Extrapolation (`32` unseen `dev` pairs, never trained on 16K)**:
     - **`A4+ (ReMapKV + Innovation)`**: **`40.62%` (`route 43.75%`)**, `31.25%` fresh rebind, `59.38%` donor redirects.
     - **`A4 (ReMapKV WY)`**: **`31.25%` (`route 34.38%`)**, `25.00%` fresh rebind, `57.81%` donor redirects.
     - **`A2 (Fair GDN)`**: `15.62%` (**`A4+` beats fair GDN by `+25.00 pp`, `2.6x`!**).
     - **`C0 (Static)`**: **`0.00%`**.
   - **Proactively Disclosed Open Gap (`unrelated`)**: `A4+ = 27.3%` / `A4 = 32.0%` vs `GDN = 50.8%` @ 4K (`31.2%` vs `42.2%` @ 16K), because `unrelated` is written ONLY on `init_page` (where `M=0`, so `delta_innov=0`) and `init_page` had only 1 train phrasing.

### What We Need From You in Turn-11
1. **Ruthless Adversarial Audit of `NoPEPageRouter` (`Probe 4c`)**: Attack EVERY potential reviewer objection (explicit `CE(gold_page)` routing supervision, shared 60-step stateless `Copy Q-LoRA`, broad disjoint train vocab `120p/194v/10c/12vb`, `GDN` fairness / step-2000 minibatch loss variance, and the `unrelated` preservation gap).
2. **Exact Go/No-Go Promotion Protocol**: If valid, specify the **minimum bulletproof protocol** (fixing `unrelated >= 80%` so `A4+` beats `GDN` on BOTH target AND unrelated, fair `GDN` tuning + `A3` residual comparator if needed, multi-seed dev + sealed `test` confirmation at 4K & 16K, and whether Stage 0B `LongMemEval`/`NoLiMa` should follow or stay deferred) before we promote this into `remapkv/regime2/` production code.
