Please respond strictly in **English**.

**Turn-6 Milestone Review — Complete 90-Shard Turn-5 4K + 16K Pilot & Mechanistic Ablation Results + Independent Tier-1 Codex Forensic Audit**

- **Repository / Branch / Pushed HEAD**: `https://github.com/erzhu419/MEIS` · branch `meis-v2-concentric-kv` · pushed HEAD `534f19cdfea78f80d54723f393537bdb5232516c` (90-run archive sealed at `055ad3cf3c543d80626abd1010dfaa94244d666e`; frozen `remapkv/phase2_benchmark.py` SHA-256 unchanged `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`; zero diff in frozen MEIS v1 dirs; `398/398` local CUDA pytest + `10/10` remote Triton 3.1.0 pytest PASS).
- **Attached Documents**:
  1. `05_plan_fidelity_and_integrity_audit.md` — full Turn-5 fidelity matrix, complete 4K + 16K 3-seed pilot & 30-shard mechanistic ablation tables, all 8 transparent audit caveats, and 4 decision questions.
  2. `01_codex_forensic_audit.md` — independent read-only `gpt-6.3-astra @ ultra` Tier-1 forensic audit across all 90 shards / 10 merged ledgers (`P0 = 0`, 100% ledger reconciliation, 270,000 training steps, 184,320 decoded outcomes, `0/90` Triton fallbacks; both minor P1s `P1-01` & `P1-02` subsequently closed on `534f19c`).

### Headline Delta Since Turn-5 (`seeds 11, 12, 13`, `3,000` fresh cosine steps, `B=4`, `2,048` fresh pairs/seed, `0` fallbacks):
1. **4K 3-Seed Pilot (`36/36` shards)**:
   - `standard_revision` (`C1, η=0`): **`A4 = 96.09%`** vs `A3 94.08%` (`+2.02 pp`, `[+1.21, +2.83]`), `A2 92.46%` (`+3.63 pp`, `[+1.60, +5.66]`), `A7 81.27%` (`+14.83 pp`), `A0/A1 0.00%`; `UnDeg = -0.02 pp`.
   - `residual_contention η=1` (`C1B`, `contention_valid=True`, `min_local=99.80%`): **`A4 = 94.38%`** vs `A3 90.04%` (`+4.35 pp`, `[+3.50, +5.19]`, `0.65 pp` shy of `+5 pp` near 4K ceiling), `A2 85.19%` (`+9.20 pp`, `[+4.08, +14.31]`), `A7 85.35%` (`+9.03 pp`), `A0/A1 0.00%`; `NuisTot = 0.070 vs 0.740/4.206/2.670` (`10.6×–60×` lower).
2. **4K 30-Shard Mechanistic Ablations (`B1..B4` + `ISO` + `CVA`)**:
   - `B1 (C1, lr=1.0)`: `+2.16 pp [+0.97, +3.36]`; `B2 (C1, lr=0.15)`: `+1.86 pp [-0.77, +4.48]`; **`B3 (C1B, lr=1.0)`: `+5.45 pp [+3.36, +7.54]`**; **`B4 (C1B, lr=0.15)`: `+5.88 pp [+2.26, +9.49]`** (point estimates strongly favor calibration dependence over `local_lr` protection, though 3-seed paired interaction CIs remain wide: `B4-B2 = +4.02 pp [-1.86, +9.90]`, `B4-B3 = +0.42 pp [-2.33, +3.18]`).
   - `ISO (A3 --isolate-local-qkv)` drops to **`83.19%`** (`NuisTot=1.751`); `CVA (A3 --centered-va-loss)` collapses to **`23.06%`** — ruling out both the local-QKV-only explanation and the uncentered-$L_{VA}$ confound.
3. **16K `B=4` Preflight + Full 3-Seed 16K Pilot (`24/24` shards, `2.64–2.83 GB` VRAM = `21.5–23.0%` of 12 GiB RTX 3080 Ti)**:
   - `standard_revision`: **`A4 = 94.87%`** vs `A3 92.40%` (`+2.47 pp`, `[+1.14, +3.80]`), `A2 88.48%` (**`+6.40 pp`, `[+2.75, +10.04]`**), `A7 84.34%` (`+10.53 pp`).
   - **`residual_contention η=1`** (`contention_valid=True`, `min_local=99.85%`): **`A4 = 91.98%`** (`3/3` strict `T/T` plateau; `100.00%` conditional copy; `local_kl_swap = 0.00295`, **`0.000%` local flips** — now `2.0×–7.7×` lower than all competitors!) vs **`A7 84.85%` (`+7.13 pp`, `[-0.12, +14.38]` df=2)**, **`A3 83.11%` (`+8.87 pp`, `[+0.0023, +17.74]` — `2.04×` mean growth vs 4K!)**, **`A2 78.01%` (`+13.96 pp`, `[-0.09, +28.02]` df=2)**; `NuisTot = 0.080` vs `0.965/7.733/1.708` (`12.1×–97×` lower); `lexical_distractor` **`+11.46 pp`** vs A3; `modality_only` **`+10.42 pp`** vs A3; `C=1` offset/lag sweep `96.88% vs 90.10%` (`+6.77 pp`, `eval_mode_s=False`).
4. **Full Caveats Disclosed**: Pilot decode latencies excluded due to GPU co-tenancy (`16K A4` `2.42–9.80 ms/tok` — exclusive 1 job/GPU mandated for confirmation); `5/90` ordinary plateau failures including `16K η1 A2/A3 s12` (`+2.15 pp` in `2500→2750`, `+0.29 pp` in `2750→3000`); compositional stress slices remain unsolved (`0–1.56%` across all arms).

### Requested Decisions
Please give a direct **GO / CONDITIONAL GO / STOP** verdict on launching **5-seed 4K + 16K Confirmation (`seeds 21–25`, homogeneous `4× RTX 3080 Ti`, exclusive 1 job/GPU, `B=4`, all 6 arms)** and address the 4 questions in Section 4 of `05_plan_fidelity_and_integrity_audit.md` (including ≥2 concrete next-step paths and exact gating criteria for unholding Gate 3 or Regime 2).
