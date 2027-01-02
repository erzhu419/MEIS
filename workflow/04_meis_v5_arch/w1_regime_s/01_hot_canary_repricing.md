# MEIS v5 Week-1 Regime S — 96-Update Dual-Card Hot Canary Repricing (`jtl110gpu`)

- **Branch & Code HEAD**: `meis-v5-hegel-attention @ ad7e4e6` (Tier-L Pass 2 `VERDICT: PASS_P0_ZERO`, `68/68` CUDA+CPU `pytest -W error -p no:anyio`, `2/2` HTTP-Range tests)
- **Real Staged LM Data**: `/home/erzhu419/datasets/meis_v5_lm` (`62 MiB`, `sha256: 3a13adee...` identical across `jtl311linux`, `jtl110gpu`, `jtl110gpu2`; `34,000,000` FineWeb-Edu train tokens, `2,000,000` disjoint val tokens `overlap=0`, `280,391` WikiText-103 val tokens, `V=16384` byte-level BPE).
- **Canary Tasks**: `t246282` (`full_causal`, `jtl110gpu:GPU0`) & `t246283` (`c4_rtr`, `jtl110gpu:GPU1`), simultaneous dual-card, `96` updates at `L=4096` (`ga=8`, `lr_total_updates=512`), `0` NaN/Inf, `0` OOM, `0` errors.

| Metric | `full_causal` (`t246282`) | `c4_rtr` (`t246283`) | Gate / Note |
| :--- | :---: | :---: | :--- |
| Total wall (96u + full eval) | `755.8 s (12.6 m)` | `1,647.0 s (27.5 m)` | Both `done` |
| Train wall (96u @ `L=4096`) | `61.89 s` | `422.29 s` | Healthy loss drop |
| Eval wall (full 512f + 16K/32K) | `~694 s (11.6 m)` | `~1,225 s (20.4 m)` | Complete panels |
| `final_32_tokens_per_sec` | **`52,568.1 tok/s`** | **`7,483.9 tok/s`** | Post-u64 rate |
| NVML peak VRAM | **`6,353 MB` (`6.20 GiB`)** | **`7,020 MB` (`6.86 GiB`)** | PASS (`< 10.8 GiB`) |
| `torch` peak VRAM | `6,034.0 MiB` | `6,412.0 MiB` | No GC needed |
| `Gate G1` physical raw-ID replay | N/A (`0.0`) | **`max_abs_diff = 0.0` (PASS)** | Exact BF16 |
| `16K` / `32K` extrapolation probe | `True` / `True` | `True` / `True` | Zero OOM |
| Loss (`u1 -> u96`) | `9.83 -> 6.40` | `10.17 -> 6.34` | Smooth descent |
| `FineWeb-Edu` / `WikiText-103` val PPL | `2,030` / `3,571` | **`1,705` / `3,196`** | Early canary |
| `F2 M6` counterfactual invariance | `0.9492` (leaks 5.1%) | **`1.0000` (0% leak)** | Structural G0 |
| Projected `512u` train GPU-h | **`0.0887 h`** | **`0.6227 h`** | Fits easily |

## Repricing Decision — **LOCK FULL `updates = 512`** (`16,777,216` tok/run)
- `3` pure-LM slots (`full_causal`, `swa_256`, `local4_swa12`) × `~0.35 GPU-h` ≈ **`1.05 GPU-h`**
- `1` `c3_loglinear` slot × `~0.75 GPU-h` ≈ **`0.75 GPU-h`**
- `8` memory-reader slots (`c1_sparse`, `c1_diff`, `c2_fixed ×2`, `direct_ptr ×2`, `c4_rtr ×2`) × `~0.96 GPU-h` (`0.623h` train + `0.34h` eval) ≈ **`7.68 GPU-h`**
- **Total 12-slot estimate**: **`~9.48 GPU-h`** (`~10.2 GPU-h` incl. canary, `~13.5–14.2 GPU-h` incl. `4.0 GPU-h` reserved overhead) — **well under the `24.0 GPU-h` hard cap!**
- **Hardware pool**: `--allowed-node jtl110gpu --allowed-node jtl110gpu2`, `--vram 8500` (strictly 1 task per 12 GB RTX 3080 Ti; **`node007` excluded**; auto-uses `jtl110gpu2` as soon as CARLA frees it).
- **Locked settings**: `updates=512`, `stage1_end_update=128` (`L=2048` -> `L=4096`), `global_tokens_per_update=32768`, `grad_checkpoint_upper=False`, `keep_opt_ckpt=False` (auto-cleans `.opt.pt` after final eval).
