#!/usr/bin/env python3
"""Emit pinned Wave 1 canary (5 fast jobs) and full Wave 1 matrix JSONL manifests."""
from __future__ import annotations

import json
import shlex
from pathlib import Path

OUT_DIR = Path("/home/erzhu419/mine_code/MEIS/.meis_v4_wt/workflow/03_meis_v4")
REPO = "/home/erzhu419/mine_code/MEIS_v4"
PY = "/home/erzhu419/.venvs/scheduleurm-torch-bench/bin/python"
QWEN15 = "/home/erzhu419/models/Qwen2.5-1.5B-Instruct"
QWEN3 = "/home/erzhu419/models/Qwen2.5-3B-Instruct"
DATA = "/home/erzhu419/datasets/sota_bench"

AMPERE = ["jtl110gpu", "jtl110gpu2"]
AMPERE_0 = ["jtl110gpu"]
TIER_C_POOL = ["jtl311linux", "jtl110gpu", "jtl110gpu2"]


def job(
    name: str,
    cmd_args: list[str],
    *,
    vram: int,
    ram_mb: int,
    nodes: list[str],
    priority: str = "high",
    out_rel: str,
    cuda_bf16_safe: bool = False,
) -> dict:
    run_dir = f"{REPO}/workflow/03_meis_v4/{out_rel}/{name}"
    out_json = f"{run_dir}/result.json"
    argv = [PY, "-u", "-m", *cmd_args, "--output-json", out_json]
    prefix = f"env PYTHONPATH={REPO} PYTHONUNBUFFERED=1 "
    cmd = prefix + f"bash -c {shlex.quote('mkdir -p ' + shlex.quote(run_dir) + ' && exec ' + shlex.join(argv))}"
    return dict(
        description=f"MEIS-v4 {out_rel}/{name}",
        project="MEIS-v4",
        signature=f"MEIS-v4/{out_rel}/{name}",
        cwd=REPO,
        cmd=cmd,
        result_dir=run_dir,
        local_result_dir=run_dir,
        vram=vram,
        est_vram_mb=vram,
        ram_mb=ram_mb,
        cpu=1,
        cpu_cores=1,
        allow_no_resume=True,
        skip_launch_staging=True,
        priority=priority,
        allowed_nodes=nodes,
    )


def build_canary() -> list[dict]:
    out = "runs_canary"
    return [
        # Track 1: R1 early-stop 100 steps on Turing
        job(
            "canary_t1_r1_es",
            ["hegelkv.v4.run_track1", "--regime", "r1_early_stop", "--arm", "t1_full_asym_portal",
             "--seed", "301", "--steps", "100", "--eval-lens", "4096", "--eval-pairs", "16",
             "--batch-pairs", "4", "--amp", "fp16", "--device", "cuda"],
            vram=4000, ram_mb=8192, nodes=TIER_C_POOL, out_rel=out,
        ),
        # Track 2A: R6-Evicted 16K oracle_page recompression canary (n=8 pairs) on Ampere
        job(
            "canary_t2a_r6_16k",
            ["hegelkv.v4.run_track2", "--part", "recompress", "--suite", "r6_evicted",
             "--model-path", QWEN15, "--model-tag", "qwen1.5b",
             "--eval-lens", "16384", "--eval-pairs", "8",
             "--methods", "oracle_page",
             "--policies", "baseline_physical_pos", "recomp_contiguous_all", "recomp_remote_pack_to_tail",
             "--dtype", "bf16", "--device", "cuda"],
            vram=6500, ram_mb=12288, nodes=AMPERE, out_rel=out,
        ),
        # Track 2B: Triton + CPU offload 16K/64K canary on jtl110gpu (503 GB RAM)
        job(
            "canary_t2b_sys",
            ["hegelkv.v4.run_track2", "--part", "systems", "--shapes", "qwen1.5b",
             "--lengths", "16384", "65536", "--top-ks", "8", "--hot-slots", "64",
             "--warmup", "3", "--steps", "8", "--dtype", "bf16", "--device", "cuda"],
            vram=8000, ram_mb=16384, nodes=AMPERE_0, out_rel=out,
        ),
        # Track 3A: Hardened Gate-3 stress 100 steps (a4 vs pde4_aufh) on Turing/Ampere
        job(
            "canary_t3a_a4",
            ["hegelkv.v4.run_track3a", "--arm", "a4_single_shell", "--seed", "301",
             "--steps", "100", "--batch-size", "16", "--train-len", "4096",
             "--eval-lens", "4096", "16384", "--eval-episodes", "64",
             "--amp", "none", "--device", "cuda"],
            vram=2500, ram_mb=6144, nodes=TIER_C_POOL, out_rel=out,
        ),
        job(
            "canary_t3a_pde4",
            ["hegelkv.v4.run_track3a", "--arm", "pde_4shell_aufhebung", "--seed", "301",
             "--steps", "100", "--batch-size", "16", "--train-len", "4096",
             "--eval-lens", "4096", "16384", "--eval-episodes", "64",
             "--amp", "none", "--device", "cuda"],
            vram=2500, ram_mb=6144, nodes=TIER_C_POOL, out_rel=out,
        ),
        # Track 3B: Mixed-curv R4 + MoE R5 canary
        job(
            "canary_t3b_r4",
            ["hegelkv.v4.run_track3b", "--regime", "r4_native", "--arm", "t3b_mixed_curv",
             "--seed", "301", "--steps", "100", "--train-len", "4096",
             "--eval-lens", "4096", "--eval-pairs", "16", "--batch-pairs", "4",
             "--amp", "fp16", "--device", "cuda"],
            vram=3500, ram_mb=6144, nodes=TIER_C_POOL, out_rel=out,
        ),
        job(
            "canary_t3b_r5",
            ["hegelkv.v4.run_track3b", "--regime", "r5_packed", "--arm", "t3b_moe_decoupled_full",
             "--seed", "301", "--steps", "100", "--train-len", "4096",
             "--eval-lens", "4096", "--eval-pairs", "16", "--batch-pairs", "4",
             "--r5-goal-loss", "--amp", "fp16", "--device", "cuda"],
            vram=4000, ram_mb=6144, nodes=TIER_C_POOL, out_rel=out,
        ),
    ]


def build_full_matrix() -> list[dict]:
    jobs: list[dict] = []
    out = "runs_wave1"

    # --- TRACK 2A: Zero-training RoPE Position Recompression (Tier-A Ampere) ---
    for tag, mpath, vram in [("1p5b", QWEN15, 6500), ("3b", QWEN3, 9500)]:
        for suite in ("r6_evicted", "r6_retained"):
            jobs.append(job(
                f"t2a_{tag}_{suite}",
                ["hegelkv.v4.run_track2", "--part", "recompress", "--suite", suite,
                 "--model-path", mpath, "--model-tag", f"qwen{tag.replace('1p5b','1.5b')}",
                 "--eval-lens", "4096", "16384", "--eval-pairs", "64",
                 "--methods", "oracle_page",
                 "--policies", "baseline_physical_pos", "recomp_contiguous_all", "recomp_remote_pack_to_tail",
                 "--dtype", "bf16", "--device", "cuda"],
                vram=vram, ram_mb=16384, nodes=AMPERE, out_rel=out,
            ))
    for suite, lens, ep in [
        ("longmemeval_ku", ["8192", "16384"], "0"),
        ("nolima", ["4096", "16384"], "100"),
    ]:
        jobs.append(job(
            f"t2a_1p5b_{suite}",
            ["hegelkv.v4.run_track2", "--part", "recompress", "--suite", suite,
             "--model-path", QWEN15, "--model-tag", "qwen1.5b",
             "--data-dir", DATA, "--top-k", "16",
             "--eval-lens", *lens, "--eval-pairs", ep,
             "--methods", "snapkv", "quest_hiertree",
             "--policies", "baseline_physical_pos", "recomp_head_adaptive",
             "--dtype", "bf16", "--device", "cuda"],
            vram=7500, ram_mb=16384, nodes=AMPERE, out_rel=out,
        ))

    # --- TRACK 2B: Full 16K-256K Triton Sparse Tree + CPU Cold-Page Offload (jtl110gpu 503 GB RAM) ---
    for shape in ("qwen1.5b", "qwen3b"):
        jobs.append(job(
            f"t2b_sys_{shape.replace('.','p')}",
            ["hegelkv.v4.run_track2", "--part", "systems", "--shapes", shape,
             "--lengths", "16384", "32768", "65536", "131072", "262144",
             "--top-ks", "4", "8", "16", "--hot-slots", "64",
             "--warmup", "5", "--steps", "20", "--dtype", "bf16", "--device", "cuda"],
            vram=10000, ram_mb=24576, nodes=AMPERE_0, out_rel=out,
        ))

    # --- TRACK 1: M2-RC5 + o_inner + Pure Quotient Portals ---
    for seed in (301, 302, 303):
        for arm in ("t1_norc5_control", "t1_rc5_only", "t1_rc5_oinner", "t1_full_asym_portal", "t1_sham", "t1_sham_wkeep"):
            jobs.append(job(
                f"t1_r1es_{arm}_s{seed}",
                ["hegelkv.v4.run_track1", "--regime", "r1_early_stop", "--arm", arm,
                 "--seed", str(seed), "--stop-cost", "0.30",
                 "--eval-lens", "4096", "16384", "--eval-pairs", "256",
                 "--batch-pairs", "4", "--amp", "fp16", "--device", "cuda"],
                vram=4500, ram_mb=8192, nodes=TIER_C_POOL, out_rel=out,
            ))
        for arm in ("t1_rc5_only", "t1_full_asym_portal", "t1_full_asym_portal_warm", "t1_sham", "t1_sham_wkeep"):
            jobs.append(job(
                f"t1_r3_{arm}_s{seed}",
                ["hegelkv.v4.run_track1", "--regime", "r3_compact", "--arm", arm,
                 "--geometry", "poincare", "--seed", str(seed),
                 "--eval-lens", "4096", "16384", "--eval-pairs", "128",
                 "--batch-pairs", "4", "--amp", "fp16", "--device", "cuda"],
                vram=4800, ram_mb=8192, nodes=TIER_C_POOL, out_rel=out,
            ))
    for seed in (1, 2, 3):
        for arm in ("t1_rc5_only", "t1_full_asym_portal"):
            jobs.append(job(
                f"t1_r6_{arm}_s{seed}",
                ["hegelkv.v4.run_track1", "--regime", "r6_v4", "--arm", arm,
                 "--geometry", "poincare", "--model-path", QWEN15,
                 "--route-warmup-steps", "150", "--seed", str(seed),
                 "--eval-lens", "4096", "16384", "--eval-pairs", "64",
                 "--batch-pairs", "1", "--amp", "bf16", "--device", "cuda"],
                vram=6500, ram_mb=12288, nodes=AMPERE, out_rel=out,
            ))

    # --- TRACK 3A: Hardened R2_Gate3_Stress (all 6 arms x 3 seeds) ---
    for seed in (301, 302, 303):
        for arm in ("a4_single_shell", "cms_periodic_clock", "pde_4shell_no_aufhebung",
                    "pde_4shell_aufhebung", "pde_8shell_aufhebung", "pde_4shell_nosalience"):
            jobs.append(job(
                f"t3a_{arm}_s{seed}",
                ["hegelkv.v4.run_track3a", "--arm", arm, "--seed", str(seed),
                 "--steps", "800", "--batch-size", "16", "--train-len", "4096",
                 "--eval-lens", "4096", "16384", "32768", "--eval-episodes", "256",
                 "--amp", "none", "--device", "cuda"],
                vram=3500, ram_mb=8192, nodes=TIER_C_POOL, out_rel=out,
            ))

    # --- TRACK 3B: Mixed-Curvature (R3, R4) & Multi-Center MoE + NeuralBloom (R5) ---
    for seed in (301, 302, 303):
        for arm in ("t3b_mixed_curv", "t3b_mixed_curv_portal"):
            jobs.append(job(
                f"t3b_r3_{arm}_s{seed}",
                ["hegelkv.v4.run_track3b", "--regime", "r3_compact", "--arm", arm,
                 "--seed", str(seed), "--phases", "300:512:direct,500:1024:one_hop,800:4096:crossed",
                 "--eval-lens", "4096", "16384", "--eval-pairs", "128", "--eval-split", "ood",
                 "--batch-pairs", "4", "--amp", "fp16", "--device", "cuda"],
                vram=4800, ram_mb=8192, nodes=TIER_C_POOL, out_rel=out,
            ))
            jobs.append(job(
                f"t3b_r4_{arm}_s{seed}",
                ["hegelkv.v4.run_track3b", "--regime", "r4_native", "--arm", arm,
                 "--seed", str(seed), "--steps", "800", "--train-len", "4096",
                 "--eval-lens", "4096", "16384", "--eval-pairs", "128", "--eval-split", "test",
                 "--batch-pairs", "4", "--amp", "fp16", "--device", "cuda"],
                vram=4800, ram_mb=8192, nodes=TIER_C_POOL, out_rel=out,
            ))
        for arm in ("t3b_moe_only", "t3b_moe_learned_bloom", "t3b_moe_decoupled_full"):
            jobs.append(job(
                f"t3b_r5_{arm}_s{seed}",
                ["hegelkv.v4.run_track3b", "--regime", "r5_packed", "--arm", arm,
                 "--seed", str(seed), "--steps", "800", "--train-len", "4096",
                 "--eval-lens", "4096", "16384", "--eval-pairs", "128", "--eval-split", "test",
                 "--batch-pairs", "4", "--r5-goal-loss", "--amp", "fp16", "--device", "cuda"],
                vram=4800, ram_mb=8192, nodes=TIER_C_POOL, out_rel=out,
            ))
    return jobs


def main() -> None:
    for fname, rows in [
        ("wave1_canary_7.jsonl", build_canary()),
        ("wave1_full_matrix.jsonl", build_full_matrix()),
    ]:
        path = OUT_DIR / fname
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"Wrote {path} ({len(rows)} jobs)")


if __name__ == "__main__":
    main()
