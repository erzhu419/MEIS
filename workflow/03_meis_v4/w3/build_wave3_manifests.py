"""Generate MEIS v4 Wave 3 canary (6 jobs) and full discovery matrix (76 jobs) manifests.

Strictly uses jtl311linux, jtl110gpu, jtl110gpu2 (NO node007).
Ampere exclusive slots for Track 7 LLM jobs; Tier-C pool for Track 8 jobs.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = "/home/erzhu419/mine_code/MEIS_v4"
PY = "/home/erzhu419/.venvs/scheduleurm-torch-bench/bin/python"
M1P5 = "/home/erzhu419/models/Qwen2.5-1.5B-Instruct"
M3B = "/home/erzhu419/models/Qwen2.5-3B-Instruct"
DATA = "/home/erzhu419/datasets/sota_bench"

AMPERE = ["jtl110gpu", "jtl110gpu2"]
TIER_C = ["jtl311linux", "jtl110gpu", "jtl110gpu2"]
DEV_SEEDS = (401, 402, 403)

T8A_ARMS = ("mixed_V", "mixed_S", "mixed_Z", "mixed_B", "mixed_SB", "mixed_H", "fixed_V", "fixed_S")
T8B_ARMS = ("original_soft128", "T256", "H256", "U", "J", "Exact1024", "H256_A", "J_A")


def _job(sig_sub: str, cmd_args: str, *, vram: int, ram_mb: int, nodes: list[str], prio: str = "normal") -> dict:
    rdir = f"{REPO}/workflow/03_meis_v4/w3/{sig_sub}"
    cmd = (
        f"env PYTHONPATH={REPO} PYTHONUNBUFFERED=1 bash -c "
        f"'mkdir -p {rdir} && exec {PY} -u {cmd_args} --output-json {rdir}/result.json'"
    )
    return {
        "description": f"MEIS-v4 W3 {sig_sub}",
        "project": "MEIS-v4",
        "signature": f"MEIS-v4/{sig_sub}",
        "cwd": REPO,
        "cmd": cmd,
        "result_dir": rdir,
        "local_result_dir": rdir,
        "vram": vram,
        "est_vram_mb": vram,
        "ram_mb": ram_mb,
        "cpu": 1,
        "cpu_cores": 1,
        "allow_no_resume": True,
        "skip_launch_staging": True,
        "priority": prio,
        "allowed_nodes": nodes,
    }


def _write_jsonl(path: Path, jobs: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(j) for j in jobs) + "\n", encoding="utf-8")
    print(f"Wrote {path} ({len(jobs)} jobs)")


def main() -> None:
    canary = [
        _job(
            "runs_wave3_canary/canary_w3_t7_31_crossed_1p5b",
            f"-m hegelkv.v4.w3.run_t7 --stage 3.1_crossed --suite r6_evicted --model-path {M1P5} --model-tag qwen1.5b --eval-lens 16384 --eval-pairs 4 --include-g64 --include-tail-swap --dtype bf16 --device cuda",
            vram=7500, ram_mb=16384, nodes=AMPERE, prio="high",
        ),
        _job(
            "runs_wave3_canary/canary_w3_t7_32_router_ku",
            f"-m hegelkv.v4.w3.run_t7 --stage 3.2_router --suite longmemeval_ku --data-dir {DATA} --model-path {M1P5} --model-tag qwen1.5b --eval-lens 16384 --eval-pairs 8 --dtype bf16 --device cuda",
            vram=7500, ram_mb=16384, nodes=AMPERE, prio="high",
        ),
        _job(
            "runs_wave3_canary/canary_w3_t7_34_serving_64k",
            f"-m hegelkv.v4.w3.run_t7 --stage 3.4_serving --suite r6_retained --model-path {M1P5} --model-tag qwen1.5b --eval-lens 16384 65536 --eval-pairs 2 --warmup 1 --repetitions 1 --dtype bf16 --device cuda",
            vram=9000, ram_mb=24576, nodes=AMPERE, prio="high",
        ),
        _job(
            "runs_wave3_canary/canary_w3_t8a_shadow",
            "-m hegelkv.v4.w3.run_t8a_shadow --arm mixed_S --regime r4 --steps 50 --eval-pairs 32 --train-seed 401 --eval-seed 1401 --amp fp16 --device cuda",
            vram=2500, ram_mb=8192, nodes=TIER_C, prio="high",
        ),
        _job(
            "runs_wave3_canary/canary_w3_t8b_joint",
            "-m hegelkv.v4.w3.run_t8b_joint --arm J_A --steps 50 --eval-pairs 32 --train-seed 401 --eval-seed 1401 --amp fp16 --device cuda",
            vram=2500, ram_mb=8192, nodes=TIER_C, prio="high",
        ),
        _job(
            "runs_wave3_canary/canary_w3_t8c_probes",
            "-m hegelkv.v4.w3.run_t8c_probes --probe t6_native_slow_gain --steps 50 --eval-episodes 4 --eval-lens 4096 --seed 401 --device cuda",
            vram=2500, ram_mb=8192, nodes=TIER_C, prio="high",
        ),
    ]
    _write_jsonl(ROOT / "wave3_canary.jsonl", canary)

    full: list[dict] = []

    # Track 7 Stage 3.1: Crossed Write/Read + G64 + Tail Swap + Diag256 (5 jobs)
    full.extend([
        _job(
            "runs_wave3_full/t7_31_crossed_1p5b_r6_evicted",
            f"-m hegelkv.v4.w3.run_t7 --stage 3.1_crossed --suite r6_evicted --model-path {M1P5} --model-tag qwen1.5b --eval-lens 16384 --eval-pairs 64 --include-g64 --include-tail-swap --dtype bf16 --device cuda",
            vram=9500, ram_mb=16384, nodes=AMPERE, prio="high",
        ),
        _job(
            "runs_wave3_full/t7_31_crossed_3b_r6_evicted",
            f"-m hegelkv.v4.w3.run_t7 --stage 3.1_crossed --suite r6_evicted --model-path {M3B} --model-tag qwen3b --eval-lens 16384 --eval-pairs 64 --include-tail-swap --dtype bf16 --device cuda",
            vram=10800, ram_mb=24576, nodes=AMPERE, prio="high",
        ),
        _job(
            "runs_wave3_full/t7_31_crossed_1p5b_ku",
            f"-m hegelkv.v4.w3.run_t7 --stage 3.1_crossed --suite longmemeval_ku --data-dir {DATA} --model-path {M1P5} --model-tag qwen1.5b --eval-lens 16384 --eval-pairs 0 --include-g64 --dtype bf16 --device cuda",
            vram=9500, ram_mb=16384, nodes=AMPERE, prio="high",
        ),
        _job(
            "runs_wave3_full/t7_31_crossed_1p5b_nolima",
            f"-m hegelkv.v4.w3.run_t7 --stage 3.1_crossed --suite nolima --data-dir {DATA} --model-path {M1P5} --model-tag qwen1.5b --eval-lens 16384 --eval-pairs 100 --include-g64 --dtype bf16 --device cuda",
            vram=9500, ram_mb=16384, nodes=AMPERE, prio="high",
        ),
        _job(
            "runs_wave3_full/t7_31_diag256_1p5b",
            f"-m hegelkv.v4.w3.run_t7 --stage 3.1_diag256 --model-path {M1P5} --model-tag qwen1.5b --eval-lens 16384 --eval-pairs 256 --dtype bf16 --device cuda",
            vram=9500, ram_mb=16384, nodes=AMPERE, prio="high",
        ),
    ])

    # Track 7 Stage 3.2: Partial-Layer Replay & Router Redesign (5 jobs)
    full.extend([
        _job(
            "runs_wave3_full/t7_32_replay_1p5b_r6_evicted",
            f"-m hegelkv.v4.w3.run_t7 --stage 3.2_replay --suite r6_evicted --model-path {M1P5} --model-tag qwen1.5b --eval-lens 16384 --eval-pairs 64 --include-tail-swap --dtype bf16 --device cuda",
            vram=9500, ram_mb=16384, nodes=AMPERE, prio="high",
        ),
        _job(
            "runs_wave3_full/t7_32_replay_1p5b_ku",
            f"-m hegelkv.v4.w3.run_t7 --stage 3.2_replay --suite longmemeval_ku --data-dir {DATA} --model-path {M1P5} --model-tag qwen1.5b --eval-lens 16384 --eval-pairs 0 --dtype bf16 --device cuda",
            vram=9500, ram_mb=16384, nodes=AMPERE, prio="high",
        ),
        _job(
            "runs_wave3_full/t7_32_replay_3b_r6_evicted",
            f"-m hegelkv.v4.w3.run_t7 --stage 3.2_replay --suite r6_evicted --model-path {M3B} --model-tag qwen3b --eval-lens 16384 --eval-pairs 64 --dtype bf16 --device cuda",
            vram=10800, ram_mb=24576, nodes=AMPERE, prio="high",
        ),
        _job(
            "runs_wave3_full/t7_32_router_1p5b_ku",
            f"-m hegelkv.v4.w3.run_t7 --stage 3.2_router --suite longmemeval_ku --data-dir {DATA} --model-path {M1P5} --model-tag qwen1.5b --eval-lens 16384 --eval-pairs 0 --dtype bf16 --device cuda",
            vram=9500, ram_mb=16384, nodes=AMPERE, prio="high",
        ),
        _job(
            "runs_wave3_full/t7_32_router_1p5b_nolima",
            f"-m hegelkv.v4.w3.run_t7 --stage 3.2_router --suite nolima --data-dir {DATA} --model-path {M1P5} --model-tag qwen1.5b --eval-lens 16384 --eval-pairs 100 --dtype bf16 --device cuda",
            vram=9500, ram_mb=16384, nodes=AMPERE, prio="high",
        ),
    ])

    # Track 7 Stage 3.4: Integrated Serving 16K-256K (4 jobs)
    full.extend([
        _job(
            "runs_wave3_full/t7_34_serving_1p5b_r6_retained",
            f"-m hegelkv.v4.w3.run_t7 --stage 3.4_serving --suite r6_retained --model-path {M1P5} --model-tag qwen1.5b --eval-lens 16384 65536 131072 262144 --eval-pairs 16 --warmup 3 --repetitions 3 --decode-backend sdpa --dtype bf16 --device cuda",
            vram=9500, ram_mb=24576, nodes=AMPERE, prio="high",
        ),
        _job(
            "runs_wave3_full/t7_34_serving_1p5b_r6_evicted_stateful",
            f"-m hegelkv.v4.w3.run_t7 --stage 3.4_serving --suite r6_evicted --model-path {M1P5} --model-tag qwen1.5b --eval-lens 16384 65536 --eval-pairs 16 --stateful-evicted-control --warmup 2 --repetitions 2 --dtype bf16 --device cuda",
            vram=9500, ram_mb=24576, nodes=AMPERE, prio="high",
        ),
        _job(
            "runs_wave3_full/t7_34_serving_1p5b_ku_blind",
            f"-m hegelkv.v4.w3.run_t7 --stage 3.4_serving --suite longmemeval_ku --data-dir {DATA} --model-path {M1P5} --model-tag qwen1.5b --eval-lens 16384 65536 --eval-pairs 0 --warmup 2 --repetitions 2 --dtype bf16 --device cuda",
            vram=9500, ram_mb=24576, nodes=AMPERE, prio="high",
        ),
        _job(
            "runs_wave3_full/t7_34_serving_3b_r6_retained",
            f"-m hegelkv.v4.w3.run_t7 --stage 3.4_serving --suite r6_retained --model-path {M3B} --model-tag qwen3b --eval-lens 16384 65536 --eval-pairs 16 --warmup 2 --repetitions 2 --dtype bf16 --device cuda",
            vram=10800, ram_mb=32768, nodes=AMPERE, prio="high",
        ),
    ])

    # Track 8A: Shadow Portal (8 arms x 3 discovery seeds = 24 jobs)
    for arm in T8A_ARMS:
        for seed in DEV_SEEDS:
            full.append(_job(
                f"runs_wave3_full/t8a_r4_{arm}_s{seed}",
                f"-m hegelkv.v4.w3.run_t8a_shadow --arm {arm} --regime r4 --train-len 4096 --eval-lens 4096 16384 --steps 800 --batch-pairs 4 --eval-pairs 128 --train-seed {seed} --eval-seed {seed + 1000} --lr 0.002 --grad-clip 1.0 --amp fp16 --device cuda",
                vram=2500, ram_mb=8192, nodes=TIER_C,
            ))

    # Track 8B: Joint-Address Residual Bloom (8 arms x 3 discovery seeds = 24 jobs)
    for arm in T8B_ARMS:
        for seed in DEV_SEEDS:
            full.append(_job(
                f"runs_wave3_full/t8b_r5_{arm}_s{seed}",
                f"-m hegelkv.v4.w3.run_t8b_joint --arm {arm} --train-len 4096 --eval-lens 4096 16384 --steps 800 --batch-pairs 4 --eval-pairs 128 --train-seed {seed} --eval-seed {seed + 1000} --lr 0.002 --grad-clip 1.0 --amp fp16 --device cuda",
                vram=2500, ram_mb=8192, nodes=TIER_C,
            ))

    # Track 8C: Bounded Probes (14 jobs)
    full.append(_job(
        "runs_wave3_full/t8c_t5_two_reflector_s401",
        "-m hegelkv.v4.w3.run_t8c_probes --probe t5_two_reflector --eval-pairs 128 --seed 401 --device cuda",
        vram=1500, ram_mb=8192, nodes=TIER_C,
    ))
    for probe in ("t5_h4_frozen_analytic", "t5_h4_random_gains", "t5_h4_indep_ortho_random_gains"):
        for seed in DEV_SEEDS:
            full.append(_job(
                f"runs_wave3_full/t8c_{probe}_s{seed}",
                f"-m hegelkv.v4.w3.run_t8c_probes --probe {probe} --steps 200 --batch-size 8 --eval-pairs 128 --seed {seed} --device cuda",
                vram=2000, ram_mb=8192, nodes=TIER_C,
            ))
    for seed in DEV_SEEDS:
        full.append(_job(
            f"runs_wave3_full/t8c_t6_native_slow_gain_s{seed}",
            f"-m hegelkv.v4.w3.run_t8c_probes --probe t6_native_slow_gain --steps 300 --batch-size 2 --eval-episodes 16 --eval-lens 4096 16384 --seed {seed} --device cuda",
            vram=2000, ram_mb=8192, nodes=TIER_C,
        ))
    full.append(_job(
        "runs_wave3_full/t8c_t6_three_match_vs_cusum_s401",
        "-m hegelkv.v4.w3.run_t8c_probes --probe t6_three_match_vs_cusum --eval-episodes 16 --seed 401 --device cuda",
        vram=1500, ram_mb=8192, nodes=TIER_C,
    ))

    _write_jsonl(ROOT / "wave3_full_matrix.jsonl", full)


if __name__ == "__main__":
    main()
