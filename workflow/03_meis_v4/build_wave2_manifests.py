"""Generate MEIS v4 Wave 2 canary and full matrix scheduler JSONL manifests.

Total Wave 2 full matrix:
- Track 4: 6 arms x 2 regimes (r3_compact_ood, r4) x 3 seeds = 36 jobs (Tier-C full GPU pool)
- Track 5: 7 arms x 3 seeds = 21 jobs (Tier-C full GPU pool, 10 conditions incl. Cond 10b & multi_transposition_2rule)
- Track 6: 5 arms x 2 suites (cond7_noise1000, r2_native 4K/16K) x 3 seeds = 30 jobs (Tier-C full GPU pool)
- Track 2A Four-Cell (A/B/C/D): 4 jobs (1.5B & 3B R6-Evicted 16K n=64 + 1.5B LongMemEval-KU 16K cap16 + 1.5B NoLiMa 16K cap16, Ampere Tier-A)
Grand total: 91 jobs.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = "/home/erzhu419/mine_code/MEIS_v4"
PY = "/home/erzhu419/.venvs/scheduleurm-torch-bench/bin/python"
TIER_C_NODES = ["jtl311linux", "jtl110gpu", "jtl110gpu2"]
TIER_A_NODES = ["jtl110gpu", "jtl110gpu2"]
SEEDS = (301, 302, 303)

T4_ARMS = (
    "t4_glued_baseline",
    "t4_contract_off_matched",
    "t4_contract_only",
    "t4_contract_sham",
    "t4_contract_fiber",
    "t4_contract_fiber_portal",
)
T5_ARMS = (
    "t5_rank1_single_head",
    "t5_multihead_add_h4",
    "t5_causal_reflector",
    "t5_metric_tensor_h1",
    "t5_metric_tensor_h4",
    "t5_metric_tensor_h8",
    "t5_metric_tensor_h4_diag",
)
T6_ARMS = (
    "t6_m3_legacy",
    "t6_m3_no_deadzone",
    "t6_m3_diag_gram",
    "t6_m3_no_cusum",
    "t6_m3_revived_full",
)


def _job(sig_sub: str, cmd_args: str, *, vram: int, ram_mb: int, nodes: list[str], prio: str = "normal") -> dict:
    rdir = f"{REPO}/workflow/03_meis_v4/{sig_sub}"
    cmd = (
        f"env PYTHONPATH={REPO} PYTHONUNBUFFERED=1 bash -c "
        f"'mkdir -p {rdir} && exec {PY} -u {cmd_args} --output-json {rdir}/result.json'"
    )
    return {
        "description": f"MEIS-v4 {sig_sub}",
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
    # 1. Wave 2 Canary (5 fast jobs)
    canary = [
        _job(
            "runs_wave2_canary/canary_t4_r4_fiber_portal",
            "-m hegelkv.v4.run_track4 --arm t4_contract_fiber_portal --regime r4 --train-len 4096 --eval-lens 4096 16384 --steps 100 --batch-pairs 4 --eval-pairs 64 --seed 301 --amp fp16 --device cuda",
            vram=2500, ram_mb=8192, nodes=TIER_C_NODES, prio="high",
        ),
        _job(
            "runs_wave2_canary/canary_t5_h4",
            "-m hegelkv.v4.run_track5 --arm t5_metric_tensor_h4 --steps 50 --batch-size 8 --eval-pairs 64 --seq-len 4096 --num-pages 128 --seed 301 --device cuda",
            vram=2000, ram_mb=8192, nodes=TIER_C_NODES, prio="high",
        ),
        _job(
            "runs_wave2_canary/canary_t6_cond7",
            "-m hegelkv.v4.run_track6 --suite cond7_noise1000 --arm t6_m3_revived_full --steps 100 --batch-size 4 --eval-episodes 8 --seed 301 --device cuda",
            vram=2000, ram_mb=8192, nodes=TIER_C_NODES, prio="high",
        ),
        _job(
            "runs_wave2_canary/canary_t6_r2",
            "-m hegelkv.v4.run_track6 --suite r2_native --arm t6_m3_revived_full --steps 100 --batch-size 2 --eval-episodes 8 --eval-lens 4096 16384 --seed 301 --device cuda",
            vram=2500, ram_mb=8192, nodes=TIER_C_NODES, prio="high",
        ),
        _job(
            "runs_wave2_canary/canary_t2a_fourcell_1p5b",
            "-m hegelkv.v4.run_track2 --part recompress --suite r6_evicted --model-path /home/erzhu419/models/Qwen2.5-1.5B-Instruct --model-tag qwen1.5b --eval-lens 16384 --eval-pairs 8 --methods oracle_page --policies baseline_physical_pos recomp_contiguous_all recomp_reprefill_physical_pos recomp_reprefill_selected --dtype bf16 --device cuda",
            vram=6500, ram_mb=16384, nodes=TIER_A_NODES, prio="high",
        ),
    ]
    _write_jsonl(ROOT / "wave2_canary.jsonl", canary)

    # 2. Wave 2 Full Matrix (91 jobs)
    full: list[dict] = []
    # Track 4: 6 arms x 2 regimes x 3 seeds = 36
    for regime in ("r3_compact_ood", "r4"):
        for arm in T4_ARMS:
            for seed in SEEDS:
                sig = f"runs_wave2_full/t4_{regime}_{arm}_s{seed}"
                cmd = (
                    f"-m hegelkv.v4.run_track4 --arm {arm} --regime {regime} "
                    f"--train-len 4096 --eval-lens 4096 16384 --steps 400 --batch-pairs 4 "
                    f"--eval-pairs 128 --seed {seed} --amp fp16 --device cuda"
                )
                full.append(_job(sig, cmd, vram=2500, ram_mb=8192, nodes=TIER_C_NODES))

    # Track 5: 7 arms x 3 seeds = 21
    for arm in T5_ARMS:
        for seed in SEEDS:
            sig = f"runs_wave2_full/t5_{arm}_s{seed}"
            cmd = (
                f"-m hegelkv.v4.run_track5 --arm {arm} --steps 200 --batch-size 8 "
                f"--eval-pairs 128 --seq-len 4096 --num-pages 128 --seed {seed} --device cuda"
            )
            full.append(_job(sig, cmd, vram=2000, ram_mb=8192, nodes=TIER_C_NODES))

    # Track 6: 5 arms x 2 suites x 3 seeds = 30
    for arm in T6_ARMS:
        for seed in SEEDS:
            sig_c7 = f"runs_wave2_full/t6_cond7_{arm}_s{seed}"
            cmd_c7 = (
                f"-m hegelkv.v4.run_track6 --suite cond7_noise1000 --arm {arm} "
                f"--steps 300 --batch-size 4 --eval-episodes 16 --seed {seed} --device cuda"
            )
            full.append(_job(sig_c7, cmd_c7, vram=2000, ram_mb=8192, nodes=TIER_C_NODES))

            sig_r2 = f"runs_wave2_full/t6_r2_{arm}_s{seed}"
            cmd_r2 = (
                f"-m hegelkv.v4.run_track6 --suite r2_native --arm {arm} "
                f"--steps 300 --batch-size 2 --eval-episodes 16 --eval-lens 4096 16384 "
                f"--seed {seed} --device cuda"
            )
            full.append(_job(sig_r2, cmd_r2, vram=2500, ram_mb=8192, nodes=TIER_C_NODES))

    # Track 2A Four-Cell (A/B/C/D): 4 jobs
    full.append(_job(
        "runs_wave2_full/t2a_fourcell_1p5b_r6_evicted",
        "-m hegelkv.v4.run_track2 --part recompress --suite r6_evicted --model-path /home/erzhu419/models/Qwen2.5-1.5B-Instruct --model-tag qwen1.5b --eval-lens 16384 --eval-pairs 64 --methods oracle_page --policies baseline_physical_pos recomp_contiguous_all recomp_reprefill_physical_pos recomp_reprefill_selected --dtype bf16 --device cuda",
        vram=6500, ram_mb=16384, nodes=TIER_A_NODES, prio="high",
    ))
    full.append(_job(
        "runs_wave2_full/t2a_fourcell_3b_r6_evicted",
        "-m hegelkv.v4.run_track2 --part recompress --suite r6_evicted --model-path /home/erzhu419/models/Qwen2.5-3B-Instruct --model-tag qwen3b --eval-lens 16384 --eval-pairs 64 --methods oracle_page --policies baseline_physical_pos recomp_contiguous_all recomp_reprefill_physical_pos recomp_reprefill_selected --dtype bf16 --device cuda",
        vram=9500, ram_mb=16384, nodes=TIER_A_NODES, prio="high",
    ))
    full.append(_job(
        "runs_wave2_full/t2a_fourcell_1p5b_ku_cap16",
        "-m hegelkv.v4.run_track2 --part recompress --suite longmemeval_ku --data-dir /home/erzhu419/datasets/sota_bench --model-path /home/erzhu419/models/Qwen2.5-1.5B-Instruct --model-tag qwen1.5b --eval-lens 16384 --eval-pairs 0 --top-k 16 --reprefill-page-cap 16 --seed 1 --methods snapkv quest_hiertree --policies baseline_physical_pos recomp_contiguous_all recomp_reprefill_physical_pos recomp_reprefill_selected --dtype bf16 --device cuda",
        vram=6500, ram_mb=16384, nodes=TIER_A_NODES, prio="high",
    ))
    full.append(_job(
        "runs_wave2_full/t2a_fourcell_1p5b_nolima_cap16",
        "-m hegelkv.v4.run_track2 --part recompress --suite nolima --data-dir /home/erzhu419/datasets/sota_bench --model-path /home/erzhu419/models/Qwen2.5-1.5B-Instruct --model-tag qwen1.5b --eval-lens 16384 --eval-pairs 100 --top-k 16 --reprefill-page-cap 16 --seed 1 --methods snapkv quest_hiertree --policies baseline_physical_pos recomp_contiguous_all recomp_reprefill_physical_pos recomp_reprefill_selected --dtype bf16 --device cuda",
        vram=6500, ram_mb=16384, nodes=TIER_A_NODES, prio="high",
    ))
    _write_jsonl(ROOT / "wave2_full_matrix.jsonl", full)


if __name__ == "__main__":
    main()
