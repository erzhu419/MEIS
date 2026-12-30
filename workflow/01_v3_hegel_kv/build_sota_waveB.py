#!/usr/bin/env python3
"""Generate Wave B JSONL: Evaluate 12 saved MEIS R6-v4 checkpoints on frozen Qwen2.5-1.5B-Instruct."""
import json
from pathlib import Path
import subprocess

ROOT = Path("/home/erzhu419/mine_code/MEIS")
HEAD = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
RUNS = ROOT / "hegelkv/runs/sota_bench"


def main():
    jobs = []
    for arm in ("b0_flat", "b1_symtree", "m4_vanilla", "m4_hegel"):
        for seed in (1, 2, 3):
            out_dir = RUNS / "meis_eval" / f"{arm}_s{seed}"
            out_token = f"@REPO@/hegelkv/runs/sota_bench/meis_eval/{arm}_s{seed}"
            ckpt_token = f"@REPO@/hegelkv/runs/sota_bench/ckpts/{arm}_s{seed}/ckpt.pt"
            cmds = []
            for bench in ("r6_evicted", "r6_retained"):
                for L in (4096, 16384):
                    tag = f"{bench}_L{L}"
                    cmds.append(
                        f"env HEGELKV_COMMIT_SHA={HEAD} bash hegelkv/sota_bench/run_node_env.sh "
                        f"-m hegelkv.sota_bench.run_sota_eval "
                        f"--model-path @MODEL@ --benchmark {bench} --method meis --meis-ckpt {ckpt_token} "
                        f"--seq-len {L} --n-items 64 --split test --r6-prompt-mode raw --max-new-tokens 12 "
                        f"--device cuda --amp bf16 "
                        f"--output-json {out_token}/{tag}.json --preds-jsonl {out_token}/{tag}_preds.jsonl"
                    )
            jobs.append({
                "description": f"MEIS-v3 sota_wB meis {arm} s{seed}",
                "project": "MEIS-v3",
                "signature": f"MEIS-v3/sota_waveB/meis_{arm}_s{seed}",
                "cwd": str(ROOT),
                "cmd": " && ".join(cmds),
                "result_dir": str(out_dir),
                "local_result_dir": str(out_dir),
                "vram": 4500,
                "est_vram_mb": 4500,
                "ram_mb": 10240,
                "cpu": 2,
                "cpu_cores": 2,
                "allow_no_resume": True,
                "skip_launch_staging": True,
                "priority": "high",
                "allowed_nodes": ["jtl110gpu", "jtl110gpu2", "jtl311linux", "node007"],
            })
    out_path = ROOT / "workflow/01_v3_hegel_kv/sota_waveB_meis_jobs.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(f"Wrote {len(jobs)} jobs to {out_path} (HEAD={HEAD[:7]})")


if __name__ == "__main__":
    main()
