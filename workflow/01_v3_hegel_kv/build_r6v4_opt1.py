#!/usr/bin/env python3
"""Generate the 13-job Wave-5 Option-1 R6-v4 matrix (route warmup + m2 edges_off)."""
import json
from pathlib import Path
import subprocess

ROOT = Path("/home/erzhu419/mine_code/MEIS")
HEAD = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
PY = "/home/erzhu419/.venvs/scheduleurm-torch-bench/bin/python"

specs = [
    ("b0_flat", "b0_flat", {}, (1, 2, 3)),
    ("b1_symtree", "b1_symtree", {}, (1, 2, 3)),
    ("m4_vanilla", "m4_vanilla", {}, (1, 2, 3)),
    ("m2_hegel_edgesoff", "m2_hegel", {"edges_off": True}, (1, 2, 3)),
    ("m4_hegel", "m4_hegel", {}, (1,)),
]
jobs = []
for tag, arm, flags, seeds in specs:
    ab = f" --ablation-flags '{json.dumps(flags)}'" if flags else ""
    for seed in seeds:
        out_dir = f"{ROOT}/hegelkv/runs/wave5/R6v4_opt1/{tag}_s{seed}"
        cmd = (
            f"env PYTHONPATH={ROOT} HEGELKV_COMMIT_SHA={HEAD} {PY} -u -m hegelkv.r6_qwen_adapter "
            f"--arm {arm} --model-path /home/erzhu419/models/Qwen2.5-1.5B-Instruct "
            f"--frozen-frontend kvbind_hier --state-dim 64 --width 64 --page 64 --local-window 512 "
            f"--batch-pairs 1 --curriculum 200:2048,600:4096 --lr 1e-3 --warmup-steps 50 "
            f"--route-warmup-steps 150 --grad-clip 1.0 --weight-decay 1e-4 "
            f"--lambda-final-ce 1.0 --lambda-pair 0.5 --lambda-qdiv 0.2 --lambda-sparse 0.05 "
            f"--eval-lens 4096 16384 --eval-pairs 64 --amp bf16 --device cuda --seed {seed}{ab} "
            f"--output-json {out_dir}/result.json"
        )
        jobs.append({
            "description": f"MEIS-v3 w5 R6v4 opt1 {tag} s{seed}",
            "project": "MEIS-v3",
            "signature": f"MEIS-v3/wave5/R6v4_opt1_{tag}_s{seed}",
            "cwd": str(ROOT),
            "cmd": cmd,
            "result_dir": out_dir,
            "local_result_dir": out_dir,
            "vram": 6500,
            "est_vram_mb": 6500,
            "ram_mb": 12288,
            "cpu": 2,
            "cpu_cores": 2,
            "allow_no_resume": True,
            "skip_launch_staging": True,
            "priority": "high",
            "allowed_nodes": ["jtl110gpu", "jtl110gpu2"],
        })

out_path = ROOT / "workflow/01_v3_hegel_kv/wave5_r6v4_opt1.jsonl"
with out_path.open("w", encoding="utf-8") as f:
    for j in jobs:
        f.write(json.dumps(j) + "\n")
print(f"Wrote {len(jobs)} jobs to {out_path} (HEAD={HEAD[:7]})")
