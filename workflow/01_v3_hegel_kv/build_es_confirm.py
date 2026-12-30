#!/usr/bin/env python3
"""Generate and submit the 18-job Wave-5 Early-Stop confirmation matrix."""
import json
from pathlib import Path
import subprocess

ROOT = Path("/home/erzhu419/mine_code/MEIS")
HEAD = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()

specs = [
    ("b0_flat", "b0_flat", 0.0, {}),
    ("b1_symtree", "b1_symtree", 0.0, {}),
    ("m2_vanilla", "m2_vanilla", 0.30, {}),
    ("m2_hegel", "m2_hegel", 0.30, {}),
    ("m2_hegel_nostop", "m2_hegel", 0.0, {"allow_stop": False}),
    ("m4_vanilla", "m4_vanilla", 0.30, {}),
]
jobs = []
for seed in (401, 402, 403):
    for tag, arm, sc, flags in specs:
        out_dir = f"{ROOT}/hegelkv/runs/wave5/ES_confirm/{tag}_s{seed}"
        ab = f" --ablation-flags '{json.dumps(flags)}'" if flags else ""
        cmd = (
            f"env PYTHONPATH={ROOT} HEGELKV_COMMIT_SHA={HEAD} {ROOT}/remapkv/scripts/cluster_env.sh "
            f"-u -m hegelkv.train_eval --arm {arm} --regime r1 --variant early_stop "
            f"--stop-cost {sc} --uniform-page-pool --public-address-sketch "
            f"--width 96 --state-dim 96 --lr 1.5e-3 --phases 300:512,900:4096 "
            f"--batch-pairs 4 --eval-lens 4096 16384 --eval-pairs 256 --eval-split test "
            f"--diag-prefix-pairs 32 --interchange-pairs 0 --page 16 --amp fp16 --device cuda "
            f"--seed {seed}{ab} --ckpt-dir {out_dir}/ckpt --output-json {out_dir}/result.json --save-every 400"
        )
        jobs.append({
            "description": f"MEIS-v3 w5 ES confirm {tag} s{seed}",
            "project": "MEIS-v3",
            "signature": f"MEIS-v3/wave5/ES_confirm_{tag}_s{seed}",
            "cwd": str(ROOT),
            "cmd": cmd,
            "ckpt_dir": f"{out_dir}/ckpt",
            "resume_flag": "--resume-from",
            "result_dir": out_dir,
            "local_result_dir": out_dir,
            "vram": 2200,
            "est_vram_mb": 2200,
            "ram_mb": 4096,
            "cpu": 1,
            "cpu_cores": 1,
            "allow_no_resume": True,
            "skip_launch_staging": True,
            "priority": "high",
            "allowed_nodes": ["node007", "jtl311linux", "jtl110gpu", "jtl110gpu2"],
        })

out_path = ROOT / "workflow/01_v3_hegel_kv/wave5_es_confirm.jsonl"
with out_path.open("w", encoding="utf-8") as f:
    for j in jobs:
        f.write(json.dumps(j) + "\n")
print(f"Wrote {len(jobs)} jobs to {out_path} (HEAD={HEAD[:7]})")
