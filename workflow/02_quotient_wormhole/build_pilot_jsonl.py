#!/usr/bin/env python3
"""Generate the 1-item canary and 17-job pilot JSONL for exp/quotient-wormhole."""
from __future__ import annotations

import json
import sys
from pathlib import Path

SHA = sys.argv[1]
OUT_DIR = Path(sys.argv[2])
OUT_DIR.mkdir(parents=True, exist_ok=True)

CWD = "/home/erzhu419/mine_code/MEIS_quotient"
PY = "/home/erzhu419/.venvs/scheduleurm-torch-bench/bin/python"
NODES = ["jtl110gpu", "jtl110gpu2"]
RUN_ROOT = f"{CWD}/hegelkv/runs/quotient_pilot"


def make_job(
    sig_suffix: str, desc: str, cmd: str, run_dir: str,
    vram_mb: int, ram_mb: int, cpu: int, priority: str = "high",
) -> dict:
    return {
        "description": desc,
        "project": "MEIS-v3",
        "signature": f"MEIS-v3/quotient_pilot/{sig_suffix}",
        "cwd": CWD,
        "cmd": f"env PYTHONPATH={CWD} HEGELKV_COMMIT_SHA={SHA} {cmd}",
        "result_dir": run_dir,
        "local_result_dir": run_dir,
        "vram": vram_mb,
        "est_vram_mb": vram_mb,
        "ram_mb": ram_mb,
        "cpu": cpu,
        "cpu_cores": cpu,
        "allow_no_resume": True,
        "skip_launch_staging": True,
        "priority": priority,
        "allowed_nodes": NODES,
    }


VARIANTS = [
    ("m4_quotient_glued", "m4_quotient_glued", "{}"),
    ("m4_quotient_portal", "m4_quotient_portal", "{}"),
    ("m4_quotient_glued_sham", "m4_quotient_glued", '{"sham_quotient":true}'),
]

canary_jobs = []
pilot_jobs = []

# R3 compact OOD (seeds 301, 302) - exact Wave-4 flags
for tag, arm, flags in VARIANTS:
    for seed in (301, 302):
        rdir = f"{RUN_ROOT}/R3/{tag}_s{seed}"
        cmd = (
            f"{PY} -u -m hegelkv.train_eval --arm {arm} --regime r3 --seed {seed} "
            f"--variant compact --phases 300:512:direct,500:1024:one_hop,800:4096:crossed "
            f"--top-pages 4 --eval-lens 4096 16384 --eval-split ood --eval-pairs 128 "
            f"--diag-prefix-pairs 32 --interchange-pairs 32 --batch-pairs 4 "
            f"--lr 0.002 --grad-clip 1 --lambda-route 1 --lambda-event 0.2 "
            f"--width 64 --state-dim 32 --page 16 --amp fp16 --device cuda "
            f"--ablation-flags '{flags}' "
            f"--ckpt-dir {rdir}/ckpt --output-json {rdir}/result.json --save-every 400"
        )
        job = make_job(f"R3_{tag}_s{seed}", f"MEIS-v3 quotient R3 {tag} s{seed}", cmd, rdir, 2200, 4096, 1)
        if tag == "m4_quotient_glued" and seed == 301:
            canary_jobs.append(job)
        else:
            pilot_jobs.append(job)

# R4 native (seeds 301, 302) - exact Wave-4 flags
for tag, arm, flags in VARIANTS:
    for seed in (301, 302):
        rdir = f"{RUN_ROOT}/R4/{tag}_s{seed}"
        cmd = (
            f"{PY} -u -m hegelkv.train_eval --arm {arm} --regime r4 --seed {seed} "
            f"--variant native --phases 300:512,700:4096 "
            f"--top-pages 1 --eval-lens 4096 16384 --eval-split test --eval-pairs 128 "
            f"--diag-prefix-pairs 32 --interchange-pairs 0 --batch-pairs 4 "
            f"--lr 0.002 --grad-clip 1 --lambda-route 1 --lambda-event 0.2 "
            f"--width 64 --state-dim 32 --page 16 --amp fp16 --device cuda "
            f"--ablation-flags '{flags}' "
            f"--ckpt-dir {rdir}/ckpt --output-json {rdir}/result.json --save-every 400"
        )
        pilot_jobs.append(
            make_job(f"R4_{tag}_s{seed}", f"MEIS-v3 quotient R4 {tag} s{seed}", cmd, rdir, 1800, 4096, 1)
        )

# R6-v4 opt1 real frozen Qwen2.5-1.5B-Instruct (seeds 1, 2) - exact Wave-5 opt1 flags
for tag, arm, flags in VARIANTS:
    for seed in (1, 2):
        rdir = f"{RUN_ROOT}/R6v4_opt1/{tag}_s{seed}"
        cmd = (
            f"{PY} -u -m hegelkv.r6_qwen_adapter --arm {arm} "
            f"--model-path /home/erzhu419/models/Qwen2.5-1.5B-Instruct "
            f"--frozen-frontend kvbind_hier --state-dim 64 --width 64 --page 64 "
            f"--local-window 512 --batch-pairs 1 --curriculum 200:2048,600:4096 "
            f"--lr 1e-3 --warmup-steps 50 --route-warmup-steps 150 --grad-clip 1.0 "
            f"--weight-decay 1e-4 --lambda-final-ce 1.0 --lambda-pair 0.5 "
            f"--lambda-qdiv 0.2 --lambda-sparse 0.05 "
            f"--eval-lens 4096 16384 --eval-pairs 64 --amp bf16 --device cuda "
            f"--seed {seed} --ablation-flags '{flags}' --output-json {rdir}/result.json"
        )
        pilot_jobs.append(
            make_job(f"R6v4_opt1_{tag}_s{seed}", f"MEIS-v3 quotient R6v4 opt1 {tag} s{seed}", cmd, rdir, 5200, 12288, 2)
        )

for name, jobs in (("canary_1.jsonl", canary_jobs), ("pilot_17.jsonl", pilot_jobs)):
    path = OUT_DIR / name
    with path.open("w", encoding="utf-8") as f:
        for job in jobs:
            f.write(json.dumps(job) + "\n")
    print(f"Wrote {len(jobs)} jobs -> {path}")
