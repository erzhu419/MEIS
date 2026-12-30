#!/usr/bin/env python3
"""Generate the 22-job controlled m4_quotient_portal verification matrix."""
from __future__ import annotations

import json
from pathlib import Path

SHA = "730e5c2688eb26ea25334964cd09107e1ea16fec"
CWD = "/home/erzhu419/mine_code/MEIS_quotient"
PY = "/home/erzhu419/.venvs/scheduleurm-torch-bench/bin/python"
NODES = ["jtl110gpu", "jtl110gpu2"]
RUN_ROOT = f"{CWD}/hegelkv/runs/quotient_pilot"
OUT = Path("/home/erzhu419/mine_code/MEIS/.meis_v3_quotient_wt/workflow/02_quotient_wormhole/portal_verify_22.jsonl")


def make_job(
    sig_suffix: str, desc: str, cmd: str, run_dir: str,
    vram_mb: int, ram_mb: int, cpu: int, priority: str = "high",
) -> dict:
    return {
        "description": desc,
        "project": "MEIS-v3",
        "signature": f"MEIS-v3/quotient_verify/{sig_suffix}",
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


jobs = []

# 1. R3 compact OOD (10 jobs)
r3_specs = [
    ("m4_quotient_portal", "{}", (302, 303, 304, 305)),
    ("m4_quotient_portal_OFF", '{"quotient_off":true}', (301, 302, 303)),
    ("m4_quotient_portal_sham", '{"sham_quotient":true}', (301, 302, 303)),
]
for tag, flags, seeds in r3_specs:
    for seed in seeds:
        rdir = f"{RUN_ROOT}/R3/{tag}_s{seed}"
        cmd = (
            f"{PY} -u -m hegelkv.train_eval --arm m4_quotient_portal --regime r3 --seed {seed} "
            f"--variant compact --phases 300:512:direct,500:1024:one_hop,800:4096:crossed "
            f"--top-pages 4 --eval-lens 4096 16384 --eval-split ood --eval-pairs 128 "
            f"--diag-prefix-pairs 32 --interchange-pairs 32 --batch-pairs 4 "
            f"--lr 0.002 --grad-clip 1 --lambda-route 1 --lambda-event 0.2 "
            f"--width 64 --state-dim 32 --page 16 --amp fp16 --device cuda "
            f"--ablation-flags '{flags}' "
            f"--ckpt-dir {rdir}/ckpt --output-json {rdir}/result.json --save-every 400"
        )
        jobs.append(make_job(f"R3_{tag}_s{seed}", f"MEIS-v3 quotient_verify R3 {tag} s{seed}", cmd, rdir, 2200, 4096, 1))

# 2. R4 native (7 jobs)
r4_specs = [
    ("m4_quotient_portal", "{}", (301, 302, 303)),
    ("m4_quotient_portal_OFF", '{"quotient_off":true}', (301, 302)),
    ("m4_quotient_portal_sham", '{"sham_quotient":true}', (301, 302)),
]
for tag, flags, seeds in r4_specs:
    for seed in seeds:
        rdir = f"{RUN_ROOT}/R4/{tag}_s{seed}"
        cmd = (
            f"{PY} -u -m hegelkv.train_eval --arm m4_quotient_portal --regime r4 --seed {seed} "
            f"--variant native --phases 300:512,700:4096 "
            f"--top-pages 1 --eval-lens 4096 16384 --eval-split test --eval-pairs 128 "
            f"--diag-prefix-pairs 32 --interchange-pairs 0 --batch-pairs 4 "
            f"--lr 0.002 --grad-clip 1 --lambda-route 1 --lambda-event 0.2 "
            f"--width 64 --state-dim 32 --page 16 --amp fp16 --device cuda "
            f"--ablation-flags '{flags}' "
            f"--ckpt-dir {rdir}/ckpt --output-json {rdir}/result.json --save-every 400"
        )
        jobs.append(make_job(f"R4_{tag}_s{seed}", f"MEIS-v3 quotient_verify R4 {tag} s{seed}", cmd, rdir, 1800, 4096, 1))

# 3. R6-v4 opt1 real frozen Qwen2.5-1.5B-Instruct (5 jobs)
r6_specs = [
    ("m4_quotient_portal", "{}", (1, 2, 3)),
    ("m4_quotient_portal_sham", '{"sham_quotient":true}', (1, 2)),
]
for tag, flags, seeds in r6_specs:
    for seed in seeds:
        rdir = f"{RUN_ROOT}/R6v4_opt1/{tag}_s{seed}"
        cmd = (
            f"{PY} -u -m hegelkv.r6_qwen_adapter --arm m4_quotient_portal "
            f"--model-path /home/erzhu419/models/Qwen2.5-1.5B-Instruct "
            f"--frozen-frontend kvbind_hier --state-dim 64 --width 64 --page 64 "
            f"--local-window 512 --batch-pairs 1 --curriculum 200:2048,600:4096 "
            f"--lr 1e-3 --warmup-steps 50 --route-warmup-steps 150 --grad-clip 1.0 "
            f"--weight-decay 1e-4 --lambda-final-ce 1.0 --lambda-pair 0.5 "
            f"--lambda-qdiv 0.2 --lambda-sparse 0.05 "
            f"--eval-lens 4096 16384 --eval-pairs 64 --amp bf16 --device cuda "
            f"--seed {seed} --ablation-flags '{flags}' --output-json {rdir}/result.json"
        )
        jobs.append(make_job(f"R6v4_opt1_{tag}_s{seed}", f"MEIS-v3 quotient_verify R6v4 opt1 {tag} s{seed}", cmd, rdir, 5200, 12288, 2))

assert len(jobs) == 22, f"Expected 22 jobs, got {len(jobs)}"
with OUT.open("w", encoding="utf-8") as f:
    for job in jobs:
        f.write(json.dumps(job) + "\n")
print(f"Wrote {len(jobs)} jobs -> {OUT}")
