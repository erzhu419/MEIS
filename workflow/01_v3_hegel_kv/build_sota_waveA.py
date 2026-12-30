#!/usr/bin/env python3
"""Generate Wave A JSONL: R6-v4 checkpoints + external SOTA evals (R6, LongMemEval-KU, NoLiMa)."""
import json
from pathlib import Path
import subprocess

ROOT = Path("/home/erzhu419/mine_code/MEIS")
HEAD = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
PY = "/home/erzhu419/.venvs/scheduleurm-torch-bench/bin/python"
MODEL = "/home/erzhu419/models/Qwen2.5-1.5B-Instruct"
DATA = "/home/erzhu419/datasets/sota_bench"
RUNS = ROOT / "hegelkv/runs/sota_bench"


def job(desc, sig, out_dir, cmd, vram=4500, ram_mb=10240, nodes=None, priority="normal"):
    return {
        "description": desc,
        "project": "MEIS-v3",
        "signature": sig,
        "cwd": str(ROOT),
        "cmd": cmd,
        "result_dir": str(out_dir),
        "local_result_dir": str(out_dir),
        "vram": vram,
        "est_vram_mb": vram,
        "ram_mb": ram_mb,
        "cpu": 2,
        "cpu_cores": 2,
        "allow_no_resume": True,
        "skip_launch_staging": True,
        "priority": priority,
        "allowed_nodes": nodes or ["jtl110gpu", "jtl110gpu2", "jtl311linux"],
    }


def eval_cmd(out_dir, tag, extra_args):
    return (
        f"env PYTHONPATH={ROOT} HEGELKV_COMMIT_SHA={HEAD} {PY} -u -m hegelkv.sota_bench.run_sota_eval "
        f"--model-path {MODEL} --device cuda --amp bf16 {extra_args} "
        f"--output-json {out_dir}/{tag}.json --preds-jsonl {out_dir}/{tag}_preds.jsonl"
    )


def chain(out_dir, cmds):
    return f"mkdir -p {out_dir} && " + " && ".join(cmds)


def main():
    jobs = []

    # Batch 1: 12 R6-v4 (route_warmup=150) checkpoints on 3080 Ti nodes (high priority)
    for arm in ("b0_flat", "b1_symtree", "m4_vanilla", "m4_hegel"):
        for seed in (1, 2, 3):
            out_dir = RUNS / "ckpts" / f"{arm}_s{seed}"
            cmd = (
                f"mkdir -p {out_dir} && "
                f"env PYTHONPATH={ROOT} HEGELKV_COMMIT_SHA={HEAD} {PY} -u -m hegelkv.r6_qwen_adapter "
                f"--arm {arm} --model-path {MODEL} "
                f"--frozen-frontend kvbind_hier --state-dim 64 --width 64 --page 64 --local-window 512 "
                f"--batch-pairs 1 --curriculum 200:2048,600:4096 --lr 1e-3 --warmup-steps 50 "
                f"--route-warmup-steps 150 --grad-clip 1.0 --weight-decay 1e-4 "
                f"--lambda-final-ce 1.0 --lambda-pair 0.5 --lambda-qdiv 0.2 --lambda-sparse 0.05 "
                f"--eval-split test --eval-lens 4096 16384 --eval-pairs 64 --amp bf16 --device cuda "
                f"--seed {seed} --save-ckpt {out_dir}/ckpt.pt --output-json {out_dir}/result.json"
            )
            jobs.append(job(
                f"MEIS-v3 sota_wA ckpt {arm} s{seed}",
                f"MEIS-v3/sota_waveA/ckpt_{arm}_s{seed}",
                out_dir, cmd, vram=6500, ram_mb=12288,
                nodes=["jtl110gpu", "jtl110gpu2"], priority="high",
            ))

    # Batch 2a: Suite A R6-Evicted & R6-Retained external SOTA baselines (24 grouped jobs)
    for bench in ("r6_evicted", "r6_retained"):
        for L in (4096, 16384):
            base = f"--benchmark {bench} --seq-len {L} --n-items 64 --split test --r6-prompt-mode raw --max-new-tokens 12"
            out_core = RUNS / bench / f"L{L}" / "core"
            cmds = [
                eval_cmd(out_core, "full_kv", f"{base} --method full_kv"),
                eval_cmd(out_core, "oracle_k1", f"{base} --method oracle_page --top-k 1"),
                eval_cmd(out_core, "streaming_k0", f"{base} --method streaming_llm --top-k 0"),
            ]
            jobs.append(job(
                f"MEIS-v3 sota_wA {bench} L{L} core",
                f"MEIS-v3/sota_waveA/{bench}_L{L}_core",
                out_core, chain(out_core, cmds), priority="high" if L == 4096 else "normal",
            ))
            for method in ("quest_flat", "quest_decode", "quest_hiertree", "snapkv", "mean_key"):
                out_m = RUNS / bench / f"L{L}" / method
                cmds = [eval_cmd(out_m, f"{method}_k{k}", f"{base} --method {method} --top-k {k}")
                        for k in (1, 4, 8)]
                jobs.append(job(
                    f"MEIS-v3 sota_wA {bench} L{L} {method}",
                    f"MEIS-v3/sota_waveA/{bench}_L{L}_{method}",
                    out_m, chain(out_m, cmds), priority="normal",
                ))

    # Batch 3: Suite B LongMemEval-KU (8K & 16K, all fitting items, ChatML) (12 grouped jobs)
    for L in (8192, 16384):
        base = (f"--benchmark longmemeval_ku --data-path {DATA}/longmemeval_s_cleaned.json "
                f"--seq-len {L} --n-items 0 --external-prompt-mode chat --max-new-tokens 32")
        out_core = RUNS / "longmemeval_ku" / f"L{L}" / "core"
        cmds = [
            eval_cmd(out_core, "full_kv", f"{base} --method full_kv"),
            eval_cmd(out_core, "streaming_k0", f"{base} --method streaming_llm --top-k 0"),
        ]
        jobs.append(job(
            f"MEIS-v3 sota_wA lme_ku L{L} core",
            f"MEIS-v3/sota_waveA/lme_ku_L{L}_core",
            out_core, chain(out_core, cmds), priority="high",
        ))
        for method in ("quest_flat", "quest_decode", "quest_hiertree", "snapkv", "mean_key"):
            out_m = RUNS / "longmemeval_ku" / f"L{L}" / method
            cmds = [eval_cmd(out_m, f"{method}_k{k}", f"{base} --method {method} --top-k {k}")
                    for k in (4, 8, 16)]
            jobs.append(job(
                f"MEIS-v3 sota_wA lme_ku L{L} {method}",
                f"MEIS-v3/sota_waveA/lme_ku_L{L}_{method}",
                out_m, chain(out_m, cmds), priority="normal",
            ))

    # Batch 4: Suite C NoLiMa (4K & 16K, n=100, ChatML) (12 grouped jobs)
    for L in (4096, 16384):
        base = (f"--benchmark nolima --data-path {DATA}/nolima "
                f"--seq-len {L} --n-items 100 --external-prompt-mode chat --max-new-tokens 24")
        out_core = RUNS / "nolima" / f"L{L}" / "core"
        cmds = [
            eval_cmd(out_core, "full_kv", f"{base} --method full_kv"),
            eval_cmd(out_core, "oracle_k1", f"{base} --method oracle_page --top-k 1"),
            eval_cmd(out_core, "streaming_k0", f"{base} --method streaming_llm --top-k 0"),
        ]
        jobs.append(job(
            f"MEIS-v3 sota_wA nolima L{L} core",
            f"MEIS-v3/sota_waveA/nolima_L{L}_core",
            out_core, chain(out_core, cmds), priority="high" if L == 4096 else "normal",
        ))
        for method in ("quest_flat", "quest_decode", "quest_hiertree", "snapkv", "mean_key"):
            out_m = RUNS / "nolima" / f"L{L}" / method
            cmds = [eval_cmd(out_m, f"{method}_k{k}", f"{base} --method {method} --top-k {k}")
                    for k in (4, 8, 16)]
            jobs.append(job(
                f"MEIS-v3 sota_wA nolima L{L} {method}",
                f"MEIS-v3/sota_waveA/nolima_L{L}_{method}",
                out_m, chain(out_m, cmds), priority="normal",
            ))

    out_path = ROOT / "workflow/01_v3_hegel_kv/sota_waveA_jobs.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(f"Wrote {len(jobs)} jobs to {out_path} (HEAD={HEAD[:7]})")


if __name__ == "__main__":
    main()
