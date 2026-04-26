"""Resume the missing PR-1 powered cells after rate-limit interruption."""

from __future__ import annotations

import subprocess
import sys
import time

CELLS = [
    # (env, condition, seeds-needed)
    ("peregrines", "relevant", [201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 222, 223, 229, 230]),
    ("peregrines", "irrelevant", list(range(205, 231))),
]

IRRELEVANT_QUERY = {
    "dugongs":    "predict count time poisson polynomial trajectory rise fall",
    "peregrines": "predict length given age",
}


def run_one(env: str, condition: str, seed: int, model: str = "gpt-5.4-mini"):
    cmd = [
        sys.executable, "-m", "phase1_mvp.run_mvp_unified",
        "--env", env,
        "--seed", str(seed),
        "--model", model,
        "--no-echo-anchor",
    ]
    if condition == "relevant":
        cmd += ["--scientist-priors", "--novice-priors"]
    elif condition == "irrelevant":
        cmd += ["--scientist-priors", "--novice-priors",
                "--prior-query-override", IRRELEVANT_QUERY[env],
                "--config-tag-suffix", "irrelevant"]
    elif condition != "no":
        raise ValueError(condition)

    t0 = time.time()
    print(f"  [{env}/{condition}/seed={seed}] starting...", flush=True)
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f"  [{env}/{condition}/seed={seed}] FAILED in {elapsed:.0f}s")
    else:
        print(f"  [{env}/{condition}/seed={seed}] done in {elapsed:.0f}s")


def main():
    total = sum(len(s) for _, _, s in CELLS)
    print(f"Resuming {total} missing PR-1 cells\n")
    t_total = time.time()
    for env, cond, seeds in CELLS:
        print(f"\n--- env={env}  condition={cond}  seeds={len(seeds)} ---")
        for seed in seeds:
            run_one(env, cond, seed)
            time.sleep(2)  # avoid 100-req/min rate limit spikes
    print(f"\nTotal elapsed: {(time.time()-t_total)/60:.1f} min")


if __name__ == "__main__":
    main()
