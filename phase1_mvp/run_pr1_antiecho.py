"""PR-1: anti-echo factorial on BoxingGym.

Cells: {relevant, irrelevant, no} priors × {Dugong, Peregrines}
Seeds: 1..N_SEEDS per cell.

Endpoint 1 (primary): novice-side MAE on the held-out evaluation
  set — measures whether priors actually help inference, not just
  lexical echoing.
Endpoint 2 (secondary, for continuity with Table 1): regex mention
  rate of the target tier terms in the scientist's explanation.

If MEIS improves MAE relative to BOTH no-prior baseline AND
irrelevant-prior control, we have evidence the gain is not pure
prompt-echo. If relevant ≈ irrelevant ≫ baseline on regex but
relevant ≈ baseline on MAE, the regex signal is echo-driven.

Usage:
  python -m phase1_mvp.run_pr1_antiecho [--n-seeds N] [--envs E1,E2]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


# Irrelevant-prior probes: use each env's name's own query for the OTHER env.
IRRELEVANT_QUERY = {
    "dugongs":    "predict count time poisson polynomial trajectory rise fall",
    "peregrines": "predict length given age",
}

ENV_TIERS = {
    "dugongs":    ("saturating_shape", "exponential_or_decay"),
    "peregrines": ("rise_and_fall", "polynomial_form", "count_or_poisson"),
}


def run_cell(env: str, *, condition: str, seeds: list[int], model: str):
    """condition is one of: 'no', 'irrelevant', 'relevant' (= MEIS-full)."""
    for seed in seeds:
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
        elif condition == "no":
            pass
        else:
            raise ValueError(condition)

        t0 = time.time()
        print(f"  [{env}/{condition}/seed={seed}] starting...", flush=True)
        result = subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=600)
        elapsed = time.time() - t0
        if result.returncode != 0:
            print(f"  [{env}/{condition}/seed={seed}] FAILED in {elapsed:.0f}s")
            print("  stderr (last 10 lines):")
            print("\n".join(result.stderr.strip().splitlines()[-10:]))
        else:
            print(f"  [{env}/{condition}/seed={seed}] done in {elapsed:.0f}s")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=8,
                   help="seeds per cell (default 8, so 48 runs total for 2 envs)")
    p.add_argument("--seed-start", type=int, default=101,
                   help="first seed (default 101 to avoid colliding with existing Step-3.5 runs)")
    p.add_argument("--envs", type=str, default="dugongs,peregrines")
    p.add_argument("--model", type=str, default="gpt-5.4-mini",
                   help="Cheaper/faster than gpt-5.4; fine for anti-echo factorial.")
    p.add_argument("--conditions", type=str, default="no,irrelevant,relevant")
    args = p.parse_args()

    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    envs = args.envs.split(",")
    conditions = args.conditions.split(",")

    print(f"PR-1 anti-echo factorial")
    print(f"  envs      : {envs}")
    print(f"  conditions: {conditions}")
    print(f"  seeds     : {seeds}  ({args.n_seeds} per cell)")
    print(f"  model     : {args.model}")
    print(f"  total runs: {len(envs) * len(conditions) * args.n_seeds}\n")

    t_total = time.time()
    for env in envs:
        for cond in conditions:
            print(f"\n--- env={env}  condition={cond} ---")
            run_cell(env, condition=cond, seeds=seeds, model=args.model)
    print(f"\nTotal elapsed: {(time.time()-t_total)/60:.1f} min")


if __name__ == "__main__":
    main()
