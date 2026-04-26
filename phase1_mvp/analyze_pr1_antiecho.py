"""PR-1 analyzer: compares novice MAE and regex-tier mention rate
across {no, irrelevant, relevant} priors on Dugong + Peregrines.

Reads cached run JSONs from
  phase1_mvp/runs/{env}/{baseline_noecho, meis_full_noecho_irrelevant, meis_full_noecho}/seed_*.json

Three primary tests per env (held-out novice MAE):
  H1: relevant < no            (any positive MEIS effect on MAE)
  H2: relevant < irrelevant    (above and beyond format echoing)
  H3: irrelevant ≠ no          (does irrelevant prior hurt or help?)

Three secondary tests per env per regex tier:
  Same MW-U structure but on the count distribution.

Multiple-comparisons: Holm correction over the (3 envs × 3 tests = 9
or 3 envs × 5 tiers = 15) families.

Usage:
  python -m phase1_mvp.analyze_pr1_antiecho [--seeds 101..108]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

from phase1_mvp.analysis.eval_scientist import FORM_PATTERNS

RUNS_ROOT = Path(__file__).parent / "runs"


SANITY_RANGES = {
    "dugongs":    (0.0, 3.0),
    "peregrines": (0.0, 5000.0),
}


def collect_runs(env: str, condition_dir: str, *, min_seed: int = 0) -> list[dict]:
    d = RUNS_ROOT / env / condition_dir
    if not d.exists():
        return []
    out = []
    for p in sorted(d.glob("seed_*.json")):
        try:
            data = json.loads(p.read_text())
        except Exception:
            continue
        seed = data.get("config", {}).get("seed", 0)
        if seed < min_seed:
            continue
        out.append(data)
    return out


def novice_mae_per_seed(runs: list[dict], env: str) -> list[float]:
    """Mean abs error per seed.
    Pulls from data.results[0][2]=gt, [3]=pred_strs. Winsorises
    predictions to SANITY_RANGES[env] to keep one bad LLM
    glitch from dominating."""
    lo, hi = SANITY_RANGES.get(env, (-float("inf"), float("inf")))
    out = []
    for r in runs:
        if "error" in r:
            continue
        try:
            res = r["data"]["results"][0]
            gts = list(map(float, res[2]))
            preds_raw = res[3]
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        errs = []
        for p, g in zip(preds_raw, gts):
            try:
                pv = float(p)
            except (TypeError, ValueError):
                continue
            pv = min(max(pv, lo), hi)  # winsorise
            errs.append(abs(pv - g))
        if errs:
            out.append(float(np.mean(errs)))
    return out


def explanation_text(run: dict) -> str:
    es = run.get("data", {}).get("explanations", [])
    if not es:
        return ""
    return es[0] if isinstance(es[0], str) else es[0].get("text", str(es[0]))


def regex_counts(runs: list[dict], env: str) -> dict[str, list[int]]:
    tiers = FORM_PATTERNS.get(env, {})
    compiled = {t: [re.compile(p, re.I) for p in pats] for t, pats in tiers.items()}
    out = {t: [] for t in tiers}
    for r in runs:
        text = explanation_text(r)
        for t, rxs in compiled.items():
            n = sum(len(rx.findall(text)) for rx in rxs)
            out[t].append(n)
    return out


def mwu_oneside(a: list[float], b: list[float], *, less: bool) -> float:
    """1-sided MW-U: testing H1 = a < b (less=True) or a > b (less=False)."""
    if not a or not b:
        return float("nan")
    alt = "less" if less else "greater"
    try:
        _, p = mannwhitneyu(a, b, alternative=alt)
    except ValueError:
        return float("nan")
    return float(p)


def _fmt_mae(vals: list[float]) -> str:
    if not vals:
        return "n/a"
    return f"{np.mean(vals):.3f}±{np.std(vals):.3f} (n={len(vals)})"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--envs", default="dugongs,peregrines")
    args = p.parse_args()

    envs = args.envs.split(",")
    print(f"PR-1 anti-echo factorial analysis ({envs})\n")

    primary_ps = []
    primary_labels = []
    tier_ps = []
    tier_labels = []

    for env in envs:
        # PR-1 batch only: seeds 101+
        no  = collect_runs(env, "baseline_noecho", min_seed=101)
        irr = collect_runs(env, "meis_full_noecho_irrelevant", min_seed=101)
        rel = collect_runs(env, "meis_full_noecho", min_seed=101)

        mae_no  = novice_mae_per_seed(no, env)
        mae_irr = novice_mae_per_seed(irr, env)
        mae_rel = novice_mae_per_seed(rel, env)

        print(f"=== {env} ===")
        print(f"  no-prior        MAE  {_fmt_mae(mae_no)}")
        print(f"  irrelevant-prior MAE  {_fmt_mae(mae_irr)}")
        print(f"  relevant-prior   MAE  {_fmt_mae(mae_rel)}")

        p_rel_lt_no  = mwu_oneside(mae_rel, mae_no, less=True)
        p_rel_lt_irr = mwu_oneside(mae_rel, mae_irr, less=True)
        p_irr_vs_no  = mwu_oneside(mae_irr, mae_no, less=True)  # irrelevant helps?

        print(f"  H1: relevant < no-prior        : p = {p_rel_lt_no:.4f}")
        print(f"  H2: relevant < irrelevant      : p = {p_rel_lt_irr:.4f}")
        print(f"  H3: irrelevant < no-prior      : p = {p_irr_vs_no:.4f}")
        primary_ps += [p_rel_lt_no, p_rel_lt_irr, p_irr_vs_no]
        primary_labels += [f"{env}/H1", f"{env}/H2", f"{env}/H3"]

        # Regex tiers
        c_no, c_irr, c_rel = regex_counts(no, env), regex_counts(irr, env), regex_counts(rel, env)
        for tier in c_no:
            p_rel = mwu_oneside(c_rel[tier], c_no[tier], less=False)  # greater
            p_rel_irr = mwu_oneside(c_rel[tier], c_irr[tier], less=False)
            p_irr_no = mwu_oneside(c_irr[tier], c_no[tier], less=False)
            n_rel = sum(1 for x in c_rel[tier] if x > 0)
            n_irr = sum(1 for x in c_irr[tier] if x > 0)
            n_no  = sum(1 for x in c_no[tier] if x > 0)
            print(f"  tier {tier:<22} no={n_no}/{len(c_no[tier]) or 0}  "
                  f"irrel={n_irr}/{len(c_irr[tier]) or 0}  "
                  f"rel={n_rel}/{len(c_rel[tier]) or 0}  "
                  f"p(rel>no)={p_rel:.3f}  p(rel>irrel)={p_rel_irr:.3f}  "
                  f"p(irrel>no)={p_irr_no:.3f}")
            tier_ps += [p_rel, p_rel_irr, p_irr_no]
            tier_labels += [f"{env}/{tier}/rel-vs-no",
                              f"{env}/{tier}/rel-vs-irrel",
                              f"{env}/{tier}/irrel-vs-no"]
        print()

    # Multiple-comparisons
    valid = [(p, lab) for p, lab in zip(primary_ps, primary_labels) if p == p]
    if valid:
        ps_vals, ps_labs = zip(*valid)
        rej, padj, _, _ = multipletests(ps_vals, alpha=0.05, method="holm")
        print("Primary endpoints (novice MAE), Holm-corrected:")
        for lab, p_raw, p_adj in zip(ps_labs, ps_vals, padj):
            star = " ***" if p_adj < 0.05 else ""
            print(f"  {lab:<22} raw p={p_raw:.4f}   adj p={p_adj:.4f}{star}")

    valid_t = [(p, lab) for p, lab in zip(tier_ps, tier_labels) if p == p]
    if valid_t:
        ps_vals, ps_labs = zip(*valid_t)
        rej, padj, _, _ = multipletests(ps_vals, alpha=0.05, method="holm")
        print("\nSecondary regex-tier endpoints, Holm-corrected (across all tier comparisons):")
        for lab, p_raw, p_adj in zip(ps_labs, ps_vals, padj):
            star = " ***" if p_adj < 0.05 else ""
            print(f"  {lab:<40} raw p={p_raw:.4f}   adj p={p_adj:.4f}{star}")


if __name__ == "__main__":
    main()
