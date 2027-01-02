"""Paired Week-1 Regime S statistics, graduation gates and Markdown scoreboard."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np

from .config import SLOTS_12, TrainConfig


CELLS = {
    "f1_std": ("f1_binding", "std"),
    "f1_reord": ("f1_binding", "reord"),
    "f1_isolated": ("f1_binding", "isolated_access"),
    "f2_M4": ("f2_interference", "M4"),
    "f3_learned": ("f3_atms", "learned_tier"),
}
F1 = ("f1_std", "f1_reord", "f1_isolated")
F2 = ("f2_M4", "f2_R_m")
F2_PANELS = {
    "f2_interference": "End-to-end",
    "f2_interference_controlled": "Retrieval-controlled",
}
F2_METRICS = tuple(f"M{i}" for i in range(1, 8))
PRIMARY = (
    ("c4_rtr", "direct_ptr", F1),
    ("c4_rtr", "c2_fixed", F1),
    ("c4_rtr", "c1_diff", F2),
    ("c4_rtr", "c1_sparse", F2),
    ("c4_rtr", "c3_loglinear", ("f1_std", "f2_M4", "f3_learned")),
    ("local4_swa12", "full_causal", ("ppl_ratio",)),
)


def holm_adjust(p_values: list[float]) -> list[float]:
    """Return monotone step-down adjusted probabilities in the input order."""
    adjusted = [0.0] * len(p_values)
    previous = 0.0
    for rank, idx in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        previous = min(1.0, max(previous, (len(p_values) - rank) * p_values[idx]))
        adjusted[idx] = previous
    return adjusted


def zero_error_upper(n: int) -> float:
    """One-sided exact 95% upper bound for zero errors in n independent families."""
    return -math.expm1(math.log(0.05) / n)


def _sign_test(wins: int, losses: int) -> float:
    n = wins + losses
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / (1 << n))


def _outcomes(cell):
    return dict(zip(cell["family_ids"], map(int, cell["per_family"]), strict=True))


def _pairs(metric, left, right, ordinary):
    """Keep all terms of a nonlinear contrast together in each family row."""
    if metric == "ppl_ratio":
        a, b = [
            {x["family_id"]: (x["nll_sum"], x["tokens"]) for x in r["lm_eval"]["fineweb_val_batches"]}
            for r in (left, right)
        ]
        return {i: a[i] + b[i] for i in a.keys() & b.keys()}
    if metric == "f2_R_m":
        gaps = []
        for r in (left, right, ordinary):
            m4, m5 = (_outcomes(r["f2_interference"][k]) for k in ("M4", "M5"))
            gaps.append({i: m5[i] - m4[i] for i in m4.keys() & m5.keys()})
        a, b, d = gaps
        return {i: (b[i] - a[i], d[i]) for i in a.keys() & b.keys() & d.keys()}
    suite, cell = CELLS[metric]
    a, b = (_outcomes(r[suite][cell]) for r in (left, right))
    return {i: (a[i] - b[i],) for i in a.keys() & b.keys()}


def _estimate(metric, means):
    if metric == "ppl_ratio":
        return np.exp(means[..., 0] / means[..., 1] - means[..., 2] / means[..., 3])
    if metric == "f2_R_m":
        numerator, ordinary = means[..., 0], means[..., 1]
        return np.divide(numerator, ordinary, where=ordinary > 0, out=np.full_like(numerator, np.nan))
    return means[..., 0]


def _paired_interval(metric, x, n_boot, rng):
    n = len(x)
    samples = np.empty(n_boot)
    for start in range(0, n_boot, 512):
        block = samples[start:start + 512]
        indices = rng.integers(n, size=(len(block), n))
        block[:] = _estimate(metric, x[indices].mean(axis=1))
    # Recovery is interpretable only with a positive resampled ordinary gap.
    valid = samples[np.isfinite(samples)]
    return (np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else None), len(valid)


def _contrast(matrix, left, right, metric, n_boot, rng):
    clusters = defaultdict(list)
    by_seed, rows = {}, {}
    for seed, arms in matrix.items():
        required = [left, right]
        if metric == "f2_R_m":
            required.append("c1_sparse")
        if not all(arm in arms for arm in required):
            continue
        # Older evaluations generated worlds with the training seed. Match the
        # world generator as well as the training seed before joining family IDs.
        worlds = {arms[arm].get("eval_benchmark_seed", seed) for arm in required}
        if len(worlds) != 1:
            continue
        world, = worlds
        pairs = _pairs(metric, arms[left], arms[right], arms.get("c1_sparse"))
        if not pairs:
            continue
        rows[str(seed)] = np.array([pairs[i] for i in sorted(pairs)])
        means = rows[str(seed)].mean(axis=0)
        if metric == "f2_R_m" and means[1] < 0.05:
            return {"status": "UNINFORMATIVE", "ordinary_gap": float(means[1]), "n_families": len(pairs)}
        by_seed[str(seed)] = float(_estimate(metric, means))
        for family, row in pairs.items():
            clusters[world, family].append(row)
    if not clusters:
        return {"status": "MISSING"}

    # Replicates of the same world form a single bootstrap and sign-test unit.
    x = np.array([np.mean(clusters[i], axis=0) for i in sorted(clusters)])
    ci, valid = _paired_interval(metric, x, n_boot, rng)
    ci_by_seed = {
        s: ci if len(rows) == 1 else _paired_interval(metric, data, n_boot, rng)[0]
        for s, data in rows.items()
    }
    signs = x[:, 0]
    if metric == "ppl_ratio":
        signs = x[:, 2] / x[:, 3] - x[:, 0] / x[:, 1]
    wins, losses = int((signs > 0).sum()), int((signs < 0).sum())
    return {
        "status": "OK", "by_seed": by_seed, "ci95_by_seed": ci_by_seed,
        "n_families": len(x), "n_families_by_seed": {s: len(data) for s, data in rows.items()},
        "estimate": float(_estimate(metric, x.mean(axis=0))),
        "ci95": ci, "valid_bootstraps": valid, "wins": wins, "losses": losses,
        "p_raw": _sign_test(wins, losses),
    }


def _contrasts(matrix, n_boot, seed):
    rng = np.random.default_rng(seed)
    results = {
        f"{left}_vs_{right}.{metric}": _contrast(matrix, left, right, metric, n_boot, rng)
        for left, right, metrics in PRIMARY for metric in metrics
    }
    # Preserve the registered multiplicity even for a partial matrix.
    adjusted = holm_adjust([r.get("p_raw", 1.0) for r in results.values()])
    for result, p in zip(results.values(), adjusted):
        if "p_raw" in result:
            result["p_holm"] = p
    return results


def _verdict(passed, evidence, **values):
    return {"status": "PASS" if passed else "FAIL", "evidence": evidence, **values}


def _binding(arms, gates, switches):
    c4 = arms["c4_rtr"]["f1_binding"]
    std, reord, isolated, ablated = (
        c4[k]["acc"] for k in ("std", "reord", "isolated_access", "no_binding_isolated")
    )
    drop = isolated - ablated
    passed = min(std, reord) >= 0.90 and drop > 0
    gates["G3"] = _verdict(
        passed, f"Standard {std:.2%}, reordered {reord:.2%}, isolated ablation drop {drop:.2%}",
        ablation_drop=drop,
    )
    if not {"direct_ptr", "c2_fixed"} <= arms.keys():
        return
    direct = arms["direct_ptr"]["f1_binding"]["isolated_access"]
    fixed = arms["c2_fixed"]["f1_binding"]["isolated_access"]
    gain = isolated - max(direct["acc"], fixed["acc"])
    k, n = sum(direct["per_family"]), len(direct["per_family"])
    p = 31 / 256
    tail = math.fsum(math.comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k, n + 1))
    result = _verdict(
        passed and round(gain, 12) >= 0.10 and drop > gain / 2,
        f"Isolated gain {gain:.2%}, direct {k}/{n} against {p:.2%} ceiling, upper-tail p = {tail:.3g}",
        isolated_gain=gain, ceiling_p=tail,
    )
    if tail < 0.05:
        result.update(status="AUDIT", action="Audit simultaneous access for leakage")
    elif direct["acc"] >= isolated:
        result["action"] = "Remove the second pass"
    else:
        result["action"] = "Keep adaptive addressing" if result["status"] == "PASS" else "Reconsider adaptive addressing"
    switches["F1"] = result


def _interference(arms, gates, switches):
    gaps = {a: r["f2_interference"]["D_m"] for a, r in arms.items()}
    ordinary = gaps.get("c1_sparse")
    if ordinary is None:
        return {}
    if round(ordinary, 12) < 0.05:
        gates["G4"] = switches["F2"] = {
            "status": "UNINFORMATIVE", "evidence": f"Ordinary gap {ordinary:.2%} below 5%",
            "ordinary_gap": ordinary,
        }
        return {arm: None for arm in gaps}
    recovery = {arm: 1 - gap / ordinary for arm, gap in gaps.items()}
    if not {"c4_rtr", "c1_diff"} <= arms.keys():
        return recovery
    c4, diff = (arms[k]["f2_interference"] for k in ("c4_rtr", "c1_diff"))
    gain = c4["M4"]["acc"] - diff["M4"]["acc"]
    clean = c4["M1"]["acc"] - diff["M1"]["acc"]
    inv, resp = c4["M6"]["acc"], c4["M7"]["acc"]
    r = recovery["c4_rtr"]
    passed = round(r, 12) >= 0.70 and round(gain, 12) >= 0.05
    gates["G4"] = _verdict(
        passed, f"Ordinary gap {ordinary:.2%}, C4 recovery {r:.2%}, M4 gain over differential {gain:.2%}",
        ordinary_gap=ordinary, R_m=r, m4_gain=gain,
    )
    clean_and_responsive = round(clean, 12) >= -0.01 and inv == resp == 1
    switches["F2"] = _verdict(
        passed and clean_and_responsive,
        f"M1 difference {clean:.2%}, M6 invariant {inv:.2%}, M7 joint {resp:.2%}",
        action="Remove differential attention" if gain >= 0 and clean_and_responsive else "Review exclusion",
    )
    return recovery


def _revision(arms, gates, switches):
    f3 = arms["c4_rtr"]["f3_atms"]
    errors, n = f3["typed_closure_errors"], f3["typed_closure_n"]
    stale, ns = f3["stale_exposure_count"], f3["stale_exposure_n"]
    collateral, nc = f3["collateral_invalidation_count"], f3["collateral_invalidation_n"]
    learned = f3["learned_tier"]["acc"]
    if not n or not ns:
        return
    passed = errors == stale == 0 and learned >= 0.95
    gates["G5"] = _verdict(
        passed, f"Closure errors {errors}/{n}, stale exposures {stale}/{ns}, learned joint {learned:.2%}",
        stale_error_upper_95=zero_error_upper(ns) if stale == 0 else None,
    )
    rates = [f3[key] for key in (
        "circular_trap_pass_rate", "surviving_proof_pass_rate", "restoration_pass_rate",
        "aliasing_detection_rate",
    )]
    if nc and None not in rates:
        success = passed and collateral == 0 and min(rates) == 1
        switches["F3"] = _verdict(
            success, f"Collateral {collateral}/{nc}, circular {rates[0]:.2%}, survival {rates[1]:.2%}, "
            f"restoration {rates[2]:.2%}, aliasing {rates[3]:.2%}",
            action="Keep revision" if success else "Repair revision or the validity interface",
        )


def _gates(matrix, contrasts, hours, missing):
    gates = {f"G{i}": {"status": "MISSING"} for i in range(8)}
    switches = {f"F{i}": {"status": "MISSING"} for i in range(1, 4)}
    runs = [r for arms in matrix.values() for r in arms.values()]
    for name, field in (("G0", "gate_g0_causality"), ("G1", "gate_g1_replay")):
        checks = [r.get(field, {}) for r in runs]
        flags = [c.get("pass") for c in checks if c.get("applicable", True)]
        if False in flags or (not missing and flags and None not in flags):
            gates[name] = _verdict(all(flags), f"{flags.count(True)}/{len(flags)} applicable slots passed")

    arms = matrix.get(501, {})
    if {"local4_swa12", "full_causal"} <= arms.keys():
        local, full = (arms[k]["lm_eval"] for k in ("local4_swa12", "full_causal"))
        ratio = local["fineweb_val_ppl"] / full["fineweb_val_ppl"]
        local_nll, full_nll = (lm.get("fineweb_val_boundary_nll", lm.get("boundary_nll"))
                               for lm in (local, full))
        if local_nll and full_nll:
            gates["G2"] = _verdict(
                ratio <= 1.03, f"Local / full FineWeb-Edu PPL {ratio:.4f} (limit 1.03)",
                ppl_ratio=ratio, local_boundary=local_nll, full_boundary=full_nll,
            )
    if "c4_rtr" in arms:
        _binding(arms, gates, switches)
        _revision(arms, gates, switches)
    recovery = _interference(arms, gates, switches)

    systems = [r["systems"] for r in runs]
    if not missing and all(s.get("peak_vram_mib") and s.get("final_32_tokens_per_sec") for s in systems):
        peak = max(s["peak_vram_mib"] for s in systems) / 1024
        forecast = hours["overhead"]
        for run in runs:
            meta = run.get("train_meta", {})
            planned = run.get(
                "planned_total_updates", meta.get("planned_total_updates", TrainConfig.updates)
            )
            tokens = planned * meta.get("global_tokens_per_update", TrainConfig.global_tokens_per_update)
            forecast += tokens / run["systems"]["final_32_tokens_per_sec"] / 3600
        gates["G6"] = _verdict(
            peak < 10.8 and max(forecast, hours["total"]) <= 24,
            f"Peak {peak:.2f} GiB, final-32 forecast {forecast:.2f} GPU-h (limits 10.8 GiB and 24 GPU-h)",
            forecast_gpu_h=forecast, peak_gib=peak,
        )

    replicated = [contrasts[f"c4_rtr_vs_{arm}.f1_isolated"].get("by_seed", {})
                  for arm in ("direct_ptr", "c2_fixed")]
    if all({"501", "502"} <= r.keys() for r in replicated):
        gains = {s: min(r[s] for r in replicated) for s in ("501", "502")}
        gates["G7"] = {
            "status": "PENDING" if min(gains.values()) > 0 else "FAIL",
            "isolated_gains": gains,
            "evidence": f"Strongest-control gains {gains['501']:.2%} and {gains['502']:.2%}. "
                        "Longer training and external comparisons remain pending.",
        }
    return gates, switches, recovery


def aggregate(results_dir: Path, overhead_gpu_h=4.0, n_boot=10_000, seed=501):
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    slots, matrix, missing = {}, defaultdict(dict), []
    training = 0.0
    diagnostics = []
    for spec in SLOTS_12:
        sid = spec.slot_id
        slot = slots[sid] = {"arm": spec.arm, "seed": spec.seed, "status": "MISSING"}
        path = Path(results_dir) / f"{sid}_result.json"
        if not path.exists():
            missing.append(sid)
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        meta = r.get("train_meta", {})
        if r.get("is_diagnostic_canary") or meta.get("is_diagnostic_canary") or meta.get("hot_canary"):
            diagnostics.append(sid)
            missing.append(sid)
            continue
        if (r["slot_id"], r["arm"], r["seed"]) != (sid, spec.arm, spec.seed):
            raise ValueError(f"{path} does not match its registered slot, arm and seed")
        matrix[spec.seed][spec.arm] = r
        if meta.get("tiny"):
            diagnostics.append(sid)
        system = r["systems"]
        training += system["train_wall_sec"] / 3600
        slot.update(
            status="OK", ppl=r["lm_eval"]["fineweb_val_ppl"], D_m=r["f2_interference"]["D_m"],
            peak_vram_mib=system["peak_vram_mib"], tokens_per_sec=system["final_32_tokens_per_sec"],
            **{key: r[suite][cell]["acc"] for key, (suite, cell) in CELLS.items()},
        )
        for name in F2_PANELS:
            if name in r:
                panel = r[name]
                slot[name] = {
                    **{k: panel[k]["acc"] for k in F2_METRICS if k in panel},
                    "D_m": panel["D_m"],
                    "distractor_sensitivity": panel.get("distractor_sensitivity"),
                    "diff_lambda": panel.get("diff_lambda"),
                }
    hours = {"overhead": overhead_gpu_h, "training": training, "total": overhead_gpu_h + training}
    contrasts = _contrasts(matrix, n_boot, seed)
    gates, switches, recovery = _gates(matrix, contrasts, hours, missing)
    return {
        "slots": slots, "n_slots": len(SLOTS_12) - len(missing), "missing_slots": missing,
        "diagnostic_slots": diagnostics, "regime_m": "HOLD",
        "contrasts": contrasts, "gates": gates, "kill_switches": switches,
        "gpu_hours": hours, "recovery": recovery, "zero_error_upper_95_512": zero_error_upper(512),
        "n_boot": n_boot, "seed": seed,
    }


def _markdown(summary):
    hours = summary["gpu_hours"]
    lines = [
        "# MEIS v5 · Regime S Week 1", "",
        f"**{summary['n_slots']}/12 slots · Regime M on hold**", "",
        f"Training {hours['training']:.3f} + overhead {hours['overhead']:.3f} "
        f"= **{hours['total']:.3f} GPU-h** for available slots.", "",
    ]
    if summary["diagnostic_slots"]:
        lines += ["Diagnostic slots include " + ", ".join(summary["diagnostic_slots"])
                  + ". Canary results are excluded from graduation gates.", ""]
    lines += [
        "| Slot | Arm | Seed | FineWeb PPL | F1 std | Reordered | Isolated | F3 learned |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sid, r in summary["slots"].items():
        prefix = f"| {sid} | {r['arm']} | {r['seed']} |"
        if r["status"] == "MISSING":
            lines.append(prefix + " MISSING | — | — | — | — |")
        else:
            keys = (*F1, "f3_learned")
            lines.append(prefix + f" {r['ppl']:.2f} |" + "".join(f" {r[k]:.2%} |" for k in keys))
    lines += [
        "", "## F2 interference", "",
        "M6 measures invariance and M7 requires joint correctness after the authority swap. "
        "G4 uses the end-to-end panel.", "",
        "| Slot | Panel | M1 | M2 | M3 | M4 | M5 | M6 | M7 | M5 − M4 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sid, r in summary["slots"].items():
        if r["status"] == "MISSING":
            continue
        for panel, label in F2_PANELS.items():
            values = r.get(panel, {})
            cells = [f"{values[k]:.2%}" if k in values else "—" for k in (*F2_METRICS, "D_m")]
            lines.append(f"| {sid} | {label} | " + " | ".join(cells) + " |")
    lines += [
        "", "## Decisions", "",
        "F1–F3 and G2–G5 use seed 501. G7 examines both paired seeds.", "",
        "| Criterion | Verdict | Evidence and action |", "|---|---|---|",
    ]
    names = ("Causality", "Replay", "LM continuity", "Binding", "Interference", "Revision",
             "Systems", "Confirmation", "Adaptive access", "Exclusion", "Alternative proofs")
    decisions = {**summary["gates"], **summary["kill_switches"]}
    for name, (key, result) in zip(names, decisions.items()):
        detail = result.get("evidence", "Incomplete evidence")
        if "action" in result:
            detail += ". " + result["action"]
        lines.append(f"| {key} · {name} | **{result['status']}** | {detail} |")
    lines += [
        "", f"With 0/512 errors in independent families, the one-sided 95% upper error bound is "
        f"{summary['zero_error_upper_95_512']:.2%}.", "",
        "## Primary paired contrasts", "",
        "| Contrast | Seed 501 (95% CI) | Seed 502 (95% CI) | Pooled (95% CI) | Families | Wins / losses | Exact p | Holm p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def estimate(value, ci):
        interval = f"[{ci[0]:.4f}, {ci[1]:.4f}]" if ci else "—"
        return f"{value:.4f} {interval}"

    for key, r in summary["contrasts"].items():
        label = key.replace("_vs_", " vs ").replace(".", " · ")
        if r["status"] != "OK":
            lines.append(f"| {label} | — | — | {r['status']} | — | — | — | — |")
            continue
        per_seed = [estimate(r["by_seed"][s], r["ci95_by_seed"][s]) if s in r["by_seed"] else "—"
                    for s in ("501", "502")]
        pooled = estimate(r["estimate"], r["ci95"])
        lines.append(f"| {label} | {per_seed[0]} | {per_seed[1]} | {pooled} | {r['n_families']} | "
                     f"{r['wins']} / {r['losses']} | {r['p_raw']:.4g} | {r['p_holm']:.4g} |")
    lines += [
        "", "Estimates are first minus second in proportion units, except for the FineWeb PPL ratio "
        "(first divided by second). Lower PPL wins. Recovery uses the ordinary C1 sparse M5 − M4 gap. "
        "Recovery intervals condition on positive resampled gaps.", "",
        f"Percentile intervals use {summary['n_boot']:,} paired family resamples (seed {summary['seed']}). "
        "A repeated family contributes its mean paired result across matched seeds. FineWeb uses matched "
        "validation batches. Exact two-sided sign tests omit ties. Holm correction covers all 14 contrasts.", "",
    ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--out-md", type=Path, default=Path("02_regime_s_scoreboard.md"))
    parser.add_argument("--out-json", type=Path, default=Path("02_regime_s_summary.json"))
    parser.add_argument("--overhead-gpu-h", type=float, default=4.0)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=501)
    args = parser.parse_args(argv)
    summary = aggregate(args.results_dir, args.overhead_gpu_h, args.n_boot, args.seed)
    for path in (args.out_json, args.out_md):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(_markdown(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
