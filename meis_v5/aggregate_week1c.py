"""Aggregate the locked Week-1c confirmation matrix and its directory diagnostics."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from .aggregate_regime_s import (
    CELLS, F1, F2, _estimate, _paired_interval, _sign_test, holm_adjust, zero_error_upper,
)
from .config import (
    WEEK1C_CONFIGS, WEEK1C_CONFIRM_TEXT_OFFSETS, WEEK1C_EVAL_SEED, WEEK1C_SEEDS, WEEK1C_SLOTS_33,
)


SEEDS = tuple(map(str, WEEK1C_SEEDS))
DIRECTORIES = ("A8", "A9", "A10")
PANELS = ("f1_std_d1", "f1_std_d2", "f1_isolated", "f2_M4")
PRECISIONS = ("fp32", "bf16")
EXHAUSTIVE = {
    f"exh_6435_{panel[-2:]}_{precision}": (panel, precision)
    for precision in PRECISIONS for panel in PANELS[:2]
}
LM = {"fineweb_ppl_ratio": "fineweb_val", "wikitext_ppl_ratio": "wikitext103_val"}
FRONTIER = ("exh_6435_d1_fp32", "exh_6435_d2_fp32", "f1_std")
PRIMARY = (
    ("A10", "A9", (*F1, *EXHAUSTIVE)),
    ("A10", "A7", F1),
    ("A10", "A6", F1),
    ("A10", "A5", F2),
    ("A10", "A4", F2),
    ("A2", "A0", tuple(LM)),
    ("A8", "A9", FRONTIER),
    ("A10", "A8", FRONTIER),
)
NA = "N/A"
MISSING = "MISSING"


def _load(directory, spec, kind):
    sid = spec.slot_id
    name = f"{sid}_{kind}.json"
    for path in (directory / name, directory / sid / name):
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            identity = {"arm": spec.arm, "seed": spec.seed}
            if kind == "result" or "slot_id" in data:
                identity["slot_id"] = sid
            if kind == "diagnostics":
                identity["config_id"] = spec.config_id
            for key, value in identity.items():
                if data.get(key) != value:
                    raise ValueError(f"{path} has {key}={data.get(key)!r}, expected {value!r}")
            return data
    return None


def _confirmation_error(run, spec):
    if run.get("eval_benchmark_seed") != WEEK1C_EVAL_SEED:
        return f"Expected eval_benchmark_seed={WEEK1C_EVAL_SEED}"
    if run.get("config_id") != spec.config_id:
        return f"Expected config_id={spec.config_id}"
    directory_bf16 = spec.config_id in DIRECTORIES
    if run.get("directory_bf16") is not directory_bf16:
        return f"Expected directory_bf16={directory_bf16} for {spec.config_id}"
    if run.get("budget_stop", False):
        return "budget_stop is set"
    meta = run.get("train_meta", {})
    planned = meta.get("planned_total_updates")
    step = run.get("step", meta.get("step"))
    if planned is not None and step != planned:
        return f"step={step} differs from planned_total_updates={planned}"
    spans = run.get("lm_eval", {}).get("text_span_manifest", {})
    for corpus, offset in WEEK1C_CONFIRM_TEXT_OFFSETS.items():
        span = spans.get(corpus, {})
        if "start_offset" in span and span["start_offset"] != offset:
            return f"Expected {corpus} start_offset={offset}"
    return None


def _diagnostic_error(run, diag):
    expected = run.get("family_manifest", {})
    actual = diag.get("family_manifest", {})
    if not (expected.get("split") == diag.get("split") == actual.get("split") == "eval"):
        return "Diagnostic split differs from the confirmation split"
    if not (expected.get("eval_benchmark_seed") == diag.get("benchmark_seed")
            == actual.get("benchmark_seed") == run["eval_benchmark_seed"]):
        return "Diagnostic benchmark_seed differs from eval_benchmark_seed"
    count = expected.get("n_families")
    if count is None or diag.get("n_families") != count or actual.get("n_families") != count:
        return "Diagnostic n_families differs from the confirmation denominator"
    for name in ("f1_std", "f1_reord", "f1_isolated", "f2_M4"):
        panel = expected.get("f2" if name == "f2_M4" else name, {})
        for key in ("count", "sha256"):
            if not panel.get(key) or actual.get(name, {}).get(key) != panel[key]:
                return f"Diagnostic {name}.{key} missing or mismatched"
    return None


def _manifest_parity(runs):
    references, mismatches = {}, []
    for sid, run in runs.items():
        if "_confirmation_error" in run:
            mismatches.append({"slot_id": sid, "manifest": "confirmation", "reason": run["_confirmation_error"]})
            continue
        reason = run.get("_diagnostic_error")
        if "diagnostics" in run:
            reason = _diagnostic_error(run, run["diagnostics"])
        if reason:
            mismatches.append({"slot_id": sid, "manifest": "diagnostics.family_manifest", "reason": reason})
        for name, source in (("family_manifest", run), ("text_span_manifest", run.get("lm_eval", {}))):
            manifest = source.get(name, {})
            panels = [v for v in manifest.values() if isinstance(v, dict)]
            if not (manifest.get("sha256") or (panels and all(p.get("sha256") for p in panels))):
                mismatches.append({"slot_id": sid, "manifest": name, "reason": "missing sha256"})
                continue
            ref_id, reference = references.setdefault(name, (sid, manifest))
            # Compare the emitted hashes together with their counts, offsets and split.
            if manifest != reference:
                mismatches.append({"slot_id": sid, "manifest": name, "reference": ref_id})
    return {"ok": bool(runs) and not mismatches, "mismatches": mismatches}


def _acc(cell):
    if cell.get("status") == NA or cell.get("applicable") is False:
        return NA
    return cell.get("acc")


def _slot_metrics(run):
    f1, f2 = run.get("f1_binding", {}), run.get("f2_interference_controlled", {})
    lm = run.get("lm_eval", {})
    ablations = run.get("ablations", {})
    return {
        **{f"{split}_ppl": lm.get(f"{split}_ppl") for split in LM.values()},
        **{k: _acc(run.get(panel, {}).get(name, {})) for k, (panel, name) in CELLS.items()},
        "f2_M7": _acc(run.get("f2_interference", {}).get("M7", {})),
        "f3_typed": _acc(run.get("f3_atms", {}).get("typed_tier", {})),
        "no_binding": _acc(f1.get("no_binding", ablations.get("no_binding", {}))),
        "no_binding_isolated": _acc(f1.get("no_binding_isolated", {})),
        "ablations": {name: _acc(cell) for name, cell in ablations.items()},
        "f2_interference_controlled": f2 if f2.get("status") == NA else {
            name: _acc(cell) for name, cell in f2.items() if name.startswith("M")
        },
    }


def _diagnostic_metrics(diag):
    panels = {}
    for panel in PANELS:
        exhaustive = diag.get("exhaustive", {}).get(panel, {})
        layouts = {}
        for layout, cells in diag.get("layouts", {}).items():
            cell = cells.get(panel, {})
            layouts[layout] = {p: cell.get(p, {}).get("em_acc") for p in PRECISIONS}
            layouts[layout]["bf16_vs_fp32"] = cell.get("bf16_vs_fp32")
        flat = diag.get("flat_top8", {}).get(panel, {})
        panels[panel] = {
            **{k: exhaustive.get(k) for k in (
                "fp32_exh_acc", "bf16_exh_acc", "bf16_exh_partition_flips",
                "bf16_exh_partition_total", "singleton_top1_acc", "flat_top8_hit_rate",
            )},
            "layouts": layouts,
            "flat_top8": {p: flat.get(p, {}).get("em_acc") for p in PRECISIONS},
        }
    return {
        "status": "OK", "panels": panels,
        "shuffled_binding": {k: v.get("em_acc") for k, v in diag.get("shuffled_binding", {}).items()},
        "physical_m7": diag.get("physical_m7", {}), "directory_costs": diag.get("directory_costs", {}),
    }


def _load_matrix(results_dir, diagnostics_dir):
    slots, runs, diagnostics = {}, {}, {}
    matrix = {s: {} for s in SEEDS}
    for spec in WEEK1C_SLOTS_33:
        sid, cid = spec.slot_id, spec.config_id
        slot = slots[sid] = dict(config_id=cid, arm=spec.arm, seed=spec.seed, status=MISSING)
        if cid in DIRECTORIES:
            diagnostics[sid] = {"status": MISSING}
        run = _load(results_dir, spec, "result")
        if run is None:
            continue
        if run.get("is_diagnostic_canary") or run.get("train_meta", {}).get("is_diagnostic_canary"):
            slot["status"] = "CANARY_EXCLUDED"
            continue
        runs[sid] = run
        # Training-only and budget-stop summaries still contribute to wall time.
        if run.get("eval_benchmark_seed") is None:
            continue
        if reason := _confirmation_error(run, spec):
            slot.update(status="INVALID_CONFIRMATION", reason=reason)
            run["_confirmation_error"] = reason
            continue
        slot.update(status="OK", **_slot_metrics(run))
        matrix[str(spec.seed)][cid] = run
        if cid in DIRECTORIES:
            diag = _load(diagnostics_dir, spec, "diagnostics")
            if diag is None:
                continue
            if reason := _diagnostic_error(run, diag):
                diagnostics[sid] = {"status": "INVALID_MANIFEST", "reason": reason}
                run["_diagnostic_error"] = reason
                continue
            run["diagnostics"] = diag
            diagnostics[sid] = _diagnostic_metrics(diag)
    return slots, runs, matrix, diagnostics


def _families(cell, field="per_family"):
    if cell.get("status") == NA or not cell.get("family_ids") or field not in cell:
        return {}
    return dict(zip(cell["family_ids"], cell[field], strict=True))


def _values(run, metric):
    if metric in LM:
        batches = run.get("lm_eval", {}).get(f"{LM[metric]}_batches", [])
        return {b["family_id"]: (b["nll_sum"], b["tokens"]) for b in batches}
    if metric in EXHAUSTIVE:
        panel, precision = EXHAUSTIVE[metric]
        cell = run.get("diagnostics", {}).get("exhaustive", {}).get(panel, {})
        return _families(cell, f"{precision}_per_family_acc")
    if metric == "f2_R_m":
        f2 = run.get("f2_interference", {})
        m4, m5 = (_families(f2.get(k, {})) for k in ("M4", "M5"))
        if m4.keys() != m5.keys():
            return {}
        return {i: m5[i] - m4[i] for i in m4}
    panel, name = CELLS[metric]
    return _families(run.get(panel, {}).get(name, {}))


def _paired_rows(arms, left, right, metric):
    names = [left, right]
    if metric == "f2_R_m":
        names.append("A4")
    if not all(k in arms for k in names):
        return {}
    worlds = {arms[k]["eval_benchmark_seed"] for k in names}
    if len(worlds) != 1:
        return {}
    world, = worlds
    a, b, *ordinary = (_values(arms[k], metric) for k in names)
    if a.keys() != b.keys():
        return {}
    if metric in LM:
        return {(world, i): a[i] + b[i] for i in a}
    if ordinary:
        # R_left - R_right = (D_right - D_left) / D_A4. Resample both terms together.
        gap, = ordinary
        if a.keys() != gap.keys():
            return {}
        return {(world, i): (b[i] - a[i], gap[i]) for i in a}
    return {(world, i): (a[i] - b[i],) for i in a}


def _samples(matrix, left, right, metric):
    clusters = defaultdict(list)
    by_seed = {}
    for seed, arms in matrix.items():
        pairs = _paired_rows(arms, left, right, metric)
        if pairs:
            by_seed[seed] = np.array([pairs[i] for i in sorted(pairs)], dtype=float)
            for key, row in pairs.items():
                clusters[key].append(row)
    pooled = np.array([np.mean(clusters[i], axis=0) for i in sorted(clusters)])
    return by_seed, pooled


def _discordances(metric, rows):
    signs = rows[:, 0]
    if metric in LM:
        signs = rows[:, 2] / rows[:, 3] - rows[:, 0] / rows[:, 1]
    elif metric in EXHAUSTIVE:
        # Equal net partition counts can differ by a float32 rounding error.
        signs = np.rint(signs * 6435 * len(SEEDS))
    return {"wins": int((signs > 0).sum()), "losses": int((signs < 0).sum())}


def _contrast(matrix, left, right, metric, n_boot, rng, ordinary_gaps):
    rows, pooled = _samples(matrix, left, right, metric)
    result = {
        "status": "OK", "n_families": len(pooled), "n_clusters": len(pooled),
        "n_families_by_seed": {s: len(x) for s, x in rows.items()},
    }
    if metric == "f2_R_m":
        result["ordinary_gap_by_seed"] = ordinary_gaps
        if any(gap < 0.05 for gap in ordinary_gaps.values()):
            return dict(result, status="UNINFORMATIVE")
    if not rows:
        return dict(result, status=MISSING)

    kind = "ppl_ratio" if metric in LM else metric
    result["by_seed"] = {s: float(_estimate(kind, x.mean(axis=0))) for s, x in rows.items()}
    result["ci95_by_seed"] = {s: _paired_interval(kind, x, n_boot, rng)[0] for s, x in rows.items()}
    result["discordances_by_seed"] = {s: _discordances(metric, x) for s, x in rows.items()}
    result["estimate"] = float(_estimate(kind, pooled.mean(axis=0)))
    result["ci95"], result["valid_bootstraps"] = _paired_interval(kind, pooled, n_boot, rng)
    result.update(_discordances(metric, pooled))
    result["p_raw"] = _sign_test(result["wins"], result["losses"])
    return result


def _contrasts(matrix, n_boot, seed):
    rng = np.random.default_rng(seed)
    # An observed weak A4 gap rules out recovery even if another arm is missing that seed.
    ordinary_gaps = {}
    for s, arms in matrix.items():
        gaps = _values(arms.get("A4", {}), "f2_R_m")
        if gaps:
            ordinary_gaps[s] = mean(gaps.values())
    results = {
        f"{left}_vs_{right}.{metric}": _contrast(matrix, left, right, metric, n_boot, rng, ordinary_gaps)
        for left, right, metrics in PRIMARY for metric in metrics
    }
    # Unobserved hypotheses retain their places in the frozen Holm family.
    adjusted = holm_adjust([r.get("p_raw", 1.0) for r in results.values()])
    for r, p in zip(results.values(), adjusted):
        if "p_raw" in r:
            r["p_holm"] = p
    return results


def _lm_diagnostics(matrix):
    ratios, boundary = {}, {}
    for metric, split in LM.items():
        for right in ("A2", "A9"):
            rows, pooled = _samples(matrix, "A10", right, metric)
            ratios[f"A10_vs_{right}.{metric}"] = {
                "status": "OK" if rows else MISSING,
                "by_seed": {s: float(_estimate("ppl_ratio", x.mean(axis=0))) for s, x in rows.items()},
                "estimate": float(_estimate("ppl_ratio", pooled.mean(axis=0))) if rows else None,
                "n_batches": len(pooled),
            }
        boundary[split] = {
            arm: {s: arms[arm]["lm_eval"][f"{split}_boundary_nll"] for s, arms in matrix.items()
                  if f"{split}_boundary_nll" in arms.get(arm, {}).get("lm_eval", {})}
            for arm in ("A0", "A2", "A9", "A10")
        }
    return {"ratios": ratios, "boundary_nll": boundary}


def _gpu_hours(runs, ledger_json):
    if ledger_json is not None:
        ledger = json.loads(Path(ledger_json).read_text(encoding="utf-8"))
        for field in ("total_gpu_s", "total_gpu_sec", "total_gpu_seconds"):
            if field in ledger:
                return {"source": "ledger", "total": ledger[field] / 3600}
        raise ValueError("Expected a ledger total in GPU-seconds (total_gpu_s)")
    seconds = 0.0
    for run in runs.values():
        sources = (run, run.get("train_meta", {}), run.get("systems", {}))
        wall = next((src[key] for key in ("allocated_wall_sec", "train_wall_sec")
                     for src in sources if src.get(key) is not None), None)
        if wall is None:
            return {"source": "results", "total": None}
        seconds += wall
    return {"source": "results", "total": seconds / 3600}


def _decision(checks, evidence, **details):
    status = "FAIL" if False in checks else MISSING if None in checks else "PASS"
    return dict(status=status, evidence=evidence, **details)


def _seed_gate(rows):
    flags = [rows[s][0] if s in rows else None for s in SEEDS]
    evidence = " · ".join(f"{s} {rows[s][1] if s in rows else MISSING}" for s in SEEDS)
    return _decision(flags, evidence)


def _run_gates(matrix, hours):
    causality, replay, probes, peaks = {}, {}, {}, []
    for spec in WEEK1C_SLOTS_33:
        sid, cid = spec.slot_id, spec.config_id
        run = matrix[str(spec.seed)].get(cid, {})
        g0 = run.get("gate_g0_causality", {})
        passed = g0.get("pass")
        for field in ("future_max_abs_diff", "cross_doc_max_abs_diff"):
            if field in g0 and g0[field] != 0:
                passed = False
        if cid in DIRECTORIES and passed is not False:
            diff = g0.get("rejected_payload_max_abs_diff")
            passed = None if diff is None else diff == 0 and passed
        causality[sid] = passed
        if cid not in ("A0", "A1"):
            replay[sid] = run.get("gate_g1_replay", {}).get("pass")
        systems = run.get("systems", {})
        if systems.get("peak_vram_mib") is not None:
            peaks.append(systems["peak_vram_mib"] / 1024)
        for length in (16, 32):
            probe = systems.get(f"eval_{length}k_ok")
            probes[f"{sid}/{length}K"] = None if probe is None else probe is True

    def evidence(flags):
        failed = [sid for sid, passed in flags.items() if passed is False]
        return (f"{sum(p is True for p in flags.values())}/{len(flags)} passed"
                + (" · failed " + ", ".join(failed) if failed else ""))

    peak = max(peaks, default=None)
    total = hours["total"]
    ledger = hours["source"] == "ledger"
    budget = total <= 16 if ledger and total is not None else None
    usage = f"{_fmt(total)} GPU-h" if ledger else "ledger missing"
    checks = [*probes.values(), budget,
              peak < 10.8 if peak is not None else None, True if len(peaks) == len(WEEK1C_SLOTS_33) else None]
    return {
        "G0": _decision(causality.values(), evidence(causality)),
        "G1": _decision(replay.values(), evidence(replay)),
        "G6": _decision(checks, f"{usage} · peak {_fmt(peak)} GiB · probes {evidence(probes)}",
                        peak_gib=peak),
    }


def _binding_gates(matrix, contrasts, slots):
    binding, isolated, directory, replicated = {}, {}, {}, {}
    for s, arms in matrix.items():
        if "A10" not in arms:
            continue
        flagship = arms["A10"]
        slot = slots[flagship["slot_id"]]
        std, reord, iso, ablated = (slot[k] for k in (*F1, "no_binding"))
        if all(v not in (None, NA) for v in (std, reord, ablated)):
            binding[s] = (min(std, reord) >= 0.9 and std > ablated,
                          f"std/reord {std:.1%}/{reord:.1%}, drop {std - ablated:.1%}")

        def gain(right, metric):
            return contrasts[f"A10_vs_{right}.{metric}"].get("by_seed", {}).get(s)

        gains = [gain(k, "f1_isolated") for k in ("A6", "A7")]
        deltas = [gain("A9", metric) for metric in EXHAUSTIVE]
        diag = flagship.get("diagnostics", {})
        if None not in gains and iso not in (None, NA):
            advantage = min(gains)
            cell = diag.get("shuffled_binding", {}).get("f1_isolated", {})
            shuffled = cell.get("em_acc")
            ids = flagship["f1_binding"]["isolated_access"].get("family_ids")
            if shuffled is not None and ids and cell.get("family_ids") == ids:
                # Turn 1 requires shuffling to remove most of the isolated advantage.
                drop = iso - shuffled
                passed = round(advantage, 12) >= 0.10 and drop > advantage / 2
                isolated[s] = (passed, f"gain {advantage:.1%}, shuffle drop {drop:.1%}")
        if None not in deltas:
            scores = [diag.get("exhaustive", {}).get(panel, {}).get(f"{p}_exh_acc")
                      for panel in PANELS for p in PRECISIONS]
            # At 512 families one net partition changes the mean by 3.04e-7.
            improved = min(deltas) > np.finfo(np.float32).eps
            if None not in scores:
                directory[s] = (min(scores) >= 0.90 and improved,
                                f"min {min(scores):.2%}, min Δ vs A9 {min(deltas):+.2%}")
            if None not in gains:
                replicated[s] = (min(gains) > 0 and improved,
                                 f"isolated {min(gains):+.2%}, min d1/d2 {min(deltas):+.2%}")
    return {"G3": _seed_gate(binding), "F1": _seed_gate(isolated),
            "Directory": _seed_gate(directory), "G7": _seed_gate(replicated)}


def _interference(matrix, contrasts):
    recovery = contrasts["A10_vs_A4.f2_R_m"]
    gains = contrasts["A10_vs_A5.f2_M4"].get("by_seed", {})
    rows = {}
    for s, arms in matrix.items():
        gap = recovery.get("ordinary_gap_by_seed", {}).get(s)
        if gap is not None and gap < 0.05:
            return {"status": "UNINFORMATIVE", "evidence": f"{s} A4 M5 − M4 = {gap:.2%} below 5%"}
        r = recovery.get("by_seed", {}).get(s)
        if r is None or s not in gains:
            continue
        a, b = (arms[k]["f2_interference"] for k in ("A10", "A5"))
        clean, control, inv, resp = (_acc(x.get(name, {})) for x, name in
                                     ((a, "M1"), (b, "M1"), (a, "M6"), (a, "M7")))
        if any(v in (None, NA) for v in (clean, control)):
            continue
        passed = (round(r, 12) >= 0.70 and round(gains[s], 12) >= 0.05
                  and round(clean - control, 12) >= -0.01)
        rows[s] = (passed, f"R {r:.1%}, ΔM4 {gains[s]:+.1%}, ΔM1 {clean-control:+.1%}, "
                           f"M6/M7 {_fmt(inv, '.1%')}/{_fmt(resp, '.1%')}")
    return _seed_gate(rows)


def _revision(matrix):
    rows, upper = {}, {}
    for s, arms in matrix.items():
        f3 = arms.get("A10", {}).get("f3_atms", {})
        learned = _acc(f3.get("learned_tier", {}))
        counts = [f3.get(k) for k in ("typed_closure_errors", "stale_exposure_count",
                                     "collateral_invalidation_count")]
        totals = [f3.get(k) for k in ("typed_closure_n", "stale_exposure_n", "collateral_invalidation_n")]
        if learned in (None, NA) or None in counts or not all(totals):
            continue
        if counts[1] == 0:
            upper[s] = zero_error_upper(totals[1])
        errors = ", ".join(f"{k}/{n}" for k, n in zip(counts, totals))
        rows[s] = (not any(counts) and learned >= 0.95, f"{errors}, learned {learned:.1%}")
    return dict(_seed_gate(rows), stale_error_upper_95_by_seed=upper)


def _gates(matrix, slots, contrasts, hours):
    gates = _run_gates(matrix, hours)
    ppl = contrasts["A2_vs_A0.fineweb_ppl_ratio"]
    ratios = ppl.get("by_seed", {})
    values = [ratios.get(s) for s in SEEDS] + [ppl.get("estimate")]
    gates["G2"] = _decision(
        [round(x, 12) <= 1.03 if x is not None else None for x in values],
        "A2/A0 FW, 511 / 512 / 513 / pooled " + " / ".join(_fmt(x, ".4f") for x in values),
    )
    gates.update(_binding_gates(matrix, contrasts, slots))
    gates["G4"] = gates["F2"] = _interference(matrix, contrasts)
    gates["G5"] = gates["F3"] = _revision(matrix)
    return gates


def aggregate(results_dir: Path, diagnostics_dir=None, ledger_json=None, n_boot=10_000, seed=WEEK1C_EVAL_SEED):
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    slots, runs, matrix, diagnostics = _load_matrix(Path(results_dir), Path(diagnostics_dir or results_dir))
    hours = _gpu_hours(runs, ledger_json)
    contrasts = _contrasts(matrix, n_boot, seed)
    missing = [sid for sid, slot in slots.items() if slot["status"] != "OK"]
    return {
        "n_slots": len(slots) - len(missing), "slots": slots, "missing_slots": missing,
        "manifest_parity": _manifest_parity(runs), "diagnostics": diagnostics,
        "contrasts": contrasts, "lm_diagnostics": _lm_diagnostics(matrix),
        "gates": _gates(matrix, slots, contrasts, hours), "gpu_hours": hours,
        "n_boot": n_boot, "seed": seed, "regime_m": "HOLD", "paper": "OFF",
    }


def _fmt(value, spec=".3f"):
    if value is None:
        return MISSING
    return value if isinstance(value, str) else format(value, spec)


def _table(header, rows):
    def line(row):
        return "| " + " | ".join(map(str, row)) + " |"

    return "\n".join([line(header), line(["---"] * len(header)), *map(line, rows)])


def _arm_rows(slots):
    for config in WEEK1C_CONFIGS:
        runs = [v for v in slots.values() if v["config_id"] == config.config_id and v["status"] == "OK"]
        row = [config.config_id, config.name, len(runs)]
        for metric in ("fineweb_val_ppl", "wikitext103_val_ppl", *F1, "no_binding",
                       "f2_M4", "f2_M7", "f3_typed", "f3_learned"):
            values = [v[metric] for v in runs]
            spec = ".2f" if metric.endswith("_ppl") else ".1%"
            if not values or None in values:
                row.append(MISSING)
            elif NA in values:
                row.append(NA)
            else:
                spread = f" ± {stdev(values):{spec}}" if len(values) > 1 else ""
                row.append(f"{mean(values):{spec}}{spread}")
        yield row


def _directory_tables(summary):
    routing, controls = [], []
    for sid, d in summary["diagnostics"].items():
        slot = summary["slots"][sid]
        cid, seed = slot["config_id"], slot["seed"]
        if d["status"] != "OK":
            controls.append([cid, seed] + [MISSING] * 6)
            continue
        for name, panel in d["panels"].items():
            layouts = panel["layouts"]
            em = [" / ".join(_fmt(row.get(p), ".4f") for p in PRECISIONS) for row in
                  (layouts.get("sorted", {}), layouts.get("random_balanced", {}),
                   layouts.get("rank_stratified", {}), panel["flat_top8"])]
            if cid != "A10" and not any(v is not None for v in panel["flat_top8"].values()):
                em[-1] = NA
            flips, total = (panel[f"bf16_exh_partition_{k}"] for k in ("flips", "total"))
            routing.append([cid, seed, name, *[_fmt(panel[f"{p}_exh_acc"], ".4f") for p in PRECISIONS],
                            f"{flips}/{total}" if None not in (flips, total) else MISSING, *em])
        shuffle, phys, cost = d["shuffled_binding"], d["physical_m7"], d["directory_costs"]
        controls.append([
            cid, seed, " / ".join(_fmt(shuffle.get(k)) for k in ("f1_isolated", "f1_std"))
            if cid == "A10" or shuffle else NA,
            " / ".join(_fmt(phys.get(f"{k}_acc")) for k in ("overall", "within_page", "cross_page")),
            _fmt(cost.get("bf16_vec_bytes_per_page"), ".0f"), _fmt(cost.get("est_meta_bytes_per_page"), ".0f"),
            _fmt(cost.get("dot_macs_per_page"), ".0f"),
            " / ".join(_fmt(cost.get(f"{k}_microsec_per_2page"), ".2f") for k in ("build", "lookup")),
        ])
    return [
        "## A8–A10 compression and BF16 routing",
        "Paired EM columns show FP32 / BF16. Flips count partitions across all families.",
        _table(["Arm", "Seed", "Panel", "exh_6435 FP32", "exh_6435 BF16", "BF16 flips",
                "Sorted", "Random balanced", "Rank stratified", "flat_top8"], routing) if routing else MISSING,
        _table(["Arm", "Seed", "shuffled_binding iso / std", "Physical M7 all / within / cross",
                "Vec B/page", "Meta B/page", "MACs/page", "Build / lookup µs per 2 pages"], controls),
    ]


def _lm_tables(diagnostics):
    ratios, boundaries = [], []
    for key, r in diagnostics["ratios"].items():
        pair, metric = key.split(".")
        ratios.append([pair.replace("_vs_", "/"), LM[metric], *[_fmt(r["by_seed"].get(s), ".4f") for s in SEEDS],
                       _fmt(r["estimate"], ".4f"), r["n_batches"]])
    for split, arms in diagnostics["boundary_nll"].items():
        for arm, seeds in arms.items():
            buckets = dict.fromkeys(k for values in seeds.values() for k in values)
            for bucket in buckets:
                boundaries.append([split, arm, bucket, *[_fmt(seeds.get(s, {}).get(bucket), ".4f") for s in SEEDS]])
    return [
        "## Separate LM diagnostics",
        _table(["PPL ratio", "Corpus", *SEEDS, "Pooled", "Batches"], ratios),
        "### Chunk-boundary NLL",
        _table(["Corpus", "Arm", "Position", *SEEDS], boundaries) if boundaries else MISSING,
    ]


def _contrast_rows(contrasts):
    def estimate(value, ci):
        if value is None:
            return MISSING
        return f"{value:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]" if ci else f"{value:.4f} [—]"

    for key, r in contrasts.items():
        label = key.replace("_vs_", " vs ").replace(".", " · ")
        if r["status"] != "OK":
            yield [label, "—", "—", "—", r["status"], r.get("n_families", "—"), "—", "—", "—"]
            continue
        seeds = [estimate(r["by_seed"].get(s), r["ci95_by_seed"].get(s)) for s in SEEDS]
        yield [label, *seeds, estimate(r["estimate"], r["ci95"]), r["n_families"],
               f"{r['wins']} / {r['losses']}", f"{r['p_raw']:.4g}", f"{r['p_holm']:.4g}"]


def _markdown(summary):
    parity, hours = summary["manifest_parity"], summary["gpu_hours"]
    lines = [
        "# MEIS v5 · Week-1c confirmation",
        f"**{summary['n_slots']}/33 slots · REGIME_M_HOLD · PAPER_OFF**",
        f"{_fmt(hours['total'])} GPU-h ({hours['source']}, target 10, cap 16) · "
        f"manifest_parity **{'OK' if parity['ok'] else 'MISMATCH' if parity['mismatches'] else MISSING}**",
    ]
    for status in (MISSING, "CANARY_EXCLUDED", "INVALID_CONFIRMATION"):
        names = [sid for sid, slot in summary["slots"].items() if slot["status"] == status]
        if names:
            lines.append(f"**{status}** " + ", ".join(names))
    if parity["mismatches"]:
        lines.append("Manifest discrepancies · " + ", ".join(
            f"{item['slot_id']} ({item['manifest']})" for item in parity["mismatches"]))
    gates = summary["gates"]
    order = [*(f"G{i}" for i in range(8)), "F1", "F2", "F3", "Directory"]
    lines += [
        "## Arms · mean ± sample SD across available seeds",
        _table(["ID", "Configuration", "Seeds", "FW PPL", "WT PPL", "F1 std", "F1 reord", "F1 iso",
                "no_binding", "F2 M4", "F2 M7", "F3 typed", "F3 learned"], _arm_rows(summary["slots"])),
        *_directory_tables(summary), *_lm_tables(summary["lm_diagnostics"]),
        "## Confirmation gates",
        "G5 and F3 counts are closure errors, stale exposures and collateral invalidations, in order.",
        _table(["Gate", "Status", "Evidence"], ([k, gates[k]["status"], gates[k]["evidence"]] for k in order)),
        "## Primary paired contrasts",
        f"95% percentile intervals use {summary['n_boot']:,} draws (seed {summary['seed']}). "
        "Each family contributes its average paired row across matched seeds. PPL uses matched text batches. "
        "Differences are left minus right. For PPL ratios, lower wins. Recovery uses positive resampled A4 gaps.",
        _table(["Contrast", *SEEDS, "Pooled (95% CI)", "Families", "Wins / losses", "p_raw", "p_holm"],
               _contrast_rows(summary["contrasts"])),
        f"Exact two-sided sign tests omit ties. Holm correction covers all {len(summary['contrasts'])} "
        "primary contrasts.",
    ]
    return "\n\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--diagnostics-dir", type=Path, help="Defaults to --results-dir")
    parser.add_argument("--ledger-json", type=Path, help="Scheduler ledger with total_gpu_s")
    parser.add_argument("--out-md", type=Path, default=Path("week1c_scoreboard.md"))
    parser.add_argument("--out-json", type=Path, default=Path("week1c_summary.json"))
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=WEEK1C_EVAL_SEED)
    args = parser.parse_args(argv)
    summary = aggregate(args.results_dir, args.diagnostics_dir, args.ledger_json, args.n_boot, args.seed)
    for path in (args.out_md, args.out_json):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.out_md.write_text(_markdown(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
