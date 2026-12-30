"""External launcher for Option-B: clean V_AK init + pure physical portal (peer_score_off).

Modes:
  - V_AK_portal_pure:        clean V_AK init + vertical peer scoring OFF (all 1600 steps)
  - V_AK_portal_pure_warmup: clean V_AK init + vertical peer scoring OFF + portals OFF for steps 0..799
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

EXPECTED_MISSING = [
    "topology.partitioner.equiv_proj.weight",
    "topology.partitioner.planes",
    "topology.partitioner.rank_weights",
    "topology.partitioner.raw_tau",
]


def require(value, message):
    if not value:
        raise RuntimeError(message)


def fingerprint(state):
    return {
        name: hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        for name, x in state.items()
    }


def setup_model_builder(te, torch, mode, record, run_state):
    original = te.build_arm
    is_warmup = mode == "V_AK_portal_pure_warmup"

    def build_pure(arm, cfg, *args, **kwargs):
        require(arm == "m4_vanilla", f"Expected m4_vanilla template, got {arm}")
        # 1. Construct ordinary m4_vanilla in exact original RNG order and apply A+K alignment
        vanilla = original("m4_vanilla", cfg, *args, **kwargs)
        before_fp = fingerprint(vanilla.state_dict())
        with torch.no_grad():
            vanilla.address.weight.copy_(vanilla.context.weight)
            torch.nn.init.eye_(vanilla.topology.key.weight)
        vak_sd = {k: v.detach().clone() for k, v in vanilla.state_dict().items()}
        vak_fp = fingerprint(vak_sd)
        delta = sorted(k for k in before_fp if before_fp[k] != vak_fp[k])
        require(delta == ["address.weight", "topology.key.weight"], f"Unexpected V_AK delta: {delta}")
        rng_after_vak = torch.get_rng_state().clone()

        # 2. Construct m4_quotient_portal inside fork_rng so global CPU RNG stays identical to V_AK
        with torch.random.fork_rng(devices=[]):
            portal = original("m4_quotient_portal", cfg, *args, **kwargs)
        incompat = portal.load_state_dict(vak_sd, strict=False)
        require(incompat.unexpected_keys == [], f"Unexpected keys: {incompat.unexpected_keys}")
        require(sorted(incompat.missing_keys) == EXPECTED_MISSING,
                f"Unexpected missing keys: {sorted(incompat.missing_keys)}")
        require(torch.equal(torch.get_rng_state(), rng_after_vak), "CPU RNG shifted after fork_rng!")
        portal_fp = fingerprint(portal.state_dict())
        for k, digest in vak_fp.items():
            require(portal_fp[k] == digest, f"Shared tensor digest mismatch for {k}")

        record.update(
            changed=delta,
            missing_keys=sorted(incompat.missing_keys),
            aligned_initial=vak_fp,
        )

        # 3. Disable vertical peer-score pooling inside propose() while keeping physical Kind.EDGE portals live
        orig_propose = portal.topology.propose

        def pure_propose(bank, edges, frontier, q):
            slate = orig_propose(bank, edges, frontier, q)
            params = dict(slate.edge_params)
            if "quotient_peer_valid" in params:
                params["quotient_peer_valid"] = torch.zeros_like(params["quotient_peer_valid"])
            return replace(slate, edge_params=params)

        portal.topology.propose = pure_propose

        # 4. Track exact training forward count; for warmup, keep portals OFF for steps 0..799
        orig_forward = portal.forward

        def tracked_forward(*f_args, **f_kwargs):
            if portal.training:
                if is_warmup:
                    portal.topology.set_quotient_off(run_state["train_calls"] < 800)
                out = orig_forward(*f_args, **f_kwargs)
                run_state["train_calls"] += 1
                return out
            if is_warmup and not run_state["warmup_released"]:
                require(run_state["train_calls"] == 1600,
                        f"Expected 1600 train calls before eval, got {run_state['train_calls']}")
                portal.topology.set_quotient_off(False)
                run_state["warmup_released"] = True
            return orig_forward(*f_args, **f_kwargs)

        portal.forward = tracked_forward
        run_state["model"] = portal
        return portal

    te.build_arm = build_pure


def setup_replay_hooks(te, seed, record, logs):
    from hegelkv.executor import HegelKVExecutor as Executor

    update = te._Evaluation.update
    interchange = te._Evaluation.interchange
    drop = Executor.compute_physical_edge_drop
    read = Executor._read
    raw = {}
    calls = Counter()

    def capture_read(self, *args, **kwargs):
        result = read(self, *args, **kwargs)
        extra = result.telemetry.extra
        if "first_edge" in extra:
            raw["frames"].append((extra["first_edge"].tolist(), extra["paid_pages"].tolist()))
        return result

    def capture_drop(self, host):
        raw["frames"] = []
        Executor._read = capture_read
        try:
            result = drop(self, host)
        finally:
            Executor._read = read
        require(result is not None and len(raw["frames"]) == 2, "Unexpected physical replay path")
        raw["result"] = {k: v.tolist() for k, v in result.items()}
        return result

    def collect(cell, model, public, pred, labels, pairs, seed_donor=-1, **kwargs):
        start = kwargs.get("first_row", 0)
        targets = kwargs["targets"]
        length = public.tokens.size(1)
        raw.clear()
        result = interchange(cell, model, public, pred, labels, pairs, seed_donor, **kwargs)
        data = raw["result"]
        (first, paid), (_, paid_after) = raw["frames"]
        branch = targets.slice_id[start:start + 2 * pairs].tolist()
        crossed = targets.meta["crossed_sl"][start:start + 2 * pairs].tolist()
        flags = targets.meta["live_vs_copy"][start:start + 2 * pairs].tolist()
        truth = labels[:2 * pairs, :, 0].tolist()
        valid = public.valid[:2 * pairs].tolist()
        for r in range(2 * pairs):
            for j, ok in enumerate(valid[r]):
                if not ok or truth[r][j] == -100:
                    continue
                key = (length, calls[length] + r // 2, r % 2, j)
                row = logs[key]
                require(row["truth"] == truth[r][j], "Scene join mismatch")
                row.update(
                    branch="BEDF"[branch[r][j]],
                    crossed_sl=crossed[r][j],
                    live_vs_copy=flags[r][j],
                    first_edge=first[r][j],
                    paid_before=paid[r][j],
                    paid_after=paid_after[r][j],
                    **{k: v[r][j] for k, v in data.items()},
                )
        calls[length] += pairs
        return result

    def per_query(cell, public, targets, result, first_row=0):
        offset = cell.pairs
        pred, labels = update(cell, public, targets, result, first_row)
        length = public.tokens.size(1)
        valid = public.valid.tolist()
        y = labels[:, :, 0].tolist()
        guess = pred[:, :, 0].tolist()
        for r, rr in enumerate(valid):
            for j, ok in enumerate(rr):
                if not ok or y[r][j] == -100:
                    continue
                key = (length, offset + r // 2, r % 2, j)
                if key not in logs:
                    logs[key] = dict(
                        seed=seed, length=length, scene=key[1], world=key[2],
                        probe=j, truth=y[r][j], normal=guess[r][j],
                    )
                else:
                    row = logs[key]
                    require(row["truth"] == y[r][j] and "q_off" not in row, "Unexpected replay order")
                    row["q_off"] = guess[r][j]
        return pred, labels

    te._Evaluation.update = per_query
    te._Evaluation.interchange = collect
    Executor.compute_physical_edge_drop = capture_drop


def summarize(logs):
    require(len(logs) == 6144, f"Expected 6144 queries over both lengths, got {len(logs)}")
    report = {}
    all_off_vs_q_off = {}
    for length in (4096, 16384):
        rows = [row for row in logs.values() if row["length"] == length]
        require(len(rows) == 3072, f"Expected 3072 valid queries at {length}, got {len(rows)}")
        require(all("q_off" in r and "before" in r for r in rows), "Incomplete crossover")
        all_off_vs_q_off[str(length)] = sum(r["all_off"] != r["q_off"] for r in rows)
        for start, stop in ((0, 32), (32, 128), (0, 128)):
            block = [r for r in rows if start <= r["scene"] < stop]
            for branch in ("BEDF", "BE", "DF", "B", "E", "D", "F"):
                sub = [r for r in block if r["branch"] in branch]
                require(sub, f"Empty branch {branch}")
                stats = dict(
                    n=len(sub),
                    baseline_mismatch=sum(r["before"] != r["normal"] for r in sub),
                    hop_queries=sum(r["has_hop"] for r in sub),
                    no_hop_flips=sum((not r["has_hop"]) and r["before"] != r["after"] for r in sub),
                    all_off_vs_q_off_diffs=sum(r["all_off"] != r["q_off"] for r in sub),
                )
                for field in ("normal", "before", "after", "all_off", "q_off"):
                    stats[field + "_correct"] = sum(r[field] == r["truth"] for r in sub)
                for field in ("after", "all_off", "q_off"):
                    base = "normal" if field == "q_off" else "before"
                    changed = [r for r in sub if r[base] != r[field]]
                    stats[field + "_flips"] = len(changed)
                    stats[field + "_helped_by_enabled"] = sum(r[base] == r["truth"] for r in changed)
                    stats[field + "_hurt_by_enabled"] = sum(r[field] == r["truth"] for r in changed)
                    stats[field + "_wrong_to_wrong"] = sum(r[base] != r["truth"] != r[field] for r in changed)
                report[f"{length}/{start}-{stop}/{branch}"] = stats
    return report, all_off_vs_q_off


def main():
    import torch
    from hegelkv import train_eval as te

    mode = sys.argv.pop(1)
    require(mode in ("V_AK_portal_pure", "V_AK_portal_pure_warmup"), f"Unknown mode: {mode}")
    arm_label = "m4_vak_portal_pure" if mode == "V_AK_portal_pure" else "m4_vak_portal_pure_warmup"
    value = lambda key: sys.argv[sys.argv.index(key) + 1]
    out = Path(value("--output-json"))
    out.parent.mkdir(exist_ok=True, parents=True)
    result_path = out.with_name("audit.json")
    trace_path = out.with_name("queries.jsonl")
    require(not any(x.exists() for x in (out, result_path, trace_path)), "Use a fresh output directory")
    require("--resume-from" not in sys.argv and value("--interchange-pairs") == "128",
            "Expected fresh fit with --interchange-pairs 128")
    require(value("--phases") == "300:512:direct,500:1024:one_hop,800:4096:crossed", "Unexpected phases")

    seed = int(value("--seed"))
    record = dict(
        mode=mode,
        arm=arm_label,
        seed=seed,
        launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    run_state = dict(train_calls=0, warmup_released=False, model=None)
    logs = {}
    setup_model_builder(te, torch, mode, record, run_state)
    setup_replay_hooks(te, seed, record, logs)

    write_json = te._write_json

    def annotate(path, report):
        report = dict(report, t8b_mode=mode, t8b_launcher_sha256=record["launcher_sha256"])
        report["base_arm"] = report["arm"]
        report["arm"] = arm_label
        write_json(path, report)

    te._write_json = annotate
    te.main()

    require(run_state["train_calls"] == 1600, f"Expected 1600 train_calls, got {run_state['train_calls']}")
    record["train_calls"] = run_state["train_calls"]
    record["partitioner_off_after_eval"] = bool(run_state["model"].topology.partitioner.quotient_off)
    require(not record["partitioner_off_after_eval"], "partitioner stayed off after eval")
    blocks, all_off_vs_q_off = summarize(logs)
    record["blocks"] = blocks
    record["all_off_vs_q_off_diffs"] = all_off_vs_q_off

    with trace_path.open("x") as stream:
        for key in sorted(logs):
            print(json.dumps(logs[key], allow_nan=False), file=stream)
    with result_path.open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
