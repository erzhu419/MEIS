"""Train, verify, and score the controlled Stage 0A transfer experiment.

Run with python -m remapkv.regime2.stage0a_runner. Verification defaults to
one 4K development pair on local Qwen2.5 weights. Smoke defaults to a tiny
offline fixture. A pilot defaults to seeds 31-33, both lengths, 1,500 updates
at effective batch four, and 1,024 test pairs. Combine separate jobs by
passing their concatenated reports lists to evaluate_stage0a_gate.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import time

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from . import stage0a_benchmark as bench
from .rope_adapter import (
    ARM_NAMES, DEFAULT_LAYERS, TRAINABLE_ARMS, RopeAdapter, adapter_resource_profile, hash_prefix_kv,
)


def training_loss(output, answer_ids, gold_pages, teacher_logits=None, *,
                  lambda_kl=0.25, lambda_route=0.5):
    """Teacher forcing on question + answer[:-1]. Supervise each answer prediction."""
    n = answer_ids.size(1)
    logits = output.logits[:, -n:].float()
    loss = F.cross_entropy(logits.flatten(0, 1), answer_ids.flatten())
    if lambda_kl:
        if teacher_logits is None:
            raise ValueError("KL requires a frozen dense teacher")
        teacher = teacher_logits[:, -n:].detach().float().softmax(-1)
        kl = F.kl_div(logits.log_softmax(-1), teacher, reduction="none").sum(-1).mean()
        loss = loss + lambda_kl * kl
    if lambda_route:
        scores = torch.stack([s[:, :, -n:] for s in output.page_scores.values()], dim=1)
        target = gold_pages[:, None, None, None].expand(scores.shape[:-1])
        routing = F.cross_entropy(scores.flatten(0, -2), target.flatten())
        loss = loss + lambda_route * routing
    return loss


MODEL_PATH = "/home/erzhu419/models/Qwen2.5-1.5B-Instruct"
LENGTHS = (4096, 16384)
PILOT_SEEDS = (31, 32, 33)
COMPETITORS = tuple(a for a in TRAINABLE_ARMS if a != "remapkv")
# Exact free generation from a large random codebook. Allow 1 percentage
# point above the effectively zero floor, applied to individual answers.
REMOVAL_LIMIT = 0.01


def _load(model_path, device, dtype):
    if model_path == "tiny":
        tokenizer = bench.TinyTokenizer()
        config = Qwen2Config(
            vocab_size=tokenizer.vocab_size, hidden_size=64, intermediate_size=96,
            num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=32768,
        )
        model = Qwen2ForCausalLM(config).to(dtype=dtype)
        options = dict(writer_layer=1, adapted_layers=(1, 2), page_size=32, top_k=1, local_window=32)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        model = Qwen2ForCausalLM.from_pretrained(
            model_path, local_files_only=True, dtype=dtype, attn_implementation="sdpa",
        )
        options = dict(writer_layer=12, adapted_layers=DEFAULT_LAYERS, page_size=64, top_k=4, local_window=512)
    return model.to(device).requires_grad_(False).eval(), tokenizer, options


def _ids(tokens, device):
    return torch.tensor([tokens], device=device, dtype=torch.long)


def _worlds(pair):
    return pair.control_doc, pair.revision_doc


def _profiles(config, layers):
    profiles = {arm: adapter_resource_profile(config, arm, layers) for arm in TRAINABLE_ARMS}
    parity = all(
        abs(profile[key] / profiles["remapkv"][key] - 1) <= .08
        for profile in profiles.values()
        for key in ("trainable_params", "estimated_adapter_flops_per_token")
    )
    return profiles, parity


@torch.no_grad()
def _verify_implementations(model, options, world, seed):
    """Hash before/after every checked call, including the oracle-only path."""
    def reader(arm, dense=False):
        torch.manual_seed(seed)
        return RopeAdapter(model, arm, **options, verify=True, dense_reference=dense).eval()

    device = model.device
    dense = reader("dense_frozen")
    prefix = dense.prefill(_ids(world.prefix_ids, device))
    question = _ids(world.question_ids, device)
    start = hash_prefix_kv(prefix.prefix_kv)
    differences = {}
    for label, reference in (("dense", dense), ("sparse", reader("sparse_frozen"))):
        baseline = reference(prefix, question).logits.float()
        differences[label] = {}
        for arm in TRAINABLE_ARMS:
            logits = reader(arm, label == "dense")(prefix, question).logits.float()
            differences[label][arm] = (logits - baseline).abs().max().item()
    reader("oracle_evidence")(prefix, question, oracle_pages=torch.tensor([world.gold_page], device=device))
    end = hash_prefix_kv(prefix.prefix_kv)
    tolerance = 1e-5 if model.dtype == torch.float32 else 1e-2
    profiles, parity = _profiles(model.config, options["adapted_layers"])
    return dict(
        prefix_kv_sha256_before=start, prefix_kv_sha256_after=end, prefix_kv_immutable=start == end,
        zero_adapter_max_abs_diff=differences, tolerance=tolerance,
        zero_adapter_equivalent=all(d <= tolerance for path in differences.values() for d in path.values()),
        resource_profiles=profiles, resource_parity=parity,
    )


@torch.no_grad()
def _greedy(reader, prefix, world, state=None, *, unrelated=False, override=None, oracle=False):
    """Use a fixed answer budget. Feed only the newly generated token after the prompt."""
    device = prefix.writer_hidden.device
    ids = _ids(world.unrelated_question_ids if unrelated else world.question_ids, device)
    pages = torch.tensor([world.gold_page], device=device) if oracle else None
    kv, generated = None, []
    for _ in range(len(world.answer_ids)):
        output = reader(prefix, ids, state=state, online_kv=kv, logits_to_keep=1,
                        oracle_pages=pages, state_override=override)
        ids = output.logits[:, -1].argmax(-1, keepdim=True)
        generated.append(ids)
        kv = output.online_kv
    return tuple(torch.cat(generated, dim=1)[0].tolist())


@torch.no_grad()
def _verification(model, options, dev, seed, *, verify_decoding=False):
    result = _verify_implementations(model, options, dev(0).control_doc, seed)
    oracle = RopeAdapter(model, "oracle_evidence", **options, verify=verify_decoding).eval()
    sparse = RopeAdapter(model, "sparse_frozen", **options, verify=verify_decoding).eval()
    oracle_hits, stripped_hits = [], []
    for i in range(dev.count):
        pair = dev(i)
        hits = []
        for world in _worlds(pair):
            prefix = oracle.prefill(_ids(world.prefix_ids, model.device))
            hits.append(_greedy(oracle, prefix, world, oracle=True) == world.answer_ids)
            del prefix
        oracle_hits.append(all(hits))
        for world in _worlds(bench.strip_evidence_payloads(pair)):
            prefix = sparse.prefill(_ids(world.prefix_ids, model.device))
            stripped_hits.append(_greedy(sparse, prefix, world) == world.answer_ids)
            del prefix
    result.update(
        split="dev", eval_pairs=dev.count, oracle_both_worlds_exact=statistics.mean(oracle_hits),
        oracle_competent=statistics.mean(oracle_hits) >= .85,
        stripped_exact=statistics.mean(stripped_hits), removal_limit=REMOVAL_LIMIT,
        evidence_removed=statistics.mean(stripped_hits) <= REMOVAL_LIMIT,
    )
    result["passed"] = all(result[k] for k in (
        "prefix_kv_immutable", "zero_adapter_equivalent", "resource_parity",
        "oracle_competent", "evidence_removed",
    ))
    return result


def _backward_world(reader, teacher, world, args):
    device = reader.backbone.device
    prefix = reader.prefill(_ids(world.prefix_ids, device))
    answer = _ids(world.answer_ids, device)
    prompt = _ids(world.question_ids + world.answer_ids[:-1], device)
    gold = torch.tensor([world.gold_page], device=device)
    n = answer.size(1)
    with torch.no_grad():
        target = teacher(prefix, prompt, logits_to_keep=n).logits if args.lambda_kl else None
    output = reader(prefix, prompt, logits_to_keep=n)
    loss = training_loss(output, answer, gold, target,
                         lambda_kl=args.lambda_kl, lambda_route=args.lambda_route)
    (loss / args.batch_size).backward()
    return loss.detach()


def _train(reader, teacher, train, args):
    """Accumulate one world at a time. Consecutive examples form a balanced pair."""
    if reader.arm not in TRAINABLE_ARMS or not args.steps:
        return None
    reader.train()
    optimizer = torch.optim.AdamW(reader.adapters.parameters(), lr=args.lr)
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        total = 0
        for j in range(args.batch_size):
            index = step * args.batch_size + j
            if index % 2 == 0:
                pair = train(index // 2)
            total = total + _backward_world(reader, teacher, _worlds(pair)[index % 2], args)
        torch.nn.utils.clip_grad_norm_(reader.adapters.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    return (total / args.batch_size).item()


class Panel:
    """Regenerate the same indexed pairs for every arm, independently at each length."""

    def __init__(self, tokenizer, length, split, seed, page_size, count):
        self.tokenizer, self.length, self.split = tokenizer, length, split
        self.seed, self.page_size, self.count = seed * 100_000 + length, page_size, count

    def __call__(self, index):
        return bench.make_pair(self.tokenizer, self.length, self.split, self.seed,
                               page_size=self.page_size, index=index)


def _time_call(device, fn, *args):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    value = fn(*args)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return value, 1000 * (time.perf_counter() - start)


def _gpu_exclusive(device):
    """Sample other compute clients on our physical device. None means unverified."""
    if device.type != "cuda":
        return None
    import os
    import subprocess
    try:
        listing = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        )
        clients = defaultdict(set)
        for line in listing.splitlines():
            uuid, pid = line.split(",")
            clients[uuid].add(int(pid))
        own = [pids for pids in clients.values() if os.getpid() in pids]
        return all(len(pids) == 1 for pids in own) if own else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _strata(bins):
    return {key: dict(n=len(items), exact=statistics.mean(items)) for key, items in sorted(bins.items())}


@torch.no_grad()
def _evaluate(reader, test, delta_pos):
    """All intervention scores are measured on the same final checkpoint and pairs."""
    reader.eval()
    device = reader.backbone.device
    remap = reader.arm == "remapkv"
    results = defaultdict(list)
    distance, position = defaultdict(list), defaultdict(list)
    prefill_ms = build_ms = decode_ms = decoded = 0
    for index in range(test.count):
        pair = test(index)
        worlds = _worlds(pair)
        hosts, states = [], []
        for world in worlds:
            prefix, elapsed = _time_call(device, reader.prefill, _ids(world.prefix_ids, device))
            prefill_ms += elapsed
            state, elapsed = _time_call(device, reader.build_state, prefix)
            build_ms += elapsed
            hosts.append(prefix)
            states.append(state)
        del prefix
        predictions, hits, unrelated, shuffled, zeros = [], [], [], [], []
        for side, world in enumerate(worlds):
            predicted, elapsed = _time_call(device, _greedy, reader, hosts[side], world, states[side])
            decode_ms += elapsed
            decoded += len(predicted)
            predictions.append(predicted)
            hits.append(predicted == world.answer_ids)
            if side:
                results["stale_answer_rate"].append(predicted == world.stale_ids)
            unrelated.append(_greedy(reader, hosts[side], world, states[side], unrelated=True)
                             == world.unrelated_answer_ids)
            # Within-pair exchange controls for archive, entities, length and question.
            if remap:
                shuffled.append(_greedy(reader, hosts[side], world, states[side],
                                        override=states[1-side]) == world.answer_ids)
                zeros.append(_greedy(reader, hosts[side], world, states[side],
                                     override="zero") == world.answer_ids)
            bin_size = test.length // 4
            start = world.retrieval_distance // bin_size * bin_size
            distance[f"{start}-{start + bin_size - 1}"].append(hits[-1])
            position[str(world.query_position)].append(hits[-1])
        del hosts
        results["control_exact"].append(hits[0])
        results["revision_exact"].append(hits[1])
        results["both_worlds_exact"].append(all(hits))
        results["unrelated_control_exact"].append(unrelated[0])
        results["unrelated_revision_exact"].append(unrelated[1])
        if remap:
            results["shuffled_both_worlds_exact"].append(all(shuffled))
            results["zero_both_worlds_exact"].append(all(zeros))
            # Regenerate KV with exchanged evidence and retain the ORIGINAL pointer state.
            swap_hits = []
            for side, world in enumerate(_worlds(bench.swap_archive_payloads(pair))):
                swapped = reader.prefill(_ids(world.prefix_ids, device))
                swap_hits.append(_greedy(reader, swapped, world, states[side]) == world.answer_ids)
                del swapped
            results["payload_swap_both_worlds_exact"].append(all(swap_hits))
            for world in _worlds(bench.strip_evidence_payloads(pair)):
                stripped = reader.prefill(_ids(world.prefix_ids, device))
                rebuilt = reader.build_state(stripped)
                results["stripped_exact"].append(_greedy(reader, stripped, world, rebuilt) == world.answer_ids)
                del stripped
        translated = []
        for world, original in zip(worlds, predictions):
            ids = _ids(world.prefix_ids, device)
            positions = bench.shift_position_ids(torch.arange(ids.size(1), device=device)[None], delta_pos)
            shifted = reader.prefill(ids, positions)
            prediction = _greedy(reader, shifted, world, reader.build_state(shifted))
            results["position_prediction_change_rate"].append(prediction != original)
            translated.append(prediction == world.answer_ids)
            position[str(world.query_position + delta_pos)].append(translated[-1])
            del shifted
        results["shifted_both_worlds_exact"].append(all(translated))
    metrics = {k: statistics.mean(v) for k, v in results.items()}
    both = metrics["both_worlds_exact"]
    metrics.update(
        unrelated_degradation_pp=100 * (metrics["unrelated_control_exact"] - metrics["unrelated_revision_exact"]),
        state_shuffle_delta=both - metrics["shuffled_both_worlds_exact"] if remap else None,
        zero_state_delta=both - metrics["zero_both_worlds_exact"] if remap else None,
        delta_pos=delta_pos, position_shift_delta=both - metrics["shifted_both_worlds_exact"],
        by_distance=_strata(distance), by_position=_strata(position),
        prefill_ms=prefill_ms / (2 * test.count), state_build_ms=build_ms / (2 * test.count),
        decode_ms_per_tok=decode_ms / decoded,
    )
    return metrics


def evaluate_stage0a_gate(reports):
    """Apply §4.1 to final-checkpoint rows. Rates are fractions, margins are pp.

    Missing cells, shortened budgets, synthetic models or unmatched seed sets
    cannot establish a GO or a scientific STOP. Compare seed means, never
    pooled individual answers. Three seeds give two degrees of freedom.
    """
    rows = {}
    for r in reports:
        if r["arm"] not in TRAINABLE_ARMS:
            continue
        key = r["seq_len"], r["seed"], r["arm"]
        if key in rows:
            return dict(decision="INVALID", reason="duplicate arm, length and seed")
        rows[key] = r
    seeds = sorted({seed for _, seed, _ in rows})
    required = {(length, seed, a) for length in LENGTHS for seed in seeds for a in TRAINABLE_ARMS}
    if len(seeds) != 3 or set(rows) != required:
        return dict(decision="INCOMPLETE", reason="need three paired seeds, both lengths and all four adapters")
    for r in rows.values():
        budget = (r.get("mode"), r.get("split"), r.get("steps"), r.get("batch_size"), r.get("eval_pairs"))
        if budget != ("pilot", "test", 1500, 4, 1024) or r.get("production_model") is not True:
            return dict(decision="INCOMPLETE", reason="requires the locked production pilot budget")
        if not all(r.get(check) is True for check in (
            "prefix_kv_immutable", "zero_adapter_equivalent", "resource_parity",
        )):
            return dict(decision="INVALID", reason="failed or missing implementation checks")
        ranges = {"both_worlds_exact": (0, 1), "oracle_both_worlds_exact": (0, 1)}
        if r["arm"] == "remapkv":
            ranges.update(stripped_exact=(0, 1), state_shuffle_delta=(-1, 1),
                          unrelated_degradation_pp=(-100, 100))
        for field, (low, high) in ranges.items():
            if type(r.get(field)) not in (int, float) or not low <= r[field] <= high:
                return dict(decision="INVALID", reason=f"missing or invalid {field}")
    if len({(r["model_path"], r["dtype"], r["lr"], r["lambda_kl"], r["lambda_route"])
            for r in rows.values()}) != 1:
        return dict(decision="INVALID", reason="unmatched model or supervision")

    checks, details = {}, {}
    for length in LENGTHS:
        def column(arm, key):
            return [rows[length, s, arm][key] for s in seeds]

        def average(key):
            return statistics.mean(column("remapkv", key))

        def accuracy(arm):
            return column(arm, "both_worlds_exact")

        label = str(length)
        reference = accuracy("remapkv")
        comparisons = {}
        ceiling = max(statistics.mean(accuracy(a)) for a in COMPETITORS)
        checks[f"oracle_{label}"] = min(
            statistics.mean(column(a, "oracle_both_worlds_exact")) for a in TRAINABLE_ARMS
        ) >= .85
        checks[f"headroom_{label}"] = ceiling <= .95 + 1e-12
        for arm in COMPETITORS:
            paired = [100 * (r - c) for r, c in zip(reference, accuracy(arm))]
            advantage = statistics.mean(paired)
            lower = advantage - 4.302652729749464 * statistics.stdev(paired) / math.sqrt(3)
            comparisons[arm] = dict(advantage_pp=advantage, paired_95_lower_pp=lower)
            checks[f"advantage_{arm}_{label}"] = advantage + 1e-10 >= (3 if length == 16384 else 0)
            if length == 16384:
                checks[f"direction_{arm}"] = lower > 0
        # The observed advantage is against the best matched competitor here.
        gain = statistics.mean(reference) - ceiling
        shuffle = average("state_shuffle_delta")
        checks[f"state_{label}"] = gain <= 0 or shuffle + 1e-12 >= .5 * gain
        checks[f"unrelated_{label}"] = average("unrelated_degradation_pp") <= 2 + 1e-10
        checks[f"evidence_{label}"] = 0 <= average("stripped_exact") <= REMOVAL_LIMIT
        details[label] = dict(comparisons=comparisons, headroom_pp=100 * (1 - ceiling),
                              unrelated_degradation_pp=average("unrelated_degradation_pp"),
                              state_shuffle_delta_pp=100 * shuffle, stripped_exact=average("stripped_exact"))
    if any(not value for name, value in checks.items() if name.startswith(("oracle_", "headroom_"))):
        decision = "DIAGNOSTICALLY_INADEQUATE"
    else:
        decision = "GO" if all(checks.values()) else "STOP"
    return dict(decision=decision, seeds=seeds, checks=checks, lengths=details, removal_limit=REMOVAL_LIMIT)


def _arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("verify-only", "smoke", "pilot"):
        mode.add_argument("--" + name, dest="mode", action="store_const", const=name)
    parser.add_argument("--model-path", help="Local Qwen2.5 directory, or 'tiny' for offline smoke")
    parser.add_argument("--arm", nargs="+", choices=(*ARM_NAMES[:-1], "all"))
    parser.add_argument("--seed", nargs="+", type=int)
    parser.add_argument("--seq-len", nargs="+", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int, help="Effective batch in worlds, accumulated one at a time")
    parser.add_argument("--eval-pairs", type=int)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lambda-kl", type=float, default=.25)
    parser.add_argument("--lambda-route", type=float, default=.5)
    parser.add_argument("--delta-pos", type=int, default=128)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=("bf16", "fp32"))
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args(argv)
    pilot = args.mode == "pilot"
    args.model_path = args.model_path or ("tiny" if args.mode == "smoke" else MODEL_PATH)
    args.arm = args.arm or (["all"] if pilot else ["remapkv"])
    if "all" in args.arm:
        args.arm = ARM_NAMES[:-1]
    args.seed = args.seed or (PILOT_SEEDS if pilot else [31])
    args.seq_len = args.seq_len or (LENGTHS if pilot else [256 if args.model_path == "tiny" else 4096])
    args.dtype = args.dtype or ("bf16" if args.device.startswith("cuda") else "fp32")
    if args.steps is None:
        args.steps = 1500 if pilot else 2
    if args.batch_size is None:
        args.batch_size = 4 if pilot else 1
    if args.eval_pairs is None:
        args.eval_pairs = 1024 if pilot else 1
    if min(args.batch_size, args.eval_pairs, *args.seq_len) <= 0 or args.steps < 0:
        parser.error("expected positive lengths, batch size and pair count, and nonnegative steps")
    if args.delta_pos <= 0 or args.lr <= 0 or min(args.lambda_kl, args.lambda_route) < 0:
        parser.error("expected a positive position shift and learning rate, and nonnegative loss weights")
    for selection in (args.arm, args.seed, args.seq_len):
        if len(selection) != len(set(selection)):
            parser.error("duplicate arm, seed or length")
    return args


def _run_arm(model, options, arm, seed, train, test, checks, args):
    device = model.device
    torch.manual_seed(seed)
    reader = RopeAdapter(model, arm, **options, gradient_checkpointing=True)
    teacher = RopeAdapter(model, "dense_frozen", **options).eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    last_loss = _train(reader, teacher, train, args)
    before = _gpu_exclusive(device)
    metrics = _evaluate(reader, test, args.delta_pos)
    after = _gpu_exclusive(device)
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0
    cfg = model.config
    production = (args.model_path != "tiny" and
                  (cfg.num_hidden_layers, cfg.hidden_size, cfg.num_attention_heads,
                   cfg.num_key_value_heads, cfg.max_position_embeddings) == (28, 1536, 12, 2, 32768))
    return dict(
        mode=args.mode, model_path=args.model_path, production_model=production,
        device=str(device), dtype=args.dtype, arm=arm, seed=seed, seq_len=test.length, split=test.split,
        steps=args.steps if arm in TRAINABLE_ARMS else 0, batch_size=args.batch_size,
        eval_pairs=test.count, lr=args.lr, lambda_kl=args.lambda_kl, lambda_route=args.lambda_route,
        last_train_loss=last_loss, adapter_resources=reader.adapter_resource_profile(),
        peak_vram_mb=peak, gpu_exclusive_samples=[before, after],
        **{k: checks[k] for k in ("prefix_kv_immutable", "zero_adapter_equivalent",
                                   "resource_parity", "oracle_both_worlds_exact")},
        **metrics,
    )


def main(argv=None):
    args = _arguments(argv)
    torch.manual_seed(0)  # Keep the random fixture identical across adapter seeds.
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    model, tokenizer, options = _load(args.model_path, args.device, dtype)
    reports, verification = [], []
    for length in args.seq_len:
        for seed in args.seed:
            def panel(split):
                return Panel(tokenizer, length, split, seed, options["page_size"], args.eval_pairs)

            dev = panel("dev")
            test = panel("test") if args.mode == "pilot" else dev
            if length + args.delta_pos + len(dev(0).control_doc.question_ids) + 4 > model.config.max_position_embeddings:
                raise ValueError("shifted sequence exceeds the model context")
            checks = _verification(model, options, dev, seed, verify_decoding=args.mode == "verify-only")
            verification.append(dict(seq_len=length, seed=seed, **checks))
            if args.mode == "verify-only":
                continue
            if not all(checks[k] for k in ("prefix_kv_immutable", "zero_adapter_equivalent", "resource_parity")):
                raise RuntimeError("implementation verification failed before training")
            for arm in args.arm:
                reports.append(_run_arm(model, options, arm, seed, panel("train"), test, checks, args))
    result = dict(mode=args.mode, model_path=args.model_path, settings=options, verification=verification,
                  verified=all(v["passed"] for v in verification), reports=reports,
                  gate=evaluate_stage0a_gate(reports))
    payload = json.dumps(result, indent=2, allow_nan=False)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    # Tiny CPU smoke spends more time launching a large thread pool than computing.
    if not torch.cuda.is_available():
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    main()
