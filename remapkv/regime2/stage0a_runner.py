"""Train, verify, and score the controlled Stage 0A transfer experiment.

Run with python -m remapkv.regime2.stage0a_runner. Verification defaults to
one 4K held-out oracle pair on local Qwen2.5 weights. Smoke defaults to a tiny
offline fixture. A pilot defaults to seeds 31-33, both lengths, 1,500 updates
at effective batch four, and 1,024 test pairs. Use --arm, --seed, --seq-len
and --out-json for individual shards, then --merge-reports with their paths.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import statistics
import time

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from . import stage0a_benchmark as bench
from .rope_adapter import (
    ARM_NAMES, DEFAULT_LAYERS, LENGTHS, TRAINABLE_ARMS, RopeAdapter,
    adapter_resource_profile, fingerprint_prefix_kv, hash_prefix_kv,
)


def training_loss(output, answer_ids, gold_pages, teacher_logits=None, *,
                  lambda_kl=0.0, lambda_route=0.5):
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
PRODUCTION_ARCHITECTURE = dict(
    model_type="qwen2", num_hidden_layers=28, hidden_size=1536, intermediate_size=8960,
    num_attention_heads=12, num_key_value_heads=2, head_dim=128, max_position_embeddings=32768,
    vocab_size=151936, tie_word_embeddings=True,
)
PRODUCTION_SETTINGS = dict(
    writer_layer=12, page_size=64, top_k=4, local_window=512, adapted_layers=list(range(28)),
)
PILOT_SEEDS = (31, 32, 33)
PHASE_II_SEEDS = {11, 12, 13, 21, 22, 23, 24, 25}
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
        options = dict(writer_layer=1, page_size=32, top_k=1, local_window=64)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        model = Qwen2ForCausalLM.from_pretrained(
            model_path, local_files_only=True, dtype=dtype, attn_implementation="sdpa",
        )
        options = PRODUCTION_SETTINGS.copy()
    options["adapted_layers"] = tuple(range(model.config.num_hidden_layers))
    return model.to(device).requires_grad_(False).eval(), tokenizer, options


def _ids(tokens, device):
    return torch.tensor([tokens], device=device, dtype=torch.long)


def _worlds(pair):
    return pair.control_doc, pair.revision_doc


def _pair_inputs(pair, device):
    control, revision = _worlds(pair)
    end = control.archive_len
    archive = control.prefix_ids[:end]
    if end != revision.archive_len or archive != revision.prefix_ids[:end]:
        raise ValueError("paired prefill requires identical archive tokens")
    return _ids(archive, device), tuple(_ids(w.prefix_ids[end:], device) for w in _worlds(pair))


def _prefilled_worlds(reader, pair, position_ids=None):
    inputs = _pair_inputs(pair, reader.backbone.device)
    return zip(_worlds(pair), reader.prefill_pair(*inputs, position_ids=position_ids), strict=True)


def _profiles(config, layers=DEFAULT_LAYERS):
    profiles = {arm: adapter_resource_profile(config, arm, layers) for arm in TRAINABLE_ARMS}
    ref = profiles["remapkv"]
    static = profiles["attuner_qlora"]
    per_token = all(
        abs(profile[key] - ref[key]) <= .08 * ref[key]
        for profile in profiles.values()
        for key in ("trainable_params", "online_adapter_flops_per_token")
    )
    totals = ref["total_request_adapter_flops"]
    recurrent = all(
        abs(p["total_request_adapter_flops"][s] - totals[s]) <= .08 * totals[s]
        for arm, p in profiles.items() if arm != "attuner_qlora"
        for s in map(str, LENGTHS)
    )
    zero_write = static["static_zero_prefix_write_flops"] and static["prefix_write_flops_per_token"] == 0
    return profiles, per_token and recurrent and zero_write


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
    profiles, parity = _profiles(model.config, dense.adapted_layers)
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
def _verification(model, options, dev, primary, seed, *, verify_decoding=False):
    if model.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(model.device)
    result = _verify_implementations(model, options, dev(0).control_doc, seed)
    oracle = RopeAdapter(model, "oracle_evidence", **options, verify=False).eval()
    sparse = RopeAdapter(model, "sparse_frozen", **options, verify=False).eval()
    dense = RopeAdapter(model, "dense_frozen", **options, verify=False).eval()
    oracle_hits, sparse_hits, dense_hits, stripped_hits = [], [], [], []
    for i in range(primary.count):
        pair = primary(i)
        # Bracket all readers and generated tokens on each cache just once.
        checks = []
        if verify_decoding:
            checks.append(fingerprint_prefix_kv)
            if i == 0:
                checks.append(hash_prefix_kv)
        hits = {oracle: [], sparse: [], dense: []}
        for source, current, scores in ((oracle, pair, hits),
                                        (sparse, bench.strip_evidence_payloads(pair), {sparse: stripped_hits})):
            for world, prefix in _prefilled_worlds(source, current):
                before = [digest(prefix.prefix_kv) for digest in checks]
                for reader, outcomes in scores.items():
                    prediction = _greedy(reader, prefix, world, oracle=reader is oracle)
                    outcomes.append(prediction == world.answer_ids)
                if before != [digest(prefix.prefix_kv) for digest in checks]:
                    raise AssertionError("historical prefix KV mutated")
            del prefix
        oracle_hits.append(all(hits[oracle]))
        sparse_hits.append(all(hits[sparse]))
        dense_hits.append(all(hits[dense]))
    oracle_exact, sparse_exact = statistics.mean(oracle_hits), statistics.mean(sparse_hits)
    result.update(
        implementation_eval_split=dev.split, split=primary.split, oracle_eval_split=primary.split,
        eval_pairs=primary.count, oracle_both_worlds_exact=oracle_exact,
        dense_both_worlds_exact=statistics.mean(dense_hits), sparse_frozen_both_worlds_exact=sparse_exact,
        oracle_competent=oracle_exact >= .85,
        sparse_headroom_ok=_has_headroom(oracle_exact, sparse_exact),
        stripped_exact=statistics.mean(stripped_hits), removal_limit=REMOVAL_LIMIT,
        evidence_removed=statistics.mean(stripped_hits) <= REMOVAL_LIMIT,
        peak_vram_mb=torch.cuda.max_memory_allocated(model.device) / 2**20 if model.device.type == "cuda" else 0,
    )
    result["passed"] = all(result[k] for k in (
        "prefix_kv_immutable", "zero_adapter_equivalent", "resource_parity",
        "oracle_competent", "sparse_headroom_ok", "evidence_removed",
    ))
    return result


def _backward_world(reader, teacher, world, args, prefix=None):
    device = reader.backbone.device
    if prefix is None:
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
    # The backbone is frozen, so a revision cache may span an odd batch boundary.
    revision = None
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        total = 0
        for j in range(args.batch_size):
            index = step * args.batch_size + j
            if index % 2 == 0:
                pair = train(index // 2)
                prefix = None
                if args.batch_size >= 2 and index + 1 < args.steps * args.batch_size:
                    prefix, revision = reader.prefill_pair(*_pair_inputs(pair, reader.backbone.device))
            else:
                prefix, revision = revision, None
            total = total + _backward_world(reader, teacher, _worlds(pair)[index % 2], args, prefix)
            del prefix
        torch.nn.utils.clip_grad_norm_(reader.adapters.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    return (total / args.batch_size).item()


class Panel:
    """Regenerate the same indexed pairs for every arm, independently at each length."""

    def __init__(self, tokenizer, length, split, seed, page_size, count, local_window=None):
        self.tokenizer, self.length, self.split = tokenizer, length, split
        self.seed, self.page_size, self.count = seed * 100_000 + length, page_size, count
        self.local_window = local_window

    def __call__(self, index):
        return bench.make_pair(self.tokenizer, self.length, self.split, self.seed,
                               page_size=self.page_size, local_window=self.local_window, index=index)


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
    immutable, checks = True, 0
    positions = bench.shift_position_ids(torch.arange(test.length, device=device)[None], delta_pos)

    def check_prefix(prefix, before):
        # Bracket the entire lifetime of each cache, outside timing windows.
        nonlocal immutable, checks
        if digest(prefix.prefix_kv) != before:
            immutable = False
        checks += 1

    for index in range(test.count):
        digest = hash_prefix_kv if index == 0 else fingerprint_prefix_kv
        pair = test(index)
        worlds = _worlds(pair)
        hosts, elapsed = _time_call(device, reader.prefill_pair, *_pair_inputs(pair, device))
        prefill_ms += elapsed
        states, digests = [], []
        for prefix in hosts:
            digests.append(digest(prefix.prefix_kv))
            state, elapsed = _time_call(device, reader.build_state, prefix)
            build_ms += elapsed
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
            check_prefix(hosts[side], digests[side])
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
            for side, (world, swapped) in enumerate(_prefilled_worlds(reader, bench.swap_archive_payloads(pair))):
                before = digest(swapped.prefix_kv)
                swap_hits.append(_greedy(reader, swapped, world, states[side]) == world.answer_ids)
                check_prefix(swapped, before)
                del swapped
            results["swapped_payload_paired_exact"].append(all(swap_hits))
            for world, stripped in _prefilled_worlds(reader, bench.strip_evidence_payloads(pair)):
                before = digest(stripped.prefix_kv)
                rebuilt = reader.build_state(stripped)
                results["evidence_removed_exact"].append(_greedy(reader, stripped, world, rebuilt) == world.answer_ids)
                check_prefix(stripped, before)
                del stripped
        translated = []
        for (world, shifted), original in zip(_prefilled_worlds(reader, pair, positions), predictions):
            before = digest(shifted.prefix_kv)
            prediction = _greedy(reader, shifted, world, reader.build_state(shifted))
            check_prefix(shifted, before)
            results["position_prediction_change_rate"].append(prediction != original)
            translated.append(prediction == world.answer_ids)
            position[str(world.query_position + delta_pos)].append(translated[-1])
            del shifted
        results["shifted_both_worlds_exact"].append(all(translated))
    metrics = {k: statistics.mean(v) for k, v in results.items()}
    both = metrics["both_worlds_exact"]
    metrics.update(
        trained_eval_prefix_kv_immutable=immutable and checks > 0, trained_eval_prefix_kv_checks=checks,
        unrelated_degradation_pp=100 * (metrics["unrelated_control_exact"] - metrics["unrelated_revision_exact"]),
        state_shuffle_delta=both - metrics["shuffled_both_worlds_exact"] if remap else None,
        zero_state_delta=both - metrics["zero_both_worlds_exact"] if remap else None,
        delta_pos=delta_pos, position_shift_delta=both - metrics["shifted_both_worlds_exact"],
        by_distance=_strata(distance), by_position=_strata(position),
        prefill_ms=prefill_ms / (2 * test.count), state_build_ms=build_ms / (2 * test.count),
        decode_ms_per_tok=decode_ms / decoded,
    )
    return metrics


def _gate_failure(reason, decision="INVALID"):
    # Keep the original decision/reason API for callers combining partial jobs.
    return dict(decision=decision, reason=reason, reasons=[reason],
                verdict="INVALID" if decision == "INCOMPLETE" else decision)


def _normalize_settings(settings):
    """Canonicalize the in-memory and JSON forms without mutating a shard."""
    if not isinstance(settings, dict):
        return None
    layers = settings.get("adapted_layers")
    if not isinstance(layers, (list, tuple)) or any(type(i) is not int for i in layers):
        return None
    if any(type(settings.get(k)) is not int for k in ("writer_layer", "page_size", "top_k")):
        return None
    window = settings.get("local_window")
    if isinstance(window, dict):
        if (len(window) != len(LENGTHS) or any(type(k) not in (int, str) for k in window)
                or {str(k) for k in window} != set(map(str, LENGTHS))
                or any(type(v) is not int or v != 512 for v in window.values())):
            return None
        window = 512
    if type(window) is not int:
        return None
    return dict(settings, adapted_layers=list(layers), local_window=window)


def _in_range(value, low=0, high=1):
    return type(value) in (int, float) and low <= value <= high and math.isfinite(value)


def _panel_key(record):
    length, seed = record.get("seq_len"), record.get("seed")
    if type(length) is int and type(seed) is int:
        return length, seed


def _has_headroom(oracle, sparse):
    return sparse <= .95 + 1e-12 and oracle - sparse + 1e-12 >= .05


def _verification_evidence_error(v):
    """Check any recorded measurements independently of the pass flags."""
    if "prefix_kv_sha256_before" in v or "prefix_kv_sha256_after" in v:
        before = v.get("prefix_kv_sha256_before")
        if (not isinstance(before, str) or not re.fullmatch("[0-9a-f]{64}", before)
                or v.get("prefix_kv_sha256_after") != before):
            return _gate_failure("inconsistent verification prefix_kv SHA-256")
    if "stripped_exact" in v or "removal_limit" in v:
        stripped, limit = v.get("stripped_exact"), v.get("removal_limit", REMOVAL_LIMIT)
        if (not _in_range(stripped) or not _in_range(limit, 0, REMOVAL_LIMIT + 1e-12)
                or stripped > min(limit, REMOVAL_LIMIT) + 1e-12):
            return _gate_failure("inconsistent verification evidence removal metrics")
    if "zero_adapter_max_abs_diff" in v or "tolerance" in v:
        diffs, tolerance = v.get("zero_adapter_max_abs_diff"), v.get("tolerance")
        if (not _in_range(tolerance, 0, 1e-2 + 1e-12)
                or not isinstance(diffs, dict) or diffs.keys() != {"dense", "sparse"}
                or any(not isinstance(path, dict) or path.keys() != set(TRAINABLE_ARMS)
                       or not all(_in_range(diff, 0, tolerance + 1e-12) for diff in path.values())
                       for path in diffs.values())):
            return _gate_failure("inconsistent verification zero-adapter diff")


def _prefix_check_error(row):
    for check in ("prefix_kv_immutable", "trained_eval_prefix_kv_immutable"):
        if row.get(check) is not True:
            return _gate_failure(f"failed or missing {check}")
    count, pairs = row.get("trained_eval_prefix_kv_checks"), row.get("eval_pairs")
    required = 1
    if type(pairs) is int and pairs > 0:
        required = (8 if row.get("arm") == "remapkv" else 4) * pairs
    if type(count) is not int or count < required:
        return _gate_failure("insufficient or invalid trained_eval_prefix_kv_checks")


def _verified(reports, verification):
    # Verify-only runs have no report rows. The implementation checks still
    # apply, independently of eligibility for a full pilot decision.
    return (bool(verification)
            and all(v.get("passed") is True and not _verification_evidence_error(v) for v in verification)
            and all(not _prefix_check_error(r) for r in reports))


def _verification_error(reports, verification):
    if (not isinstance(verification, (list, tuple)) or not verification
            or not all(isinstance(v, dict) for v in verification)):
        return _gate_failure("missing or empty verification records")
    panels = defaultdict(list)
    for row in reports:
        panels[_panel_key(row)].append(row)
    covered = set()
    for v in verification:
        panel = _panel_key(v)
        if panel is None or panel not in panels:
            return _gate_failure("invalid or unmatched verification panel")
        covered.add(panel)
        error = _verification_evidence_error(v)
        if error:
            return error
        for check in ("prefix_kv_immutable", "zero_adapter_equivalent", "resource_parity", "evidence_removed"):
            if v.get(check) is not True:
                return _gate_failure(f"failed or missing verification {check}")
        if (v.get("oracle_eval_split") != "test" or type(v.get("eval_pairs")) is not int
                or v["eval_pairs"] != 1024):
            return _gate_failure("verification requires 1024 held-out test pairs")
        oracle, sparse = v.get("oracle_both_worlds_exact"), v.get("sparse_frozen_both_worlds_exact")
        if not _in_range(oracle) or not _in_range(sparse):
            return _gate_failure("missing or invalid verification accuracies")
        for row in panels[panel]:
            reported = row.get("oracle_both_worlds_exact")
            if not _in_range(reported) or abs(reported - oracle) > 1e-12:
                return _gate_failure("inconsistent oracle_both_worlds_exact across verification and reports")
    if covered != panels.keys():
        return _gate_failure("missing verification coverage for pilot panels")

    # A diagnostic failure also clears 'passed'. Classify it only after every
    # record (including repeated panels from different arms) passes protocol checks.
    for v in verification:
        oracle = v["oracle_both_worlds_exact"]
        if v.get("oracle_competent") is not True or oracle < .85:
            return _gate_failure("insufficient oracle competence", "DIAGNOSTICALLY_INADEQUATE")
        if v.get("sparse_headroom_ok") is not True or not _has_headroom(oracle, v["sparse_frozen_both_worlds_exact"]):
            return _gate_failure("insufficient sparse headroom", "DIAGNOSTICALLY_INADEQUATE")
    if any(v.get("passed") is not True for v in verification):
        return _gate_failure("verification passed flag is false")


def _consistency_error(row, require_pilot_eligibility):
    """Check measured marginals and derived metrics for every reported arm."""
    if ("unrelated_control_exact" in row or "unrelated_revision_exact" in row
            or (require_pilot_eligibility and row["arm"] == "remapkv")):
        control, revision = row.get("unrelated_control_exact"), row.get("unrelated_revision_exact")
        if not _in_range(control) or not _in_range(revision):
            return _gate_failure("inconsistent unrelated preservation metrics")
        if "unrelated_degradation_pp" in row:
            degradation = row["unrelated_degradation_pp"]
            if not _in_range(degradation, -100, 100) or abs(100 * (control - revision) - degradation) > 1e-9:
                return _gate_failure("inconsistent unrelated preservation metrics")
    if "control_exact" in row or "revision_exact" in row:
        control, revision, both = (row.get(k) for k in ("control_exact", "revision_exact", "both_worlds_exact"))
        if (not all(_in_range(v) for v in (control, revision, both))
                or not control + revision - 1 - 1e-12 <= both <= min(control, revision) + 1e-12):
            return _gate_failure("inconsistent control/revision/both_worlds_exact")


def _pilot_error(row, first):
    """Validate a pilot row before comparing any experimental outcomes."""
    locked = dict(mode="pilot", split="test", steps=1500, batch_size=4, eval_pairs=1024)
    for key, expected in locked.items():
        if type(row.get(key)) is not type(expected):
            return _gate_failure(f"missing or invalid {key}")
        if row[key] != expected:
            return _gate_failure(f"locked pilot requires {key}={expected}", "INCOMPLETE")
    if row.get("oracle_eval_split") != "test":
        return _gate_failure("oracle_eval_split must be the held-out test panel")
    if row.get("production_model") is not True or row.get("model_architecture") != PRODUCTION_ARCHITECTURE:
        return _gate_failure("missing or invalid production model_architecture")
    path = row.get("model_path")
    if not isinstance(path, str) or not path.strip() or path == "tiny":
        return _gate_failure("missing or invalid model_path")
    if row.get("dtype") not in ("bf16", "fp32"):
        return _gate_failure("missing or invalid dtype")
    for key in ("lr", "lambda_kl", "lambda_route"):
        value = row.get(key)
        if type(value) not in (int, float) or not 0 <= value < math.inf or (key != "lambda_kl" and value == 0):
            return _gate_failure(f"missing or invalid {key}")
    for key in ("model_path", "dtype", "lr", "lambda_kl", "lambda_route"):
        if row[key] != first.get(key):
            return _gate_failure(f"unmatched {key}")


def evaluate_stage0a_gate(reports, *, require_pilot_eligibility=True, verification=None, settings=None):
    """Apply §4.1 to final-checkpoint rows. Rates are fractions, margins are pp.

    Missing cells, shortened budgets, synthetic models or unmatched seed sets
    cannot establish a GO or a scientific STOP. Compare seed means, never
    pooled individual answers. Disabling pilot eligibility is for diagnostics
    only and still needs paired observations for the confidence interval.
    """
    if require_pilot_eligibility and settings is not None and _normalize_settings(settings) != PRODUCTION_SETTINGS:
        return _gate_failure("missing or non-production reader settings")
    reports = list(reports or ())
    rows = {}
    seen = set()
    inadequate_headroom = False
    for r in reports:
        if not isinstance(r, dict) or r.get("arm") not in ARM_NAMES:
            return _gate_failure("missing or invalid arm")
        for field in ("seq_len", "seed"):
            if type(r.get(field)) is not int:
                return _gate_failure(f"missing or invalid {field}")
        key = r["seq_len"], r["seed"], r["arm"]
        if key in seen:
            return _gate_failure("duplicate arm, length and seed")
        seen.add(key)
        error = _prefix_check_error(r) or _consistency_error(r, require_pilot_eligibility)
        if error:
            return error
        if require_pilot_eligibility:
            if "reader_settings" in r and _normalize_settings(r["reader_settings"]) != PRODUCTION_SETTINGS:
                return _gate_failure("missing or non-production reader settings")
            if "sparse_headroom_ok" in r and r["sparse_headroom_ok"] is not True:
                inadequate_headroom = True
            if "sparse_frozen_both_worlds_exact" in r:
                oracle, sparse = r.get("oracle_both_worlds_exact"), r["sparse_frozen_both_worlds_exact"]
                if not _in_range(oracle) or not _in_range(sparse):
                    return _gate_failure("missing or invalid sparse headroom accuracies")
                if not _has_headroom(oracle, sparse):
                    inadequate_headroom = True
        if r["arm"] not in TRAINABLE_ARMS:
            continue
        rows[key] = r
    if require_pilot_eligibility and verification is not None:
        error = _verification_error(reports, verification)
        if error:
            return error
    seeds = sorted({seed for _, seed, _ in rows})
    if require_pilot_eligibility and PHASE_II_SEEDS.intersection(seeds):
        return _gate_failure("training seeds overlap Phase-II seeds")
    minimum = 3 if require_pilot_eligibility else 2
    required = {(length, seed, a) for length in LENGTHS for seed in seeds for a in TRAINABLE_ARMS}
    if len(seeds) < minimum or set(rows) != required:
        return _gate_failure(f"need at least {minimum} paired seeds, both lengths and all four adapters",
                             "INCOMPLETE")
    first = next(iter(rows.values()))
    for r in rows.values():
        if require_pilot_eligibility:
            error = _pilot_error(r, first)
            if error:
                return error
        for check in ("zero_adapter_equivalent", "resource_parity"):
            if r.get(check) is not True:
                return _gate_failure(f"failed or missing {check}")
        ranges = {"both_worlds_exact": (0, 1), "oracle_both_worlds_exact": (0, 1)}
        if r["arm"] == "remapkv":
            ranges.update(evidence_removed_exact=(0, 1), swapped_payload_paired_exact=(0, 1),
                          state_shuffle_delta=(-1, 1), unrelated_degradation_pp=(-100, 100))
            if r["seq_len"] == 16384:
                ranges["zero_state_delta"] = (-1, 1)
        for field, (low, high) in ranges.items():
            if not _in_range(r.get(field), low, high):
                decision = "STOP" if field == "zero_state_delta" else "INVALID"
                return _gate_failure(f"missing or invalid {field}", decision)
        # A stale derived delta must not hide a contradictory measured score.
        for score, delta in (("zero_both_worlds_exact", "zero_state_delta"),
                             ("shuffled_both_worlds_exact", "state_shuffle_delta")):
            if score in r and delta in ranges:
                value = r[score]
                if (not _in_range(value) or
                        abs(r["both_worlds_exact"] - value - r[delta]) > 1e-12):
                    return _gate_failure(f"inconsistent {score} and {delta}", "STOP")
    if inadequate_headroom:
        return _gate_failure("insufficient sparse headroom", "DIAGNOSTICALLY_INADEQUATE")

    from scipy.stats import t
    critical = float(t.ppf(.975, df=len(seeds) - 1))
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
        checks[f"oracle_{label}"] = all(
            min(column(a, "oracle_both_worlds_exact")) >= .85 for a in TRAINABLE_ARMS
        )
        checks[f"headroom_{label}"] = ceiling <= .95 + 1e-12
        for arm in COMPETITORS:
            paired = [100 * (r - c) for r, c in zip(reference, accuracy(arm))]
            advantage = statistics.mean(paired)
            lower = advantage - critical * statistics.stdev(paired) / math.sqrt(len(seeds))
            comparisons[arm] = dict(advantage_pp=advantage, paired_95_lower_pp=lower)
            checks[f"advantage_{arm}_{label}"] = advantage + 1e-10 >= (3 if length == 16384 else 0)
            if length == 16384:
                checks[f"direction_{arm}"] = lower > 0
        # The observed advantage is against the best matched competitor here.
        gain = statistics.mean(reference) - ceiling
        shuffle = average("state_shuffle_delta")
        checks[f"state_{label}"] = gain <= 0 or shuffle + 1e-12 >= .5 * gain
        if length == 16384:
            checks[f"zero_state_{label}"] = average("zero_state_delta") + 1e-12 >= .5 * gain
        checks[f"unrelated_{label}"] = average("unrelated_degradation_pp") <= 2 + 1e-10
        checks[f"evidence_{label}"] = max(column("remapkv", "evidence_removed_exact")) <= REMOVAL_LIMIT
        checks[f"swapped_payload_{label}"] = all(
            swapped + 1e-12 >= .85 * original
            for swapped, original in zip(column("remapkv", "swapped_payload_paired_exact"), reference)
        )
        details[label] = dict(comparisons=comparisons, headroom_pp=100 * (1 - ceiling),
                              unrelated_degradation_pp=average("unrelated_degradation_pp"),
                              state_shuffle_delta_pp=100 * shuffle,
                              swapped_payload_paired_exact=average("swapped_payload_paired_exact"),
                              evidence_removed_exact=average("evidence_removed_exact"))
        if length == 16384:
            details[label]["zero_state_delta_pp"] = 100 * average("zero_state_delta")
    if any(not value for name, value in checks.items() if name.startswith(("oracle_", "headroom_"))):
        decision = "DIAGNOSTICALLY_INADEQUATE"
    else:
        decision = "GO" if all(checks.values()) else "STOP"
    return dict(decision=decision, verdict=decision, reasons=[k for k, passed in checks.items() if not passed],
                seeds=seeds, checks=checks, lengths=details, removal_limit=REMOVAL_LIMIT)


def _arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("verify-only", "smoke", "pilot"):
        mode.add_argument("--" + name, dest="mode", action="store_const", const=name)
    mode.add_argument("--merge-reports", type=Path, nargs="+", metavar="SHARD")
    parser.add_argument("--model-path", help="Local Qwen2.5 directory, or 'tiny' for offline smoke")
    parser.add_argument("--arm", nargs="+", choices=(*ARM_NAMES[:-1], "all"))
    parser.add_argument("--seed", nargs="+", type=int)
    parser.add_argument("--seq-len", nargs="+", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int, help="Effective batch in worlds, accumulated one at a time")
    parser.add_argument("--eval-pairs", type=int)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lambda-kl", type=float, default=0.)
    parser.add_argument("--lambda-route", type=float, default=.5)
    parser.add_argument("--delta-pos", type=int, default=128)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=("bf16", "fp32"))
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args(argv)
    if args.merge_reports:
        return args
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
    teacher = RopeAdapter(model, "dense_frozen", **options).eval() if args.lambda_kl else None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    last_loss = _train(reader, teacher, train, args)
    before = _gpu_exclusive(device)
    metrics = _evaluate(reader, test, args.delta_pos)
    after = _gpu_exclusive(device)
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0
    cfg = model.config
    architecture = {key: getattr(cfg, key, None) for key in PRODUCTION_ARCHITECTURE}
    architecture["head_dim"] = architecture["head_dim"] or cfg.hidden_size // cfg.num_attention_heads
    production = args.model_path != "tiny" and architecture == PRODUCTION_ARCHITECTURE
    return dict(
        mode=args.mode, model_path=args.model_path, production_model=production, model_architecture=architecture,
        device=str(device), dtype=args.dtype, arm=arm, seed=seed, seq_len=test.length, split=test.split,
        steps=args.steps if arm in TRAINABLE_ARMS else 0, batch_size=args.batch_size,
        eval_pairs=test.count, lr=args.lr, lambda_kl=args.lambda_kl, lambda_route=args.lambda_route,
        last_train_loss=last_loss, adapter_resources=reader.adapter_resource_profile(), reader_settings=options,
        peak_vram_mb=peak, gpu_exclusive_samples=[before, after],
        prefix_kv_immutable=checks["prefix_kv_immutable"] and metrics["trained_eval_prefix_kv_immutable"],
        **{k: checks[k] for k in ("zero_adapter_equivalent", "resource_parity", "oracle_eval_split",
                                   "oracle_both_worlds_exact", "sparse_frozen_both_worlds_exact",
                                   "sparse_headroom_ok")},
        **metrics,
    )


def _run(args):
    torch.manual_seed(0)  # Keep the random fixture identical across adapter seeds.
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    model, tokenizer, defaults = _load(args.model_path, args.device, dtype)
    windows = {length: bench.default_local_window(length) for length in args.seq_len}
    reports, verification = [], []
    for length in args.seq_len:
        options = dict(defaults, local_window=windows[length])
        for seed in args.seed:
            def panel(split):
                return Panel(tokenizer, length, split, seed, options["page_size"], args.eval_pairs,
                             options["local_window"])

            dev = panel("dev")
            test = dev if args.mode == "smoke" else panel("test")
            if length + args.delta_pos + len(dev(0).control_doc.question_ids) + 4 > model.config.max_position_embeddings:
                raise ValueError("shifted sequence exceeds the model context")
            checks = _verification(model, options, dev, test, seed, verify_decoding=args.mode == "verify-only")
            verification.append(dict(seq_len=length, seed=seed, **checks))
            if args.mode == "verify-only":
                continue
            if not all(checks[k] for k in ("prefix_kv_immutable", "zero_adapter_equivalent", "resource_parity")):
                raise RuntimeError("implementation verification failed before training")
            for arm in args.arm:
                reports.append(_run_arm(model, options, arm, seed, panel("train"), test, checks, args))
    verified = _verified(reports, verification)
    settings = options if len(set(windows.values())) == 1 else dict(defaults, local_window=windows)
    gate = evaluate_stage0a_gate(reports, verification=verification, settings=settings)
    if not verified and gate.get("decision") == "GO":
        gate = _gate_failure("unverified pilot metadata", "INVALID")
    return dict(mode=args.mode, model_path=args.model_path, settings=settings, verification=verification,
                verified=verified, reports=reports, gate=gate)


def _merge_reports(paths):
    """Apply the same pilot gate to shard rows without loading a model."""
    def invalid(reason):
        return dict(mode="merge-reports", settings=None, reports=[], verified=False, verification=[],
                    gate=_gate_failure(reason))

    def finite_float(raw):
        # Never echo a non-finite JSON number into main's strict JSON output.
        number = float(raw)
        if not math.isfinite(number):
            raise ValueError("non-finite JSON number")
        return number

    def no_duplicates(pairs):
        result = {}
        for k, value in pairs:
            if k in result:
                raise ValueError(f"duplicate JSON key {k!r}")
            result[k] = value
        return result

    shards, settings = [], None
    for path in paths or ():
        try:
            shard = json.loads(Path(path).read_text(encoding="utf-8"),
                               parse_float=finite_float, parse_constant=finite_float,
                               object_pairs_hook=no_duplicates)
        except (OSError, TypeError, ValueError, RecursionError) as exc:
            return invalid(f"cannot read shard {path}: {exc}")
        if not isinstance(shard, dict):
            return invalid(f"expected a shard object in {path}")
        current = _normalize_settings(shard.get("settings"))
        if current is None:
            return invalid(f"missing or invalid settings in {path}")
        if settings is not None and current != settings:
            return invalid(f"mismatched reader settings in {path}")
        settings = current
        if type(shard.get("verified")) is not bool:
            return invalid(f"missing or invalid verified flag in {path}")
        for key in ("reports", "verification"):
            records = shard.get(key)
            if not isinstance(records, list) or not records or not all(isinstance(r, dict) for r in records):
                return invalid(f"missing, empty or invalid {key} in {path}")
        # Another arm's verification for the same panel cannot cover a missing
        # or unrelated record in this shard.
        panels = {_panel_key(r) for r in shard["reports"]}
        if None in panels or panels != {_panel_key(v) for v in shard["verification"]}:
            return invalid(f"invalid verification coverage in {path}")
        shards.append(shard)
    if not shards:
        return invalid("no report shards supplied")
    reports = [row for shard in shards for row in shard["reports"]]
    verification = [v for shard in shards for v in shard["verification"]]
    verified = all(s["verified"] is True for s in shards) and _verified(reports, verification)
    gate = evaluate_stage0a_gate(reports, verification=verification, settings=settings)
    if not verified and gate.get("decision") == "GO":
        gate = _gate_failure("unverified shard metadata")
    return dict(mode="merge-reports", settings=settings, reports=reports,
                verified=verified, verification=verification, gate=gate)


def main(argv=None):
    args = _arguments(argv)
    result = _merge_reports(args.merge_reports) if args.merge_reports else _run(args)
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
