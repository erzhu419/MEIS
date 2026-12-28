"""Train, verify, and score the controlled Stage 0A transfer experiment.

Run with python -m remapkv.regime2.stage0a_runner. Verification defaults to
one 4K held-out oracle pair on local Qwen2.5 weights. Smoke defaults to a tiny
offline fixture. A pilot defaults to seeds 31-33, both lengths, 1,500 updates
at effective batch four, and 1,024 test pairs. Use --arm, --seed, --seq-len
and --out-json for individual shards, then --merge-reports with their paths.

For the v5.2.1 screen run --smoke --arm remapkv_hybrid --seed 78 --seq-len
4096 --steps 250 --batch-size 4 --eval-pairs 64 --lr .001 --model-path PATH
with each combination of --directive-kv retained/evicted and --writer-gate
hard/smooth. Use --arm remapkv_hybrid attuner_qlora in one evicted run
for the integrity control. Merge the five rows for the joint screen_gate.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace
import json
import math
from pathlib import Path
import random
import re
import statistics
import time

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from . import stage0a_benchmark as bench
from .rope_adapter import (
    ARM_NAMES, BLOCK, DEFAULT_LAYERS, LENGTHS, STATEFUL_QUERY_ARMS, TRAINABLE_ARMS, RopeAdapter, State,
    adapter_resource_profile, fingerprint_prefix_kv, hash_prefix_kv,
)


def training_loss(output, answer_ids, gold_pages, teacher_logits=None, *,
                  lambda_kl=0.0, lambda_route=0.5, route_margin=0.25, route_layers=None,
                  eligible_remote_pages=None, top_k=4):
    """Supervise answer predictions and late-layer inclusion in the remote top K.

    An integer eligibility bound denotes the exclusive end of pages [1, n_remote).
    Explicit sequences instead list the eligible page IDs.
    """
    n = answer_ids.size(1)
    logits = output.logits[:, -n:].float()
    loss = F.cross_entropy(logits.flatten(0, 1), answer_ids.flatten())
    if lambda_kl:
        if teacher_logits is None:
            raise ValueError("KL requires a frozen dense teacher")
        teacher = teacher_logits[:, -n:].detach().float().softmax(-1)
        kl = F.kl_div(logits.log_softmax(-1), teacher, reduction="none").sum(-1).mean()
        loss = loss + lambda_kl * kl
    if not lambda_route:
        return loss
    layers = sorted(output.page_scores)[-8:] if route_layers is None else list(route_layers)
    if not layers or top_k < 1:
        raise ValueError("routing requires adapted layers and a positive top_k")
    scores = torch.stack([output.page_scores[i][:, :, -n:] for i in layers], dim=1).float()
    limit = getattr(output, "n_remote", None)
    if limit is None:
        limit = scores.size(-1)
    pages = limit if eligible_remote_pages is None else eligible_remote_pages
    excluded = getattr(output, "excluded_pages", None)
    if isinstance(pages, int):
        if not 1 <= pages <= limit:
            raise ValueError("invalid eligible remote page bound")
        if excluded is not None:
            pages = torch.arange(1, pages, device=scores.device)
    if isinstance(pages, int):
        eligible = scores[..., 1:pages]
        gold = gold_pages - 1
    else:
        pages = torch.as_tensor(pages, device=scores.device)
        if pages.ndim != 1:
            raise ValueError("expected a vector of eligible pages")
        if pages.dtype == torch.bool:
            pages = pages.nonzero().flatten()
        pages = pages.long().unique()
        if ((pages < 1) | (pages >= limit)).any():
            raise ValueError("sink and local pages are ineligible")
        if excluded is not None:
            pages = pages[~torch.isin(pages, torch.as_tensor(excluded, device=pages.device))]
        eligible = scores.index_select(-1, pages)
        matches = gold_pages[:, None] == pages
        if not matches.any(-1).all():
            raise ValueError("gold must be an eligible remote page")
        gold = matches.long().argmax(-1)
    # Gather on the restricted scores so an ineligible label cannot silently
    # participate in the margin. A sole eligible page has no competitor.
    index = gold[:, None, None, None, None].expand(*eligible.shape[:-1], 1)
    target = eligible.gather(-1, index).squeeze(-1)
    k = min(top_k, eligible.size(-1) - 1)
    if not k:
        return loss
    competing = eligible.scatter(-1, index, -torch.inf)
    kth = competing.topk(k, dim=-1).values[..., -1]
    return loss + lambda_route * F.relu(route_margin + kth - target).mean()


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
COMPETITORS = tuple(a for a in TRAINABLE_ARMS if a not in STATEFUL_QUERY_ARMS)
ORACLE_METRICS = ("oracle_both_worlds_exact", "assisted_oracle_both_worlds_exact",
                  "composition_oracle_both_worlds_exact", "unrelated_composition_oracle_exact")
FROZEN_METRICS = ("sparse_frozen_both_worlds_exact", "dense_frozen_both_worlds_exact",
                  "sparse_frozen_unrelated_exact", "dense_frozen_unrelated_exact")
# Exact free generation from a large random codebook. Allow 1 percentage
# point above the effectively zero floor, applied to individual answers.
REMOVAL_LIMIT = 0.01
EVICTED_INVARIANTS = ("evicted_kv_identical_across_worlds", "evicted_directive_page_excluded",
                      "evicted_writer_redacted_no_answer_codes", "evicted_common_future_identical")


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


def _hosts(reader, pair, tokenizer, evicted, position_ids=None, *, fixed_state=False):
    """Every evicted call shares a single neutral decoder cache, including interventions."""
    if not evicted:
        return reader.prefill_pair(*_pair_inputs(pair, reader.backbone.device), position_ids=position_ids)
    c, r = _worlds(pair)
    if (c.question_ids != r.question_ids or c.unrelated_question_ids != r.unrelated_question_ids
            or c.directive_page != r.directive_page or c.answer_ids == r.answer_ids):
        raise AssertionError("eviction requires matched prompts and masks with distinct answers")
    if fixed_state:
        safe = bench.make_neutral_directive_pair(pair, tokenizer)
        host = reader.prefill(_ids(safe.control_doc.prefix_ids, reader.backbone.device), position_ids)
        return host, host
    # The adapter checks writer redaction and exact common-future splicing.
    host, left, right = reader.prefill_evicted_pair(pair, tokenizer, position_ids=position_ids)
    return replace(host, writer_hidden=left), replace(host, writer_hidden=right)


def _check_exclusion(output, directive_page, pending=None):
    """Check actual sparse selections for all heads, queries, and routed layers."""
    if output.page_scores:
        if output.selected_pages.keys() != output.page_scores.keys():
            raise AssertionError("missing selected pages for an audited layer")
        selected = [x.flatten() for x in output.selected_pages.values()]
        if pending is not None:
            pending.extend(selected)
        elif (torch.cat(selected) == directive_page).any():
            raise AssertionError("evicted directive entered top-k")


def _profiles(config, layers=DEFAULT_LAYERS, block_size=BLOCK):
    profiles = {arm: adapter_resource_profile(config, arm, layers, block_size=block_size)
                for arm in TRAINABLE_ARMS}
    ref = profiles["remapkv"]
    static = profiles["attuner_qlora"]
    per_token = all(
        abs(profile[key] - ref[key]) <= .08 * ref[key]
        for profile in profiles.values()
        for key in ("trainable_params", "online_adapter_flops_per_token")
    )
    totals = ref["total_request_adapter_flops"]
    # Isolate the recurrent transitions from learned token scoring. Report
    # the full request budget separately and enforce it for pilot decisions.
    recurrent = all(
        abs(p["total_request_adapter_flops"][s] - int(s) * p["pool_score_flops_per_token"]
            - totals[s]) <= .08 * totals[s]
        for arm, p in profiles.items() if arm != "attuner_qlora"
        for s in map(str, LENGTHS)
    )
    zero_write = static["static_zero_prefix_write_flops"] and static["prefix_write_flops_per_token"] == 0
    return profiles, per_token and recurrent and zero_write


def _request_parity(profiles):
    ref = profiles["remapkv"]["total_request_adapter_flops"]
    return {
        arm: all(abs(profile["total_request_adapter_flops"][s] - total) <= .08 * total
                 for s, total in ref.items())
        for arm, profile in profiles.items() if arm != "attuner_qlora"
    }


@torch.no_grad()
def _verify_implementations(model, options, world, seed, writer_gate="hard", block_size=BLOCK):
    """Hash before/after every checked call, including the oracle-only path."""
    def reader(arm, dense=False):
        torch.manual_seed(seed)
        return RopeAdapter(model, arm, **options, verify=True, dense_reference=dense,
                           writer_gate=writer_gate, block_size=block_size).eval()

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
    reader("oracle_evidence")(prefix, question, oracle_pages=_oracle_pages(world, "copy", device))
    end = hash_prefix_kv(prefix.prefix_kv)
    tolerance = 1e-5 if model.dtype == torch.float32 else 1e-2
    profiles, parity = _profiles(model.config, dense.adapted_layers, block_size)
    return dict(
        writer_block_size=block_size,
        prefix_kv_sha256_before=start, prefix_kv_sha256_after=end, prefix_kv_immutable=start == end,
        zero_adapter_max_abs_diff=differences, tolerance=tolerance,
        zero_adapter_equivalent=all(d <= tolerance for path in differences.values() for d in path.values()),
        resource_profiles=profiles, resource_parity=parity, request_parity_by_arm=_request_parity(profiles),
    )


def _oracle_pages(world, oracle, device):
    if not oracle:
        return None
    if oracle is True or oracle == "copy":
        return _ids((world.directive_page, world.gold_page), device)
    if oracle == "composition":
        return _ids((world.directive_page, *world.candidate_pages), device)
    if oracle == "unrelated_composition":
        return _ids((world.init_page, *world.unrelated_candidate_pages), device)
    if oracle == "assisted":
        distractors = [p for p in world.archive_record_pages if p not in world.candidate_pages]
        # Packed smoke fixtures can colocate all records on the three candidate pages.
        if len(distractors) < 2:
            distractors.extend(p for p in world.candidate_pages if p != world.gold_page)
        return _ids((world.directive_page, world.gold_page, *distractors[:2]), device)
    raise ValueError(f"unknown oracle {oracle}")


def _record_trace(output, trace):
    trace["logits"] = output.logits[:, -1].float()
    chosen = torch.stack([s[:, :, -1] for s in output.selected_pages.values()])
    trace["pages"] = chosen.sort(dim=-1).values


@torch.no_grad()
def _greedy(reader, prefix, world, state=None, *, unrelated=False, override=None, oracle=False, trace=None,
            exact_only=False, excluded_pages=None):
    """Decode greedily. Verification can stop at the first irreversible mismatch."""
    device = prefix.writer_hidden.device
    ids = _ids(world.unrelated_question_ids if unrelated else world.question_ids, device)
    pages = _oracle_pages(world, oracle, device)
    kv, generated, selected = None, [], []
    answer = world.unrelated_answer_ids if unrelated else world.answer_ids
    for expected in answer:
        output = reader(prefix, ids, state=state, online_kv=kv, logits_to_keep=1,
                        oracle_pages=pages, state_override=override, excluded_pages=excluded_pages)
        if excluded_pages is not None:
            _check_exclusion(output, world.directive_page, selected)
        if trace is not None and not generated:
            _record_trace(output, trace)
        ids = output.logits[:, -1].argmax(-1, keepdim=True)
        generated.append(ids)
        # Never short-circuit intervention traces, which require all four
        # generated tokens even when the first prediction is already wrong.
        if exact_only and ids.item() != expected:
            break
        kv = output.online_kv
    # Synchronize the page audit once for the whole generated answer.
    if selected and (torch.cat(selected) == world.directive_page).any():
        raise AssertionError("evicted directive entered top-k")
    return tuple(torch.cat(generated, dim=1)[0].tolist())


@torch.no_grad()
def _verification(model, options, dev, primary, seed, *, verify_decoding=False, writer_gate="hard",
                  block_size=BLOCK):
    if model.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(model.device)
    result = _verify_implementations(model, options, dev(0).control_doc, seed, writer_gate, block_size)
    options = dict(options, block_size=block_size)
    oracle = RopeAdapter(model, "oracle_evidence", **options, verify=False).eval()
    sparse = RopeAdapter(model, "sparse_frozen", **options, verify=False).eval()
    dense = RopeAdapter(model, "dense_frozen", **options, verify=False).eval()
    results = defaultdict(list)
    tests = (
        (ORACLE_METRICS[0], oracle, dict(oracle=True)),
        (ORACLE_METRICS[1], oracle, dict(oracle="assisted")),
        (ORACLE_METRICS[2], oracle, dict(oracle="composition")),
        (ORACLE_METRICS[3], oracle, dict(oracle="unrelated_composition", unrelated=True)),
        (FROZEN_METRICS[0], sparse, {}),
        (FROZEN_METRICS[1], dense, {}),
        (FROZEN_METRICS[2], sparse, dict(unrelated=True)),
        (FROZEN_METRICS[3], dense, dict(unrelated=True)),
    )
    for i in range(primary.count):
        pair = primary(i)
        # Bracket all readers and generated tokens on each cache just once.
        checks = []
        if verify_decoding:
            checks.append(fingerprint_prefix_kv)
            if i == 0:
                checks.append(hash_prefix_kv)
        hits = defaultdict(list)
        for current, readers in ((pair, tests),
                                 (bench.strip_evidence_payloads(pair), (("stripped_exact", sparse, {}),))):
            for world, prefix in _prefilled_worlds(sparse, current):
                before = [digest(prefix.prefix_kv) for digest in checks]
                for key, reader, kwargs in readers:
                    answer = world.unrelated_answer_ids if kwargs.get("unrelated") else world.answer_ids
                    hits[key].append(_greedy(reader, prefix, world, exact_only=True, **kwargs) == answer)
                if before != [digest(prefix.prefix_kv) for digest in checks]:
                    raise AssertionError("historical prefix KV mutated")
            del prefix
        for key, outcomes in hits.items():
            if key.endswith("_both_worlds_exact"):
                results[key].append(all(outcomes))
            else:
                results[key].extend(outcomes)
    result.update({key: statistics.mean(values) for key, values in results.items()})
    oracle_exact = result["oracle_both_worlds_exact"]
    sparse_exact = result["sparse_frozen_both_worlds_exact"]
    result.update(
        implementation_eval_split=dev.split, split=primary.split, oracle_eval_split=primary.split,
        oracle_directive_kv="retained", writer_gate=writer_gate,
        eval_pairs=primary.count, dense_both_worlds_exact=result["dense_frozen_both_worlds_exact"],
        oracle_competent=oracle_exact >= .85,
        composition_competent=result["composition_oracle_both_worlds_exact"] >= .60,
        sparse_headroom_ok=_has_headroom(oracle_exact, sparse_exact),
        removal_limit=REMOVAL_LIMIT, evidence_removed=result["stripped_exact"] <= REMOVAL_LIMIT,
        peak_vram_mb=torch.cuda.max_memory_allocated(model.device) / 2**20 if model.device.type == "cuda" else 0,
    )
    result["passed"] = all(result[k] for k in (
        "prefix_kv_immutable", "zero_adapter_equivalent", "resource_parity",
        "oracle_competent", "composition_competent", "sparse_headroom_ok", "evidence_removed",
    ))
    return result


def _backward_world(reader, teacher, world, args, prefix=None):
    device = reader.backbone.device
    excluded = (world.directive_page,) if args.directive_kv == "evicted" else None
    if prefix is None:
        if excluded:
            raise ValueError("evicted training requires a paired neutral prefill")
        prefix = reader.prefill(_ids(world.prefix_ids, device))
    remote = max(0, len(world.prefix_ids) - reader.local_window)
    n_remote = (remote + reader.page_size - 1) // reader.page_size
    weight = args.preserve_weight

    def backward(question, answer, page, scale):
        # Each call builds a fresh writer/online graph over the same frozen
        # tensors. Release it before starting the next supervision pass.
        prompt = _ids(question + answer[:-1], device)
        gold = torch.tensor([page], device=device)
        with torch.no_grad():
            target = (teacher(prefix, prompt, logits_to_keep=len(answer), excluded_pages=excluded).logits
                      if args.lambda_kl else None)
        output = reader(prefix, prompt, logits_to_keep=len(answer), excluded_pages=excluded)
        if excluded:
            _check_exclusion(output, world.directive_page)
        loss = scale * training_loss(
            output, _ids(answer, device), gold, target, lambda_kl=args.lambda_kl,
            lambda_route=args.lambda_route, route_margin=args.route_margin,
            eligible_remote_pages=n_remote, top_k=reader.top_k,
        )
        (loss / args.batch_size).backward()
        return loss.detach()

    total = 0
    if weight < 1:
        total = backward(world.question_ids, world.answer_ids, world.gold_page, 1 - weight)
    if weight:
        total = total + backward(world.unrelated_question_ids, world.unrelated_answer_ids,
                                 world.unrelated_gold_page, weight)
    return total


def _grad_norm(module):
    if module is None:
        return 0.
    norms = [p.grad.detach().norm() for p in module.parameters() if p.grad is not None]
    return torch.stack(norms).norm().item() if norms else 0.


def _paired_loss_floor(preserve_weight):
    # One unpredictable digit in four. Allow 1e-6 for FP32 rounding.
    return (1 - preserve_weight) * math.log(2) / 4 - 1e-6


def _train(reader, teacher, train, args, dev=None):
    """Accumulate one world at a time. Consecutive examples form a balanced pair."""
    if reader.arm not in TRAINABLE_ARMS:
        return None, [], None
    evicted = getattr(args, "directive_kv", "retained") == "evicted"
    integrity = evicted and reader.arm == "attuner_qlora"
    if integrity and args.steps and args.batch_size % 2:
        raise ValueError("evicted C0 requires complete paired batches (even --batch-size)")
    log_steps = {0, 1, 5, 10, 25, 50, 100, args.steps}
    trajectory = []
    if dev is not None:
        trajectory.append(_probe(reader, dev, evicted, 0))
    if not args.steps:
        return None, trajectory, None
    reader.train()
    optimizer = torch.optim.AdamW(reader.adapters.parameters(), lr=args.lr)
    order = list(range((args.steps * args.batch_size + 1) // 2))
    random.Random(f"presentation/{train.seed}/{train.length}").shuffle(order)
    # The backbone is frozen, so a revision cache may span an odd batch boundary.
    revision = None
    window, paired_losses = [], []
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        total = 0
        for j in range(args.batch_size):
            index = (step - 1) * args.batch_size + j
            if index % 2 == 0:
                pair = train(order[index // 2])
                prefix = None
                if evicted or (args.batch_size >= 2 and index + 1 < args.steps * args.batch_size):
                    prefix, revision = _hosts(reader, pair, train.tokenizer, evicted, fixed_state=integrity)
                    if evicted:
                        before = fingerprint_prefix_kv(prefix.prefix_kv)
            else:
                prefix, revision = revision, None
            total = total + _backward_world(reader, teacher, _worlds(pair)[index % 2], args, prefix)
            if evicted and (index % 2 or index + 1 == args.steps * args.batch_size):
                if fingerprint_prefix_kv(prefix.prefix_kv) != before:
                    raise AssertionError("evicted training KV changed across worlds")
            del prefix
        loss = total / args.batch_size
        window.append(loss)
        if integrity:
            paired_losses.append(loss.item())
            # At the locked 75/25 mixture the first differing digit alone
            # contributes at least 0.75 * log(2) / 4, even before routing.
            if not _in_range(paired_losses[-1], _paired_loss_floor(args.preserve_weight), math.inf):
                raise AssertionError("evicted C0 paired loss below the state-blind floor")
        log = dev is not None and step in log_steps
        if log:
            writer_grad = _grad_norm(reader.adapters.writer)
            read_grad = _grad_norm(reader.adapters.reads)
        torch.nn.utils.clip_grad_norm_(reader.adapters.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if log:
            mean_loss = torch.stack(window).mean().item()
            snapshot = _probe(reader, dev, evicted, step, mean_loss, writer_grad, read_grad)
            if integrity:
                snapshot["mean_paired_train_loss"] = mean_loss
            trajectory.append(snapshot)
            window.clear()
    return loss.item(), trajectory, statistics.mean(paired_losses) if paired_losses else None


class Panel:
    """Regenerate the same indexed pairs for every arm, independently at each length."""

    def __init__(self, tokenizer, length, split, seed, page_size, count, local_window=None):
        self.tokenizer, self.length, self.split = tokenizer, length, split
        self.seed, self.page_size, self.count = seed, page_size, count
        self.local_window = local_window

    def __call__(self, index):
        return bench.make_pair(self.tokenizer, self.length, self.split, self.seed,
                               page_size=self.page_size, local_window=self.local_window, index=index)


def _time_call(device, fn, *args, **kwargs):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    value = fn(*args, **kwargs)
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


def _directive_block(reader, world):
    end = (world.directive_page + 1) * reader.page_size
    return (end - 1) // reader.block_size


def _overlapping_blocks(start, end, block_size):
    return range(start // block_size, (end + block_size - 1) // block_size)


def _block_regions(world, page_size, count, block_size=BLOCK):
    """Classify writer blocks by overlap with the corresponding content."""
    def blocks(start, end):
        return set(_overlapping_blocks(start, end, block_size))

    archive = set()
    for page in world.archive_record_pages:
        archive.update(blocks(page * page_size, (page + 1) * page_size))
    directive = blocks(world.directive_start, world.directive_end)
    if hasattr(world, "directive_page"):
        directive = blocks(world.directive_page * page_size, (world.directive_page + 1) * page_size)
    sink, init = blocks(0, page_size), blocks(*world.initial_span)
    all_blocks = set(range(count))
    return dict(sink=sink, init_binding=init, archive=archive, directive=directive,
                filler=all_blocks - sink - init - archive - directive, all=all_blocks)


_writer_regions = _block_regions


def _writer_admissions(world, page_size, alpha, block_size=BLOCK):
    regions = _block_regions(world, page_size, alpha.size(1), block_size)
    for label, (start, end) in (("confirmed", world.confirmed_span), ("rejected", world.rejected_span)):
        regions[label] = _overlapping_blocks(start, end, block_size)
    return {k: alpha[:, sorted(indices)].mean() for k, indices in regions.items() if indices}


@torch.no_grad()
def _probe(reader, dev, evicted, step, loss=None, writer_grad=None, read_grad=None):
    """Probe dev(0) after the update. Gradients are from the preceding unclipped backward."""
    pair = dev(0)
    hosts = _hosts(reader, pair, dev.tokenizer, evicted, fixed_state=reader.adapters.writer is None)
    states, diagnostics = [], []
    norms = defaultdict(list)
    snapshot = dict(step=step, mean_train_loss=loss, writer_grad_norm=writer_grad, read_grad_norm=read_grad)

    def observe(module, inputs, correction):
        # Hold each normalized input fixed at the first answer prediction.
        total = correction[:, -1].float()
        norms["delta_q_norm"].append(total.norm())
        if module.dyn_scale is not None:
            static = module.out(module.probe(inputs[0].float()))[:, -1]
            norms["static_delta_q_norm"].append(static.norm())
            norms["dynamic_delta_q_norm"].append((total - static).norm())

    with ExitStack() as hooks:
        for read in reader.adapters.reads.values():
            hooks.enter_context(read.register_forward_hook(observe))
        for world, host in zip(_worlds(pair), hosts, strict=True):
            state = None
            if reader.adapters.writer is not None:
                state, diag = reader.build_state_with_diagnostics(host, _directive_block(reader, world))
                states.append(state)
                diagnostics.append(diag)
            excluded = (world.directive_page,) if evicted else None
            output = reader(host, _ids(world.question_ids, reader.backbone.device), state=state,
                            logits_to_keep=1, excluded_pages=excluded)
            if evicted:
                _check_exclusion(output, world.directive_page)
    snapshot.update({name: torch.stack(values).mean().item() for name, values in norms.items()})
    if diagnostics:
        alpha = torch.cat([diag.alpha for diag in diagnostics])
        logits = torch.cat([diag.pre_gate_logits for diag in diagnostics])
        snapshot.update(within_pair_delta_M_frob=(states[0].M - states[1].M).norm().item(),
                        mean_M_frob=torch.stack([state.M.norm() for state in states]).mean().item(),
                        writer_gate=diagnostics[0].writer_gate,
                        blocks=dict(pre_gate_logits=logits.tolist(), alpha=alpha.tolist(),
                                    active_fraction=(alpha > 0).float().mean(0).tolist()))
        regions = _block_regions(pair.control_doc, reader.page_size, alpha.size(1), reader.block_size)
        snapshot["regions"] = {}
        for name, indices in regions.items():
            ids = sorted(indices)
            if ids:
                gates = alpha[:, ids]
                snapshot["regions"][name] = dict(
                    mean_pre_gate_logit=logits[:, ids].mean().item(), mean_alpha=gates.mean().item(),
                    active_fraction=(gates > 0).float().mean().item(),
                )
    return snapshot


def _state_geometry(worlds, states, diagnostics, page_size, block_size=BLOCK):
    magnitude = torch.stack([state.M.norm() for state in states]).mean()
    delta = (states[0].M - states[1].M).norm()
    after = (diagnostics[0].M_after_directive - diagnostics[1].M_after_directive).norm()
    values = dict(mean_M_frob=magnitude, within_pair_delta_M_frob=delta,
                  within_pair_delta_M_rel=delta / magnitude.clamp_min(1e-12),
                  delta_M_after_directive_frob=after, delta_M_at_query_frob=delta,
                  delta_M_retention_ratio=delta / after.clamp_min(1e-12))
    admission = defaultdict(list)
    for world, diag in zip(worlds, diagnostics):
        for name, value in _writer_admissions(world, page_size, diag.alpha, block_size).items():
            admission[name].append(value)
    for name, values_by_world in admission.items():
        values[f"writer_admission_mean_{name}"] = torch.stack(values_by_world).mean()
    return dict(zip(values, torch.stack(list(values.values())).tolist()))


def _paired_swap(reader, host, world, state, donor, predicted, trace, results, excluded_pages=None):
    swapped_trace = {}
    # Hold each swapped host's normalized layer input fixed and compare to
    # its own state, outside the timed baseline decode.
    with reader.projected_query_differences(state) as diffs:
        swapped = _greedy(reader, host, world, state, override=donor, trace=swapped_trace,
                          excluded_pages=excluded_pages)
    if diffs:
        pre, post = torch.stack(diffs).mean(0).tolist()
        results["projected_delta_q_diff_frob"].append(pre)
        results["projected_delta_q_post_add_diff_frob"].append(post)
    if trace and swapped_trace:
        changes = (trace["pages"] != swapped_trace["pages"]).any(-1)
        results["paired_swap_topk_change_rate"].append(changes.float().mean().item())
        logit_diff = trace["logits"] - swapped_trace["logits"]
        results["paired_swap_first_logit_diff_frob"].append(logit_diff.norm().item())
    results["paired_swap_pred_flip_rate"].append(swapped != predicted)
    # Distinguish redirection from an unchanged, already stale answer.
    results["paired_swap_donor_redirect_rate"].append(swapped != predicted and swapped == world.stale_ids)
    return swapped


@torch.no_grad()
def _evaluate(reader, test, delta_pos, train=None, *, directive_kv="retained"):
    """Score one checkpoint. Only training histories contribute to the fixed mean."""
    reader.eval()
    device = reader.backbone.device
    remap = reader.arm in STATEFUL_QUERY_ARMS
    evicted = directive_kv == "evicted"
    results = defaultdict(list)
    distance, position = defaultdict(list), defaultdict(list)
    prefill_ms = build_ms = decode_ms = decoded = 0
    immutable, checks = True, 0
    positions = bench.shift_position_ids(torch.arange(test.length, device=device)[None], delta_pos)

    def audit(hosts, index):
        # Bracket the entire lifetime of each host outside timing windows.
        digest = hash_prefix_kv if index == 0 else fingerprint_prefix_kv
        before = [digest(host.prefix_kv) for host in hosts]
        if evicted and before[0] != before[1]:
            raise AssertionError("evicted decoder KV differs between worlds")
        if evicted and index == 0:
            if fingerprint_prefix_kv(hosts[0].prefix_kv) != fingerprint_prefix_kv(hosts[1].prefix_kv):
                raise AssertionError("evicted decoder fingerprints differ between worlds")

        def finish():
            nonlocal immutable, checks
            for host, expected in zip(hosts, before, strict=True):
                unchanged = digest(host.prefix_kv) == expected
                if evicted and not unchanged:
                    raise AssertionError("evicted historical prefix KV mutated")
                immutable &= unchanged
                checks += 1
        return finish

    if remap:
        if train is None:
            train = Panel(test.tokenizer, test.length, "train", test.seed, test.page_size, 32, test.local_window)
        if train.split != "train" or train.count < 1:
            raise ValueError("mean state requires a nonempty training panel")
        mean_pairs = min(32, train.count)
        samples = []
        for i in range(mean_pairs):
            hosts = _hosts(reader, train(i), train.tokenizer, evicted)
            finish = audit(hosts, i)
            samples.extend(reader.build_state(host) for host in hosts)
            finish()
            del hosts, finish
        mean_state = State(torch.stack([s.M for s in samples]).mean(0), torch.stack([s.G for s in samples]).mean(0))

    def cross_donor(pending, donors):
        # Delay only this intervention until the next pair's states exist.
        # This preserves cyclic donors without a second prefill of the panel.
        pair, hosts, states, excluded, finish = pending
        hits = []
        for world, host, state, donor in zip(_worlds(pair), hosts, states, donors, strict=True):
            results["cross_history_delta_M_frob"].append((state.M - donor.M).norm().item())
            predicted = _greedy(reader, host, world, state, override=donor, excluded_pages=excluded)
            hits.append(predicted == world.answer_ids)
        results["cross_donor_both_worlds_exact"].append(all(hits))
        finish()

    pending = None
    for index in range(test.count):
        pair = test(index)
        worlds = _worlds(pair)
        excluded = (worlds[0].directive_page,) if evicted else None
        hosts, elapsed = _time_call(device, _hosts, reader, pair, test.tokenizer, evicted)
        prefill_ms += elapsed
        finish = audit(hosts, index)
        states = []
        for host in hosts:
            state, elapsed = _time_call(device, reader.build_state, host)
            build_ms += elapsed
            states.append(state)
        if remap:
            directive_block = _directive_block(reader, worlds[0])
            diagnostics = [reader.build_state_with_diagnostics(h, directive_block)[1] for h in hosts]
            geometry = _state_geometry(worlds, states, diagnostics, reader.page_size, reader.block_size)
            for key, value in geometry.items():
                results[key].append(value)
            if pending is None:
                first_states = states
            else:
                cross_donor(pending, states)
            pending = (pair, hosts, states, excluded, finish)
        predictions, hits, unrelated, swapped = [], [], [], []
        fixed_predictions = {}
        interventions = defaultdict(list)
        for side, world in enumerate(worlds):
            host, state = hosts[side], states[side]
            predicted, elapsed = _time_call(device, _greedy, reader, host, world, state,
                                            excluded_pages=excluded)
            decode_ms += elapsed
            decoded += len(predicted)
            predictions.append(predicted)
            hits.append(predicted == world.answer_ids)
            if side:
                results["stale_answer_rate"].append(predicted == world.stale_ids)
            unrelated.append(_greedy(reader, host, world, state, unrelated=True, excluded_pages=excluded)
                             == world.unrelated_answer_ids)
            if remap:
                # First-token traces and projected-query hooks are outside timed generation.
                trace = {}
                out = reader(host, _ids(world.question_ids, device), state=state,
                             logits_to_keep=1, excluded_pages=excluded)
                if evicted:
                    _check_exclusion(out, world.directive_page)
                _record_trace(out, trace)
                del out
                swapped.append(_paired_swap(reader, host, world, state, states[1-side], predicted,
                                            trace, results, excluded))
                interventions["shuffled"].append(swapped[-1] == world.answer_ids)
                for label, override in (("zero", "zero"), ("mean_state", mean_state)):
                    prediction = _greedy(reader, host, world, state, override=override, excluded_pages=excluded)
                    if evicted and fixed_predictions.setdefault(label, prediction) != prediction:
                        raise AssertionError(f"{label} distinguished evicted worlds")
                    interventions[label].append(prediction == world.answer_ids)
            bin_size = test.length // 4
            start = world.retrieval_distance // bin_size * bin_size
            distance[f"{start}-{start + bin_size - 1}"].append(hits[-1])
            position[str(world.query_position)].append(hits[-1])
        if not remap:
            finish()
        del hosts, host, finish
        results["control_exact"].append(hits[0])
        results["revision_exact"].append(hits[1])
        results["both_worlds_exact"].append(all(hits))
        results["unrelated_control_exact"].append(unrelated[0])
        results["unrelated_revision_exact"].append(unrelated[1])
        if evicted and reader.adapters.writer is None and (predictions[0] != predictions[1] or all(hits)):
            raise AssertionError("state-blind reader distinguished evicted worlds")
        if remap:
            for label, outcomes in interventions.items():
                results[f"{label}_both_worlds_exact"].append(all(outcomes))
            was_correct, now_correct = all(hits), all(interventions["shuffled"])
            results["paired_swap_pairs_lost"].append(was_correct and not now_correct)
            results["paired_swap_pairs_gained"].append(now_correct and not was_correct)
            exchange = [swapped[i] == predictions[1-i] for i in (0, 1)]
            results["paired_swap_pred_exchange_rate"].extend(exchange)
            if evicted and (not all(exchange) or all(interventions["zero"]) or all(interventions["mean_state"])):
                raise AssertionError("evicted state exchange or fixed-state control failed")

        def intervention(current, *, fixed=False, shifted=False):
            altered = _hosts(reader, current, test.tokenizer, evicted, positions if shifted else None,
                             fixed_state=fixed)
            check = audit(altered, index)
            exact = []
            state_blind = evicted and reader.arm == "attuner_qlora"
            for side, (world, host) in enumerate(zip(_worlds(current), altered, strict=True)):
                state = states[side] if fixed else reader.build_state(host)
                prediction = _greedy(reader, host, world, state, excluded_pages=excluded)
                if state_blind:
                    if not side:
                        control_prediction = prediction
                    elif prediction != control_prediction:
                        raise AssertionError("C0 distinguished evicted worlds during intervention")
                exact.append(prediction == world.answer_ids)
                if shifted:
                    results["position_prediction_change_rate"].append(prediction != predictions[side])
                    position[str(world.query_position + delta_pos)].append(exact[-1])
            check()
            return exact

        if remap:
            exchanged = bench.swap_archive_payloads(pair)
            results["swapped_payload_paired_exact"].append(all(intervention(exchanged, fixed=True)))
        if reader.arm in TRAINABLE_ARMS:
            results["evidence_removed_exact"].extend(intervention(bench.strip_evidence_payloads(pair)))
            if evicted:
                redacted = bench.redact_archive_payloads_for_writer(pair, test.tokenizer)
                fresh = bench.rebind_archive_payloads(pair, test.tokenizer, f"fresh/{test.seed}/{test.length}/{index}")
                results["fixed_state_archive_redacted_exact"].extend(intervention(redacted, fixed=True))
                rebound = all(intervention(fresh, fixed=True))
                if reader.arm == "attuner_qlora" and rebound:
                    raise AssertionError("state-blind C0 solved a fresh evicted pair")
                results["fresh_payload_rebinding_exact"].append(rebound)
        results["shifted_both_worlds_exact"].append(all(intervention(pair, shifted=True)))
    if remap:
        cross_donor(pending, first_states)
    metrics = {k: statistics.mean(v) for k, v in results.items()}
    if evicted:
        # Every paired prefill, cache lifetime and routed decoding step was checked.
        metrics.update(dict.fromkeys(EVICTED_INVARIANTS, True))
    both = metrics["both_worlds_exact"]
    if remap:
        metrics.update(
            mean_state_source="train_32_pairs", mean_state_pairs=mean_pairs,
            mean_state_delta=both - metrics["mean_state_both_worlds_exact"],
            dynamic_state_benefit=both - metrics["zero_both_worlds_exact"],
            counterfactual_shuffle_cost=both - metrics["shuffled_both_worlds_exact"],
            paired_swap_pred_flips=sum(results["paired_swap_pred_flip_rate"]),
            paired_swap_donor_redirects=sum(results["paired_swap_donor_redirect_rate"]),
            paired_swap_pairs_lost=sum(results["paired_swap_pairs_lost"]),
            paired_swap_pairs_gained=sum(results["paired_swap_pairs_gained"]),
        )
    metrics.update(
        trained_eval_prefix_kv_immutable=immutable and checks > 0, trained_eval_prefix_kv_checks=checks,
        unrelated_degradation_pp=100 * (metrics["unrelated_control_exact"] - metrics["unrelated_revision_exact"]),
        state_shuffle_delta=metrics.get("counterfactual_shuffle_cost"),
        zero_state_delta=metrics.get("dynamic_state_benefit"),
        delta_pos=delta_pos, position_shift_delta=both - metrics["shifted_both_worlds_exact"],
        by_distance=_strata(distance), by_position=_strata(position),
        prefill_ms=prefill_ms / (2 * test.count), state_build_ms=build_ms / (2 * test.count),
        decode_ms_per_tok=decode_ms / decoded, decode_includes_page_audit=evicted,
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


def _writer_block_size(record):
    # Reports predating the flag always used BLOCK tokens per transition.
    size = record.get("writer_block_size", BLOCK)
    if type(size) is int and size > 0:
        return size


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
    if type(pairs) is not int or pairs <= 0:
        return _gate_failure("missing or invalid eval_pairs for prefix checks")
    # v5.2 shares the main prefill with cyclic donor scoring and brackets
    # training-mean caches separately. Preserve the archived pilot contract.
    remap = row.get("arm") in STATEFUL_QUERY_ARMS
    required = (10 if remap else 4) * pairs
    if row.get("protocol") in ("v5.2_retained", "v5.2_evicted") and row.get("arm") in TRAINABLE_ARMS:
        required = (8 if remap else 6) * pairs
        if row["protocol"] == "v5.2_evicted":
            required += 4 * pairs
        if remap:
            sample = row.get("mean_state_pairs")
            if type(sample) is not int or not 1 <= sample <= 32 or row.get("mean_state_source") != "train_32_pairs":
                return _gate_failure("invalid training mean state")
            required += 2 * sample
    if type(count) is not int or count < required:
        return _gate_failure("insufficient or invalid trained_eval_prefix_kv_checks")


def _verified(reports, verification):
    # Verify-only runs have no report rows. The implementation checks still
    # apply, independently of eligibility for a full pilot decision.
    return (bool(verification)
            and all(v.get("passed") is True and not _verification_evidence_error(v) for v in verification)
            and not _screen_request_error([r for r in reports if r.get("mode") == "smoke"], verification)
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
        if _writer_block_size(v) != BLOCK:
            return _gate_failure(f"pilot verification requires writer_block_size={BLOCK}")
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
        required = (*ORACLE_METRICS, "sparse_frozen_both_worlds_exact")
        if not all(_in_range(v.get(key)) for key in required):
            return _gate_failure("missing or invalid verification accuracies")
        budgets = v.get("request_parity_by_arm")
        for row in panels[panel]:
            if not _request_certified(row["arm"], budgets):
                return _gate_failure("failed or missing request FLOP parity")
            for key in (*ORACLE_METRICS, *FROZEN_METRICS):
                if key in v and not _in_range(v[key]):
                    return _gate_failure(f"invalid verification {key}")
                if key in ORACLE_METRICS or (key in row and key in v):
                    if not _in_range(row.get(key)) or abs(row[key] - v[key]) > 1e-12:
                        return _gate_failure(f"inconsistent {key} across verification and reports")
    if covered != panels.keys():
        return _gate_failure("missing verification coverage for pilot panels")

    # A diagnostic failure also clears 'passed'. Classify it only after every
    # record (including repeated panels from different arms) passes protocol checks.
    for v in verification:
        oracle = v["oracle_both_worlds_exact"]
        if v.get("oracle_competent") is not True or oracle < .85:
            return _gate_failure("insufficient oracle competence", "DIAGNOSTICALLY_INADEQUATE")
        if v["composition_oracle_both_worlds_exact"] < .70 or v.get("composition_competent", True) is not True:
            return _gate_failure("insufficient composition oracle competence", "DIAGNOSTICALLY_INADEQUATE")
        if v.get("sparse_headroom_ok") is not True or not _has_headroom(oracle, v["sparse_frozen_both_worlds_exact"]):
            return _gate_failure("insufficient sparse headroom", "DIAGNOSTICALLY_INADEQUATE")
    if any(v.get("passed") is not True for v in verification):
        return _gate_failure("verification passed flag is false")


def _request_certified(arm, budgets):
    if arm not in TRAINABLE_ARMS or arm == "attuner_qlora":
        return True
    return isinstance(budgets, dict) and budgets.get(arm) is True


def _consistency_error(row, require_pilot_eligibility):
    """Check measured marginals and derived metrics for every reported arm."""
    for field in ("sparse_frozen_unrelated_exact", "dense_frozen_unrelated_exact", "dense_frozen_both_worlds_exact",
                  "assisted_oracle_both_worlds_exact", "unrelated_composition_oracle_exact"):
        if field in row and not _in_range(row[field]):
            return _gate_failure(f"invalid {field}")
    if ("unrelated_control_exact" in row or "unrelated_revision_exact" in row
            or (require_pilot_eligibility and row["arm"] in STATEFUL_QUERY_ARMS)):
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
    if row["arm"] in STATEFUL_QUERY_ARMS:
        pairs = row["eval_pairs"]
        for count, rate in (("paired_swap_pred_flips", "paired_swap_pred_flip_rate"),
                            ("paired_swap_donor_redirects", "paired_swap_donor_redirect_rate")):
            if count in row and (type(row[count]) is not int or not _in_range(row.get(rate))
                                 or abs(row[count] - 2 * pairs * row[rate]) > 1e-9):
                return _gate_failure(f"inconsistent {count}")
        if "paired_swap_pairs_lost" in row or "paired_swap_pairs_gained" in row:
            lost, gained = row.get("paired_swap_pairs_lost"), row.get("paired_swap_pairs_gained")
            cost = row.get("counterfactual_shuffle_cost")
            if (not all(type(n) is int and 0 <= n <= pairs for n in (lost, gained)) or lost + gained > pairs
                    or not _in_range(cost, -1, 1) or abs(lost - gained - pairs * cost) > 1e-9):
                return _gate_failure("inconsistent paired swap gains and losses")


def _pilot_error(row, first):
    """Validate a pilot row before comparing any experimental outcomes."""
    if (row.get("directive_kv", "retained") != "retained"
            or row.get("writer_gate", "hard") != first.get("writer_gate", "hard")):
        return _gate_failure("pilot requires matched retained-directive arms")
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
    for key in ("preserve_weight", "route_margin"):
        if not _in_range(row.get(key)) or row[key] != .25:
            return _gate_failure(f"locked pilot requires {key}=0.25")
    for key in ("lr", "lambda_kl", "lambda_route"):
        value = row.get(key)
        if type(value) not in (int, float) or not 0 <= value < math.inf or (key != "lambda_kl" and value == 0):
            return _gate_failure(f"missing or invalid {key}")
    for key in ("model_path", "dtype", "lr", "lambda_kl", "lambda_route"):
        if row[key] != first.get(key):
            return _gate_failure(f"unmatched {key}")


def evaluate_stage0a_gate(reports, *, require_pilot_eligibility=True, verification=None, settings=None):
    """Apply the comparative pilot and Turn-8 gates to one prespecified candidate.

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
    frozen_preservation = {}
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
        if "sparse_frozen_unrelated_exact" in r:
            baseline = r["sparse_frozen_unrelated_exact"]
            if abs(frozen_preservation.setdefault(key[:2], baseline) - baseline) > 1e-12:
                return _gate_failure("inconsistent sparse_frozen_unrelated_exact across reports")
        if require_pilot_eligibility:
            if _writer_block_size(r) != BLOCK:
                return _gate_failure(f"locked pilot requires writer_block_size={BLOCK}")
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
        for record in verification:
            if "sparse_frozen_unrelated_exact" in record:
                baseline = record["sparse_frozen_unrelated_exact"]
                if abs(frozen_preservation.setdefault(_panel_key(record), baseline) - baseline) > 1e-12:
                    return _gate_failure("inconsistent sparse_frozen_unrelated_exact across verification")
    seeds = sorted({seed for _, seed, _ in rows})
    if require_pilot_eligibility and PHASE_II_SEEDS.intersection(seeds):
        return _gate_failure("training seeds overlap Phase-II seeds")
    minimum = 3 if require_pilot_eligibility else 2
    candidates = {arm for _, _, arm in rows if arm in STATEFUL_QUERY_ARMS}
    if len(candidates) != 1:
        return _gate_failure("need exactly one stateful query candidate for the matched pilot", "INCOMPLETE")
    candidate, = candidates
    arms = (*COMPETITORS, candidate)
    required = {(length, seed, a) for length in LENGTHS for seed in seeds for a in arms}
    if len(seeds) < minimum or set(rows) != required:
        return _gate_failure(f"need at least {minimum} paired seeds, both lengths and all four adapters",
                             "INCOMPLETE")
    first = next(iter(rows.values()))
    for r in rows.values():
        if require_pilot_eligibility:
            error = _pilot_error(r, first)
            if error:
                return error
            if verification is None and not _request_certified(r["arm"], r.get("request_parity_by_arm")):
                return _gate_failure("failed or missing request FLOP parity")
        for check in ("zero_adapter_equivalent", "resource_parity"):
            if r.get(check) is not True:
                return _gate_failure(f"failed or missing {check}")
        ranges = dict.fromkeys(("both_worlds_exact", *ORACLE_METRICS), (0, 1))
        if r["arm"] == candidate:
            ranges.update(evidence_removed_exact=(0, 1), swapped_payload_paired_exact=(0, 1),
                          state_shuffle_delta=(-1, 1), unrelated_degradation_pp=(-100, 100),
                          zero_state_delta=(-1, 1), dynamic_state_benefit=(-1, 1),
                          counterfactual_shuffle_cost=(-1, 1), paired_swap_pred_flip_rate=(0, 1))
        for field, (low, high) in ranges.items():
            if not _in_range(r.get(field), low, high):
                decision = "STOP" if field == "zero_state_delta" else "INVALID"
                return _gate_failure(f"missing or invalid {field}", decision)
        # A stale derived delta must not hide a contradictory measured score.
        if r["arm"] != candidate:
            continue
        if (abs(r["dynamic_state_benefit"] - r["zero_state_delta"]) > 1e-12 or
                abs(r["counterfactual_shuffle_cost"] - r["state_shuffle_delta"]) > 1e-12):
            return _gate_failure("inconsistent state intervention deltas", "STOP")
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
            return statistics.mean(column(candidate, key))

        def accuracy(arm):
            return column(arm, "both_worlds_exact")

        label = str(length)
        reference = accuracy(candidate)
        comparisons = {}
        ceiling = max(statistics.mean(accuracy(a)) for a in COMPETITORS)
        checks[f"oracle_{label}"] = all(
            min(column(a, "oracle_both_worlds_exact")) >= .85 for a in arms
        )
        checks[f"oracle_composition_{label}"] = all(
            min(column(a, "composition_oracle_both_worlds_exact")) >= .70 for a in arms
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
        # A model can be using its state even if a competitor outranks it.
        # Apply the absolute intervention thresholds independently.
        shuffle = average("counterfactual_shuffle_cost")
        dynamic = average("dynamic_state_benefit")
        checks[f"zero_state_{label}"] = dynamic + 1e-12 >= .05
        checks[f"state_{label}"] = shuffle + 1e-12 >= max(.05, .5 * dynamic)
        checks[f"prediction_flips_{label}"] = average("paired_swap_pred_flip_rate") + 1e-12 >= .15
        preservation = []
        for seed in seeds:
            row = rows[length, seed, candidate]
            if "unrelated_control_exact" not in row:  # Non-pilot diagnostics only.
                continue
            control, revision = row["unrelated_control_exact"], row["unrelated_revision_exact"]
            worst = min(control, revision)
            frozen = frozen_preservation.get((length, seed))
            preservation.append(worst + 1e-12 >= .90 and abs(control - revision) <= .02 + 1e-12
                                and (frozen is None or frozen - worst <= .02 + 1e-12))
        checks[f"unrelated_{label}"] = bool(preservation) and all(preservation)
        checks[f"evidence_{label}"] = max(column(candidate, "evidence_removed_exact")) <= REMOVAL_LIMIT
        checks[f"swapped_payload_{label}"] = all(
            swapped + 1e-12 >= .85 * original
            for swapped, original in zip(column(candidate, "swapped_payload_paired_exact"), reference)
        )
        details[label] = dict(comparisons=comparisons, headroom_pp=100 * (1 - ceiling),
                              unrelated_degradation_pp=average("unrelated_degradation_pp"),
                              state_shuffle_delta_pp=100 * shuffle, zero_state_delta_pp=100 * dynamic,
                              paired_swap_pred_flip_rate=average("paired_swap_pred_flip_rate"),
                              swapped_payload_paired_exact=average("swapped_payload_paired_exact"),
                              evidence_removed_exact=average("evidence_removed_exact"))
    if any(not value for name, value in checks.items() if name.startswith(("oracle_", "headroom_"))):
        decision = "DIAGNOSTICALLY_INADEQUATE"
    else:
        decision = "GO" if all(checks.values()) else "STOP"
    return dict(decision=decision, verdict=decision, reasons=[k for k, passed in checks.items() if not passed],
                candidate=candidate, seeds=seeds, checks=checks, lengths=details, removal_limit=REMOVAL_LIMIT)


# The development screens use absolute thresholds at one fixed checkpoint.
# They cannot establish a comparative pilot GO.
_FACTORIAL = {
    ("retained", "hard"): "E0", ("retained", "smooth"): "E1",
    ("evicted", "hard"): "E2", ("evicted", "smooth"): "E3",
}


def _screen_condition(record):
    panel = _panel_key(record)
    directive, gate = record.get("directive_kv"), record.get("writer_gate")
    size = _writer_block_size(record)
    if panel and size and directive in ("retained", "evicted") and gate in ("hard", "smooth"):
        return panel, directive, gate, size


def _screen_request_error(rows, verification):
    """Require independent certification for each arm on its own panel and condition."""
    if not rows:
        return None
    if not isinstance(verification, (list, tuple)) or not verification:
        return _gate_failure("missing screen verification records")
    records = defaultdict(list)
    for record in verification:
        if not isinstance(record, dict) or (condition := _screen_condition(record)) is None:
            return _gate_failure("invalid screen verification condition")
        records[condition].append(record)
    for row in rows:
        arm = row.get("arm")
        if not _request_certified(arm, row.get("request_parity_by_arm")):
            return _gate_failure(f"failed or missing screen request FLOP parity for {arm}")
        matches = records.get(_screen_condition(row))
        if not matches or not all(_request_certified(arm, v.get("request_parity_by_arm")) for v in matches):
            return _gate_failure(f"failed or missing verification request FLOP parity for {arm}")


# Most accuracies have one observation per pair, including single-side
# marginals. These metrics instead pool individual answers from both worlds.
_WORLD_RATES = {
    "evidence_removed_exact", "fixed_state_archive_redacted_exact", "stripped_exact",
    "unrelated_composition_oracle_exact", "sparse_frozen_unrelated_exact", "dense_frozen_unrelated_exact",
    "paired_swap_pred_flip_rate", "paired_swap_donor_redirect_rate", "paired_swap_pred_exchange_rate",
    "position_prediction_change_rate",
}


def _factorial_count_error(record):
    for key, rate in record.items():
        if key in _WORLD_RATES:
            total = 128
        elif key.endswith("_exact") or key == "stale_answer_rate":
            total = 64
        else:
            continue
        if not _in_range(rate) or abs(rate * total - round(rate * total)) > 1e-9:
            return _gate_failure(f"{key} must represent an integer count out of {total}")
    if record.get("paired_swap_pred_exchange_rate") == 1:
        flips = record.get("paired_swap_pred_flips")
        if type(flips) is not int or flips % 2:
            return _gate_failure("perfect exchange requires an even paired_swap_pred_flips count")


def _screen_panel_error(rows, factorial, verification):
    locked = dict(mode="smoke", split="dev", oracle_eval_split="dev", oracle_directive_kv="retained",
                  seq_len=4096, eval_pairs=64, steps=250, batch_size=4, lr=.001,
                  preserve_weight=.25, lambda_kl=0., lambda_route=.5, route_margin=.25)
    if factorial:
        locked["seed"] = 78
    reference = rows[0]
    for row in rows:
        if _writer_block_size(row) != BLOCK:
            return _gate_failure(f"locked screen requires writer_block_size={BLOCK}")
        for field, value in locked.items():
            if type(row.get(field)) is bool or row.get(field) != value:
                return _gate_failure(f"screen requires {field}={value}", "INCOMPLETE")
        if (row.get("production_model") is not True or row.get("model_architecture") != PRODUCTION_ARCHITECTURE
                or _normalize_settings(row.get("reader_settings")) != PRODUCTION_SETTINGS
                or not row.get("model_path") or row["model_path"] == "tiny"
                or row.get("dtype") not in ("bf16", "fp32") or type(row.get("seed")) is not int):
            return _gate_failure("screen requires the production reader and backbone")
        if row.get("protocol") != "v5.2_" + row["directive_kv"]:
            return _gate_failure("inconsistent screen protocol")
        if row.get("writer_gate") not in ("hard", "smooth"):
            return _gate_failure("missing or invalid writer gate")
        if row.get("zero_adapter_equivalent") is not True:
            return _gate_failure("missing zero-adapter equivalence")
        if row.get("resource_parity") is not True:
            return _gate_failure("failed or missing screen resource parity")
        error = _prefix_check_error(row) or _consistency_error(row, False)
        if error:
            return error
        for key in ("seed", "dtype", "model_path", ORACLE_METRICS[0], ORACLE_METRICS[2]):
            if row.get(key) != reference.get(key):
                return _gate_failure(f"unmatched screen {key}")
        for key in ("both_worlds_exact", "unrelated_control_exact", "unrelated_revision_exact",
                    "evidence_removed_exact", ORACLE_METRICS[0], ORACLE_METRICS[2]):
            if not _in_range(row.get(key)):
                return _gate_failure(f"missing or invalid screen {key}")
        if factorial:
            error = _factorial_count_error(row)
            if error:
                return error
        if row["directive_kv"] == "evicted":
            for key in EVICTED_INVARIANTS:
                if row.get(key) is not True:
                    return _gate_failure(f"failed or missing {key}")
            for key in ("fixed_state_archive_redacted_exact", "fresh_payload_rebinding_exact"):
                if not _in_range(row.get(key)):
                    return _gate_failure(f"missing or invalid evicted {key}")
            if row["arm"] == "attuner_qlora":
                if row["both_worlds_exact"] or row["fresh_payload_rebinding_exact"]:
                    return _gate_failure("C0 must have zero original and rebound paired accuracy")
                if row["fixed_state_archive_redacted_exact"] > 1 / 128:
                    return _gate_failure("C0 fails fixed-state archive redaction")
                floor = _paired_loss_floor(row["preserve_weight"])
                if not _in_range(row.get("mean_paired_train_loss"), floor, math.inf):
                    return _gate_failure("C0 violates evicted paired loss floor")
            else:
                for key, expected in (("zero_both_worlds_exact", 0), ("mean_state_both_worlds_exact", 0),
                                      ("paired_swap_pred_exchange_rate", 1)):
                    if not _in_range(row.get(key)) or row[key] != expected:
                        return _gate_failure(f"eviction invariant failed for {key}")
        if row["arm"] in STATEFUL_QUERY_ARMS:
            if row.get("mean_state_pairs") != 32:
                return _gate_failure("screen requires 32 fixed training pairs")
            for delta, metric in (("dynamic_state_benefit", "zero_both_worlds_exact"),
                                  ("counterfactual_shuffle_cost", "shuffled_both_worlds_exact")):
                if (not _in_range(row.get(delta), -1, 1) or not _in_range(row.get(metric))
                        or abs(row[delta] - row["both_worlds_exact"] + row[metric]) > 1e-12):
                    return _gate_failure(f"invalid or inconsistent {delta}")
            if row["directive_kv"] == "evicted":
                # Exact permutation forces two flips for every pair solved
                # in either orientation, and two redirects for a full hit.
                flips = row.get("paired_swap_pred_flip_rate")
                redirects = row.get("paired_swap_donor_redirect_rate")
                full, swapped = row["both_worlds_exact"], row["shuffled_both_worlds_exact"]
                if (row.get("paired_swap_pairs_lost") != round(full * 64)
                        or row.get("paired_swap_pairs_gained") != round(swapped * 64)):
                    return _gate_failure("evicted paired swap losses and gains must equal full and shuffled hits")
                if (not _in_range(flips) or not _in_range(redirects)
                        or not full <= redirects <= flips or full + swapped > flips):
                    return _gate_failure("inconsistent evicted swap outcomes")
    error = _screen_request_error(rows, verification)
    if error:
        return error
    if factorial:
        for record in verification:
            error = _factorial_count_error(record)
            if error:
                return error
    if reference[ORACLE_METRICS[0]] < .85 or reference[ORACLE_METRICS[2]] < .60:
        return _gate_failure("insufficient accessible-directive oracle competence", "DIAGNOSTICALLY_INADEQUATE")


def _screen_result(checks, **details):
    failed = [name for name, passed in checks.items() if not passed]
    decision = "STOP" if failed else "GO"
    return dict(decision=decision, verdict=decision, reasons=failed, checks=checks, **details)


def evaluate_stage0a_screen_gate(reports, verification=None):
    """Turn-8 §6.3 retained 250-step screen against a matched static Q-LoRA."""
    rows = {}
    for row in reports:
        if (not isinstance(row, dict) or row.get("directive_kv") != "retained"
                or row.get("arm") not in (*STATEFUL_QUERY_ARMS, "attuner_qlora")):
            return _gate_failure("expected retained stateful and static screen rows")
        if row["arm"] in rows:
            return _gate_failure("duplicate retained screen arm")
        rows[row["arm"]] = row
    if "attuner_qlora" not in rows or len(rows) < 2:
        return _gate_failure("need a retained candidate and retained C0", "INCOMPLETE")
    error = _screen_panel_error(list(rows.values()), False, verification)
    if error:
        return error
    static = rows.pop("attuner_qlora")
    candidates = {}
    for name, row in rows.items():
        if not _in_range(row.get("paired_swap_pred_flip_rate")):
            return _gate_failure("invalid paired_swap_pred_flip_rate")
        candidates[name] = _screen_result(dict(
            dynamic_state_benefit=row["dynamic_state_benefit"] >= .03,
            counterfactual_shuffle_cost=row["counterfactual_shuffle_cost"] >= .03,
            prediction_changes=row["paired_swap_pred_flip_rate"] >= .10,
            unrelated=min(row["unrelated_control_exact"], row["unrelated_revision_exact"]) >= .80,
            static_gap=row["both_worlds_exact"] + .05 >= static["both_worlds_exact"],
            evidence_removed=max(row["evidence_removed_exact"], static["evidence_removed_exact"]) <= REMOVAL_LIMIT,
        ))
    passing = [arm for arm, gate in candidates.items() if gate["decision"] == "GO"]
    return _screen_result(dict(any_candidate_passed=bool(passing)), candidates=candidates, passing=passing)


def evaluate_evicted_feasibility_gate(reports, verification=None):
    """Turn-9 §7.2 feasibility only, evaluated jointly on all five v5.2 cells."""
    cells = {}
    for row in reports:
        if not isinstance(row, dict):
            return _gate_failure("invalid factorial row")
        key = row.get("directive_kv"), row.get("writer_gate")
        if not all(isinstance(x, str) for x in key) or key not in _FACTORIAL:
            return _gate_failure("invalid factorial condition")
        if row.get("arm") == "attuner_qlora" and key[0] == "evicted":
            cell = "C0"
        elif row.get("arm") == "remapkv_hybrid":
            cell = _FACTORIAL[key]
        else:
            return _gate_failure("factorial requires the hybrid and evicted C0")
        if cell in cells:
            return _gate_failure(f"duplicate factorial cell {cell}")
        cells[cell] = row
    missing = sorted({"E0", "E1", "E2", "E3", "C0"} - cells.keys())
    if missing:
        return _gate_failure(f"missing factorial cells {', '.join(missing)}", "INCOMPLETE")
    error = _screen_panel_error(list(cells.values()), True, verification)
    if error:
        return error
    e3 = cells["E3"]
    full = e3["both_worlds_exact"]
    scores = {name: row["both_worlds_exact"] for name, row in cells.items()}
    return _screen_result(dict(
        accessible_copy=e3[ORACLE_METRICS[0]] >= 55 / 64,
        accessible_composition=e3[ORACLE_METRICS[2]] >= 39 / 64,
        paired_exact=full >= 26 / 64,
        relative_to_E1=full >= .60 * scores["E1"],
        net_shuffle_loss=e3["counterfactual_shuffle_cost"] >= 13 / 64,
        donor_redirects=e3["paired_swap_donor_redirect_rate"] >= 39 / 128,
        unrelated=min(e3["unrelated_control_exact"], e3["unrelated_revision_exact"]) >= 52 / 64,
        fixed_state_archive_redacted=e3["fixed_state_archive_redacted_exact"] <= 1 / 128,
        fresh_payload_rebinding=e3["fresh_payload_rebinding_exact"] >= .85 * full,
    ), candidate="E3", both_worlds_exact=scores)


def _screen_gate(reports, verification, verified, settings):
    if not reports or not all(r.get("mode") == "smoke" for r in reports):
        return _gate_failure("requires development screen reports", "INCOMPLETE")
    evicted = any(r.get("directive_kv") == "evicted" for r in reports)
    evaluate = evaluate_evicted_feasibility_gate if evicted else evaluate_stage0a_screen_gate
    gate = evaluate(reports, verification=verification)
    if gate["decision"] in ("GO", "STOP"):
        if not verification or _normalize_settings(settings) != PRODUCTION_SETTINGS:
            return _gate_failure("missing screen verification or non-production settings")
        # The retained sparse-headroom diagnostic does not govern Path 1.
        if not verified and not (evicted and all(v.get("sparse_headroom_ok") is False for v in verification)):
            return _gate_failure("unverified screen metadata")
        for record in verification:
            if (record.get("oracle_directive_kv") != "retained" or record.get("oracle_eval_split") != "dev"
                    or record.get("eval_pairs") != 64 or record.get("prefix_kv_immutable") is not True
                    or record.get("resource_parity") is not True or record.get("evidence_removed") is not True
                    or record.get("zero_adapter_equivalent") is not True or _verification_evidence_error(record)
                    or any(record.get(k) != reports[0][k] for k in (ORACLE_METRICS[0], ORACLE_METRICS[2]))):
                return _gate_failure("inconsistent screen verification")
    return gate


def _arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("verify-only", "smoke", "pilot"):
        mode.add_argument("--" + name, dest="mode", action="store_const", const=name)
    mode.add_argument("--merge-reports", type=Path, nargs="+", metavar="SHARD")
    parser.add_argument("--model-path", help="Local Qwen2.5 directory, or 'tiny' for offline smoke")
    parser.add_argument("--directive-kv", choices=("retained", "evicted"), default="retained")
    parser.add_argument("--writer-gate", choices=("hard", "smooth"), default="hard")
    parser.add_argument("--writer-block-size", type=int, default=BLOCK,
                        help="Prefix tokens per writer transition (default: %(default)s)")
    parser.add_argument("--allow-unverified-oracle", action="store_true",
                        help="Permit diagnostic training despite low oracle competence")
    parser.add_argument("--arm", nargs="+", choices=(*ARM_NAMES[:-1], "all"))
    parser.add_argument("--seed", nargs="+", type=int)
    parser.add_argument("--seq-len", nargs="+", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int, help="Effective batch in worlds, accumulated one at a time")
    parser.add_argument("--eval-pairs", type=int)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lambda-kl", type=float, default=0.)
    parser.add_argument("--lambda-route", type=float, default=.5)
    parser.add_argument("--route-margin", type=float, default=.25)
    parser.add_argument("--preserve-weight", type=float, default=.25)
    parser.add_argument("--delta-pos", type=int, default=128)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=("bf16", "fp32"))
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args(argv)
    if args.writer_block_size <= 0:
        parser.error("--writer-block-size must be a positive integer")
    if args.merge_reports:
        return args
    pilot = args.mode == "pilot"
    args.model_path = args.model_path or ("tiny" if args.mode == "smoke" else MODEL_PATH)
    # Retain the original four-adapter pilot by default. Select a different
    # candidate explicitly, or use --arm all for exploratory runs.
    default_pilot = ["dense_frozen", "sparse_frozen", *COMPETITORS, "remapkv"]
    args.arm = args.arm or (default_pilot if pilot else ["remapkv"])
    if "all" in args.arm:
        args.arm = ARM_NAMES[:-1]
    args.seed = args.seed or (PILOT_SEEDS if pilot else [31])
    args.seq_len = args.seq_len or (LENGTHS if pilot else [256 if args.model_path == "tiny" else 4096])
    args.dtype = args.dtype or ("bf16" if args.device.startswith("cuda") else "fp32")
    if args.steps is None:
        args.steps = 1500 if pilot else 2
    if args.batch_size is None:
        args.batch_size = 4 if pilot else (2 if args.directive_kv == "evicted" else 1)
    if args.eval_pairs is None:
        args.eval_pairs = 1024 if pilot else 1
    if min(args.batch_size, args.eval_pairs, *args.seq_len) <= 0 or args.steps < 0:
        parser.error("expected positive lengths, batch size and pair count, and nonnegative steps")
    if (args.delta_pos <= 0 or args.lr <= 0 or min(args.lambda_kl, args.lambda_route, args.route_margin) < 0
            or not all(math.isfinite(x) for x in (args.lr, args.lambda_kl, args.lambda_route, args.route_margin))):
        parser.error("expected a positive position shift and learning rate, and nonnegative loss weights")
    if not 0 <= args.preserve_weight <= 1:
        parser.error("--preserve-weight must be between zero and one")
    for selection in (args.arm, args.seed, args.seq_len):
        if len(selection) != len(set(selection)):
            parser.error("duplicate arm, seed or length")
    return args


def _run_arm(model, options, arm, seed, train, test, checks, args):
    device = model.device
    torch.manual_seed(seed)
    reader = RopeAdapter(model, arm, **options, gradient_checkpointing=True,
                         writer_gate=args.writer_gate, block_size=args.writer_block_size)
    teacher = (RopeAdapter(model, "dense_frozen", **options, block_size=args.writer_block_size).eval()
               if args.lambda_kl else None)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    dev = Panel(test.tokenizer, test.length, "dev", seed, test.page_size, 1, test.local_window)
    last_loss, trajectory, paired_loss = _train(reader, teacher, train, args, dev)
    before = _gpu_exclusive(device)
    metrics = _evaluate(reader, test, args.delta_pos, train, directive_kv=args.directive_kv)
    after = _gpu_exclusive(device)
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0
    cfg = model.config
    architecture = {key: getattr(cfg, key, None) for key in PRODUCTION_ARCHITECTURE}
    architecture["head_dim"] = architecture["head_dim"] or cfg.hidden_size // cfg.num_attention_heads
    production = args.model_path != "tiny" and architecture == PRODUCTION_ARCHITECTURE
    return dict(
        mode=args.mode, model_path=args.model_path, production_model=production, model_architecture=architecture,
        protocol="v5.2_" + args.directive_kv, directive_kv=args.directive_kv, writer_gate=args.writer_gate,
        writer_block_size=args.writer_block_size,
        allow_unverified_oracle=args.allow_unverified_oracle, oracle_directive_kv="retained",
        telemetry_trajectory=trajectory, mean_paired_train_loss=paired_loss,
        device=str(device), dtype=args.dtype, arm=arm, seed=seed, seq_len=test.length, split=test.split,
        steps=args.steps if arm in TRAINABLE_ARMS else 0, batch_size=args.batch_size,
        eval_pairs=test.count, lr=args.lr, lambda_kl=args.lambda_kl, lambda_route=args.lambda_route,
        preserve_weight=args.preserve_weight, route_margin=args.route_margin,
        last_train_loss=last_loss, adapter_resources=reader.adapter_resource_profile(), reader_settings=options,
        peak_vram_mb=peak, gpu_exclusive_samples=[before, after],
        prefix_kv_immutable=checks["prefix_kv_immutable"] and metrics["trained_eval_prefix_kv_immutable"],
        request_parity_by_arm=checks.get("request_parity_by_arm"),
        resource_parity=checks["resource_parity"] and _request_certified(arm, checks.get("request_parity_by_arm")),
        **{k: checks[k] for k in ("zero_adapter_equivalent", "oracle_eval_split", "sparse_headroom_ok",
                                   *ORACLE_METRICS, *FROZEN_METRICS)},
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
                count = max(1, (args.steps * args.batch_size + 1) // 2) if split == "train" else args.eval_pairs
                return Panel(tokenizer, length, split, seed, options["page_size"], count,
                             options["local_window"])

            dev = panel("dev")
            test = dev if args.mode == "smoke" else panel("test")
            if length + args.delta_pos + len(dev(0).control_doc.question_ids) + 4 > model.config.max_position_embeddings:
                raise ValueError("shifted sequence exceeds the model context")
            checks = _verification(model, options, dev, test, seed, verify_decoding=args.mode == "verify-only",
                                   writer_gate=args.writer_gate, block_size=args.writer_block_size)
            verification.append(dict(seq_len=length, seed=seed, directive_kv=args.directive_kv, **checks))
            if args.mode == "verify-only":
                continue
            if not all(checks[k] for k in ("prefix_kv_immutable", "zero_adapter_equivalent", "resource_parity")):
                raise RuntimeError("implementation verification failed before training")
            if (args.model_path != "tiny" and not args.allow_unverified_oracle and args.steps
                    and any(arm in TRAINABLE_ARMS for arm in args.arm)
                    and not (_in_range(checks.get(ORACLE_METRICS[0]), .85)
                             and _in_range(checks.get(ORACLE_METRICS[2]), .60))):
                raise RuntimeError("accessible-directive oracle competence failed before training "
                                   f"(copy={checks.get(ORACLE_METRICS[0])}, "
                                   f"composition={checks.get(ORACLE_METRICS[2])})")
            for arm in args.arm:
                reports.append(_run_arm(model, options, arm, seed, panel("train"), test, checks, args))
    verified = _verified(reports, verification)
    settings = options if len(set(windows.values())) == 1 else dict(defaults, local_window=windows)
    gate = evaluate_stage0a_gate(reports, verification=verification, settings=settings)
    if not verified and gate.get("decision") == "GO":
        gate = _gate_failure("unverified pilot metadata", "INVALID")
    return dict(mode=args.mode, model_path=args.model_path, settings=settings, verification=verification,
                verified=verified, reports=reports, gate=gate,
                screen_gate=_screen_gate(reports, verification, verified, settings))


def _merge_reports(paths):
    """Apply the same pilot gate to shard rows without loading a model."""
    def invalid(reason):
        return dict(mode="merge-reports", settings=None, reports=[], verified=False, verification=[],
                    gate=_gate_failure(reason), screen_gate=_gate_failure(reason))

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
        if any(r.get("mode") == "smoke" and "protocol" in r for r in shard["reports"]):
            conditions = {_screen_condition(row) for row in shard["reports"]}
            if None in conditions or conditions != {_screen_condition(v) for v in shard["verification"]}:
                return invalid(f"unmatched screen condition in {path}")
        shards.append(shard)
    if not shards:
        return invalid("no report shards supplied")
    reports = [row for shard in shards for row in shard["reports"]]
    verification = [v for shard in shards for v in shard["verification"]]
    sizes = {_writer_block_size(record) for record in (*reports, *verification)}
    if None in sizes or len(sizes) != 1:
        return invalid("invalid or mismatched writer_block_size in report shards")
    verified = all(s["verified"] is True for s in shards) and _verified(reports, verification)
    gate = evaluate_stage0a_gate(reports, verification=verification, settings=settings)
    if not verified and gate.get("decision") == "GO":
        gate = _gate_failure("unverified shard metadata")
    return dict(mode="merge-reports", settings=settings, reports=reports,
                verified=verified, verification=verification, gate=gate,
                screen_gate=_screen_gate(reports, verification, verified, settings))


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
