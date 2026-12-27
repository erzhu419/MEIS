"""Paired raw-token Gate 2 experiments. Smoke runs only exercise the protocol."""

import argparse
import glob
import json
import math
import os
import statistics
import tempfile
import time
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import triton_scans
from .core import deadzone_gate, gdn_write_gate, signed_norm
from .phase2_benchmark import (
    ALIAS_START, BIND_OPEN, BYTE_START, ID_START, LAGS, LOCAL_TAG_OPEN, LOCAL_WINDOW, MOD_A0,
    MOD_B0, PAGE_SIZE, QUERY_CLOSE, QUERY_OPEN, REGIMES, REL_START, RULE_OPEN, SHORT_CLAUSES,
    SLICES, generate_batch, short_control_batch,
)
from .phase2_models import (
    ARMS, Phase2Model, StandaloneCopyReader, load_shared_reader_state_dict,
    shared_reader_sha256, shared_reader_state_dict,
)


PRIMARY = "single_alias_flip"
COMPETITORS = ("A2", "A3", "A7")
SERIAL = ("A2", "A3", "A4", "A7")
_SCAN_FAMILY = {"A0": "none", "A1": "gdn", "A2": "gdn", "A3": "editable", "A4": "editable", "A7": "slots"}
_DEV_OFFSET = 15_000_000
TRAIN_MIX = (
    PRIMARY, "quoted_hypothetical_rejected", PRIMARY, "lexical_distractor",
    PRIMARY, "intra_chunk_double_flip", PRIMARY, "global_rule_compatible",
    "object_only", "modality_only_counterfactual",
)


@contextmanager
def _atomic_file(path):
    """Publish only complete files, even when multiple workers share a directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temp = Path(stream.name)
    try:
        yield temp
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _write_report(path, report):
    with _atomic_file(path) as temp:
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


# Host paths and the other scheduled arms can change across a restart.
# The checkpoint separately pins the numerical runtime and device model.
_IO_FIELDS = {"shard_out", "reader_cache_dir", "ckpt_dir", "ckpt_every", "resume_from",
              "merge_shards", "merged_out", "expected_seeds", "expected_arms"}
_PATH_A_DEFAULTS = {"gdn_deadzone": False, "clean_context_va_loss": False}


def _local_lr_scale(arguments):
    scale = arguments.get("local_lr_scale")
    if scale is None:
        return arguments.get("reader_lr_scale", 1.) if arguments.get("calibrate_local") else 1.
    return scale


def _protocol(arguments):
    exclude = _IO_FIELDS | {"device", "arms", "seeds", "prior_4k", "regime"}
    protocol = _PATH_A_DEFAULTS | {key: value for key, value in arguments.items() if key not in exclude}
    protocol["local_lr_scale"] = _local_lr_scale(arguments)
    return protocol


def _group_mean(loss, *masks):
    """Give each nonempty group equal weight without data-dependent shapes."""
    counts = torch.stack([mask.sum() for mask in masks])
    totals = torch.stack([(loss * mask).sum() for mask in masks])
    return (totals / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)


def stratified_event_loss(logits, tokens, event_labels):
    """Balance valid events, rejected clauses and non-candidate background."""
    opener = tokens.roll(4, 1)
    candidate = (opener == BIND_OPEN) | (opener == RULE_OPEN)
    positive = event_labels.bool()
    targets = positive.unsqueeze(-1).expand_as(logits).float()
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none").mean(-1)
    return _group_mean(loss, positive, candidate & ~positive, ~candidate)


def lexical_alignment_losses(model, batch, out, projections, *, centered_va=False) -> dict[str, Tensor]:
    """Path C amendment to §3.1.4. Learn raw clause equality without resolving it.

    Both accepted and rejected mentions contribute. The projections come from
    the actual causal mixer forward, including any optional prefix blocks.
    """
    memory = model.memory
    if memory is None:
        return {}
    tokens, positions = batch.tokens, batch.query_positions
    candidate = tokens.roll(4, 1) == BIND_OPEN
    # Clauses occupy eight tokens each. Even the largest benchmark churn
    # slice has at most 228 mentions. Padding stays masked during capture.
    indices = candidate.int().topk(min(tokens.size(1) // 8, 256), dim=1).indices
    valid = candidate.gather(1, indices)
    rows = torch.arange(len(tokens), device=tokens.device)[:, None]
    q, k, v = projections.chunk(3, -1)

    def heads(tensor):
        return tensor.unflatten(-1, (model.heads, -1))

    query = F.normalize(heads(q.index_select(1, positions)), dim=-1)
    key = F.normalize(heads(k[rows, indices]), dim=-1)
    similarity = torch.einsum("bqhd,bchd->bqch", query, key)
    same = ((tokens[:, positions - 2, None] == tokens[rows, indices - 3][:, None])
            & (tokens[:, positions - 1, None] == tokens[rows, indices - 2][:, None]))
    mse = (similarity - same.unsqueeze(-1).float()).square().mean(-1)
    losses = {"qk": _group_mean(mse, valid[:, None] & same, valid[:, None] & ~same)}
    if not model.serial:
        # A1 adds its read after routing, so there is no value-to-address path.
        return losses

    headers = tokens[:, :batch.num_pages * PAGE_SIZE].unflatten(1, (batch.num_pages, PAGE_SIZE))
    matches = ((tokens[rows, indices - 1][:, :, None] == headers[:, None, :, 1])
               & (tokens[rows, indices][:, :, None] == headers[:, None, :, 2]))
    value = heads(v[rows, indices])
    if memory.editable:
        value = signed_norm(value)[0]
    direction = memory.project_read(value)
    if model.arm != "A4":
        def remote_query(x):
            return model.reader.remote_q(model.second_norm(model.first_ffn(x)))

        if model.clean_context_va_loss:
            if centered_va:
                raise ValueError("Choose either clean-context or centered VA")
            # Hold x fixed as in centered VA. Both F_Q calls and the candidate
            # projection remain differentiable. Keep every [example, query,
            # clause] combination through the nonlinearity and cross entropy.
            context = out.query_context
            if context.size(1) == tokens.size(1):
                context = context.index_select(1, positions)
            context = context.unsqueeze(2)
            direction = remote_query(context + direction[:, None]) - remote_query(context)
            direction = direction.flatten(1, 2)
        elif centered_va:
            # Hold the observed query context fixed across all candidate clauses.
            # Both evaluations of F_Q still train the same query transformation.
            context = out.query_context.detach()
            if context.size(1) == tokens.size(1):  # Full-sequence forward.
                context = context.index_select(1, positions)
            context = context.mean(1, keepdim=True)
            direction = remote_query(context + direction) - remote_query(context)
        else:
            direction = remote_query(direction)
    scores = (direction @ out.addresses.mT) / math.sqrt(model.width)
    page = matches.long().argmax(-1)
    va_valid = valid & matches.any(-1)
    if model.clean_context_va_loss:
        page = page.repeat(1, positions.numel())
        va_valid = va_valid.repeat(1, positions.numel())
    ce = F.cross_entropy(scores.transpose(1, 2), page, reduction="none")
    losses["va"] = _group_mean(ce, va_valid)
    return losses


def loss_terms(out, batch, aux_supervision="route_only", *, stratified_event=False,
               local_loss_weight: float = 1.0) -> dict[str, Tensor]:
    """Labels enter here, after the model has routed and read its single page."""
    if aux_supervision not in ("route_only", "route_plus_event", "path_c"):
        raise ValueError("Unknown supervision policy")
    if not math.isfinite(local_loss_weight) or local_loss_weight < 0:
        raise ValueError("Local loss weight must be finite and nonnegative")
    task = F.cross_entropy(out.payload_logits.flatten(0, -2), batch.gold_payloads.flatten())
    if out.local_logits is not None and local_loss_weight > 0:
        task = task + local_loss_weight * F.cross_entropy(out.local_logits[:, 0], batch.local_values)
    route = F.cross_entropy(out.route_logits.flatten(0, 1), batch.gold_pages.flatten())
    terms = {"task": task, "route": route}
    if aux_supervision != "route_only" and out.event_logits is not None:
        if stratified_event or aux_supervision == "path_c":
            terms["event"] = stratified_event_loss(out.event_logits, batch.tokens, batch.event_labels)
        else:
            labels = batch.event_labels.unsqueeze(-1).expand_as(out.event_logits)
            terms["event"] = F.binary_cross_entropy_with_logits(out.event_logits, labels.float())
    return terms


def _gradient_cosines(model, terms):
    # Some parameters are private to one loss. They contribute zero elsewhere.
    params = tuple(model.parameters())
    vectors = {}
    for name, loss in terms.items():
        grad = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        vectors[name] = torch.cat([
            (torch.zeros_like(p) if g is None else g).flatten() for p, g in zip(params, grad)
        ])
    return {f"{a}_{b}": F.cosine_similarity(vectors[a], vectors[b], dim=0).item()
            for a, b in combinations(terms, 2)}


def _use_cuda_graph(args):
    return (args.device.startswith("cuda") and args.seq_len <= 4096
            and not args.no_cuda_graph)


@lru_cache(maxsize=None)
def _capture_stream(device):
    # cuBLAS retains workspaces per stream. Reuse one across arms and slices.
    return torch.cuda.Stream(device=device)


class _BatchGraph:
    """One fixed shape. Warmups consume real batches and count as ordinary steps."""

    def __init__(self, device, warmups=1, labels=(), pool=None):
        self.stream = _capture_stream(torch.cuda.current_stream(device).device)
        self.pool = pool
        self.warmups = warmups
        self.fields = ("tokens", "query_positions", *labels)
        self.graph = None

    def run(self, forward, batch):
        if self.warmups:
            current = torch.cuda.current_stream(batch.tokens.device)
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                result = forward(batch)
            current.wait_stream(self.stream)
            self.warmups -= 1
            return result
        if self.graph is None:
            self.static = batch
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream, pool=self.pool):
                self.result = forward(self.static)
        else:
            for name in self.fields:
                getattr(self.static, name).copy_(getattr(batch, name))
        self.graph.replay()
        return self.result


_WARM_READER_PREFIXES = (
    "reader.semantic_kv", "reader.role", "reader.remote_q", "reader.fuse",
    "reader.mix", "second_ffn.", "final.", "payload.", "second_norm.",
)
_WARM_LOCAL_PREFIXES = ("reader.local.", "local_head.")


class _TrainingProgress:
    """Checkpoint after the optimizer and scheduler have completed the same step."""

    def __init__(self, args, regime, arm, seed, data_seed, reader_hash=None, *, start=None,
                 initial_hash=None):
        self.start = time.perf_counter() if start is None else start
        self.seed = seed
        self.args = args
        self.initial_metrics = None
        self.dev_seed = data_seed + _DEV_OFFSET
        self.dev_checkpoints = getattr(args, "dev_checkpoints", ())
        self.dev_panel = []
        self.family = _SCAN_FAMILY[arm]
        self.launches, self.fallbacks, failed = triton_scans.backend_snapshot(self.family)
        self.previous_backend = {}
        self.peak_mb = 0.
        self.checkpoint = None
        device_type = torch.device(args.device).type
        self.identity = dict(regime=regime, arm=arm, seed=seed, training_seed=data_seed,
                             shared_reader_sha256=reader_hash, protocol=_protocol(vars(args)),
                             slice_schedule=TRAIN_MIX, device_type=device_type,
                             hardware=torch.cuda.get_device_name(args.device) if device_type == "cuda" else "cpu",
                             torch_version=str(torch.__version__),
                             triton_version=getattr(triton_scans.triton, "__version__", None),
                             triton_disabled=os.environ.get("REMAPKV_DISABLE_TRITON") == "1",
                             triton_fallback_count=len(failed), triton_fallback_keys=failed)
        if initial_hash is not None:
            self.identity["initial_state_sha256"] = initial_hash
        name = f"ckpt_{regime}_{arm}_seed{seed}.pt"
        self.path = Path(args.ckpt_dir) / name if getattr(args, "ckpt_dir", None) else None
        if not getattr(args, "resume_from", None):
            return
        source = Path(args.resume_from)
        if source.is_dir() or (self.path and source == self.path.parent):
            source = source / name
            # A directory may cover many arms, some of which have not started.
            if not source.exists():
                return
        saved = torch.load(source, map_location="cpu", weights_only=True)
        if isinstance(saved.get("protocol"), dict):
            # Pre-Path A checkpoints have neither diagnostic enabled.
            saved["protocol"] = _PATH_A_DEFAULTS | saved["protocol"]
        if any(k not in saved or saved[k] != v for k, v in self.identity.items()):
            raise ValueError(f"Checkpoint does not match this run or shared reader: {source}")
        step = saved["step"]
        if (not 0 < step <= args.steps or step != len(saved["history"])
                or saved["history"][-1]["step"] != step
                or saved["scheduler_state"]["last_epoch"] != step):
            raise ValueError(f"Inconsistent checkpoint step: {source}")
        self.checkpoint = saved
        self.initial_metrics = saved["initial_metrics"]
        self.dev_panel = saved["dev_panel"]
        if [row["step"] for row in self.dev_panel] != [s for s in self.dev_checkpoints if s <= step]:
            raise ValueError(f"Inconsistent checkpoint dev panel: {source}")
        self.previous_backend = saved["scan_backend"]
        self.peak_mb = saved["peak_vram_mb"]
        self.start -= saved["elapsed_seconds"]

    def scan_backend(self):
        """Accumulate only this run's dispatches, including pre-interruption work."""
        launches, fallbacks, failed = triton_scans.backend_snapshot(self.family)
        # Pin the actual failed specializations at save time. A fresh runtime
        # must not silently retry a kernel previously replaced by the reference.
        self.identity.update(triton_fallback_count=len(failed), triton_fallback_keys=failed)
        events = fallbacks - self.fallbacks
        previous = self.previous_backend
        counts = dict.fromkeys(launches, 0)
        for key, count in events.items():
            counts[key[0]] += count
        for family in launches:
            launches[family] -= self.launches[family]
            launches[family] += previous.get("launches_delta", {}).get(family, 0)
            counts[family] += previous.get("fallbacks_delta", {}).get(family, 0)
        return {
            "triton_disabled": self.identity["triton_disabled"], "launches_delta": launches,
            "fallback_count_delta": sum(counts.values()), "fallbacks_delta": counts,
            "fallback_keys": sorted(set(previous.get("fallback_keys", ())).union(map(str, events))),
        }

    def restore(self, model, optimizer, schedule):
        saved, self.checkpoint = self.checkpoint, None
        if saved is None:
            return []
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        schedule.load_state_dict(saved["scheduler_state"])
        # In graph mode AdamW distinguishes an existing zero gradient from
        # None. Recreate the warm gradient buffers before recapturing.
        if _use_cuda_graph(self.args):
            buffers = set(saved["grad_buffers"])
            for name, param in model.named_parameters():
                param.grad = torch.zeros_like(param) if name in buffers else None
        torch.set_rng_state(saved["torch_rng_state"])
        if self.args.device.startswith("cuda"):
            torch.cuda.set_rng_state(saved["cuda_rng_state"], self.args.device)
        return saved["history"]

    def save(self, model, optimizer, schedule, history):
        step = len(history)
        if self.path is None or (step % self.args.ckpt_every and step != self.args.steps
                                 and step not in self.dev_checkpoints):
            return
        device = self.args.device
        if device.startswith("cuda"):
            self.peak_mb = max(self.peak_mb, torch.cuda.max_memory_allocated(device) / 2**20)
        backend = self.scan_backend()
        state = {
            **self.identity, "step": step, "history": history, "initial_metrics": self.initial_metrics,
            "dev_panel": self.dev_panel, "scan_backend": backend,
            "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "scheduler_state": schedule.state_dict(), "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(device) if device.startswith("cuda") else None,
            "grad_buffers": [name for name, p in model.named_parameters() if p.grad is not None],
            "elapsed_seconds": time.perf_counter() - self.start,
            "peak_vram_mb": self.peak_mb,
        }
        with _atomic_file(self.path) as temp:
            torch.save(state, temp)


def _train_backward(model, args, optimizer, batch, *, capture, soft, diagnostics=None):
    local_loss_weight = getattr(args, "local_loss_weight", 1.0)
    lexical = args.lexical_align and model.memory is not None
    # Both query counts and eager diagnostics share the grad addresses
    # populated by warmup. Capture the in-place zeros as part of each graph.
    optimizer.zero_grad(set_to_none=not capture)
    observed = []
    hook = (model.memory.qkv.register_forward_hook(
        lambda module, inputs, output: observed.append(output)
    ) if lexical else nullcontext())
    with hook:
        prediction = model(batch.tokens, positions=batch.query_positions, soft_routing=soft)
    terms = loss_terms(prediction, batch, args.aux_supervision,
                       stratified_event=args.stratified_event, local_loss_weight=local_loss_weight)
    total = terms["task"] + args.lambda_r * terms["route"]
    if "event" in terms:
        total = total + args.lambda_e * terms["event"]
    if lexical:
        alignment = lexical_alignment_losses(model, batch, prediction, observed[0],
                                             centered_va=getattr(args, "centered_va_loss", False))
        terms.update(alignment)
        total = total + args.lambda_a * sum(alignment.values())
    if diagnostics is not None:
        diagnostics["gradient_cosines"] = _gradient_cosines(model, terms)
    total.backward()
    return total.detach(), {k: v.detach() for k, v in terms.items()}


def _train_optimizer(model, args):
    reader_lr_scale = getattr(args, "reader_lr_scale", 1.0)
    local_lr_scale = _local_lr_scale(vars(args))
    fast, reader, local = [], [], []
    for name, param in model.named_parameters():
        if local_lr_scale != 1. and name.startswith(_WARM_LOCAL_PREFIXES):
            local.append(param)
        elif reader_lr_scale != 1. and name.startswith(_WARM_READER_PREFIXES):
            reader.append(param)
        else:
            fast.append(param)
    groups = [{"params": params, "lr": args.lr * scale}
              for params, scale in ((fast, 1.), (reader, reader_lr_scale), (local, local_lr_scale))
              if params]
    return torch.optim.AdamW(groups, lr=args.lr, weight_decay=.01, fused=args.device.startswith("cuda"))


def _plateau(panel):
    if len(panel) < 3:
        return None
    intervals = []
    for left, right in zip(panel[-3:-1], panel[-2:]):
        dy = right["paired_both_correct"] - left["paired_both_correct"]
        dce = right["route_ce"] - left["route_ce"]
        intervals.append({"start": left["step"], "end": right["step"],
                          "delta_paired_accuracy_pp": 100 * dy, "delta_route_ce": dce,
                          "passed": abs(dy) < .02 - 1e-12 and abs(dce) < .05 - 1e-12,
                          "strict_1pp_passed": abs(dy) < .01 - 1e-12 and abs(dce) < .05 - 1e-12})
    return {"intervals": intervals, "passed": all(row["passed"] for row in intervals),
            "strict_1pp_passed": all(row["strict_1pp_passed"] for row in intervals)}


def _dev_checkpoint(model, args, regime, progress, step):
    stats, _ = evaluate(model, args, regime, progress.dev_seed, args.dev_pairs, stage4b=True)
    model.train()
    progress.dev_panel.append({"step": step, **stats})
    local = (f" local={stats['local_probe_accuracy']:.4f}" if "local_probe_accuracy" in stats else "")
    copy = stats["conditional_copy_given_paired_pages"]
    print(f"{regime} {model.arm} seed={progress.seed} dev step {step} "
          f"P(H)={stats['paired_pages_both_correct']:.4f} "
          f"P(Y|H)={format(copy, '.4f') if copy is not None else 'n/a'} "
          f"P(Y)={stats['paired_both_correct']:.4f} route_ce={stats['route_ce']:.4f}{local}",
          flush=True)


def train(model, args, regime, seed, *, on_step=None, progress=None):
    if progress is None:
        run_seed = args.seeds[0] if len(getattr(args, "seeds", ())) == 1 else getattr(args, "seed", seed)
        progress = _TrainingProgress(args, regime, model.arm, run_seed, seed)
        # Standalone train callers may resume directly into a partially trained
        # model. Only run_arm reconstructs and verifies the initial model.
        if progress.path is not None:
            progress.identity["initial_state_sha256"] = (
                progress.checkpoint["initial_state_sha256"] if progress.checkpoint is not None
                else shared_reader_sha256(model.state_dict()))
    model.train()
    optimizer = _train_optimizer(model, args)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps)
    capture = _use_cuda_graph(args) and args.batch_size <= 4 and args.steps >= 10
    graphs = {}
    if capture:
        # The query and routing buckets run serially. Inputs and gradients live outside
        # the pool, and we read every loss before replaying another graph.
        pool = torch.cuda.graph_pool_handle()
    labels = ["gold_pages", "gold_payloads"]
    if model.local_head is not None:
        labels.append("local_values")
    if args.aux_supervision in ("route_plus_event", "path_c") and model.memory is not None:
        labels.append("event_labels")
    soft_steps = int(args.steps * args.soft_fraction)

    def backward(batch, diagnostics=None):
        return _train_backward(model, args, optimizer, batch, capture=capture, soft=soft,
                               diagnostics=diagnostics)

    history = progress.restore(model, optimizer, schedule)
    for step in range(len(history), args.steps):
        condition = TRAIN_MIX[step % len(TRAIN_MIX)]
        alternate = ("ABA", "ABC")[(step // len(TRAIN_MIX)) % 2]
        batch = generate_batch(args.batch_size, seq_len=args.seq_len, regime=regime,
                               seed=seed + step, slice_name=condition, device=args.device,
                               double_flip=alternate if args.batch_size == 1 else None)
        soft = step < soft_steps
        record = {"step": step + 1, "slice": condition, "lr": schedule.get_last_lr()[0],
                  "soft_routing": soft}
        diagnostic = args.pilot and step in (0, args.steps // 2, args.steps - 1)
        if capture and not diagnostic:
            bucket = (batch.query_positions.numel(), soft)
            if bucket not in graphs:
                graphs[bucket] = _BatchGraph(args.device, warmups=2, labels=labels, pool=pool)
            total, terms = graphs[bucket].run(backward, batch)
        else:
            # A large warmup can leave a second activation set cached on the
            # side stream. Reclaim it before the eager diagnostic needs a third.
            if capture and graphs and (torch.cuda.memory_reserved(args.device)
                                       > torch.cuda.get_device_properties(args.device).total_memory // 2):
                torch.cuda.empty_cache()
            total, terms = backward(batch, record if diagnostic else None)
        norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        history.append({**record, "loss": total.item(), "gradient_norm": norm.item(),
                        "terms": {key: v.item() for key, v in terms.items()}})
        del total, terms
        if (step + 1) % 50 == 0 or step + 1 == args.steps:
            # The scheduler's structured reader uses step/total. Its text
            # parser also needs a literal "step N/M" within the same line.
            row = dict(step=step + 1, total=args.steps, fraction=(step + 1) / args.steps,
                       progress=f"step {step + 1}/{args.steps}", arm=model.arm, seed=progress.seed,
                       loss=history[-1]["loss"], elapsed_seconds=time.perf_counter() - progress.start)
            print("SCHEDULEURM_PROGRESS", json.dumps(row, allow_nan=False), flush=True)
        if step + 1 in progress.dev_checkpoints:
            _dev_checkpoint(model, args, regime, progress, step + 1)
        progress.save(model, optimizer, schedule, history)
        if on_step is not None:
            on_step(step + 1, model)
            if not model.training:
                model.train()
    optimizer.zero_grad(set_to_none=True)
    if capture:
        del graphs
        torch.cuda.empty_cache()
    return history


def _kl(first, second):
    """KL(first || second) on finite soft page distributions, in nats."""
    logp = first.double().log_softmax(-1)
    logq = second.double().log_softmax(-1)
    return (logp.exp() * (logp - logq)).sum(-1).clamp_min(0)


def _key_geometry(raw, batch, heads, *, object_only=False):
    """Compare paired writes at the same position, isolating one changed field.

    Initial writes are explicitly indexed because other valid clauses may
    intervene. Neither these indices nor the comparisons enter the model.
    """
    rows = torch.arange(len(raw), device=raw.device)
    times = torch.cat((batch.initial_positions, batch.write_positions[:, None]), 1)
    keys = F.normalize(raw[rows[:, None], times].unflatten(-1, (heads, -1)), dim=-1, eps=1e-6)
    # Subjects and relations are three and two positions before the write.
    subject = batch.tokens[rows[:, None], times - 3]
    relation = batch.tokens[rows[:, None], times - 2]
    match = ((subject[:, :-1] == subject[:, -1:]) & (relation[:, :-1] == relation[:, -1:]))
    previous = keys[rows, match.long().argmax(1)]
    update = keys[:, -1]
    paired = (update[::2] * update[1::2]).sum(-1).mean(-1)
    initial = keys[::2, :-1].transpose(1, 2)
    gram = initial @ initial.mT
    spectrum = torch.linalg.eigvalsh(gram).clamp_min(0)
    p = spectrum / spectrum.sum(-1, keepdim=True).clamp_min(1e-12)
    rank = (-(p * p.clamp_min(1e-12).log()).sum(-1)).exp()
    return {
        "same_binding_key_cosine": paired if object_only else (previous * update).sum(-1).mean(-1),
        "different_binding_key_cosine": (gram.triu(1).sum((-1, -2)).mean(-1) / 28
                                         if object_only else paired),
        "initial_key_gram_effective_rank": rank.mean(-1),
        "initial_key_collision_rate": (gram.triu(1) >= .9).sum((-1, -2)).float().mean(-1) / 28,
    }


def _metrics(out, batch):
    # Each metric retains the pair axis until all minibatches have been joined.
    c, r = slice(0, None, 2), slice(1, None, 2)
    pages = out.route_logits.argmax(-1)
    hit = pages == batch.gold_pages
    payload = out.payload_logits.argmax(-1)
    correct = (payload == batch.gold_payloads).all(-1)
    kl = _kl(out.route_logits[c], out.route_logits[r])
    stale = batch.stale_page[r]
    moved = stale != batch.gold_pages[r, 0]
    route = out.route_logits[r, 0]
    margin = route.gather(1, batch.gold_pages[r, :1]) - route.gather(1, stale[:, None])
    metrics = {
        "payload_exact_accuracy": correct[r, 0], "control_payload_accuracy": correct[c, 0],
        "byte_accuracy": (payload[r, 0] == batch.gold_payloads[r, 0]).float().mean(-1),
        "target_page_accuracy": hit[r, 0], "control_page_accuracy": hit[c, 0],
        "paired_both_correct": correct[c, 0] & correct[r, 0],
        "paired_pages_both_correct": hit[c, 0] & hit[r, 0],
        "stale_page_rate": (pages[r, 0] == stale)[moved],
        "routing_logit_margin": margin[moved, 0],
        "unrelated_control_accuracy": correct[c, 1],
        "unrelated_revision_accuracy": correct[r, 1],
        "unrelated_degradation_pp": 100 * (correct[c, 1].float() - correct[r, 1].float()),
        "unrelated_page_accuracy": hit[r, 1],
        "unrelated_page_degradation_pp": 100 * (hit[c, 1].float() - hit[r, 1].float()),
        "D_target": kl[:, 0], "D_collateral": kl[:, 1],
    }
    if out.local_logits is not None:
        local = out.local_logits[:, 0].argmax(-1) == batch.local_values
        metrics.update(local_probe_accuracy=local[r], local_control_accuracy=local[c])
    if pages.size(1) > 2:
        # The unrelated probe is always column 1, including in both global suites.
        targets = [0, *range(2, pages.size(1))]
        metrics.update(
            dependent_page_accuracy=hit[r][:, targets].float().mean(-1),
            all_targets_both_worlds=(hit[c] & hit[r])[:, targets].all(-1),
            all_payloads_both_worlds=(correct[c] & correct[r])[:, targets].all(-1),
        )
    return metrics


def _interchange(base, swapped, batch):
    # Score both directions. A random flip is distinct from landing on donor gold.
    donor = torch.arange(len(batch.tokens), device=batch.tokens.device) ^ 1
    page = swapped.route_logits.argmax(-1)
    original = base.route_logits.argmax(-1)
    answer = swapped.payload_logits[:, 0].argmax(-1)
    before = base.payload_logits[:, 0].argmax(-1)
    page_flip = page[:, 0] != original[:, 0]
    answer_flip = (answer != before).any(-1)
    page_redirect = page_flip & (page[:, 0] == batch.gold_pages[donor, 0])
    answer_redirect = answer_flip & (answer == batch.gold_payloads[donor, 0]).all(-1)
    success = page_redirect & answer_redirect & (original[:, 0] == batch.gold_pages[:, 0])
    kl = _kl(base.route_logits, swapped.route_logits)
    effects = {
        "intervention_input_l2_diff": swapped.intervention_input_l2_diff[:, 0],
        "intervention_active_fraction": swapped.intervention_input_l2_diff[:, 0] > 0,
        "local_output_l2_diff": (base.local_output - swapped.local_output)[:, 0].norm(dim=-1),
        "target_page_flip_rate": page_flip, "answer_flip_rate": answer_flip,
        "donor_page_redirect_rate": page_redirect, "donor_answer_redirect_rate": answer_redirect,
        "paired_interchange_success": success[::2] & success[1::2],
        # Only a host actually selecting the old page can suppress it.
        "stale_page_suppression_rate": page_flip[::2][original[::2, 0] == batch.stale_page[::2]],
        "unrelated_page_invariance": page[:, 1] == original[:, 1],
        "D_target": kl[:, 0], "D_collateral": kl[:, 1],
        "mean_abs_payload_logit_change":
            (base.payload_logits[:, 0] - swapped.payload_logits[:, 0]).abs().mean((-2, -1)),
    }
    if base.local_logits is not None and swapped.local_logits is not None:
        host, post = base.local_logits[:, 0], swapped.local_logits[:, 0]
        predictions = post.argmax(-1)
        effects.update(local_kl_swap=_kl(host, post),
                       local_flip_rate=host.argmax(-1) != predictions,
                       local_accuracy_post_swap=predictions == batch.local_values)
    return effects


def _aggregate(rows, *, retain_pairs=False, stage4b=False):
    # When a quoted or restored binding leaves no stale page, report null.
    columns = {k: torch.cat([row[k] for row in rows]) for k in rows[0]}
    means = torch.stack([v.double().mean() if v.numel() else v.new_zeros((), dtype=torch.double)
                         for v in columns.values()]).tolist()
    result = {k: mean if columns[k].numel() else None for k, mean in zip(columns, means)}
    if "paired_pages_both_correct" in columns and "paired_both_correct" in columns:
        hits = columns["paired_pages_both_correct"].bool()
        copies = columns["paired_both_correct"].bool()
        count, joint = torch.stack((hits.sum(), (copies & hits).sum())).tolist()
        result.update(pair_count=hits.numel(), paired_page_hits=count, paired_copy_hits=joint,
                      conditional_copy_given_paired_pages=joint / count if count else None)
        if retain_pairs and stage4b:
            result.update(paired_page_hit=hits.tolist(), paired_copy_exact=copies.tolist())
            if "local_probe_accuracy" in columns:
                result.update(local_rev_hit=columns["local_probe_accuracy"].tolist(),
                              local_ctrl_hit=columns["local_control_accuracy"].tolist())
        elif retain_pairs:
            # Keep trial order for the intersection of all four serial arms.
            result["paired_outcomes"] = "".join(map(str, (2 * hits.long() + copies).tolist()))
    elif retain_pairs and stage4b:
        # Preserve both directions in [control, revision] order for each pair.
        # Stale suppression is conditional on a host hit and has no common axis.
        result["per_pair"] = {
            key: value.tolist() if key == "paired_interchange_success" else value.view(-1, 2).tolist()
            for key, value in columns.items() if key != "stale_page_suppression_rate"
        }
    return result


_EVAL_CACHE_SIZE = 32


@lru_cache(maxsize=_EVAL_CACHE_SIZE)
def _cached_eval_batch(size, options):
    return generate_batch(size, device="cpu", **dict(options))


def _eval_batch(size, *, device, cache=True, **options):
    if not cache or os.environ.get("REMAPKV_EVAL_CACHE") == "0":
        return generate_batch(size, device=device, **options)
    batch = _cached_eval_batch(size, tuple(sorted(options.items())))
    # _BatchGraph overwrites its static batch on replay. Never alias that
    # storage to a cached tensor, including during CPU-only evaluations.
    return replace(batch, **{
        name: value.to(device, non_blocking=True, copy=True)
        for name, value in vars(batch).items() if isinstance(value, Tensor)
    })


@torch.inference_mode()
def evaluate(model, args, regime, seed, pairs, condition=PRIMARY, *, swaps=False,
             oracle=False, retain_pairs=False, _sweep_graph=None, stage4b=False, extra_metrics=None,
             **episode_options):
    model.eval()
    rows = []
    interventions = {}
    graph = None
    if (not swaps and not oracle and getattr(model, "chunk", 16) > 1
            and pairs >= args.eval_batch_size and _use_cuda_graph(args)):
        graph = _sweep_graph or _BatchGraph(args.device)

    def forward(batch):
        observed = []
        hook = nullcontext()
        if condition in (PRIMARY, "object_only") and model.memory is not None:
            hook = model.memory.qkv.register_forward_hook(
                lambda module, inputs, output: observed.append(output.chunk(3, -1)[1])
            )
        with hook:
            if swaps:
                outputs = model.interventions(batch.tokens, batch.fork, batch.query_positions)
            else:
                outputs = {"base": model(batch.tokens, positions=batch.query_positions,
                                         oracle_pages=batch.gold_pages if oracle else None)}
        # The hook runs at capture. Its view stays live and receives the fresh
        # projection on every replay, just like the model outputs.
        return outputs, observed

    for start in range(0, pairs, args.eval_batch_size):
        size = min(args.eval_batch_size, pairs - start)
        # Bypass admission for long sequential tails. Otherwise a second
        # pass over a panel larger than the LRU evicts every potential hit.
        batch = _eval_batch(size, seq_len=args.seq_len, regime=regime, seed=seed + start,
                            slice_name=condition, device=args.device, **episode_options,
                            cache=start < _EVAL_CACHE_SIZE * args.eval_batch_size)
        if graph is not None and size == args.eval_batch_size:
            outputs, observed = graph.run(forward, batch)
        else:
            outputs, observed = forward(batch)
        out = outputs["base"]
        for name, other in outputs.items():
            if name != "base":
                effects = _interchange(out, other, batch)
                if name == "swap_address_correction":
                    state = outputs["swap_recurrent_state"]
                    effects["vs_state_route_l2_diff"] = (
                        other.route_logits[:, 0] - state.route_logits[:, 0]
                    ).norm(dim=-1)
                interventions.setdefault(name, []).append(effects)
        row = _metrics(out, batch)
        if stage4b:
            # Match the training CE over both worlds and all query rows.
            row["route_ce"] = F.cross_entropy(out.route_logits.transpose(1, 2), batch.gold_pages,
                                              reduction="none").mean(-1)
        if extra_metrics is not None:
            row.update(extra_metrics(out, batch))
        if observed:
            row.update(_key_geometry(observed[0], batch, model.heads,
                                     object_only=condition == "object_only"))
        rows.append(row)
    del graph
    return (_aggregate(rows, retain_pairs=retain_pairs, stage4b=stage4b),
            {key: _aggregate(values, retain_pairs=retain_pairs and stage4b, stage4b=stage4b)
             for key, values in interventions.items()})


def intervention_controls(model, args, regime, seed):
    checks = {}
    for name, options in (("near_fork", {"lag": 32}), ("asymmetric_probe", {"asymmetric_probe": True})):
        _, effects = evaluate(model, args, regime, seed, args.stress_pairs, swaps=True, **options)
        checks[name] = {**options, "interventions": effects}
    return checks


def stress_suite(model, args, regime, seed):
    results = {}
    for index, condition in enumerate(SLICES):
        if condition == PRIMARY:
            continue
        base = seed + index * 1_000_000
        if condition == "intra_chunk_double_flip":
            results[condition] = {
                path: evaluate(model, args, regime, base, args.stress_pairs, condition,
                               double_flip=path)[0] for path in ("ABA", "ABC")
            }
        elif condition == "offset_and_lag_sweep":
            results[condition] = offset_and_lag_sweep(model, args, regime, base)
        else:
            results[condition] = evaluate(model, args, regime, base, args.stress_pairs, condition)[0]
    return results


def offset_and_lag_sweep(model, args, regime, seed):
    """Replay the same trials with different write-to-read delays in Mode W.

    GDN and slots use chronological reads independent of chunk size. Only
    editable arms have a semantic chunk intervention. Keep smoke bounded.
    """
    chunks = (1, 4, 16, 32) if model.arm in ("A3", "A4") and not args.smoke else (model.chunk,)
    results = {}
    for chunk in chunks:
        replay = model
        if chunk != model.chunk:
            replay = Phase2Model(model.arm, local_probe=regime == "residual_contention",
                                 chunk_size=chunk, isolate_local_qkv=model.isolate_local_qkv,
                                 full_admission=model.full_admission, use_read_norm=model.use_read_norm,
                                 num_local_prefix_blocks=args.num_local_prefix_blocks).to(args.device)
            replay.load_state_dict(model.state_dict())
        cells = []
        grid = [(offset, lag) for offset in range(chunk) for lag in LAGS]
        if args.smoke:
            grid = [(0, 1), (min(15, chunk - 1), 32)]
        # Most cells are a single minibatch. Reuse the graph only while the
        # model, chunk size and query count stay fixed.
        graph = (_BatchGraph(args.device) if chunk > 1 and args.sweep_pairs >= args.eval_batch_size
                 and _use_cuda_graph(args) else None)
        for offset, lag in grid:
            stats, _ = evaluate(replay, args, regime, seed + (8*offset + LAGS.index(lag))*2048,
                                args.sweep_pairs, "offset_and_lag_sweep", offset=offset, lag=lag,
                                _sweep_graph=graph)
            cells.append({"offset_mod_32": offset, "offset": offset % chunk, "lag": lag,
                          **{key: stats[key] for key in ("paired_both_correct", "target_page_accuracy",
                                                         "paired_pages_both_correct",
                                                         "conditional_copy_given_paired_pages",
                                                         "D_target", "D_collateral")}})
        results[str(chunk)] = cells
        del graph
    return results


@torch.inference_mode()
def profile_decode(model, args, regime):
    """Teacher-force successive single tokens through one evolving decode cache."""
    length = max(args.seq_len, 4096)
    warmup, steps = 16, 16 if args.smoke else 128
    gpu = args.device.startswith("cuda")
    result = {"batch_size": 1, "seq_len": length, "num_pages": length // 32,
              "resource_profile": model.resource_profile(length, length // 32),
              "warmup": warmup, "steps": steps, "ms_per_token": None, "peak_vram_mb": None}
    if not gpu:
        return {**result, "timer": "CUDA unavailable on selected device"}
    model.eval()
    tokens = generate_batch(1, seq_len=length, seed=17, regime=regime, device=args.device).tokens[:1]
    suffix = tokens[:, :steps].unbind(1)
    torch.cuda.synchronize(args.device)
    torch.cuda.reset_peak_memory_stats(args.device)
    cache = model.prefill(tokens[:, :-warmup], num_pages=length // 32)
    for token in tokens[:, -warmup:].unbind(1):
        model.decode_step(token, cache)
    torch.cuda.synchronize(args.device)
    result["prefill_peak_vram_mb"] = torch.cuda.max_memory_allocated(args.device) / 2**20
    torch.cuda.reset_peak_memory_stats(args.device)
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for token in suffix:
        model.decode_step(token, cache)
    stop.record()
    stop.synchronize()
    result.update(timer="torch.cuda.Event", ms_per_token=start.elapsed_time(stop) / steps,
                  peak_vram_mb=torch.cuda.max_memory_allocated(args.device) / 2**20)
    return result


def _summary(values):
    mean = statistics.mean(values)
    interval = None
    if len(values) > 1:
        from scipy.stats import t
        n = len(values)
        radius = float(t.ppf(0.975, df=n - 1)) * statistics.stdev(values) / math.sqrt(n)
        interval = [mean - radius, mean + radius]
    return {"mean": mean, "ci95": interval}


def _rate_only(run):
    """Historical statistical summaries have neither trial records nor training history."""
    trial_fields = {"pair_count", "paired_outcomes", "paired_page_hits", "paired_copy_hits",
                    "conditional_copy_given_paired_pages"}
    return ("training" not in run and "seq_len" not in run
            and trial_fields.isdisjoint(run["trained"]["primary"]))


def _probability(value):
    return type(value) in (int, float) and 0. <= value <= 1.


def _validate_primary(run, eval_pairs, *, check_marginals=False):
    """Reconstruct each primary count and rate from 2 * page_hit + exact_copy."""
    primary = run.get("trained", {}).get("primary", {})
    n = primary.get("pair_count")
    outcomes = primary.get("paired_outcomes")
    if (type(n) is not int or n <= 0 or (eval_pairs is not None and n != eval_pairs)
            or n != run.get("eval_pairs", n)
            or not isinstance(outcomes, str) or len(outcomes) != n or not set(outcomes) <= set("0123")):
        raise ValueError("Invalid primary pair_count or paired_outcomes")
    joint = outcomes.count("3")
    hits = joint + outcomes.count("2")
    copies = joint + outcomes.count("1")
    # paired_copy_hits counts joint successes. A correct copy without a
    # page hit (digit 1) still contributes to marginal copy accuracy.
    counts = {"paired_page_hits": hits, "paired_copy_hits": joint}
    for key, expected in counts.items():
        if type(primary.get(key)) is not int or primary[key] != expected:
            raise ValueError(f"Inconsistent primary {key}")
    rates = {"paired_both_correct": copies / n, "paired_pages_both_correct": hits / n,
             "conditional_copy_given_paired_pages": joint / hits if hits else None}
    for key, expected in rates.items():
        value = primary.get(key)
        if expected is None:
            valid = key in primary and value is None
        else:
            valid = type(value) in (int, float) and math.isclose(value, expected, rel_tol=0., abs_tol=1e-12)
        if not valid:
            raise ValueError(f"Inconsistent primary {key}")
    if check_marginals:
        control = primary.get("unrelated_control_accuracy")
        revision = primary.get("unrelated_revision_accuracy")
        deg = primary.get("unrelated_degradation_pp")
        if (not _probability(control) or not _probability(revision) or type(deg) not in (int, float)
                or not math.isclose(deg, 100. * (control - revision), rel_tol=0., abs_tol=1e-9)):
            raise ValueError("Missing or inconsistent primary unrelated_degradation_pp or unrelated marginals")
        for pair_key, marginals in (("paired_both_correct", ("control_payload_accuracy", "payload_exact_accuracy")),
                                    ("paired_pages_both_correct", ("control_page_accuracy", "target_page_accuracy"))):
            for mkey in marginals:
                if mkey in primary:
                    mval = primary[mkey]
                    if not _probability(mval) or primary[pair_key] > mval + 1e-12:
                        raise ValueError(f"Inconsistent primary {pair_key} vs {mkey}")
            if all(key in primary for key in marginals):
                lower = max(0., sum(primary[key] for key in marginals) - 1.)
                if primary[pair_key] < lower - 1e-12:
                    raise ValueError(f"Inconsistent primary {pair_key} below Fréchet lower bound")


def _copy_metrics(groups, seeds):
    """Pool paired counts across seeds and intersect hits on identical primary trials."""
    primary = {arm: [rows[s]["trained"]["primary"] for s in seeds]
               for arm, rows in groups.items()}
    result = {}
    for arm, rows in primary.items():
        complete = all("pair_count" in row for row in rows)
        total = sum(row["pair_count"] for row in rows) if complete else 0
        hits = sum(row["paired_page_hits"] for row in rows) if complete else 0
        joint = sum(row["paired_copy_hits"] for row in rows) if complete else 0
        # Older equal-size runs stored marginal rates only. Those rates do
        # not identify the joint probability needed for conditional copying.
        page_rate = None
        if total:
            copy_rate = sum(row["pair_count"] * row["paired_both_correct"] for row in rows) / total
            page_rate = hits / total
        else:
            copy_rate = statistics.mean(row["paired_both_correct"] for row in rows)
            if all(row.get("paired_pages_both_correct") is not None for row in rows):
                page_rate = statistics.mean(row["paired_pages_both_correct"] for row in rows)
        result[arm] = {
            "paired_both_correct": copy_rate, "paired_pages_both_correct": page_rate,
            "conditional_copy_given_paired_pages": joint / hits if hits else None,
            "common_hit_copy_accuracy": None,
        }
    common = 0
    copies = dict.fromkeys(groups, 0)
    for i, seed in enumerate(seeds):
        data = {group[seed].get("data_seeds", {}).get("primary") for group in groups.values()}
        outcomes = [rows[i].get("paired_outcomes") for rows in primary.values()]
        if (len(data) != 1 or None in data or None in outcomes
                or len({len(x) for x in outcomes}) != 1):
            # Older ledgers do not contain aligned pair outcomes.
            return result, None
        for trial in zip(*outcomes):
            if all(x in "23" for x in trial):
                common += 1
                for arm, x in zip(groups, trial):
                    copies[arm] += x == "3"
    if common:
        for arm in groups:
            result[arm]["common_hit_copy_accuracy"] = copies[arm] / common
    return result, common


def _gate_protocol_error(runs, arguments, contention, *, rate_only=False):
    """Check ledger and run metadata independently so neither can mask a diagnostic."""
    configs = [run["arguments"] for run in runs if "arguments" in run]
    if arguments is not None:
        configs.append(vars(arguments) if isinstance(arguments, argparse.Namespace) else arguments)
    for config in [*configs, *runs]:
        if config.get("isolate_local_qkv") or config.get("centered_va_loss"):
            return "Isolated local QKV and centered VA runs are diagnostic only"
        if config.get("gdn_deadzone") or config.get("clean_context_va_loss"):
            return "GDN deadzone and clean-context VA runs are diagnostic only"
        if config.get("local_loss_weight", 1.) != 1.:
            return "Gate 2 requires local_loss_weight=1.0, other weights are diagnostic only"
    if contention:
        if not rate_only and not configs and not all(
                run.get("reader_warmup") is True and run.get("calibrate_local") is True for run in runs):
            return "Residual contention requires affirmative reader_warmup and calibrate_local (Stage C1B)"
        for key in ("reader_warmup", "calibrate_local"):
            if (any(config.get(key) is not True for config in configs)
                    or any(key in run and run[key] is not True for run in runs)):
                return "Residual contention requires reader_warmup and calibrate_local (Stage C1B)"
        if not rate_only and any(not run.get("shared_reader_sha256") for run in runs):
            return "Residual contention requires verified Stage C1B shared_reader_sha256 on every run"
    return None


def gate2(runs, *, smoke=False, seq_len=4096, eval_pairs=None, prior_4k=None, arguments=None):
    """Intersection test across eligible competitors, pairing by training seed.

    Each route must beat all three baselines. The highest mean accuracy is
    identified for reporting only, never used for post-hoc baseline selection.
    """
    runs = list(runs)
    rate_only = all(_rate_only(run) for run in runs)
    groups = {arm: {} for arm in (*COMPETITORS, "A4")}
    for run in runs:
        if not rate_only:
            _validate_primary(run, eval_pairs, check_marginals=(eval_pairs or 0) >= 2048)
        if run["arm"] in groups:
            group = groups[run["arm"]]
            if run["seed"] in group:
                raise ValueError("Duplicate training seed for this arm")
            group[run["seed"]] = run
    seeds = sorted(groups["A4"])
    report = {
        "status": "HOLD", "quality_route": False, "efficiency_route": False,
        "eligible_at_length": False, "contention_valid": False, "min_serial_local_accuracy": None,
        "strongest_competitor": None, "comparisons": {}, "seeds": seeds,
        "criterion": "paired_both_correct",
        "seq_len": seq_len, "eval_pairs": eval_pairs,
        "budget": "Equal serial stages and remote bytes, ±8% parameters and estimated decode FLOPs",
        "interval": "Two-sided paired Student t across training seeds",
    }
    if not seeds or any(sorted(group) != seeds for group in groups.values()):
        return {**report, "reason": "Require A2, A3, A4 and A7 with the same seeds"}

    def metrics(arm, key):
        return [groups[arm][seed]["trained"]["primary"][key] for seed in seeds]

    rows = [run for group in groups.values() for run in group.values()]
    regimes = {r.get("regime") for r in rows}
    if len(regimes) != 1:
        return {**report, "reason": "Cannot pair different regimes"}
    report["regime"] = rows[0].get("regime")
    report["copy_metrics"], report["common_hit_pairs"] = _copy_metrics(groups, seeds)
    ready = not smoke and len(seeds) >= 3 and seq_len in (4096, 16384)
    contention = report["regime"] == "residual_contention"
    protocol_error = _gate_protocol_error(runs, arguments, contention, rate_only=rate_only)
    report["contention_valid"] = not contention
    local = None
    if contention:
        values = []
        for run in rows:
            primary = run["trained"]["primary"]
            revision = primary.get("local_probe_accuracy")
            control = primary.get("local_control_accuracy", revision if rate_only else None)
            if not _probability(revision) or not _probability(control):
                if ready and not rate_only:
                    report["status"] = "HOLD_INVALID_CONTENTION"
                return {**report, "reason": "Require valid local probe evidence in both worlds"}
            values.extend((revision, control))
        report["min_serial_local_accuracy"] = min(values)
        report["contention_valid"] = protocol_error is None and min(values) >= .90
        local = {arm: metrics(arm, "local_probe_accuracy") for arm in groups}
    accuracy = {arm: metrics(arm, "paired_both_correct") for arm in groups}
    report["strongest_competitor"] = max(COMPETITORS, key=lambda a: statistics.mean(accuracy[a]))
    report["tied_strongest"] = [
        arm for arm in COMPETITORS if statistics.mean(accuracy[arm])
        == statistics.mean(accuracy[report["strongest_competitor"]])
    ]
    collateral = _summary(metrics("A4", "unrelated_degradation_pp"))
    report["unrelated_degradation_pp"] = collateral
    for arm in COMPETITORS:
        delta = _summary([100 * (x - y) for x, y in zip(accuracy["A4"], accuracy[arm])])
        reductions = []
        matched = True
        for seed in seeds:
            ours, other = groups["A4"][seed], groups[arm][seed]
            a, b = ours["resource_profile"], other["resource_profile"]
            matched &= (
                a["remote_bytes_per_decode_token"] == b["remote_bytes_per_decode_token"]
                and a["serial_recurrent_stages"] == b["serial_recurrent_stages"] == 1
                and a["serial_sparse_stages"] == b["serial_sparse_stages"] == 1
                and all(abs(a[k] / b[k] - 1) <= 0.08 + 1e-12
                        for k in ("trainable_params", "estimated_decode_flops"))
            )
            x, y = ours["decode"]["ms_per_token"], other["decode"]["ms_per_token"]
            if all(t is not None and math.isfinite(t) and t > 0 for t in (x, y)):
                reductions.append(100 * (1 - x / y))
        latency = _summary(reductions) if len(reductions) == len(seeds) else None
        lower = delta["ci95"][0] if delta["ci95"] else -math.inf
        local_delta = (_summary([100 * (x - y) for x, y in zip(local["A4"], local[arm])])
                       if local else None)
        local_ok = local_delta is None or local_delta["mean"] >= -1.0 - 1e-10
        report["comparisons"][arm] = {
            "accuracy_difference_pp": delta, "latency_reduction_pct": latency,
            "local_probe_difference_pp": local_delta, "local_noninferiority": local_ok,
            "matched_budget": matched,
            "quality_route": (ready and matched and local_ok and delta["mean"] >= 5 - 1e-10
                              and lower > 0 and collateral["mean"] <= 2),
            "efficiency_route": (ready and matched and local_ok and lower > -1 + 1e-10
                                 and latency is not None and latency["mean"] >= 15 - 1e-10),
        }
    comparisons = report["comparisons"].values()
    for route in ("quality_route", "efficiency_route"):
        report[route] = all(item[route] for item in comparisons)
    if not ready:
        return {**report, "reason": "Smoke or incomplete paired pilot"}

    # A threshold crossed at a single length is never a Gate 2 decision.
    # Verify the provenance of the paired evaluation, not just CLI defaults.
    report["status"] = "PILOT_3SEED_PRELIMINARY"
    validation = [groups["A4"][s].get("data_seeds", {}).get("primary") for s in seeds]
    paired = all([groups[a][s].get("data_seeds", {}).get("primary") for s in seeds] == validation
                 for a in COMPETITORS)
    def disjoint(start, count, other, size):
        return start + count <= other or other + size <= start

    fresh = (paired and None not in validation and (eval_pairs or 0) >= 2048
             and all(disjoint(x, eval_pairs, y, eval_pairs) for x, y in combinations(validation, 2))
             and all("training" in r.get("data_seeds", {}) and
                     disjoint(r["data_seeds"]["training"], len(r.get("training", [])) or 1,
                              first, eval_pairs) for r in rows for first in validation))
    eligible = (len(seeds) >= 5 and (eval_pairs or 0) >= 2048
                and all(r.get("eval_pairs") == eval_pairs and r.get("seq_len", seq_len) == seq_len
                        for r in rows)
                and report["regime"] is not None and fresh
                and all(item["matched_budget"] for item in comparisons))
    report.update(eligible_at_length=eligible, primary_data_seeds=validation)
    # Keep historical rate-only pilot comparisons descriptive. Enforce the
    # floor on trial-backed pilots and every candidate for confirmation.
    if protocol_error or (contention and not report["contention_valid"] and (eligible or not rate_only)):
        report.update(status="HOLD_INVALID_CONTENTION" if contention else "HOLD",
                      eligible_at_length=False, quality_route=False, efficiency_route=False,
                      reason=protocol_error or "Every serial arm and seed must reach 90% local accuracy in both worlds")
        return report
    if not eligible:
        report["reason"] = "Require five matched seeds and at least 2048 fresh pairs per seed"
        return report
    if seq_len == 4096:
        report["reason"] = "4K evidence only. A formal decision requires 16K confirmation."
        return report
    prior = prior_4k or {}
    if not (prior.get("eligible_at_length") and prior.get("seq_len") == 4096
            and (not contention or prior.get("contention_valid") is True)
            and prior.get("regime") == report["regime"] and prior.get("seeds") == seeds
            and prior.get("criterion") == report["criterion"] and prior.get("eval_pairs", 0) >= 2048
            and len(prior.get("primary_data_seeds", [])) == len(seeds)
            and all(disjoint(x, eval_pairs, y, prior["eval_pairs"])
                    for x in validation for y in prior["primary_data_seeds"])):
        report["reason"] = "Need qualifying paired 4K evidence on the same training seeds"
        return report
    report["prior_4k"] = prior
    same_route_pass = ((prior.get("quality_route") and report["quality_route"])
                       or (prior.get("efficiency_route") and report["efficiency_route"]))
    if same_route_pass:
        report["status"] = "GATE2_CONFIRMED_PASS"
    elif all(length.get("comparisons", {}).get(arm, {}).get("latency_reduction_pct") is not None
             for length in (prior, report) for arm in COMPETITORS):
        report["status"] = "GATE2_CONFIRMED_STOP"
    else:
        report["reason"] = "Missing measured CUDA decode latency"
    return report


def _data_seeds(seed, seq_len, confirm, dev_checkpoints=()):
    """Use identical trials across arms and disjoint primary panels by protocol."""
    base = (seed + 1) * 100_000_000
    validation = base + 10_000_000
    if confirm:
        validation = base + (50_000_000 if seq_len == 4096 else 60_000_000)
    seeds = {"training": base, "primary": validation, "stress": base + 20_000_000}
    if dev_checkpoints:
        seeds["dev"] = base + _DEV_OFFSET
    return seeds


def _final_evaluation(model, args, regime, seed):
    """Measure Stage 4B write mass on the host pass used for the paired outcomes."""
    editable = model.memory is not None and model.memory.editable
    valid_k = valid_v = None

    def eligibility(module, inputs, output):
        nonlocal valid_k, valid_v
        _, key, value = output.unflatten(-1, (3, model.heads, -1)).unbind(-3)
        valid_k, valid_v = signed_norm(key)[1], signed_norm(value)[1]

    def writes(out, batch):
        if out.event_logits is None:
            return {}
        if editable:
            gate = deadzone_gate(out.event_logits, tau=.4, valid_k=valid_k, valid_v=valid_v)
        elif model.arm == "A2":
            gate = gdn_write_gate(out.event_logits, gdn_deadzone=model.memory.gdn_deadzone)
        else:
            gate = out.event_logits.sigmoid()
        mass = gate.mean(-1)
        # Archive headers include the masked archive. Candidate write positions
        # are the second ID components of the raw binding and rule clauses.
        archive = torch.arange(mass.size(1), device=mass.device) < batch.num_pages * PAGE_SIZE
        opener = batch.tokens.roll(4, 1)
        candidate = (opener == BIND_OPEN) | (opener == RULE_OPEN)
        masks = {"archive_header": archive, "filler": ~(archive | candidate),
                 "rejected_clause": candidate & ~batch.event_labels,
                 "valid_event": batch.event_labels}
        return {name: (mass * mask).sum(-1) for name, mask in masks.items()}

    hook = model.memory.qkv.register_forward_hook(eligibility) if editable else nullcontext()
    with hook:
        # Shard validation requires the production digit string even for A0/A1.
        primary, effects = evaluate(model, args, regime, seed, args.eval_pairs,
                                    swaps=True, retain_pairs=True, extra_metrics=writes)
    mass = None
    if model.memory is not None:
        mass = {name: primary.pop(name) for name in
                ("archive_header", "filler", "rejected_clause", "valid_event")}
        mass["nuisance_total"] = mass["archive_header"] + mass["filler"] + mass["rejected_clause"]
    return primary, effects, mass


def run_arm(args, regime, arm, seed, shared_state=None):
    torch.manual_seed(seed)
    start = time.perf_counter()
    gpu = args.device.startswith("cuda")
    if gpu:
        torch.cuda.reset_peak_memory_stats(args.device)
    model = Phase2Model(arm, local_probe=(regime == "residual_contention"),
                        full_admission=args.full_admission, use_read_norm=args.use_read_norm,
                        isolate_local_qkv=getattr(args, "isolate_local_qkv", False),
                        gdn_deadzone=getattr(args, "gdn_deadzone", False),
                        clean_context_va_loss=getattr(args, "clean_context_va_loss", False),
                        num_local_prefix_blocks=args.num_local_prefix_blocks).to(args.device)
    if args.reader_warmup != (shared_state is not None):
        raise ValueError("The reader initialization must match the run configuration")
    digest = load_shared_reader_state_dict(model, shared_state) if shared_state is not None else None
    initial_hash = shared_reader_sha256(model.state_dict())
    profile = model.resource_profile(args.seq_len, args.seq_len // 32)
    seeds = _data_seeds(seed, args.seq_len, args.confirm, getattr(args, "dev_checkpoints", ()))
    base, validation, stress = seeds["training"], seeds["primary"], seeds["stress"]
    progress = _TrainingProgress(args, regime, arm, seed, base, digest, start=start, initial_hash=initial_hash)
    if progress.initial_metrics is None:
        progress.initial_metrics, _ = evaluate(model, args, regime, validation, args.eval_pairs)
    initial = progress.initial_metrics
    history = train(model, args, regime, base, progress=progress)
    final, swaps, mass = _final_evaluation(model, args, regime, validation)
    controls = intervention_controls(model, args, regime, base + 40_000_000)
    suites = stress_suite(model, args, regime, stress)
    if args.eval_mode_s and arm in ("A3", "A4"):
        # Replay the very same trials and fitted parameters at C=1.
        sequential = Phase2Model(arm, local_probe=regime == "residual_contention", chunk_size=1,
                                 isolate_local_qkv=model.isolate_local_qkv,
                                 full_admission=model.full_admission, use_read_norm=model.use_read_norm,
                                 num_local_prefix_blocks=args.num_local_prefix_blocks).to(args.device)
        sequential.load_state_dict(model.state_dict())
        condition = "intra_chunk_double_flip"
        base_seed = stress + SLICES.index(condition) * 1_000_000
        suites["mode_s_double_flip"] = {
            path: evaluate(sequential, args, regime, base_seed, args.stress_pairs,
                           condition, double_flip=path)[0] for path in ("ABA", "ABC")
        }
        del sequential
    peak = max(progress.peak_mb, torch.cuda.max_memory_allocated(args.device) / 2**20) if gpu else None
    decode = profile_decode(model, args, regime)
    result = {
        "arm": arm, "seed": seed, "regime": regime, "resource_profile": profile,
        "shared_reader_sha256": digest, "initial_state_sha256": initial_hash,
        "dev_panel": progress.dev_panel, "plateau": _plateau(progress.dev_panel),
        "nuisance_write_mass_per_seq": mass, "scan_backend": progress.scan_backend(),
        "local_lr_scale": _local_lr_scale(vars(args)), "local_loss_weight": args.local_loss_weight,
        "reader_warmup": args.reader_warmup, "calibrate_local": args.calibrate_local,
        "isolate_local_qkv": model.isolate_local_qkv, "centered_va_loss": getattr(args, "centered_va_loss", False),
        "gdn_deadzone": getattr(args, "gdn_deadzone", False), "clean_context_va_loss": model.clean_context_va_loss,
        "eval_pairs": args.eval_pairs, "seq_len": args.seq_len,
        "data_seeds": seeds,
        "step0_untrained": {"primary": initial}, "training": history,
        "trained": {"primary": final, "interventions": swaps, "stress": suites,
                    "intervention_controls": controls},
        "decode": decode, "train_eval_peak_vram_mb": peak, "seconds": time.perf_counter() - progress.start,
    }
    print(f"{regime} {arm} seed={seed} {result['seconds']:.2f}s "
          f"page={initial['target_page_accuracy']:.2%}->{final['target_page_accuracy']:.2%} "
          f"payload={final['payload_exact_accuracy']:.2%} ms/token={decode['ms_per_token']}",
          flush=True)
    return result


def _copy_examples(count, device):
    """Each independent record is the only page visible to its query."""
    tokens = StandaloneCopyReader.random_page(count, device, query_space=4)
    tokens[:, -4], tokens[:, -1] = QUERY_OPEN, QUERY_CLOSE
    tokens[:, -3].random_(ALIAS_START, ID_START)
    tokens[:, -2].random_(REL_START, BYTE_START)
    return tokens, tokens[:, 4:8] - BYTE_START


def _copy_loss(logits, labels, records, attention=None):
    loss = F.cross_entropy(logits.reshape(-1, 256), labels.flatten())
    if attention is not None:
        # Sum probability over all occurrences of the byte, including duplicates.
        matches = records.unsqueeze(-2) == (labels + BYTE_START).unsqueeze(-1)
        weights = attention.log_softmax(-1).masked_fill(~matches, -torch.inf)
        loss = loss - .25 * weights.logsumexp(-1).mean()
    return loss


def _reader_optimizer(model, lr, steps, device):
    # Fit stable within-page roles before the query projection can saturate
    # the attention softmax on a narrow set of directions.
    groups = [
        {"params": [model.reader.role], "lr": 5 * lr},
        {"params": model.reader.remote_q.parameters(), "lr": lr / 4},
        {"params": [p for name, p in model.named_parameters()
                    if name not in ("reader.role", "reader.remote_q.weight")]},
    ]
    optimizer = torch.optim.AdamW(groups, lr=lr, fused=str(device).startswith("cuda"))
    # Keep the copy rate high during alignment, then settle the byte classifiers.
    decay_steps = max(1, steps // 3)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, decay_steps, eta_min=lr / 10)
    return optimizer, decay, decay_steps


def standalone_reader_warmup(device, seed, *, steps=240, archives_per_batch=16,
                             perturbation_scale=1.0, held_out_examples=256, lr=.004):
    """Stage C1. Unpack each 512-token control archive into 16 single-page examples."""
    torch.manual_seed(seed)
    model = StandaloneCopyReader().to(device)
    optimizer, decay, decay_steps = _reader_optimizer(model, lr, steps, device)
    records_per_archive = 16
    count = archives_per_batch * records_per_archive
    for step in range(steps):
        tokens, labels = _copy_examples(count, device)
        optimizer.zero_grad(set_to_none=True)
        logits, attention = model(tokens, perturbation_scale=perturbation_scale, return_attention=True)
        loss = _copy_loss(logits, labels, tokens[:, :PAGE_SIZE], attention if step < 50 else None)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step >= steps - decay_steps:
            decay.step()

    model.eval()
    validation = 100_000_000 * (seed + 1) + 70_000_000
    torch.manual_seed(validation)
    with torch.inference_mode():
        tokens, labels = _copy_examples(held_out_examples, device)
        logits = model(tokens, perturbation_scale=perturbation_scale)
        correct = logits.argmax(-1) == labels
        exact = correct.all(-1).float().mean().item()
    state = shared_reader_state_dict(model)
    report = {
        "seed": seed, "steps": steps, "lr": lr, "cosine_decay_steps": decay_steps,
        "role_lr": 5 * lr, "remote_q_lr": lr / 4,
        "archives_per_batch": archives_per_batch,
        "records_per_archive": records_per_archive, "training_examples": steps * count,
        "warmup_byte_alignment_steps": min(50, steps), "perturbation_scale": perturbation_scale,
        "evaluation_seed": validation, "held_out_examples": len(tokens),
        "payload_exact_accuracy": exact, "byte_accuracy": correct.float().mean().item(),
        "shared_reader_sha256": shared_reader_sha256(state), "passed": exact >= .995,
    }
    return state, report


_JOINT_STEPS = 2400
_TRANSFER_ARMS = ("A0", "A1", *SERIAL)


def _local_examples(count, seed, device):
    # At 512 the benchmark reserves only 40 tokens and samples lags 32..39.
    # Supplement these examples with the shortest default full-window episodes
    # (768 tokens) to cover 32..64. Never rewrite a tag, query or filler token.
    batches = [generate_batch(count, seq_len=length, seed=seed + i,
                              regime="residual_contention") for i, length in enumerate((512, 768))]
    # Both worlds have the same local label. Use one suffix per independent pair.
    tokens = torch.cat([b.tokens[::2, -LOCAL_WINDOW:] for b in batches]).to(device)
    page = torch.cat([b.tokens[::2, :PAGE_SIZE] for b in batches]).to(device)
    labels = torch.cat([b.local_values[::2] for b in batches]).to(device)
    return tokens, page, labels


@torch.inference_mode()
def _transfer_checks(state, batch, copy_tokens, labels, seed, perturbation_scale):
    """Measure full, untrained arms separately from the perturbed standalone tests."""
    device = batch.tokens.device
    results = {}
    position = copy_tokens.new_tensor([copy_tokens.size(1) - 1])

    def perturb(module, args, q):
        return q + StandaloneCopyReader._perturbation(q, perturbation_scale)

    for arm in _TRANSFER_ARMS:
        torch.manual_seed(seed)
        model = Phase2Model(arm, local_probe=True, use_read_norm=False).to(device).eval()
        digest = load_shared_reader_state_dict(model, state)
        # Perturb the one-page task only. The full 4K pass below uses each
        # arm's actual recurrent path and selected page without a hook.
        with model.reader.remote_q.register_forward_hook(perturb):
            copy = model(copy_tokens, position, num_pages=1)
        exact = (copy.payload_logits[:, 0].argmax(-1) == labels).all(-1)
        local_hits, selected_hits = [], []
        for start in range(0, len(batch.tokens), 16):
            tokens = batch.tokens[start:start + 16]
            out = model(tokens, batch.query_positions[:1])
            local_hits.append(out.local_logits[:, 0].argmax(-1) == batch.local_values[start:start + 16])
            # Routing is untrained. Check copying from the actually selected
            # page without granting the model an oracle route.
            page = out.route_logits[:, 0].argmax(-1)
            records = tokens[:, :batch.num_pages * PAGE_SIZE].unflatten(1, (-1, PAGE_SIZE))
            target = records[torch.arange(len(tokens), device=device), page, 4:8] - BYTE_START
            selected_hits.append((out.payload_logits[:, 0].argmax(-1) == target).all(-1))
        local = torch.cat(local_hits).float()
        results[arm] = {
            "shared_reader_sha256": digest,
            "remote_copy_exact": exact.float().mean().item(),
            "selected_page_copy_exact_4k": torch.cat(selected_hits).float().mean().item(),
            "local_control_accuracy": local[::2].mean().item(),
            "local_revision_accuracy": local[1::2].mean().item(),
        }
    return results


def standalone_joint_reader_warmup(device, seed, *, steps=_JOINT_STEPS, archives_per_batch=16,
                                   perturbation_scale=1.0, held_out_examples=256, lr=.004):
    """Stage C1B. Fit isolated and post-fusion copying alongside random-lag local CE."""
    torch.manual_seed(seed)
    model = StandaloneCopyReader(local_probe=True).to(device)
    optimizer, decay, decay_steps = _reader_optimizer(model, lr, steps, device)
    count = archives_per_batch * 16
    base = (seed + 1) * 100_000_000
    position = torch.tensor([LOCAL_WINDOW - 1], device=device)
    grad_norms = []
    for step in range(steps):
        tokens, labels = _copy_examples(count, device)
        suffix, page, local = _local_examples(archives_per_batch, base + 71_000_000 + 2*step, device)
        optimizer.zero_grad(set_to_none=True)
        # During settling, alternate clean updates with embedding weight noise
        # to tolerate the private residual block added at transfer. Keep the
        # raw byte vectors, the forward path and the saved checkpoint clean.
        noisy = step >= steps - decay_steps and step % 2 == 0
        if noisy:
            with torch.no_grad():
                rows = model.embedding.weight[:BYTE_START]
                clean = rows.clone()
                rows.add_(torch.randn_like(rows), alpha=.2)
        logits, attention = model(tokens, perturbation_scale=perturbation_scale, return_attention=True)
        loss = _copy_loss(logits, labels, tokens[:, :PAGE_SIZE], attention if step < 50 else None)
        predicted, weights, payload = model.forward_local(
            suffix, position, archive=page, perturbation_scale=perturbation_scale,
            return_attention=True, return_payload=True)
        # The local task shares the fused hidden state with the byte classifier.
        # Keep the latter accountable for the random page even when local KV is active.
        loss = loss + F.cross_entropy(predicted[:, 0], local)
        loss = loss + _copy_loss(payload[:, 0], page[:, 4:8] - BYTE_START, page)
        if step < steps - decay_steps:
            # As in C1, align to all occurrences of the target class during
            # early training. No marker index or relative lag enters the reader.
            match = suffix == (local[:, None] + REL_START)
            mass = (weights[:, 0] * match[:, None]).sum(-1)
            loss = loss - mass.clamp_min(1e-30).log().mean()
        loss.backward()
        if noisy:
            with torch.no_grad():
                rows.copy_(clean)
        grad_norms.append(model.local_head.weight.grad.norm())
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step >= steps - decay_steps:
            decay.step()

    model.eval()
    state = shared_reader_state_dict(model)
    # Reserve a fresh panel, separate from the 72M offset used to tune C1B.
    validation = base + 73_000_000
    torch.manual_seed(validation)
    with torch.inference_mode():
        tokens, labels = _copy_examples(held_out_examples, device)
        logits = model(tokens, perturbation_scale=perturbation_scale)
        correct = logits.argmax(-1) == labels
        exact = correct.all(-1).float().mean().item()
        batch = generate_batch(held_out_examples, seq_len=4096, seed=validation + 1,
                               regime="residual_contention", device=device)
        suffix = batch.tokens[:, -LOCAL_WINDOW:]
        logits, weights = model.forward_local(
            suffix, position, archive=batch.tokens[:, :PAGE_SIZE],
            perturbation_scale=perturbation_scale, return_attention=True)
        hits = (logits[:, 0].argmax(-1) == batch.local_values).float()
        control, revision = hits[::2].mean().item(), hits[1::2].mean().item()
        value = (suffix == LOCAL_TAG_OPEN).long().argmax(-1) + 2
        mass = weights[:, 0].gather(-1, value[:, None, None].expand(-1, model.heads, 1))
        transfer = _transfer_checks(state, batch, tokens, labels, seed, perturbation_scale)
    report = {
        "seed": seed, "steps": steps, "lr": lr, "cosine_decay_steps": decay_steps,
        "archives_per_batch": archives_per_batch, "training_examples": steps * count,
        "local_training_lengths": [512, 768], "local_examples_per_length": steps * archives_per_batch,
        "local_training_seed": base + 71_000_000, "settling_embedding_noise_std": .2,
        "warmup_byte_alignment_steps": min(50, steps),
        "local_alignment_steps": steps - decay_steps, "perturbation_scale": perturbation_scale,
        "evaluation_seed": validation, "held_out_examples": len(tokens),
        "local_evaluation_seed": validation + 1, "local_eval_pairs": held_out_examples,
        "local_eval_seq_len": 4096, "local_control_accuracy": control,
        "local_revision_accuracy": revision,
        "local_ce": F.cross_entropy(logits[:, 0], batch.local_values).item(),
        "local_attention_mass_on_value_token": mass.mean().item(),
        "local_tag_lag_range": [int((position - value + 2).min()), int((position - value + 2).max())],
        "local_head_mean_gradient_norm": torch.stack(grad_norms).mean().item(),
        "remote_copy_exact": exact, "payload_exact_accuracy": exact,
        "byte_accuracy": correct.float().mean().item(), "step0_transfer": transfer,
        "shared_reader_sha256": shared_reader_sha256(state),
        "passed": (exact >= .995 and min(control, revision) >= .90
                   and all(row["remote_copy_exact"] >= .995 for row in transfer.values())),
    }
    return state, report


def _checked_reader(device, seed, *, calibrate_local=False, **options):
    warmup = standalone_joint_reader_warmup if calibrate_local else standalone_reader_warmup
    state, report = warmup(device, seed, **options)
    print(json.dumps(report, allow_nan=False), flush=True)
    if not report["passed"]:
        if calibrate_local:
            raise SystemExit("Stage C1B requires 99.5% remote and 90% local in both worlds. HOLD.")
        raise SystemExit("Stage C1 held-out exact copying below 99.5%. Gate 2 remains on hold.")
    return state, report


def _valid_reader_check(check, joint, *, steps=None, archives_per_batch=16,
                        held_out_examples=256, lr=.004, perturbation_scale=1.):
    """Use the same C1/C1B requirements for caches, shards and prior ledgers."""
    steps = steps if steps is not None else (_JOINT_STEPS if joint else 240)
    if joint:
        transfer = check.get("step0_transfer")
        if not isinstance(transfer, dict):
            return False
        for arm in _TRANSFER_ARMS:
            row = transfer.get(arm)
            if not isinstance(row, dict) or row.get("shared_reader_sha256") != check.get("shared_reader_sha256"):
                return False
            exact = row.get("remote_copy_exact")
            if type(exact) not in (int, float) or not .995 <= exact <= 1.:
                return False
    return (check.get("passed") is True and check.get("payload_exact_accuracy", 0) >= .995
            and check.get("held_out_examples") == held_out_examples
            and check.get("perturbation_scale") == perturbation_scale
            and check.get("steps") == steps and check.get("lr", .004) == lr
            and check.get("archives_per_batch") == archives_per_batch
            and bool(check.get("shared_reader_sha256"))
            and (not joint or (type(check.get("remote_copy_exact")) in (int, float)
                               and math.isclose(check["remote_copy_exact"], check["payload_exact_accuracy"],
                                                rel_tol=0., abs_tol=1e-12)
                               and check.get("local_control_accuracy", 0) >= .90
                               and check.get("local_revision_accuracy", 0) >= .90
                               and check.get("local_eval_pairs") == held_out_examples
                               and check.get("local_eval_seq_len") == 4096)))


def _cached_reader(device, seed, cache_dir, *, calibrate_local=False, **options):
    if not cache_dir:
        return _checked_reader(device, seed, calibrate_local=calibrate_local, **options)
    import fcntl

    kind = "joint" if calibrate_local else "copy"
    path = Path(cache_dir) / f"reader_{kind}_seed{seed}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the lock on a stable inode, separate from the atomically replaced file.
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cached = path.exists()
        if cached:
            state, check = torch.load(path, map_location="cpu", weights_only=True)
        else:
            state, check = _checked_reader(device, seed, calibrate_local=calibrate_local, **options)
        if (check.get("seed") != seed or not _valid_reader_check(check, calibrate_local, **options)
                or shared_reader_sha256(state) != check["shared_reader_sha256"]):
            raise ValueError(f"Reader checkpoint failed protocol or SHA-256 verification: {path}")
        if cached:
            print(json.dumps(check, allow_nan=False), flush=True)
        else:
            with _atomic_file(path) as temp:
                torch.save((state, check), temp)
        return state, check


def oracle_copy_check(args, arm, seed, *, steps, archives):
    """Train only on byte labels with forced pages. No oracle enters a scored run.

    Replicating a query over every complete page amortizes the recurrent
    pass. During warmup, head h is encouraged to attend to a token matching
    byte h. All duplicate matches share credit. No byte position is supplied.
    After warmup use only the final 4 x 256 classifier cross entropy.
    """
    torch.manual_seed(seed)
    model = Phase2Model(arm, full_admission=args.full_admission,
                        use_read_norm=args.use_read_norm).to(args.device)
    lr = args.lr
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, fused=args.device.startswith("cuda"))
    base = seed * 100_000_000
    warmup = min(50, steps // 3)
    history = []
    for step in range(steps):
        batch = generate_batch(archives, seq_len=args.seq_len, seed=base + 1000 + step,
                               device=args.device)
        # Both worlds share the archive. Each example below has distinct
        # pages and independently sampled random payloads.
        tokens = batch.tokens[::2]
        pages = torch.arange(batch.num_pages, device=args.device).expand(archives, -1)
        pos = batch.query_positions[0].expand(batch.num_pages)
        raw = tokens.view(archives, -1, PAGE_SIZE)[:, :batch.num_pages]
        y = raw[..., 4:8] - BYTE_START
        optimizer.zero_grad(set_to_none=True)
        out = model(tokens, pos, oracle_pages=pages)
        loss = _copy_loss(out.payload_logits, y, raw,
                          out.oracle_attention_logits if step < warmup else None)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step == 0 or (step + 1) % 25 == 0 or step + 1 == steps:
            exact = (out.payload_logits.argmax(-1) == y).all(-1).float().mean().item()
            history.append({"step": step + 1, "training_exact": exact, "loss": loss.item()})
            print(f"{arm} oracle step {step + 1} 32-bit match {exact:.2%}", flush=True)
    validation = base + 10_000_000
    stats, _ = evaluate(model, args, REGIMES[0], validation, args.eval_pairs, oracle=True)
    passed = min(stats["payload_exact_accuracy"], stats["control_payload_accuracy"]) >= .95
    report = {"arm": arm, "seed": seed, "steps": steps, "archives_per_batch": archives,
              "lr": lr, "warmup_byte_alignment_steps": warmup, "training": history,
              "evaluation": stats, "evaluation_seed": validation, "passed": passed}
    return model, report


@torch.inference_mode()
def short_metrics(model, args, seed):
    """Fresh independent pairs with a hard single-page read. No teacher."""
    model.eval()
    rows = []
    for start in range(0, args.eval_pairs, args.eval_batch_size):
        x, pos, pages, payloads = short_control_batch(
            min(args.eval_pairs - start, args.eval_batch_size), seq_len=args.seq_len,
            seed=seed + start, device=args.device,
        )
        out = model(x, pos)
        exact = (out.payload_logits[:, 0].argmax(-1) == payloads).all(-1).reshape(-1, 2)
        hit = out.route_logits[:, 0].argmax(-1) == pages
        rows.append({"paired_both_correct": exact.all(1), "control_payload_accuracy": exact[:, 0],
                     "payload_exact_accuracy": exact[:, 1],
                     "paired_pages_both_correct": hit.reshape(-1, 2).all(1)})
    return _aggregate(rows)


def _short_binding_losses(model, tokens, events, context, projections):
    """Training-only supervision for admission and alias equality.

    The ten clauses have no fixed order of initial writes. Score the two
    modality signs at each candidate write and upweight these rare tokens.
    Neither the gold record nor its location supplies a key or slot label.
    """
    candidate = tokens.roll(4, 1) == BIND_OPEN
    valid = (tokens.roll(6, 1) < MOD_A0 + 2) == (tokens.roll(5, 1) < MOD_B0 + 2)
    labels = (candidate & valid).unsqueeze(-1).expand_as(events)
    bce = F.binary_cross_entropy_with_logits(events, labels.float(), reduction="none")
    event = (bce * (1 + 55 * candidate.float()).unsqueeze(-1)).mean()

    # Static shape for CUDA graphs. All ten alias labels enter symmetrically,
    # including those of rejected clauses. No slot index is prescribed.
    writes = candidate.int().topk(SHORT_CLAUSES, dim=1).indices
    rows = torch.arange(len(tokens), device=tokens.device)[:, None]
    aliases = tokens[rows, writes - 3]
    q, k, _ = projections.chunk(3, -1)

    def heads(x):
        return x.unflatten(-1, (model.heads, -1))

    similarity = (F.normalize(heads(q[:, -1:]), dim=-1)
                  * F.normalize(heads(k[rows, writes]), dim=-1)).sum(-1)
    match = aliases == tokens[:, -3:-2]
    alias = (similarity - match.unsqueeze(-1).float()).square().mean()
    if model.memory.slots:
        slots = heads(model.memory.slot_logits(context[rows, writes])).softmax(-1).transpose(1, 2)
        same_alias = aliases[:, None, :, None] == aliases[:, None, None, :]
        alias = alias + (slots @ slots.mT - same_alias.float()).square().mean()
    return event, alias


def short_learning_check(args, arm, seed, common):
    """Train on fresh episodes, then test hard routing without any supervision."""
    start = time.perf_counter()
    torch.manual_seed(seed)
    model = Phase2Model(arm, full_admission=args.full_admission,
                        use_read_norm=args.use_read_norm).to(args.device)
    digest = load_shared_reader_state_dict(model, common)
    fast, slow = [], []
    routing = ("memory.", "reader.pool", "reader.address", "embedding.", "first_norm.")
    for name, parameter in model.named_parameters():
        (fast if name.startswith(routing) else slow).append(parameter)
    gpu = args.device.startswith("cuda")
    optimizer = torch.optim.AdamW([{"params": fast, "lr": args.lr},
                                   {"params": slow, "lr": args.lr / 7}], fused=gpu)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps,
                                                         eta_min=args.lr / 35)
    base = seed * 100_000_000

    def backward(x, pos, pages, payloads):
        optimizer.zero_grad(set_to_none=True)
        features = []
        with model.memory.qkv.register_forward_hook(
                lambda module, inputs, output: features.append((inputs[0], output))):
            out = model(x, pos, soft_routing=True)
        scores = out.route_logits[:, 0]
        route = F.cross_entropy(scores, pages)
        copy = F.cross_entropy(out.payload_logits.reshape(-1, 256), payloads.flatten())
        event, alias = _short_binding_losses(model, x, out.event_logits, *features[0])
        loss = route + .1 * copy + event + 2 * alias
        loss.backward()
        hit = (scores.argmax(-1) == pages).reshape(-1, 2).all(1)
        exact = (out.payload_logits[:, 0].argmax(-1) == payloads).reshape(-1, 8).all(1)
        return loss.detach(), hit.float().mean(), exact.float().mean()

    history = []
    for step in range(args.steps):
        batch = short_control_batch(args.batch_size, seq_len=args.seq_len,
                                    seed=base + 2000 + step, device=args.device, stratified=True)
        if not gpu or step < 4:
            metrics = backward(*batch)
        else:
            # Replay only the fixed-shape forward/backward. Each replay
            # receives new tokens and labels. AdamW and the LR schedule
            # remain outside capture, as does hard single-page validation.
            if step == 4:
                static = batch
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    metrics = backward(*static)
            else:
                for buffer, tensor in zip(static, batch):
                    buffer.copy_(tensor)
            graph.replay()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step == 0 or (step + 1) % 50 == 0 or step + 1 == args.steps:
            loss, hit, exact = metrics
            history.append({"step": step + 1, "soft": True, "loss": loss.item(),
                            "training_paired_pages": hit.item(),
                            "training_paired_exact": exact.item()})
            print(f"{arm} step {step + 1} paired {history[-1]['training_paired_exact']:.2%}",
                  flush=True)
    validation = base + 20_000_000
    stats = short_metrics(model, args, validation)
    return {"arm": arm, "seed": seed, "shared_reader_sha256": digest,
            "soft_steps": args.steps, "training": history,
            "evaluation_seed": validation, "evaluation": stats,
            "seconds": time.perf_counter() - start,
            "passed": min(stats["paired_both_correct"], stats["paired_pages_both_correct"]) >= .70}


def learning_controls(args, directory, hardware):
    oracle = args.oracle_copy_check
    kind = "oracle_copy_check" if oracle else "short_learning_check"
    path = directory / f"{kind}_{args.seq_len}_{'-'.join(args.arms)}.json"
    report = {"run_type": kind, "arguments": _ledger_arguments(args), "hardware": hardware,
              "torch_version": torch.__version__, "gate2": {"status": "HOLD"},
              "oracle_copy": [], "reader_warmups": [], "runs": [], "complete": False}
    if not oracle:
        report["scope"] = (
            "Four shuffled bindings and one fresh destination among independently sampled "
            "composite IDs per pair, five invalid distractors, constant filler and fresh bytes. "
            "Shared non-recurrent copy warmup. Stratified training with soft routing, write "
            "validity and alias similarity losses (including slot overlap for A7). Independent "
            "unstratified validation with raw tokens, hard K=1 routing and no oracle."
        )
    start = time.perf_counter()
    for seed in args.seeds:
        if oracle:
            for arm in args.arms:
                _, check = oracle_copy_check(args, arm, seed, steps=args.steps, archives=args.batch_size)
                report["oracle_copy"].append(check)
                print(f"{arm} held-out oracle {check['evaluation']['payload_exact_accuracy']:.2%}",
                      flush=True)
        else:
            common, check = _cached_reader(args.device, seed, args.reader_cache_dir)
            report["reader_warmups"].append(check)
            for arm in args.arms:
                result = short_learning_check(args, arm, seed, common)
                report["runs"].append(result)
                print(f"{arm} held-out paired {result['evaluation']['paired_both_correct']:.2%}",
                      flush=True)
                path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    passed = all(r["passed"] for r in report["oracle_copy"] + report["runs"])
    report.update(complete=True, passed=passed, seconds=time.perf_counter() - start)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Saved {path} in {report['seconds']:.2f}s")
    if not passed:
        raise SystemExit("Learning control below threshold. Gate 2 remains on hold.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--confirm", action="store_true", help="Independent five-seed confirmation")
    mode.add_argument("--oracle-copy-check", action="store_true")
    mode.add_argument("--short-learning-check", action="store_true")
    mode.add_argument("--standalone-reader-check", action="store_true",
                      help="Check Stage C1 copying on fresh perturbed queries and print JSON")
    mode.add_argument("--standalone-joint-check", action="store_true",
                      help="Check Stage C1B copying, local accuracy and step-zero transfer")
    mode.add_argument("--merge-shards", help="Quoted glob, directory or path of completed shard JSONs")
    parser.add_argument("--merged-out", help="Output path for the reconstructed Gate 2 ledger")
    parser.add_argument("--expected-seeds", help="Exact comma-separated training seeds for a complete merge")
    parser.add_argument("--expected-arms", help="Exact comma-separated arm names for a complete merge")
    parser.add_argument("--shard-out", help="Write one regime's selected seeds and arms here")
    parser.add_argument("--reader-cache-dir", help="Share verified C1/C1B weights by seed")
    parser.add_argument("--ckpt-dir", help="Save training checkpoints by regime, arm and seed")
    parser.add_argument("--ckpt-every", type=int, default=500, help="Steps between saves (default 500)")
    parser.add_argument("--resume-from", help="Checkpoint file, or directory of per-run checkpoints")
    parser.add_argument("--prior-4k", help="Completed matching 4K confirmation JSON for a 16K decision")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-cuda-graph", action="store_true",
                        help="Use eager training and evaluation for the competitive arms")
    parser.add_argument("--arms")
    parser.add_argument("--regime", choices=REGIMES, help="Default pilot runs both regimes")
    parser.add_argument("--full-admission", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--read-norm", dest="use_read_norm", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--aux-supervision",
                        choices=("route_only", "route_plus_event", "path_c", "short_binding"))
    parser.add_argument("--reader-warmup", action="store_true",
                        help="Initialize every arm from the same verified Stage C1 state per seed")
    parser.add_argument("--calibrate-local", action="store_true",
                        help="Use the joint Stage C1B reader with --reader-warmup")
    parser.add_argument("--local-loss-weight", type=float, default=1.0)
    parser.add_argument("--isolate-local-qkv", action="store_true",
                        help="A3 diagnostic using the clean stream for local Q/K/V only")
    parser.add_argument("--gdn-deadzone", action="store_true",
                        help="A2 diagnostic with matched deadzone writes and unchanged GDN decay")
    va = parser.add_mutually_exclusive_group()
    va.add_argument("--centered-va-loss", action="store_true",
                    help="Use query displacement for residual-arm lexical alignment")
    va.add_argument("--clean-context-va-loss", action="store_true",
                    help="Use per-query displacement from the pre-residual context")
    parser.add_argument("--lexical-align", action="store_true")
    parser.add_argument("--stratified-event", action="store_true")
    parser.add_argument("--soft-fraction", type=float, help="Fraction of training with soft routing")
    parser.add_argument("--seeds")
    parser.add_argument("--seq-len", type=int)
    parser.add_argument("--num-local-prefix-blocks", type=int, choices=(0, 2), default=0)
    parser.add_argument("--eval-mode-s", action="store_true",
                        help="Also replay A3/A4 double flips at C=1 with the trained weights")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--reader-lr-scale", type=float, default=1.0,
                        help="Optional shared LR multiplier for Stage C1 warmed reader weights")
    parser.add_argument("--local-lr-scale", type=float,
                        help="Local reader and probe LR multiplier (default reader scale for C1B, else 1)")
    parser.add_argument("--lambda-r", type=float, default=1.0)
    parser.add_argument("--lambda-e", type=float, default=0.5)
    parser.add_argument("--lambda-a", type=float, default=1.0)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int, help="Training pairs (independent archives for oracle)")
    parser.add_argument("--eval-batch-size", type=int)
    parser.add_argument("--eval-pairs", type=int)
    parser.add_argument("--dev-checkpoints", default="", help="Comma-separated training steps for fixed dev evaluation")
    parser.add_argument("--dev-pairs", type=int, default=1024)
    parser.add_argument("--stress-pairs", type=int)
    parser.add_argument("--sweep-pairs", type=int, help="Pairs per offset and lag cell")
    args = parser.parse_args(argv)
    if (args.gdn_deadzone or args.clean_context_va_loss) and not (args.smoke or args.pilot):
        parser.error("Path A diagnostics require --smoke or --pilot and cannot be used with --confirm")
    if bool(args.merge_shards) != bool(args.merged_out):
        parser.error("Use --merge-shards together with --merged-out")
    if args.ckpt_every <= 0:
        parser.error("--ckpt-every must be positive")
    if (args.shard_out or args.ckpt_dir or args.resume_from) and not (
            args.smoke or args.pilot or args.confirm):
        parser.error("Sharding and training checkpoints require --smoke, --pilot or --confirm")
    if args.merge_shards:
        if args.expected_seeds is not None:
            try:
                args.expected_seeds = [int(s) for s in args.expected_seeds.split(",")]
            except ValueError:
                parser.error("Expected seeds must be integers")
            if min(args.expected_seeds) < 0 or len(args.expected_seeds) != len(set(args.expected_seeds)):
                parser.error("Use distinct nonnegative expected seeds")
        if args.expected_arms is not None:
            args.expected_arms = [a.strip() for a in args.expected_arms.split(",")]
            if (len(set(args.expected_arms)) != len(args.expected_arms)
                    or not set(args.expected_arms).issubset(ARMS)):
                parser.error(f"Choose distinct expected arms from {','.join(ARMS)}")
        return args
    if args.expected_seeds is not None or args.expected_arms is not None:
        parser.error("Use --expected-seeds and --expected-arms with --merge-shards")
    control = args.oracle_copy_check or args.short_learning_check
    standalone = args.standalone_reader_check or args.standalone_joint_check
    if standalone:
        length = 4096 if args.standalone_joint_check else PAGE_SIZE + 4
        steps = _JOINT_STEPS if args.standalone_joint_check else 240
        for field, default in (("steps", steps), ("batch_size", 16), ("eval_pairs", 256),
                               ("lr", .004), ("seq_len", length)):
            if getattr(args, field) is None:
                setattr(args, field, default)
        if args.seq_len != length:
            parser.error(f"This standalone check requires --seq-len {length}")
    if not math.isfinite(args.local_loss_weight) or args.local_loss_weight < 0:
        parser.error("Local loss weight must be finite and nonnegative")
    args.calibrate_local |= args.standalone_joint_check
    if args.calibrate_local:
        if not args.standalone_joint_check and (not args.reader_warmup or control or standalone):
            parser.error("Use --calibrate-local with --reader-warmup or --standalone-joint-check")
        if args.regime == "standard_revision":
            parser.error("Stage C1B requires a local probe")
        args.regime = "residual_contention"
    args.local_lr_scale = _local_lr_scale(vars(args))
    if not math.isfinite(args.local_lr_scale) or args.local_lr_scale <= 0:
        parser.error("Local LR scale must be finite and positive")
    if args.shard_out and not args.regime:
        if not args.smoke:
            parser.error("Choose one --regime for --shard-out")
        args.regime = REGIMES[0]
    if args.aux_supervision is None:
        args.aux_supervision = "short_binding" if args.short_learning_check else "route_only"
    path_c = args.aux_supervision == "path_c"
    args.lexical_align |= path_c or args.centered_va_loss or args.clean_context_va_loss
    args.stratified_event |= path_c
    args.reader_warmup |= standalone or args.short_learning_check
    if args.soft_fraction is None:
        args.soft_fraction = .6 if path_c else 0.
    if not 0 <= args.soft_fraction <= 1:
        parser.error("Soft routing fraction must be in [0, 1]")
    if not math.isfinite(args.lambda_a) or args.lambda_a < 0:
        parser.error("Lexical weight must be finite and nonnegative")
    if (args.aux_supervision == "short_binding") != args.short_learning_check:
        parser.error("short_binding supervision is exclusive to --short-learning-check")
    if args.arms is None:
        args.arms = "A4" if args.oracle_copy_check else ",".join(SERIAL if control else ARMS)
    args.arms = [a.strip() for a in args.arms.split(",")]
    if len(set(args.arms)) != len(args.arms) or not set(args.arms).issubset(ARMS):
        parser.error(f"Choose distinct arms from {','.join(ARMS)}")
    if (args.isolate_local_qkv or args.centered_va_loss) and not (args.smoke or args.pilot):
        parser.error("Diagnostic controls require --smoke or --pilot and cannot be used with --confirm")
    if args.isolate_local_qkv and args.arms != ["A3"]:
        parser.error("--isolate-local-qkv requires --arms A3")
    if args.centered_va_loss and not set(args.arms).issubset(COMPETITORS):
        parser.error("--centered-va-loss requires residual arms A2, A3 or A7")
    if args.gdn_deadzone and args.arms != ["A2"]:
        parser.error("--gdn-deadzone requires --arms A2")
    if args.clean_context_va_loss and not set(args.arms).issubset(COMPETITORS):
        parser.error("--clean-context-va-loss requires residual arms A2, A3 or A7")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    default_seeds = ("0" if args.smoke or control or standalone
                     else ("0,1,2,3,4" if args.confirm else "0,1,2"))
    args.seeds = [int(s) for s in (args.seeds or default_seeds).split(",")]
    if len(args.seeds) != len(set(args.seeds)) or min(args.seeds) < 0:
        parser.error("Use distinct nonnegative training seeds")
    if args.seq_len is None:
        args.seq_len = 512 if control else 4096
    if args.lr is None:
        args.lr = .007 if args.short_learning_check else (.004 if control else .001)
    if args.batch_size is None:
        args.batch_size = 16 if control else 1
    if args.eval_batch_size is None:
        args.eval_batch_size = 8 if args.seq_len <= 4096 else 2
    for key, smoke, pilot, check in (("steps", 2, 1000, 225 if args.oracle_copy_check else 540),
                                     ("eval_pairs", 16, 2048, 128),
                                     ("stress_pairs", 2, 64, 2)):
        if getattr(args, key) is None:
            setattr(args, key, check if control else (smoke if args.smoke else pilot))
    if args.sweep_pairs is None:
        args.sweep_pairs = 2 if args.smoke else min(args.stress_pairs, 8)
    try:
        args.dev_checkpoints = sorted(map(int, args.dev_checkpoints.split(","))) if args.dev_checkpoints else []
    except ValueError:
        parser.error("Development checkpoints must be comma-separated integers")
    if (len(args.dev_checkpoints) != len(set(args.dev_checkpoints))
            or any(not 1 <= s <= args.steps for s in args.dev_checkpoints)):
        parser.error("Choose distinct development checkpoints in [1, --steps]")
    if min(args.steps, args.batch_size, args.eval_batch_size, args.eval_pairs, args.stress_pairs,
           args.dev_pairs, args.sweep_pairs, args.lr, args.reader_lr_scale, args.lambda_r, args.lambda_e) <= 0:
        parser.error("Counts, rates and loss weights must be positive")
    if args.pilot and (args.seq_len not in (4096, 16384) or args.eval_pairs < 512
                       or (not args.shard_out and len(args.seeds) < 3)):
        parser.error("Pilot needs 4K or 16K, at least 512 evaluation pairs and three seeds")
    if args.confirm and (args.seq_len not in (4096, 16384) or args.eval_pairs < 2048
                         or (not args.shard_out and
                             (len(args.seeds) < 5 or not set(SERIAL).issubset(args.arms)))):
        parser.error("Confirmation requires 4K or 16K, 2048+ pairs, five seeds and all serial arms")
    if args.prior_4k and (not args.confirm or args.seq_len != 16384 or not args.regime):
        parser.error("Use --prior-4k with --confirm --seq-len 16384 and the matching --regime")
    if control and (args.seq_len not in range(512, 1025, 32) or args.num_local_prefix_blocks
                    or args.regime == REGIMES[1] or args.aux_supervision in ("route_plus_event", "path_c")
                    or not set(args.arms).issubset(SERIAL)):
        parser.error("Use 512–1024 tokens, serial arms and two blocks for standard learning controls")
    return args


def _reader_hashes(report):
    checks = report.get("reader_warmups", [])
    seeds = {run["seed"] for run in report["runs"]}
    args = report["arguments"]
    if args.get("calibrate_local") and (not args.get("reader_warmup")
                                        or report.get("regime") != "residual_contention"):
        raise ValueError("Stage C1B calibration requires reader_warmup and residual_contention")
    hashes = {check["seed"]: check["shared_reader_sha256"] for check in checks}
    if (len(checks) != len(hashes)
            or set(hashes) != (seeds if args.get("reader_warmup") else set())
            or any(not _valid_reader_check(check, args.get("calibrate_local")) for check in checks)
            or any(run.get("shared_reader_sha256") != hashes.get(run["seed"])
                   for run in report["runs"])):
        raise ValueError("Ledger lacks matching Stage C1 checkpoints or reader hashes")
    return hashes


def _per_seed(value, seed):
    # Legacy ledgers identify one machine. Heterogeneous clusters can use
    # different accelerators across seeds, but must pair arms on the same one.
    if isinstance(value, dict):
        value = value.get(str(seed))
    if not isinstance(value, str) or not value:
        raise ValueError(f"Missing placement for seed {seed}")
    return value


def _ledger_metadata(seq_len):
    return {
        "torch_version": torch.__version__, "dtype": "float32",
        "architecture": {"d_model": 128, "n_heads": 4, "ffn_hidden": 256,
                         "page_size": 16, "chunk_size": 16, "local_window": 128,
                         "remote_pages": 1, "num_pages": seq_len // 32},
        "optimizer": {"name": "AdamW", "weight_decay": 0.01, "schedule": "cosine",
                      "gradient_clip": 1.0, "slice_schedule": list(TRAIN_MIX)},
        "conventions": {
            "accuracy": "Gate 2 requires exact 32-bit matches in both worlds on the same pair",
            "paired_outcomes": "One digit per primary pair, 2 times paired page hit plus paired exact copy",
            "conditional_copy_given_paired_pages": "Pooled joint successes divided by paired page hits, null without hits",
            "common_hit_copy_accuracy": "Paired exact copy on the intersection of A2, A3, A4 and A7 page hits",
            "KL": "control || revision and host || intervention, in nats",
            "stale": "Only changed targets count. Null when no stale page exists.",
            "key_geometry": "Per-head eigenspectrum entropy rank and pairwise cosine >= 0.9 among eight initial writes",
            "intervention_input_l2_diff": "Mean per-host target L2 over the actual replaced state, visible historical KV or correction",
            "offset_and_lag_sweep": "Offset of second record component, lag in tokens between BIND_CLOSE and QUERY_OPEN. Smoke samples two cells.",
            "reads": "Logical FP32 model and cache reads averaged over one chunk, excluding temporary activations and hardware rereads",
            "memory": "Peak PyTorch allocated bytes divided by 2**20",
        },
    }


def load_prior(args, hardware, *, current=None):
    """Recompute 4K evidence against the 16K protocol, ignoring any saved verdict."""
    if not args.prior_4k:
        return None
    prior = json.loads(Path(args.prior_4k).read_text())
    # Older analysis callers can inspect rate-only summaries. They cannot
    # supply confirmation evidence. Both CLI paths always pass current.
    summary_only = (current is None and bool(prior.get("runs"))
                    and prior.keys() <= {"run_type", "regime", "hardware", "arguments", "runs", "reader_warmups"}
                    and all(_rate_only(run) for run in prior["runs"]))
    if not summary_only:
        if prior.get("complete") is not True:
            raise ValueError("Prior ledger lacks a true completion marker")
        _validate_shard(prior)
        if current is None:
            current = _ledger_metadata(args.seq_len)
        # Both ledgers validate their length-dependent page counts.
        if (prior["architecture"] != {**current["architecture"], "num_pages": 4096 // 32}
                or any(prior[key] != current[key] for key in ("optimizer", "dtype", "conventions"))
                or any(_per_seed(prior["torch_version"], s) != _per_seed(current["torch_version"], s)
                       for s in args.seeds)):
            raise ValueError("Prior 4K ledger has incompatible metadata or torch_version")
    config = prior["arguments"]
    fields = ("steps", "aux_supervision", "batch_size", "num_local_prefix_blocks",
              "lr", "lambda_r", "lambda_e")
    defaults = {"full_admission": True, "use_read_norm": True, "reader_warmup": False,
                "local_loss_weight": 1.0, "calibrate_local": False,
                "isolate_local_qkv": False, "centered_va_loss": False,
                **_PATH_A_DEFAULTS,
                "reader_lr_scale": 1.0, "lambda_a": 1., "lexical_align": False,
                "soft_fraction": 0., "stratified_event": False}
    if (prior["run_type"] != "confirmation" or config["seq_len"] != 4096
            or prior["regime"] != args.regime or set(config["seeds"]) != set(args.seeds)
            or _local_lr_scale(config) != _local_lr_scale(vars(args))
            or {run["seed"] for run in prior["runs"]} != set(args.seeds)
            or any(_per_seed(prior["hardware"], s) != _per_seed(hardware, s) for s in args.seeds)
            or any(config[k] != getattr(args, k) for k in fields)
            or any(config.get(k, default) != getattr(args, k, default)
                   for k, default in defaults.items())):
        raise ValueError("Prior ledger is not a matching 4K confirmation")
    report = gate2(prior["runs"], seq_len=4096, eval_pairs=config["eval_pairs"], arguments=config)
    if summary_only:
        report.update(status="HOLD", eligible_at_length=False, reason="Unverified legacy rates only")
    elif not report.get("eligible_at_length"):
        raise ValueError("Prior 4K confirmation lacks eligible paired evidence")
    if config.get("reader_warmup"):
        hashes = _reader_hashes(prior)
        if set(args.seeds) != set(hashes):
            raise ValueError("Prior ledger lacks matching Stage C1 checkpoints")
        report["reader_hashes"] = hashes
    return report


def _validate_shard(shard, *, partial=False):
    """Validate provenance before using a shard for resume or recomputing Gate 2."""
    if not {"run_type", "regime", "arguments", "hardware", "torch_version",
            "architecture", "optimizer", "dtype", "conventions",
            "reader_warmups", "runs", "complete"}.issubset(shard):
        raise ValueError("Missing required fields in shard")
    args = shard["arguments"]
    mode = shard["run_type"]
    modes = {"pilot": "pilot", "confirmation": "confirm", "smoke": "smoke"}
    if ([key for key, flag in modes.items() if args.get(flag)] != [mode]
            or shard["regime"] not in REGIMES
            or args["regime"] != shard["regime"]):
        raise ValueError("Shard regime or run type conflicts with its arguments")
    if not partial and shard.get("complete") is not True:
        raise ValueError("Cannot merge an incomplete shard")
    if (len(set(args["seeds"])) != len(args["seeds"]) or len(set(args["arms"])) != len(args["arms"])
            or not isinstance(shard["architecture"], dict)
            or shard["architecture"].get("num_pages") != args["seq_len"] // 32):
        raise ValueError("Inconsistent shard seeds, arms or page count")
    expected = {(seed, arm) for seed in args["seeds"] for arm in args["arms"]}
    observed = set()
    for run in shard["runs"]:
        key = (run["seed"], run["arm"])
        if key in observed:
            raise ValueError(f"Duplicate seed and arm {key}")
        if (key not in expected or run["arm"] not in ARMS or run.get("regime") != shard["regime"]
                or run.get("seq_len") != args["seq_len"] or run.get("eval_pairs") != args["eval_pairs"]
                or len(run.get("training", ())) != args["steps"]):
            raise ValueError(f"Run {key} conflicts with shard arguments")
        if run.get("data_seeds") != _data_seeds(run["seed"], args["seq_len"], args["confirm"],
                                                args.get("dev_checkpoints")):
            raise ValueError(f"Inconsistent data seeds in run {key}")
        if "local_lr_scale" in run and run["local_lr_scale"] != _local_lr_scale(args):
            raise ValueError(f"Inconsistent local_lr_scale in run {key}")
        if (args.get("dev_checkpoints")
                and [row["step"] for row in run.get("dev_panel", ())] != args["dev_checkpoints"]):
            raise ValueError(f"Inconsistent dev panel in run {key}")
        _validate_primary(run, args["eval_pairs"], check_marginals=True)
        observed.add(key)
    if not observed or (expected == observed) != shard["complete"]:
        raise ValueError("Incomplete set of shard runs")
    _reader_hashes(shard)
    return observed


def _compact(values):
    return next(iter(values.values())) if len(set(values.values())) == 1 else values


def merge_shards(pattern, merged_out, *, prior_4k=None, expected_seeds=None, expected_arms=None):
    """Assemble independent runs in seed/arm order. Never trust saved verdicts."""
    output = Path(merged_out)
    paths = (Path(pattern).glob("*.json") if Path(pattern).is_dir() else
             map(Path, glob.glob(str(pattern), recursive=True)))
    shards = sorted(path for path in paths if path.resolve() != output.resolve())
    if not shards:
        raise ValueError(f"No shard JSONs matched {pattern}")
    readers, hardware, versions, runs = {}, {}, {}, {}
    fields = ("run_type", "regime", "architecture", "optimizer", "dtype", "conventions")
    report = None
    seconds = 0.
    for path in shards:
        current = json.loads(path.read_text())
        _validate_shard(current)
        if report is None:
            report = current
        if (any(current.get(k) != report.get(k) for k in fields)
                or _protocol(current["arguments"]) != _protocol(report["arguments"])):
            raise ValueError(f"Inconsistent shard protocol or arguments in {path}")
        for check in current.get("reader_warmups", []):
            previous = readers.setdefault(check["seed"], check)
            if previous["shared_reader_sha256"] != check["shared_reader_sha256"]:
                raise ValueError(f"Inconsistent reader hashes in {path}")
        for run in current["runs"]:
            seed, arm = run["seed"], run["arm"]
            if (seed, arm) in runs:
                raise ValueError(f"Duplicate seed and arm {(seed, arm)} in {path}")
            runs[seed, arm] = run
            for mapping, key in ((hardware, "hardware"), (versions, "torch_version")):
                value = _per_seed(current[key], seed)
                if mapping.setdefault(str(seed), value) != value:
                    raise ValueError(f"Inconsistent {key} for seed {seed}")
        seconds += current.get("seconds", 0.)

    seeds = sorted({s for s, _ in runs})
    arms = [arm for arm in ARMS if any(a == arm for _, a in runs)]
    config = {k: v for k, v in report["arguments"].items() if k not in _IO_FIELDS}
    config.update(seeds=seeds, arms=arms, prior_4k=str(prior_4k) if prior_4k else None)
    args = argparse.Namespace(**config)
    if prior_4k and (not args.confirm or args.seq_len != 16384):
        raise ValueError("--prior-4k requires 16K confirmation shards")
    complete = (len(runs) == len(seeds) * len(arms)
                and (expected_seeds is None or set(seeds) == set(expected_seeds))
                and (expected_arms is None or set(arms) == set(expected_arms))
                and (not args.confirm or (len(seeds) >= 5 and set(SERIAL).issubset(arms)))
                and (not args.pilot or len(seeds) >= 3))
    report.update(arguments=config, seconds=seconds, hardware=_compact(hardware),
                  torch_version=_compact(versions), reader_warmups=[readers[s] for s in sorted(readers)],
                  runs=[runs[s, a] for s in seeds for a in arms if (s, a) in runs], complete=complete)
    prior = load_prior(args, report["hardware"], current=report)
    if prior and prior.get("reader_hashes", {}) != _reader_hashes(report):
        raise ValueError("Prior 4K confirmation lacks matching evidence or reader hashes")
    report["gate2"] = gate2(report["runs"], smoke=args.smoke or not complete,
                            seq_len=args.seq_len, eval_pairs=args.eval_pairs, prior_4k=prior,
                            arguments=config)
    if not complete:
        report["gate2"].update(eligible_at_length=False, reason="Incomplete merge of required seeds and arms")
    _write_report(output, report)
    return report


def _ledger_arguments(args):
    return {k: v for k, v in vars(args).items() if k not in _IO_FIELDS}


def main(argv=None):
    args = parse_args(argv)
    if args.merge_shards:
        report = merge_shards(args.merge_shards, args.merged_out, prior_4k=args.prior_4k,
                              expected_seeds=args.expected_seeds, expected_arms=args.expected_arms)
        print(f"Saved {args.merged_out}, Gate 2 {report['gate2']['status']}")
        return
    previous = None
    completed = set()
    if args.resume_from and args.shard_out and Path(args.shard_out).exists():
        previous = json.loads(Path(args.shard_out).read_text())
        saved = previous["arguments"]
        if (_protocol(saved) != _protocol(vars(args)) or previous["regime"] != args.regime
                or saved["seeds"] != args.seeds or saved["arms"] != args.arms):
            raise ValueError("Existing shard does not match requested protocol, seeds and arms")
        completed = _validate_shard(previous, partial=previous.get("complete") is False)
        if previous["complete"]:
            print(f"Already complete: {args.shard_out}")
            return
    torch.set_num_threads(1)
    if args.device.startswith("cuda"):
        if torch.device(args.device).index is not None:
            torch.cuda.set_device(args.device)
        hardware = torch.cuda.get_device_name(args.device)
    else:
        hardware = args.device
    if previous and (previous["hardware"] != hardware or previous["torch_version"] != torch.__version__):
        raise ValueError("Cannot mix placements within a partially completed shard")
    if args.standalone_reader_check or args.standalone_joint_check:
        for seed in args.seeds:
            _cached_reader(args.device, seed, args.reader_cache_dir, calibrate_local=args.calibrate_local,
                           steps=args.steps, archives_per_batch=args.batch_size,
                           held_out_examples=args.eval_pairs, lr=args.lr)
        return
    directory = Path(__file__).parent / "runs" / "phase2_gate2"
    directory.mkdir(parents=True, exist_ok=True)
    if args.oracle_copy_check or args.short_learning_check:
        return learning_controls(args, directory, hardware)
    mode = "smoke" if args.smoke else ("confirmation" if args.confirm else "pilot")
    metadata = _ledger_metadata(args.seq_len)
    prior = load_prior(args, hardware, current=metadata)
    regimes = [args.regime] if args.regime else ([REGIMES[0]] if args.smoke else REGIMES)
    warmups = {}
    for regime in regimes:
        start = time.perf_counter()
        runs = previous["runs"] if previous else []
        if previous:
            start -= previous["seconds"]
        report = {
            "run_type": mode, "regime": regime, "arguments": {**_ledger_arguments(args), "regime": regime},
            "hardware": hardware, **metadata,
            "reader_warmups": [], "runs": runs,
        }
        name = f"{mode}_{regime}_{args.aux_supervision}_{args.seq_len}"
        if not args.full_admission:
            name += "_head_admission"
        if not args.use_read_norm:
            name += "_no_read_norm"
        if args.reader_warmup:
            name += "_joint" if args.calibrate_local else "_warm"
        if args.local_loss_weight != 1.:
            name += "_eta" + repr(args.local_loss_weight).removesuffix(".0")
        if args.local_lr_scale != (args.reader_lr_scale if args.calibrate_local else 1.):
            name += "_local_lr" + repr(args.local_lr_scale).removesuffix(".0")
        if args.isolate_local_qkv:
            name += "_isolate_local_qkv"
        if args.centered_va_loss:
            name += "_centered_va_loss"
        if args.gdn_deadzone:
            name += "_gdn_deadzone"
        if args.clean_context_va_loss:
            name += "_clean_context_va_loss"
        if args.stratified_event and args.aux_supervision != "path_c":
            name += "_stratified"
        if args.lexical_align:
            name += f"_lexical{args.lambda_a:g}"
        if args.soft_fraction or args.aux_supervision == "path_c":
            name += f"_soft{args.soft_fraction:g}"
        if args.num_local_prefix_blocks:
            name += "_4block"
        if args.eval_mode_s:
            name += "_mode_s"
        if set(args.arms) != set(ARMS):
            name += "_" + "-".join(args.arms)
        path = Path(args.shard_out) if args.shard_out else directory / f"{name}.json"
        for seed in args.seeds:
            shared = None
            if args.reader_warmup:
                if seed not in warmups:
                    warmups[seed] = _cached_reader(args.device, seed, args.reader_cache_dir,
                                                    calibrate_local=args.calibrate_local)
                shared, check = warmups[seed]
                if prior and prior["reader_hashes"][seed] != check["shared_reader_sha256"]:
                    raise ValueError("Stage C1 checkpoint differs from the paired 4K seed")
                if any(r["seed"] == seed and r["shared_reader_sha256"] != check["shared_reader_sha256"]
                       for r in runs):
                    raise ValueError("Stage C1 checkpoint differs from the resumed shard")
                report["reader_warmups"].append(check)
            for arm in args.arms:
                if (seed, arm) in completed:
                    continue
                arm_start = time.perf_counter()
                runs.append(run_arm(args, regime, arm, seed, shared))
                if args.resume_from:
                    # Include work completed before a mid-arm interruption.
                    elapsed = time.perf_counter() - arm_start
                    start -= max(0., runs[-1]["seconds"] - elapsed)
                report["complete"] = len(runs) == len(args.seeds) * len(args.arms)
                report["gate2"] = gate2(runs, smoke=args.smoke or not report["complete"],
                                        seq_len=args.seq_len, eval_pairs=args.eval_pairs, prior_4k=prior,
                                        arguments=report["arguments"])
                report["seconds"] = time.perf_counter() - start
                # Preserve completed results during long multi-seed runs.
                _write_report(path, report)
        print(f"Saved {path} in {report['seconds']:.2f}s, Gate 2 {report['gate2']['status']}")


if __name__ == "__main__":
    main()
