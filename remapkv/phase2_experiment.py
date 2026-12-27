"""Paired raw-token Gate 2 experiments. Smoke runs only exercise the protocol."""

import argparse
import json
import math
import statistics
import time
from contextlib import nullcontext
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .phase2_benchmark import (
    BIND_OPEN, BYTE_START, LAGS, MOD_A0, MOD_B0, PAGE_SIZE, REGIMES, SHORT_CLAUSES, SLICES,
    generate_batch, short_control_batch,
)
from .phase2_models import ARMS, Phase2Model


PRIMARY = "single_alias_flip"
COMPETITORS = ("A2", "A3", "A7")
TRAIN_MIX = (
    PRIMARY, "quoted_hypothetical_rejected", PRIMARY, "lexical_distractor",
    PRIMARY, "intra_chunk_double_flip", PRIMARY, "global_rule_compatible",
    "object_only", "modality_only_counterfactual",
)


def loss_terms(out, batch, aux_supervision="route_only") -> dict[str, Tensor]:
    """Labels enter here, after the model has routed and read its single page."""
    if aux_supervision not in ("route_only", "route_plus_event"):
        raise ValueError("Unknown supervision policy")
    task = F.cross_entropy(out.payload_logits.flatten(0, -2), batch.gold_payloads.flatten())
    if out.local_logits is not None:
        task = task + F.cross_entropy(out.local_logits[:, 0], batch.local_values)
    route = F.cross_entropy(out.route_logits.flatten(0, 1), batch.gold_pages.flatten())
    terms = {"task": task, "route": route}
    if aux_supervision == "route_plus_event" and out.event_logits is not None:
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


def train(model, args, regime, seed):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01,
                                  fused=args.device.startswith("cuda"))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps)
    capture = _use_cuda_graph(args) and args.batch_size <= 4 and args.steps >= 10
    graphs = {}
    if capture:
        # The two shapes run serially. Their inputs and gradients live outside
        # the pool, and we read every loss before replaying another graph.
        pool = torch.cuda.graph_pool_handle()
    labels = ["gold_pages", "gold_payloads"]
    if model.local_head is not None:
        labels.append("local_values")
    if args.aux_supervision == "route_plus_event" and model.memory is not None:
        labels.append("event_labels")

    def backward(batch, diagnostics=None):
        # Both query counts and eager diagnostics share the grad addresses
        # populated by warmup. Capture the in-place zeros as part of each graph.
        optimizer.zero_grad(set_to_none=not capture)
        prediction = model(batch.tokens, positions=batch.query_positions)
        terms = loss_terms(prediction, batch, args.aux_supervision)
        total = terms["task"] + args.lambda_r * terms["route"]
        if "event" in terms:
            total = total + args.lambda_e * terms["event"]
        if diagnostics is not None:
            diagnostics["gradient_cosines"] = _gradient_cosines(model, terms)
        total.backward()
        return total.detach(), {k: v.detach() for k, v in terms.items()}

    history = []
    for step in range(args.steps):
        condition = TRAIN_MIX[step % len(TRAIN_MIX)]
        alternate = ("ABA", "ABC")[(step // len(TRAIN_MIX)) % 2]
        batch = generate_batch(args.batch_size, seq_len=args.seq_len, regime=regime,
                               seed=seed + step, slice_name=condition, device=args.device,
                               double_flip=alternate if args.batch_size == 1 else None)
        record = {"step": step + 1, "slice": condition, "lr": schedule.get_last_lr()[0]}
        diagnostic = args.pilot and step in (0, args.steps // 2, args.steps - 1)
        if capture and not diagnostic:
            q = batch.query_positions.numel()
            if q not in graphs:
                graphs[q] = _BatchGraph(args.device, warmups=2, labels=labels, pool=pool)
            total, terms = graphs[q].run(backward, batch)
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
    return {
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


def _aggregate(rows):
    # When a quoted or restored binding leaves no stale page, report null.
    columns = {k: torch.cat([row[k] for row in rows]) for k in rows[0]}
    means = torch.stack([v.double().mean() if v.numel() else v.new_zeros((), dtype=torch.double)
                         for v in columns.values()]).tolist()
    return {k: mean if columns[k].numel() else None for k, mean in zip(columns, means)}


@torch.inference_mode()
def evaluate(model, args, regime, seed, pairs, condition=PRIMARY, *, swaps=False,
             oracle=False, _sweep_graph=None, **episode_options):
    model.eval()
    rows = []
    interventions = {}
    graph = None
    if not swaps and not oracle and pairs >= args.eval_batch_size and _use_cuda_graph(args):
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
        batch = generate_batch(size, seq_len=args.seq_len, regime=regime, seed=seed + start,
                               slice_name=condition, device=args.device, **episode_options)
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
        if observed:
            row.update(_key_geometry(observed[0], batch, model.heads,
                                     object_only=condition == "object_only"))
        rows.append(row)
    del graph
    return _aggregate(rows), {key: _aggregate(values) for key, values in interventions.items()}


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
                                 chunk_size=chunk,
                                 num_local_prefix_blocks=args.num_local_prefix_blocks).to(args.device)
            replay.load_state_dict(model.state_dict())
        cells = []
        grid = [(offset, lag) for offset in range(chunk) for lag in LAGS]
        if args.smoke:
            grid = [(0, 1), (min(15, chunk - 1), 32)]
        # Most cells are a single minibatch. Reuse the graph only while the
        # model, chunk size and query count stay fixed.
        graph = (_BatchGraph(args.device) if args.sweep_pairs >= args.eval_batch_size
                 and _use_cuda_graph(args) else None)
        for offset, lag in grid:
            stats, _ = evaluate(replay, args, regime, seed + (8*offset + LAGS.index(lag))*2048,
                                args.sweep_pairs, "offset_and_lag_sweep", offset=offset, lag=lag,
                                _sweep_graph=graph)
            cells.append({"offset_mod_32": offset, "offset": offset % chunk, "lag": lag,
                          **{key: stats[key] for key in ("paired_both_correct", "target_page_accuracy",
                                                         "paired_pages_both_correct", "D_target",
                                                         "D_collateral")}})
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


def gate2(runs, *, smoke=False, seq_len=4096, eval_pairs=None, prior_4k=None):
    """Intersection test across eligible competitors, pairing by training seed.

    Each route must beat all three baselines. The highest mean accuracy is
    identified for reporting only, never used for post-hoc baseline selection.
    """
    groups = {arm: {} for arm in (*COMPETITORS, "A4")}
    for run in runs:
        if run["arm"] in groups:
            group = groups[run["arm"]]
            if run["seed"] in group:
                raise ValueError("Duplicate training seed for this arm")
            group[run["seed"]] = run
    seeds = sorted(groups["A4"])
    report = {
        "status": "HOLD", "quality_route": False, "efficiency_route": False,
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

    accuracy = {arm: metrics(arm, "paired_both_correct") for arm in groups}
    report["strongest_competitor"] = max(COMPETITORS, key=lambda a: statistics.mean(accuracy[a]))
    report["tied_strongest"] = [
        arm for arm in COMPETITORS if statistics.mean(accuracy[arm])
        == statistics.mean(accuracy[report["strongest_competitor"]])
    ]
    collateral = _summary(metrics("A4", "unrelated_degradation_pp"))
    report["unrelated_degradation_pp"] = collateral
    ready = not smoke and len(seeds) >= 3 and seq_len in (4096, 16384)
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
            if x and y:
                reductions.append(100 * (1 - x / y))
        latency = _summary(reductions) if len(reductions) == len(seeds) else None
        lower = delta["ci95"][0] if delta["ci95"] else -math.inf
        report["comparisons"][arm] = {
            "accuracy_difference_pp": delta, "latency_reduction_pct": latency,
            "matched_budget": matched,
            "quality_route": (ready and matched and delta["mean"] >= 5 - 1e-10
                              and lower > 0 and collateral["mean"] <= 2),
            "efficiency_route": (ready and matched and lower > -1 + 1e-10 and latency is not None
                                 and latency["mean"] >= 15 - 1e-10),
        }
    comparisons = report["comparisons"].values()
    for route in ("quality_route", "efficiency_route"):
        report[route] = all(item[route] for item in comparisons)
    if not ready:
        return {**report, "reason": "Smoke or incomplete paired pilot"}

    # A threshold crossed at a single length is never a Gate 2 decision.
    # Verify the provenance of the paired evaluation, not just CLI defaults.
    report["status"] = "PILOT_3SEED_PRELIMINARY"
    rows = [run for group in groups.values() for run in group.values()]
    regimes = {r.get("regime") for r in rows}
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
                and len(regimes) == 1 and None not in regimes and fresh
                and all(item["matched_budget"] for item in comparisons))
    report.update(eligible_at_length=eligible, primary_data_seeds=validation,
                  regime=rows[0].get("regime"))
    if not eligible:
        report["reason"] = "Require five matched seeds and at least 2048 fresh pairs per seed"
        return report
    if seq_len == 4096:
        report["reason"] = "4K evidence only. A formal decision requires 16K confirmation."
        return report
    prior = prior_4k or {}
    if not (prior.get("eligible_at_length") and prior.get("seq_len") == 4096
            and prior.get("regime") == report["regime"] and prior.get("seeds") == seeds
            and prior.get("criterion") == report["criterion"] and prior.get("eval_pairs", 0) >= 2048
            and len(prior.get("primary_data_seeds", [])) == len(seeds)
            and all(disjoint(x, eval_pairs, y, prior["eval_pairs"])
                    for x in validation for y in prior["primary_data_seeds"])
            and (prior.get("quality_route") or prior.get("efficiency_route"))):
        report["reason"] = "Need qualifying paired 4K evidence on the same training seeds"
        return report
    report["prior_4k"] = prior
    if report["quality_route"] or report["efficiency_route"]:
        report["status"] = "GATE2_CONFIRMED_PASS"
    elif all(item["latency_reduction_pct"] is not None for item in comparisons):
        report["status"] = "GATE2_CONFIRMED_STOP"
    else:
        report["reason"] = "Missing measured CUDA decode latency"
    return report


def run_arm(args, regime, arm, seed):
    torch.manual_seed(seed)
    start = time.perf_counter()
    gpu = args.device.startswith("cuda")
    if gpu:
        torch.cuda.reset_peak_memory_stats(args.device)
    model = Phase2Model(arm, local_probe=(regime == "residual_contention"),
                        num_local_prefix_blocks=args.num_local_prefix_blocks).to(args.device)
    profile = model.resource_profile(args.seq_len, args.seq_len // 32)
    # Training, validation and stress use disjoint ranges and identical schedules
    # across arms. Regenerate the same validation set at both checkpoints.
    base = (seed + 1) * 100_000_000
    validation, stress = base + 10_000_000, base + 20_000_000
    if args.confirm:
        validation = base + (50_000_000 if args.seq_len == 4096 else 60_000_000)
    initial, _ = evaluate(model, args, regime, validation, args.eval_pairs)
    history = train(model, args, regime, base)
    final, swaps = evaluate(model, args, regime, validation, args.eval_pairs, swaps=True)
    controls = intervention_controls(model, args, regime, base + 40_000_000)
    suites = stress_suite(model, args, regime, stress)
    if args.eval_mode_s and arm in ("A3", "A4"):
        # Replay the very same trials and fitted parameters at C=1.
        sequential = Phase2Model(arm, local_probe=regime == "residual_contention", chunk_size=1,
                                 num_local_prefix_blocks=args.num_local_prefix_blocks).to(args.device)
        sequential.load_state_dict(model.state_dict())
        condition = "intra_chunk_double_flip"
        base_seed = stress + SLICES.index(condition) * 1_000_000
        suites["mode_s_double_flip"] = {
            path: evaluate(sequential, args, regime, base_seed, args.stress_pairs,
                           condition, double_flip=path)[0] for path in ("ABA", "ABC")
        }
        del sequential
    peak = torch.cuda.max_memory_allocated(args.device) / 2**20 if gpu else None
    decode = profile_decode(model, args, regime)
    result = {
        "arm": arm, "seed": seed, "regime": regime, "resource_profile": profile,
        "eval_pairs": args.eval_pairs, "seq_len": args.seq_len,
        "data_seeds": {"training": base, "primary": validation, "stress": stress},
        "step0_untrained": {"primary": initial}, "training": history,
        "trained": {"primary": final, "interventions": swaps, "stress": suites,
                    "intervention_controls": controls},
        "decode": decode, "train_eval_peak_vram_mb": peak, "seconds": time.perf_counter() - start,
    }
    print(f"{regime} {arm} seed={seed} {result['seconds']:.2f}s "
          f"page={initial['target_page_accuracy']:.2%}->{final['target_page_accuracy']:.2%} "
          f"payload={final['payload_exact_accuracy']:.2%} ms/token={decode['ms_per_token']}",
          flush=True)
    return result


def oracle_copy_check(args, arm, seed, *, steps, archives):
    """Train only on byte labels with forced pages. No oracle enters a scored run.

    Replicating a query over every complete page amortizes the recurrent
    pass. During warmup, head h is encouraged to attend to a token matching
    byte h. All duplicate matches share credit. No byte position is supplied.
    After warmup use only the final 4 x 256 classifier cross entropy.
    """
    torch.manual_seed(seed)
    model = Phase2Model(arm).to(args.device)
    lr = .004 if args.short_learning_check else args.lr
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
        loss = F.cross_entropy(out.payload_logits.reshape(-1, 256), y.flatten())
        if step < warmup:
            matches = raw.unsqueeze(-2) == (y + BYTE_START).unsqueeze(-1)
            weights = out.oracle_attention_logits.log_softmax(-1).masked_fill(~matches, -torch.inf)
            loss = loss - .25 * weights.logsumexp(-1).mean()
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
    model = Phase2Model(arm).to(args.device)
    model.load_state_dict(common, strict=False)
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
    return {"arm": arm, "seed": seed, "soft_steps": args.steps, "training": history,
            "evaluation_seed": validation, "evaluation": stats,
            "seconds": time.perf_counter() - start,
            "passed": min(stats["paired_both_correct"], stats["paired_pages_both_correct"]) >= .70}


def learning_controls(args, directory, hardware):
    oracle = args.oracle_copy_check
    kind = "oracle_copy_check" if oracle else "short_learning_check"
    path = directory / f"{kind}_{args.seq_len}_{'-'.join(args.arms)}.json"
    report = {"run_type": kind, "arguments": vars(args), "hardware": hardware,
              "torch_version": torch.__version__, "gate2": {"status": "HOLD"},
              "oracle_copy": [], "runs": [], "complete": False}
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
        for arm in (args.arms if oracle else ["A4"]):
            model, check = oracle_copy_check(args, arm, seed, steps=args.steps if oracle else 160,
                                             archives=args.batch_size if oracle else 16)
            report["oracle_copy"].append(check)
            print(f"{arm} held-out oracle {check['evaluation']['payload_exact_accuracy']:.2%}",
                  flush=True)
        if not oracle:
            common = {k: v for k, v in model.state_dict().items() if not k.startswith("memory.")}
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
    parser.add_argument("--prior-4k", help="Completed matching 4K confirmation JSON for a 16K decision")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-cuda-graph", action="store_true",
                        help="Use eager training and evaluation for the competitive arms")
    parser.add_argument("--arms")
    parser.add_argument("--regime", choices=REGIMES, help="Default pilot runs both regimes")
    parser.add_argument("--aux-supervision", choices=("route_only", "route_plus_event", "short_binding"))
    parser.add_argument("--seeds")
    parser.add_argument("--seq-len", type=int)
    parser.add_argument("--num-local-prefix-blocks", type=int, choices=(0, 2), default=0)
    parser.add_argument("--eval-mode-s", action="store_true",
                        help="Also replay A3/A4 double flips at C=1 with the trained weights")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--lambda-r", type=float, default=1.0)
    parser.add_argument("--lambda-e", type=float, default=0.5)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int, help="Training pairs (independent archives for oracle)")
    parser.add_argument("--eval-batch-size", type=int)
    parser.add_argument("--eval-pairs", type=int)
    parser.add_argument("--stress-pairs", type=int)
    parser.add_argument("--sweep-pairs", type=int, help="Pairs per offset and lag cell")
    args = parser.parse_args(argv)
    control = args.oracle_copy_check or args.short_learning_check
    if args.aux_supervision is None:
        args.aux_supervision = "short_binding" if args.short_learning_check else "route_only"
    if (args.aux_supervision == "short_binding") != args.short_learning_check:
        parser.error("short_binding supervision is exclusive to --short-learning-check")
    serial = ("A2", "A3", "A4", "A7")
    if args.arms is None:
        args.arms = "A4" if args.oracle_copy_check else ",".join(serial if control else ARMS)
    args.arms = [a.strip() for a in args.arms.split(",")]
    if len(set(args.arms)) != len(args.arms) or not set(args.arms).issubset(ARMS):
        parser.error(f"Choose distinct arms from {','.join(ARMS)}")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    default_seeds = "0" if args.smoke or control else ("0,1,2,3,4" if args.confirm else "0,1,2")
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
    if min(args.steps, args.batch_size, args.eval_batch_size, args.eval_pairs, args.stress_pairs,
           args.sweep_pairs, args.lr, args.lambda_r, args.lambda_e) <= 0:
        parser.error("Counts, rates and loss weights must be positive")
    if args.pilot and (args.seq_len not in (4096, 16384) or args.eval_pairs < 512
                       or len(args.seeds) < 3):
        parser.error("Pilot needs 4K or 16K, at least 512 evaluation pairs and three seeds")
    if args.confirm and (args.seq_len not in (4096, 16384) or args.eval_pairs < 2048
                         or len(args.seeds) < 5 or not set(serial).issubset(args.arms)):
        parser.error("Confirmation requires 4K or 16K, 2048+ pairs, five seeds and all serial arms")
    if args.prior_4k and (not args.confirm or args.seq_len != 16384 or not args.regime):
        parser.error("Use --prior-4k with --confirm --seq-len 16384 and the matching --regime")
    if control and (args.seq_len not in range(512, 1025, 32) or args.num_local_prefix_blocks
                    or args.regime == REGIMES[1] or args.aux_supervision == "route_plus_event"
                    or not set(args.arms).issubset(serial)):
        parser.error("Use 512–1024 tokens, serial arms and two blocks for standard learning controls")
    return args


def load_prior(args, hardware):
    """Recompute the 4K result from its individual runs, ignoring any saved verdict."""
    if not args.prior_4k:
        return None
    prior = json.loads(Path(args.prior_4k).read_text())
    config = prior["arguments"]
    fields = ("steps", "aux_supervision", "batch_size", "num_local_prefix_blocks",
              "lr", "lambda_r", "lambda_e")
    if (prior["run_type"] != "confirmation" or config["seq_len"] != 4096
            or prior["hardware"] != hardware or prior["regime"] != args.regime
            or any(config[k] != getattr(args, k) for k in fields)):
        raise ValueError("Prior ledger is not a matching 4K confirmation")
    return gate2(prior["runs"], seq_len=4096, eval_pairs=config["eval_pairs"])


def main():
    args = parse_args()
    torch.set_num_threads(1)
    if args.device.startswith("cuda"):
        if torch.device(args.device).index is not None:
            torch.cuda.set_device(args.device)
        hardware = torch.cuda.get_device_name(args.device)
    else:
        hardware = args.device
    directory = Path(__file__).parent / "runs" / "phase2_gate2"
    directory.mkdir(parents=True, exist_ok=True)
    if args.oracle_copy_check or args.short_learning_check:
        return learning_controls(args, directory, hardware)
    mode = "smoke" if args.smoke else ("confirmation" if args.confirm else "pilot")
    prior = load_prior(args, hardware)
    regimes = [args.regime] if args.regime else ([REGIMES[0]] if args.smoke else REGIMES)
    for regime in regimes:
        start = time.perf_counter()
        runs = []
        report = {
            "run_type": mode, "regime": regime, "arguments": vars(args),
            "hardware": hardware, "torch_version": torch.__version__, "dtype": "float32",
            "architecture": {"d_model": 128, "n_heads": 4, "ffn_hidden": 256,
                             "page_size": 16, "chunk_size": 16, "local_window": 128,
                             "remote_pages": 1, "num_pages": args.seq_len // 32},
            "optimizer": {"name": "AdamW", "weight_decay": 0.01, "schedule": "cosine",
                          "gradient_clip": 1.0, "slice_schedule": TRAIN_MIX},
            "conventions": {
                "accuracy": "Gate 2 requires exact 32-bit matches in both worlds on the same pair",
                "KL": "control || revision and host || intervention, in nats",
                "stale": "Only changed targets count. Null when no stale page exists.",
                "key_geometry": "Per-head eigenspectrum entropy rank and pairwise cosine >= 0.9 among eight initial writes",
                "intervention_input_l2_diff": "Mean per-host target L2 over the actual replaced state, visible historical KV or correction",
                "offset_and_lag_sweep": "Offset of second record component, lag in tokens between BIND_CLOSE and QUERY_OPEN. Smoke samples two cells.",
                "reads": "Logical FP32 model and cache reads averaged over one chunk, excluding temporary activations and hardware rereads",
                "memory": "Peak PyTorch allocated bytes divided by 2**20",
            },
            "runs": runs,
        }
        name = f"{mode}_{regime}_{args.aux_supervision}_{args.seq_len}"
        if args.num_local_prefix_blocks:
            name += "_4block"
        if args.eval_mode_s:
            name += "_mode_s"
        if set(args.arms) != set(ARMS):
            name += "_" + "-".join(args.arms)
        path = directory / f"{name}.json"
        for seed in args.seeds:
            for arm in args.arms:
                runs.append(run_arm(args, regime, arm, seed))
                report["gate2"] = gate2(runs, smoke=args.smoke, seq_len=args.seq_len,
                                        eval_pairs=args.eval_pairs, prior_4k=prior)
                report["seconds"] = time.perf_counter() - start
                # Preserve completed results during long multi-seed runs.
                path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"Saved {path} in {report['seconds']:.2f}s, Gate 2 {report['gate2']['status']}")


if __name__ == "__main__":
    main()
