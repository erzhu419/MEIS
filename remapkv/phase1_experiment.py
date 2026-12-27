"""Train and evaluate address-only ReMapKV on fresh counterfactual pairs.

Run with /usr/bin/python3 -m remapkv.phase1_experiment --smoke --device cuda
or --gate1 --seeds 0,1,2 --eval-pairs 2048 --seq-len 4096 --num-pages 128.
Rates are fractions. All fields ending in _pp are percentage points.
"""

import argparse
from dataclasses import asdict, dataclass, replace
from itertools import combinations
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .benchmark import (
    AddressInputs, BenchmarkConfig, CHURN, CONDITIONS, Context, LAGS, PairBatch,
    D_CTX, ROUTE_SCALE, generate_pair_batch, mixing_matrices,
)
from .core import (
    NoPESparseArchiveRouter, Support, admission_signals, contrastive_address_loss,
    SolvedSupport, cached_solve32, deadzone_gate, update_cholesky, mode_s_transition,
    frobenius_project, mode_s_step, mode_w_chunk_wy, signed_norm,
)


MAX_FROB_NORM = 8.0
EPS, TAU = 1e-6, 0.5
WARMUP_STEPS = 64
BASE_LR, GAIN_LR = 0.02, 0.20


class AdmissionHead(nn.Module):
    """Shared classifier of noisy surface cues and recurrent feedback."""

    def __init__(self, d_ctx: int = D_CTX):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_ctx + 3, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x: Tensor, support: Tensor, response: Tensor, innovation: Tensor) -> Tensor:
        feedback = torch.stack((support, response, innovation), dim=-1)
        return self.net(torch.cat((x, feedback), dim=-1)).squeeze(-1)


@dataclass
class Prediction:
    M: Tensor                    # (2,B,D,D) exactly at the read boundary
    keys: Tensor                 # (B,A+1,D)
    values: Tensor               # (B,N,D) object codebook
    read: Tensor                 # (2,B,Q,D)
    delta_q: Tensor
    scores: Tensor               # (2,B,Q,P)
    indices: Tensor              # (2,B,Q)
    probs: Tensor
    logits: Tensor               # (2,B,L)
    alpha: Tensor
    max_state_frob_norm: Tensor
    write_states: tuple[Tensor, Tensor] | None
    post_write: Tensor | None    # M_next k for margin telemetry only


@dataclass
class Scan:
    snapshot: Tensor
    logits: Tensor
    alpha: Tensor
    max_state_frob_norm: Tensor
    write_states: tuple[Tensor, Tensor] | None
    post_write: Tensor | None


@torch.compile(fullgraph=True, dynamic=False)
def _cuda_step(M, G, k, v, x, valid, y, admission, read, snapshot):
    """Fuse the elementwise work within a single token only."""
    snapshot = torch.where(read[:, None, None], M, snapshot)
    support = SolvedSupport.apply(G, k, y).clamp_min(0).minimum(k.square().sum(-1))
    updated, G, alpha, score, _, _ = mode_s_transition(
        M, G, k, v, x, valid, support, admission, TAU, eps=EPS)
    projected = frobenius_project(updated, MAX_FROB_NORM)
    return projected, G, alpha, score, snapshot, torch.linalg.matrix_norm(updated.detach()).amax(), updated


def _capture_block(fn, inputs, parameters):
    """Capture a fixed number of sequential CUDA steps, with block checkpointing.

    Replays share temporary buffers. Clone the outputs and restore the block's
    own forward activations before applying its VJP, including on repeated
    backward calls for the separate loss diagnostics.
    """
    args = tuple(x.detach().contiguous().clone().requires_grad_(x.requires_grad) for x in inputs)
    variables = args + parameters
    indices = [i for i, x in enumerate(variables) if x.requires_grad]
    grad_mode = torch.is_grad_enabled()

    def vjp(outputs, incoming):
        return torch.autograd.grad([x for x in outputs if x.requires_grad],
                                   [variables[i] for i in indices], incoming)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            outputs = fn(*args)
            if grad_mode:
                incoming = [torch.zeros_like(x) for x in outputs if x.requires_grad]
                vjp(outputs, incoming)
    forward = torch.cuda.CUDAGraph()
    with torch.cuda.graph(forward, stream=stream):
        outputs = fn(*args)
    if grad_mode:
        backward = torch.cuda.CUDAGraph()
        with torch.cuda.graph(backward, stream=stream):
            gradients = vjp(outputs, incoming)

    def replay(values):
        for target, value in zip(args, values):
            target.copy_(value)
        forward.replay()

    class Checkpoint(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *values):
            ctx.save_for_backward(*values)
            replay(values)
            result = tuple(x.clone() for x in outputs)
            ctx.mark_non_differentiable(*(y for x, y in zip(outputs, result) if not x.requires_grad))
            return result

        @staticmethod
        def backward(ctx, *grads):
            replay(ctx.saved_tensors)
            for dest, source in zip(incoming, (g for g, x in zip(grads, outputs) if x.requires_grad)):
                dest.copy_(source)
            backward.replay()
            result = [None] * len(variables)
            for i, g in zip(indices, gradients):
                result[i] = g.clone()
            return tuple(result)

    def run(*values):
        return Checkpoint.apply(*values, *parameters)

    return run


class ReMapKV(nn.Module):
    """One address state per world. Never receives archive answers or gold IDs."""

    def __init__(self, config: BenchmarkConfig, mode: str = "W", support: Support = "full",
                 init_mode: str = "random"):
        super().__init__()
        if mode not in ("S", "W") or support not in ("full", "diagonal"):
            raise ValueError("Expected S or W and full or diagonal support")
        self.config, self.mode, self.support = config, mode, support
        d = config.dim
        self.init_mode = init_mode
        self.admission = AdmissionHead()
        if init_mode == "random":
            self.W_a = nn.Parameter(nn.init.orthogonal_(torch.empty(d, 2 * d)))
            self.W_b = nn.Parameter(nn.init.orthogonal_(torch.empty(d, d)))
            self.P_Q = nn.Parameter(nn.init.orthogonal_(torch.empty(d, d)))
            self.gamma = nn.Parameter(torch.tensor(1.0))
        elif init_mode == "analytic":
            # Geometry-only control. Undo dataset rotations in the column convention.
            ent, rel, obj = mixing_matrices(d)
            self.W_a = nn.Parameter(torch.cat((ent.T, rel.T), -1) / math.sqrt(2))
            self.W_b = nn.Parameter(obj.T.clone())
            self.P_Q = nn.Parameter(torch.eye(d))
            self.gamma = nn.Parameter(torch.tensor(ROUTE_SCALE * math.sqrt(d)))
        else:
            raise ValueError("Expected random or analytic initialization")
        self.router = NoPESparseArchiveRouter(top_k=1)
        self._graphs = {}

    @staticmethod
    def probes(keys: Tensor, inputs: AddressInputs) -> Tensor:
        rows = torch.arange(keys.size(0), device=keys.device)[:, None]
        base = keys[rows, inputs.probe_id]
        return signed_norm(base + inputs.probe_mix @ keys)[0]

    def transport(
        self, M: Tensor, keys: Tensor, inputs: AddressInputs,
    ) -> tuple[Tensor, Tensor]:
        read = self.probes(keys, inputs) @ M.mT
        if inputs.two_hop.any():
            # Oracle depth only. Decode the predicted intermediate alias in the
            # object frame before looking up its learned key.
            aliases = signed_norm(F.linear(inputs.objects[:, self.config.num_pages:], self.W_b))[0]
            predicted = (read @ aliases.mT).argmax(-1)
            rows = torch.arange(keys.size(0), device=M.device)[:, None]
            second = keys[rows, predicted] @ M.mT
            # An empty read ties every alias. Do not let index zero win by default.
            second = second.masked_fill(read.norm(dim=-1, keepdim=True) < EPS, 0)
            read = torch.where(inputs.two_hop[..., None], second, read)
        return read, self.gamma * F.linear(read, self.P_Q)

    def forward(
        self, inputs: AddressInputs, addresses: Tensor, *, mode: str | None = None,
        chunk_size: int | None = None, record_writes: bool = False, cache_cholesky: bool = True,
        record_at: Tensor | None = None,
    ) -> Prediction:
        mode = mode or self.mode
        if mode not in ("S", "W"):
            raise ValueError("Unknown execution mode")
        width = 1 if mode == "S" else (chunk_size or self.config.chunk_size)
        raw_keys = F.linear(torch.cat((inputs.entity, inputs.relation), -1), self.W_a)
        raw_values = F.linear(inputs.objects, self.W_b)
        keys, valid_k = signed_norm(raw_keys)
        values, valid_v = signed_norm(raw_values)
        rows = torch.arange(keys.size(0), device=keys.device)[:, None]
        eligible = valid_k[rows, inputs.key_id] & valid_v[rows, inputs.value_id]
        features = inputs.utterance_features
        stream_k = (raw_keys if mode == "S" else keys)[rows, inputs.key_id]
        stream_v = (raw_values if mode == "S" else values)[rows, inputs.value_id]
        scan = self._scan(stream_k, stream_v, features, eligible, inputs.query_at,
                          mode, width, record_writes, record_at, cache_cholesky)
        read, correction = self.transport(scan.snapshot, keys, inputs)
        routed = self.router(inputs.raw_q + correction, addresses)
        return Prediction(
            scan.snapshot, keys, values, read, correction, routed.scores, routed.indices.squeeze(-1),
            routed.probs, scan.logits, scan.alpha, scan.max_state_frob_norm,
            scan.write_states, scan.post_write,
        )

    def _scan(
        self, stream_k: Tensor, stream_v: Tensor, features: Tensor, eligible: Tensor,
        query_at: Tensor, mode: str, width: int, record_writes: bool,
        record_at: Tensor | None = None, cache_cholesky: bool = True,
    ) -> Scan:
        _, b, _, d = stream_k.shape
        if (mode == "S" and self.support == "full" and stream_k.is_cuda and d == 32
                and stream_k.dtype == torch.float32 and hasattr(torch.cuda, "_compile_kernel")):
            return self._cuda_scan(stream_k, stream_v, features, eligible, query_at,
                                   record_writes, record_at, cache_cholesky)
        def w_step(M, G, k, v, x, valid):
            signals = admission_signals(M, G, k.mT, v.mT, support=self.support)
            score = self.admission(x, *signals)
            alpha = deadzone_gate(score, tau=TAU, valid_k=valid)
            M, G = mode_w_chunk_wy(M, G, k.mT, v.mT, alpha)
            return M, G, score, alpha

        M = stream_k.new_zeros(2, b, d, d)
        G = torch.zeros_like(M)
        snapshot = M
        peak = M.new_zeros(())
        write_states = None
        if record_at is not None:
            pre, post = M[1], M[1]
        query_chunk = query_at // width
        logits, gates, readbacks = [], [], []
        L_chol = previous_alpha = None
        chunks = zip(stream_k.split(width, -2), stream_v.split(width, -2),
                     features.split(width, -2), eligible.split(width, -1))
        for i, (k, v, x, valid) in enumerate(chunks):
            previous = M
            # In W, queries in the same chunk as a revision cannot see it.
            snapshot = torch.where((query_chunk == i)[:, None, None], M, snapshot)
            if mode == "S":
                # The semantic reference takes one candidate at a time. Only
                # the simultaneous queries at query_at need remote routing.
                if self.support == "full" and cache_cholesky:
                    L_chol = update_cholesky(G, 1.0, L_chol, previous_alpha)
                key = k.squeeze(-2)
                step = mode_s_step(
                    M, G, key, signed_norm(key)[0], key, v.squeeze(-2), x.squeeze(-2),
                    self.P_Q, self.admission, support=self.support, eps=EPS, tau=TAU,
                    L_chol=L_chol,
                )
                previous_alpha = step.alpha
                M, G = step.M, step.G
                logits.append(step.logits.unsqueeze(-1))
                gates.append(step.alpha.unsqueeze(-1))
            else:
                if M.is_cuda and not torch.is_grad_enabled():
                    key = ("W", self.admission, self.support, k.shape, k.device, k.dtype)
                    if key not in self._graphs:
                        self._graphs[key] = _capture_block(w_step, (M, G, k, v, x, valid), ())
                    step_fn = self._graphs[key]
                else:
                    step_fn = w_step
                M, G, score, alpha = step_fn(M, G, k, v, x, valid)
                logits.append(score)
                gates.append(alpha)
            if record_at is not None:
                # Record the revision world before and after the selected step.
                mask = (record_at // width == i)[:, None, None]
                pre = torch.where(mask, previous[1], pre)
                post = torch.where(mask, M[1], post)
            peak = torch.maximum(peak, torch.linalg.matrix_norm(M.detach()).amax())
            M = frobenius_project(M, MAX_FROB_NORM)
            if record_writes:
                readbacks.append((signed_norm(k)[0] if mode == "S" else k) @ M.mT)
        alpha = torch.cat(gates, -1)
        if record_at is not None:
            if mode == "W" and width > 1:
                # Isolate the elementary transition inside the recorded chunk
                # with the actual gates from the fixed-gate WY computation.
                rows = torch.arange(b, device=M.device)
                start = (record_at // width) * width
                for j in range(width):
                    t = (start + j).minimum(record_at)
                    k, v = stream_k[1, rows, t], stream_v[1, rows, t]
                    error = v - (pre @ k.unsqueeze(-1)).squeeze(-1)
                    post = pre + (alpha[1, rows, t, None] * error).unsqueeze(-1) * k.unsqueeze(-2)
                    pre = torch.where((t < record_at)[:, None, None], post, pre)
            write_states = pre, post
        return Scan(snapshot, torch.cat(logits, -1), alpha, peak, write_states,
                    torch.cat(readbacks, -2) if record_writes else None)

    def _cuda_scan(self, keys, values, features, valid, query_at, record_writes, record_at, cache):
        """Reduce launch overhead only. Every replay still executes in token order."""
        _, b, length, d = keys.shape
        grad = torch.is_grad_enabled()
        M = keys.new_zeros(2, b, d, d, requires_grad=grad)
        G = torch.zeros_like(M, requires_grad=grad)
        L = torch.zeros_like(M)
        # A nonzero sentinel initializes all factors at t=0.
        state = (M, G, L, keys.new_ones(2, b), M)
        steps = torch.arange(length, device=keys.device)[:, None]
        read = steps == query_at
        record = steps == record_at if record_at is not None else torch.zeros_like(read)
        streams = (signed_norm(keys)[0], signed_norm(values)[0], features, valid)
        streams = tuple(x.movedim(2, 0).contiguous() for x in streams) + (read, record)
        logits, alpha, peaks, readbacks = [], [], [], []
        if record_at is not None:
            pre, post = M[1], M[1]

        def block(M, G, L, last, snapshot, K, V, X, valid, read, record):
            scores, gates, back = [], [], []
            peak = M.new_zeros(())
            if record_at is not None:
                before, after = torch.zeros_like(M[1]), torch.zeros_like(M[1])
            for t in range(K.size(0)):
                previous = M
                L, y = cached_solve32(G, K[t], last if cache else torch.ones_like(last), L)
                M, G, last, score, snapshot, norm, updated = _cuda_step(
                    M, G, K[t], V[t], X[t], valid[t], y, self.admission, read[t], snapshot)
                if record_at is not None:
                    mask = record[t, :, None, None]
                    before = torch.where(mask, previous[1], before)
                    after = torch.where(mask, updated[1], after)
                peak = torch.maximum(peak, norm)
                scores.append(score)
                gates.append(last)
                if record_writes:
                    back.append((M @ K[t].unsqueeze(-1)).squeeze(-1))
            result = (M, G, L, last.detach(), snapshot, torch.stack(scores, -1),
                      torch.stack(gates, -1), peak)
            if record_writes:
                result += (torch.stack(back, -2),)
            if record_at is not None:
                result += (before, after)
            return result

        for start in range(0, length, 16):
            part = tuple(x[start:start+16] for x in streams)
            args = state + part
            key = (self.admission, grad, b, part[0].size(0), record_writes, record_at is not None,
                   cache, keys.device, tuple(x.requires_grad for x in args))
            if key not in self._graphs:
                self._graphs[key] = _capture_block(block, args, tuple(self.admission.parameters()))
            result = self._graphs[key](*args)
            state = result[:5]
            logits.append(result[5])
            alpha.append(result[6])
            peaks.append(result[7])
            if record_writes:
                readbacks.append(result[8])
            if record_at is not None:
                mask = part[-1].any(0)[:, None, None]
                pre = torch.where(mask, result[-2], pre)
                post = torch.where(mask, result[-1], post)
        return Scan(state[4], torch.cat(logits, -1), torch.cat(alpha, -1), torch.stack(peaks).amax(),
                    (pre, post) if record_at is not None else None,
                    torch.cat(readbacks, -2) if record_writes else None)


class OracleAddressSelector(nn.Module):
    """Give the same router the current semantic address, with no payload access."""

    def forward(self, addresses: Tensor, gold: Tensor) -> Tensor:
        rows = torch.arange(addresses.size(0), device=gold.device)[:, None]
        return NoPESparseArchiveRouter()(addresses[rows, gold], addresses).indices.squeeze(-1)


class BlindOnePageSelector(nn.Module):
    """Unmodulated queries with no view of the event stream."""

    def forward(self, addresses: Tensor, raw_q: Tensor) -> Tensor:
        return NoPESparseArchiveRouter()(raw_q, addresses).indices.squeeze(-1)


def _training_pair(
    config: BenchmarkConfig, seed: int, step: int, batch_size: int, device: str | torch.device,
) -> PairBatch:
    """Learn filler refusal on short streams before backpropagating through long ones."""
    schedule = ("single_alias_flip", "quoted_hypothetical_rejected",
                "intra_chunk_double_flip", "lexical_distractor")
    condition = schedule[step % len(schedule)]
    if condition == "intra_chunk_double_flip" and config.chunk_size == 1:
        condition = "single_alias_flip"
    if step < WARMUP_STEPS:
        config = replace(config, seq_len=config.num_pages * config.page_size + 64)
    return generate_pair_batch(config, batch_size, condition, seed=seed + step, device=device)


def _admission_scores(tp, predicted, positives, total):
    balanced = .5 * (1 + tp / positives - (predicted - tp) / (total - positives))
    return balanced, 2 * tp / (predicted + positives)


def _fit_stumps(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    """Exact best cuts for balanced accuracy and F1, for each of x > t and -x > t."""
    values, order = torch.cat((x, -x), 1).sort(dim=0, descending=True)
    # Include both constant predictions. Never cut through a run of equal values.
    below_min = torch.nextafter(values[-1:], values.new_tensor(-torch.inf))
    cuts = torch.cat((values, below_min))
    valid = torch.cat((torch.ones_like(cuts[:1], dtype=torch.bool), cuts[:-1] > cuts[1:]))
    tp = F.pad(y[order].cumsum(0), (0, 0, 1, 0))
    predicted = torch.arange(len(cuts), device=x.device)[:, None]
    scores = _admission_scores(tp.double(), predicted, y.sum(), len(y))
    maxima, indices = torch.stack(scores).masked_fill_(~valid, -1).max(dim=1)
    return cuts.gather(0, indices), maxima


class AdmissionProbes(nn.Module):
    """Use the training-optimal balanced stump as a drop-in admission head."""

    def __init__(self, x: Tensor, y: Tensor):
        super().__init__()
        thresholds, maxima = _fit_stumps(x, y)
        self.register_buffer("thresholds", thresholds)
        self.best = int(maxima[0].argmax())
        self.coordinate = self.best % D_CTX
        self.direction = 1 if self.best < D_CTX else -1
        self.threshold = float(thresholds[0, self.best])
        # Tensor inputs keep the CUDA step independent of which cut won the fit.
        self.register_buffer("column", torch.tensor([self.coordinate]))
        self.register_buffer("sign", torch.tensor(float(self.direction)))
        self.register_buffer("cut", thresholds[0, self.best].clone())
        self.training_maxima = maxima.amax(1).tolist()
        # Balance the two classes in an affine least-squares fit to +/-1.
        weight = torch.where(y, y.sum(), (~y).sum()).double().rsqrt()
        design = F.pad(x.double(), (0, 1), value=1)
        fit = torch.linalg.lstsq(design * weight[:, None], (2 * y.double() - 1) * weight)
        self.register_buffer("linear", fit.solution.float())
        # One row per training-fitted threshold, then the linear classifier.
        self.register_buffer("counts", torch.zeros(thresholds.numel() + 1, 2, dtype=torch.long))
        self.register_buffer("positives", torch.zeros((), dtype=torch.long))
        self.total = 0

    def forward(self, x: Tensor, support: Tensor, response: Tensor, innovation: Tensor) -> Tensor:
        feature = x.index_select(-1, self.column).squeeze(-1)
        return torch.where(self.sign * feature > self.cut, 100., -100.)

    def observe(self, pair: PairBatch) -> None:
        # Surfaces and labels are identical in both worlds. Count each only once.
        x = pair.inputs.utterance_features[0].reshape(-1, D_CTX)
        y = pair.event_labels[0].flatten()
        stumps = torch.cat((x, -x), 1)[:, None, :] > self.thresholds
        linear = x @ self.linear[:-1] + self.linear[-1] > 0
        predicted = torch.cat((stumps.flatten(1), linear[:, None]), 1)
        self.counts[:, 0] += (predicted & y[:, None]).sum(0)
        self.counts[:, 1] += predicted.sum(0)
        self.positives += y.sum()
        self.total += len(y)

    def report(self) -> dict:
        """Primary maxima range over the training-optimal cuts for both metrics and signs."""
        scores = _admission_scores(*self.counts.double().T, self.positives, self.total)
        report = {
            "coordinate": self.coordinate, "operator": ">" if self.direction == 1 else "<",
            "threshold": self.direction * self.threshold, "primary_tokens": self.total,
        }
        for key, train_max, score in zip(("balanced_accuracy", "f1"), self.training_maxima, scores):
            report[key] = {
                "train_stump_max": train_max, "primary_stump_max": float(score[:-1].max()),
                "primary_selected_stump": float(score[self.best]), "primary_linear": float(score[-1]),
            }
        return report


def fit_admission_probes(
    config: BenchmarkConfig, seed: int, batch_size: int, steps: int,
) -> AdmissionProbes:
    """Replay training examples only. Selection never sees a primary label."""
    cues, labels = [], []
    for step in range(steps):
        pair = _training_pair(config, seed, step, batch_size, "cpu")
        cues.append(pair.inputs.utterance_features[0].reshape(-1, D_CTX))
        labels.append(pair.event_labels[0].flatten())
    return AdmissionProbes(torch.cat(cues), torch.cat(labels))


def training_losses(out: Prediction, pair: PairBatch) -> dict[str, Tensor]:
    """Address supervision for local-binding training, including double flips."""
    gold = pair.gold_pages
    route = F.cross_entropy(out.scores.flatten(0, 2), gold.flatten())
    rows = torch.arange(gold.size(1), device=gold.device)[:, None]
    target = out.values[rows, gold]
    # The complete page bank contains each stale binding. Mask by semantic
    # object ID, even if the target is a restored historical address.
    page_ids = torch.arange(pair.archive.addresses.size(1), device=gold.device)
    # Give previous bindings extra weight as hard negatives. On A->B->A,
    # both the page-bank A and the historical A must disappear.
    ids = torch.cat((page_ids.expand(gold.size(1), -1), pair.initial_pages), dim=1)
    candidates = out.values[rows, ids]
    same = gold[..., None] == ids[:, None, :]
    addr = contrastive_address_loss(out.read, target, candidates, same)
    # Balance positive events, filler and explicit nonbinding proposals to
    # avoid diluting the latter among thousands of background tokens.
    labels = pair.event_labels
    negative = ~labels
    loss = F.binary_cross_entropy_with_logits(out.logits, labels.float(), reduction="none")
    background = pair.inputs.context == Context.BACKGROUND
    groups = (labels, negative & background, negative & ~background)
    event = sum((loss * mask).sum() / mask.sum().clamp_min(1) for mask in groups)
    return {"route": route, "addr": addr, "event": event}


def gradient_cosines(losses: dict[str, Tensor], model: ReMapKV) -> dict[str, float]:
    params = tuple(model.parameters())
    grads = {}
    for name, loss in losses.items():
        parts = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        grads[name] = torch.cat([
            (g if g is not None else torch.zeros_like(p)).flatten() for g, p in zip(parts, params)
        ])
    return {
        f"{i}_{j}": float(grads[i].dot(grads[j]) / (grads[i].norm() * grads[j].norm() + 1e-12))
        for i, j in combinations(grads, 2)
    }


def train(
    model: ReMapKV, config: BenchmarkConfig, seed: int, steps: int, batch_size: int,
    lambda_a: float, lambda_e: float,
) -> list[dict]:
    """Fresh training examples, disjoint from all evaluation seed ranges."""
    model.train()
    optimizer = torch.optim.AdamW([
        {"params": [model.W_a, model.W_b, model.P_Q], "lr": BASE_LR},
        {"params": [model.gamma], "lr": GAIN_LR},
        {"params": model.admission.parameters(), "lr": BASE_LR},
    ], weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    history = []
    for step in range(steps):
        pair = _training_pair(config, seed, step, batch_size, model.P_Q.device)
        optimizer.zero_grad(set_to_none=True)
        out = model(pair.inputs, pair.archive.addresses)
        losses = training_losses(out, pair)
        total = losses["route"] + lambda_a * losses["addr"] + lambda_e * losses["event"]
        trace = step in (0, steps // 2, steps - 1)
        if trace:
            alignment = gradient_cosines(losses, model)
        total.backward()
        if trace:
            feedback_norm = model.admission.net[0].weight.grad[:, -3:].norm().item()
        norm = nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        if trace:
            history.append({
                "step": step + 1, "condition": pair.condition, "total": total.item(),
                "losses": {k: v.item() for k, v in losses.items()},
                "gradient_cosines": alignment, "gradient_norm": norm.item(),
                "feedback_grad_norm": feedback_norm, "stream_len": pair.event_labels.size(-1),
                "max_state_frob_norm": out.max_state_frob_norm.item(),
            })
        optimizer.step()
        scheduler.step()
    return history


def _mean(x: Tensor) -> float:
    return x.double().mean().item()


def interchange(
    model: ReMapKV, pair: PairBatch, out: Prediction, *, swap_state: bool = False,
) -> dict[str, float]:
    """Perform both directed interventions on the same archive and host queries."""
    x, archive = pair.inputs, pair.archive
    if swap_state:
        _, correction = model.transport(out.M.flip(0), out.keys, x)
    else:
        correction = out.delta_q.flip(0)
    selected = model.router(x.raw_q + correction, archive.addresses).indices.squeeze(-1)
    n = pair.num_targets
    host = out.indices[..., :n]
    donor = pair.gold_pages.flip(0)[..., :n]
    changed = selected[..., :n]
    flip = (host != changed) & (changed == donor)
    host_answers = torch.stack([archive.copy(p) for p in host])
    changed_answers = torch.stack([archive.copy(p) for p in changed])
    gold_answers = torch.stack([archive.copy(p) for p in donor])
    answer_flip = (changed_answers != host_answers) & (changed_answers == gold_answers)
    # Require correct starting pages, correct replacements, and a genuine
    # answer change in *both* directions of the pair.
    success = flip & answer_flip & (host == pair.gold_pages[..., :n])
    return {
        "success": _mean(success.all(0).all(-1)),
        "target_page_flip_rate": _mean(flip),
        "stale_page_suppression": _mean(changed[0] != pair.gold_pages[0, :, :n]),
        "answer_flip_rate": _mean(answer_flip),
        "unrelated_query_invariance": _mean(selected[..., n:] == out.indices[..., n:]),
    }


def primary_metrics(model: ReMapKV, pair: PairBatch, out: Prediction) -> dict[str, float]:
    """One fresh batch. Report the stream maximum and per-pair means."""
    if out.post_write is None:
        raise ValueError("Primary margin telemetry requires record_writes=True")
    archive, truth = pair.archive, pair.gold_pages
    baseline = OracleAddressSelector()(archive.addresses, truth[1])
    blind = BlindOnePageSelector()(archive.addresses, pair.inputs.raw_q)
    correct = out.indices == truth
    answers = torch.stack([archive.copy(i) for i in out.indices])
    gold_answers = torch.stack([archive.copy(i) for i in truth])
    control_probe, revised_probe = correct[..., 1:].double().mean((1, 2))
    # KL(control || revision) in log space, without point-mass KL or
    # pseudocounts. Use the same temperature as the router.
    logp = (out.scores.double() / model.router.temperature).log_softmax(-1)
    kl = (logp[0].exp() * (logp[0] - logp[1])).sum(-1).clamp_min(0)

    keys = out.keys[:, :-1]
    gram = keys @ keys.mT
    eigenvalues = torch.linalg.eigvalsh(gram).clamp_min(0)
    mass = eigenvalues / eigenvalues.sum(-1, keepdim=True).clamp_min(1e-12)
    rank = torch.exp(-torch.special.xlogy(mass, mass).sum(-1))
    off_diag = ~torch.eye(keys.size(1), device=keys.device, dtype=torch.bool)
    # eta=1. Every background candidate has an actual key and object.
    distractors = out.alpha[~pair.event_labels]
    rows = torch.arange(truth.size(1), device=truth.device)
    updated = out.post_write[1, rows, pair.fork]
    current = out.values[rows, truth[1, :, 0]]
    stale = out.values[rows, truth[0, :, 0]]
    margin = F.cosine_similarity(updated, current) - F.cosine_similarity(updated, stale)
    metrics = {
        "oracle_accuracy": _mean(baseline[:, 0] == truth[1, :, 0]),
        "blind_accuracy": _mean(blind[:, 0] == truth[1, :, 0]),
        "target_page_accuracy": _mean(correct[1, :, 0]),
        "control_page_accuracy": _mean(correct[0, :, 0]),
        "stale_page_rate": _mean(out.indices[1, :, 0] == truth[0, :, 0]),
        "paired_both_correct": _mean((answers == gold_answers).all(0)[:, 0]),
        "unrelated_control_accuracy": control_probe.item(),
        "unrelated_revision_accuracy": revised_probe.item(),
        "unrelated_degradation_pp": 100 * (control_probe - revised_probe).item(),
        "D_target": _mean(kl[:, 0]), "D_collateral": _mean(kl[:, 1:]),
        "key_gram_effective_rank": _mean(rank),
        "mean_pairwise_key_cosine": _mean(gram[:, off_diag]),
        "mean_absolute_key_cosine": _mean(gram[:, off_diag].abs()),
        "admission_accuracy": _mean((out.alpha > 0) == pair.event_labels),
        "distractor_mean_g": _mean(distractors),
        "distractor_zero_fraction": _mean(distractors == 0),
        "overwrite_margin": _mean(margin),
        "routing_logit_margin": _mean(out.scores[1, rows, 0, truth[1, :, 0]]
                                      - out.scores[1, rows, 0, truth[0, :, 0]]),
        "max_state_frob_norm": out.max_state_frob_norm.item(),
        "positive_overwrite_fraction": _mean(margin > 0),
        "state_frobenius_norm": _mean(torch.linalg.matrix_norm(out.M)),
    }
    for swap_state, prefix in ((False, "interchange"), (True, "state_interchange")):
        intervention = interchange(model, pair, out, swap_state=swap_state)
        metrics.update({f"{prefix}_{k}": v for k, v in intervention.items()})
    return metrics


@torch.no_grad()
def evaluate_primary(
    model: ReMapKV, seed: int, eval_pairs: int, batch_size: int,
) -> dict[str, float]:
    model.eval()
    totals = {}
    for start in range(0, eval_pairs, batch_size):
        n = min(batch_size, eval_pairs - start)
        pair = generate_pair_batch(model.config, n, seed=seed + start, device=model.P_Q.device)
        if isinstance(model.admission, AdmissionProbes):
            model.admission.observe(pair)
        out = model(pair.inputs, pair.archive.addresses, record_writes=True)
        for key, value in primary_metrics(model, pair, out).items():
            if key == "max_state_frob_norm":
                totals[key] = max(totals.get(key, 0.0), value)
            else:
                totals[key] = totals.get(key, 0.0) + n * value / eval_pairs
    return totals


def _sweep_summary(hits: Tensor, width: int) -> dict:
    # Grid order is (repeats, 32 offsets, 8 lags). Fold offsets modulo C.
    matrix = hits.double().reshape(-1, width, len(LAGS)).mean(0)
    accuracy = matrix.mean(1)
    spread = 100 * (accuracy.max() - accuracy.min()).item()
    return {
        "accuracy_by_offset": accuracy.tolist(),
        "accuracy_by_lag": dict(zip(map(str, LAGS), matrix.mean(0).tolist())),
        "accuracy_grid": matrix.tolist(),
        "offset_variance": accuracy.var(unbiased=False).item(),
        "offset_range_pp": spread,
        "scope": "all tested offsets" if spread <= 5 else "chunk-delayed remapping only",
        "worst_lag_offset_range_pp": 100 * (matrix.amax(0) - matrix.amin(0)).max().item(),
    }


@torch.no_grad()
def offset_sweep(model: ReMapKV, seed: int, batch_size: int, repeats: int) -> dict:
    """Same episode grid for S and W. C=1 has the S transition and timing."""
    cfg = model.config
    length = max(cfg.stream_len, max(LAGS) + 32 + cfg.num_aliases)
    sweep_cfg = replace(cfg, seq_len=cfg.seq_len + length - cfg.stream_len, chunk_size=32)
    grid = torch.cartesian_prod(torch.arange(32), torch.tensor(LAGS)).repeat(repeats, 1)
    hits = {1: [], 4: [], 16: [], 32: []}
    for i, block in enumerate(grid.split(batch_size)):
        pair = generate_pair_batch(
            sweep_cfg, len(block), "offset_and_lag_sweep", seed=seed + i,
            offset=block[:, 0], lag=block[:, 1], device=model.P_Q.device,
        )
        for width, chunks in hits.items():
            out = model(pair.inputs, pair.archive.addresses,
                        mode="S" if width == 1 else "W", chunk_size=width)
            chunks.append(out.indices[1, :, 0] == pair.gold_pages[1, :, 0])
    grouped = {w: torch.cat(chunks) for w, chunks in hits.items()}
    selected = grouped[1 if model.mode == "S" else cfg.chunk_size]
    return {
        "num_pairs": len(grid), "stream_len": length, "lags": list(LAGS),
        "primary": _sweep_summary(selected, cfg.chunk_size),
        "by_chunk_size": {str(w): _sweep_summary(h, w) for w, h in grouped.items()},
    }


def _stress_scores(pair: PairBatch, out: Prediction, model: ReMapKV) -> dict[str, float]:
    n = pair.num_targets
    correct = out.indices == pair.gold_pages
    metrics = {
        "target_accuracy": _mean(correct[1, :, :n]),
        "control_accuracy": _mean(correct[0, :, :n]),
        "all_targets_both_worlds": _mean(correct[..., :n].all(0).all(-1)),
        "probe_accuracy": _mean(correct[1, :, n:]),
        "admission_accuracy": _mean((out.alpha > 0) == pair.event_labels),
        "max_state_frob_norm": out.max_state_frob_norm.item(),
        "distractor_mean_g": _mean(out.alpha[~pair.event_labels]),
        "distractor_zero_fraction": _mean(out.alpha[~pair.event_labels] == 0),
    }
    rows = torch.arange(pair.fork.numel(), device=pair.fork.device)
    metrics["mean_gate_at_fork"] = _mean(out.alpha[1, rows, pair.fork])
    if pair.condition == "intra_chunk_double_flip":
        metrics["mean_second_gate"] = _mean(out.alpha[1, rows, pair.fork + 1])
    if pair.condition == "unrelated_bindings":
        # In control the only changed subject is 1, in revision it is 0.
        control = torch.cat((correct[0, :, :1], correct[0, :, 2:]), dim=-1)
        revision = correct[1, :, 1:]
        metrics["unflipped_per_world"] = revision.size(-1)
        metrics["unflipped_control_accuracy"] = _mean(control)
        metrics["unflipped_revision_accuracy"] = _mean(revision)
        metrics["all_unflipped_correct"] = _mean((control & revision).all(-1))
    if pair.condition.startswith("global_rule_"):
        # Use the revision world's two actual elementary states, including
        # any intervening writes earlier in a W chunk. The control world
        # makes its own write and is not a pre-write baseline.
        if out.write_states is None:
            raise ValueError("Global-rule telemetry requires record_at=pair.fork")
        probes = model.probes(out.keys, pair.inputs)[:, :n]
        alignment = (probes * out.keys[:, -1:]).sum(-1)
        states = torch.stack(out.write_states).double()
        read = probes.double() @ states.mT
        transported = pair.inputs.raw_q[:, :n].double() + model.gamma.double() * F.linear(
            read, model.P_Q.double())
        pages = pair.archive.addresses.double().mT / math.sqrt(read.size(-1))
        shift = (transported[1] - transported[0]) @ pages
        singular = torch.linalg.svdvals(shift)
        # Both snapshots were stored in FP32. Allow for rounding the rank-1
        # update into the pre-existing state before differencing in FP64.
        tol = (singular[:, :1] * 1e-5).clamp_min(1e-6)
        metrics["max_score_shift_rank"] = int((singular > tol).sum(-1).max())
        metrics["second_singular_value_max"] = float(singular[:, 1].max())
        metrics["min_rule_alignment"] = float(alignment.min())
        old, new = pair.gold_pages[:, :, :n]
        scores = transported @ pages
        before, after = scores.argmax(-1)
        metrics["pre_write_old_accuracy"] = _mean(before == old)
        metrics["post_write_new_accuracy"] = _mean(after == new)
        metrics["all_targets_crossed"] = _mean(((before == old) & (after == new)).all(-1))
    return metrics


@torch.no_grad()
def stress_suite(model: ReMapKV, seed: int, n: int) -> dict:
    """All secondary conditions. The primary and offset grid are run separately."""
    model.eval()
    stress = {}
    for index, condition in enumerate(CONDITIONS):
        if condition in ("single_alias_flip", "offset_and_lag_sweep"):
            continue
        cfg = model.config
        if condition == "global_rule_plus_local_churn":
            extra = max(0, CHURN + cfg.num_aliases + 3 - cfg.stream_len)
            cfg = replace(cfg, seq_len=cfg.seq_len + extra)
        if condition == "intra_chunk_double_flip":
            if cfg.chunk_size == 1:
                cfg = replace(cfg, chunk_size=16)
            results = {}
            for j, path in enumerate(("ABA", "ABC")):
                pair = generate_pair_batch(
                    cfg, n, condition, seed=seed + 2 * index + j,
                    device=model.P_Q.device, double_flip=path,
                )
                predictions = {}
                for mode in ("S", "W"):
                    out = model(pair.inputs, pair.archive.addresses, mode=mode,
                                chunk_size=cfg.chunk_size)
                    predictions[mode] = out.indices[1, :, 0]
                    results[f"{mode}_{path}"] = _stress_scores(pair, out, model)
                results[f"disagreement_{path}"] = _mean(predictions["S"] != predictions["W"])
            stress[condition] = {"chunk_size": cfg.chunk_size, **results}
        else:
            pair = generate_pair_batch(cfg, n, condition, seed=seed + 2 * index,
                                       device=model.P_Q.device)
            trace = pair.fork if condition.startswith("global_rule_") else None
            out = model(pair.inputs, pair.archive.addresses, record_at=trace)
            label = ("two_hop_chain_oracle_depth_diagnostic"
                     if condition == "two_hop_chain" else condition)
            stress[label] = _stress_scores(pair, out, model)
    return stress


def gate1_pass(metrics: dict[str, float], sweep: dict, stress: dict) -> dict[str, bool]:
    """Apply the locked cutoffs. D_collateral has no prescribed numeric cutoff."""
    compatible = stress["global_rule_compatible"]
    incompatible = stress["global_rule_incompatible_perm"]
    checks = {
        "oracle_ge_99pct": metrics["oracle_accuracy"] >= 0.99,
        "blind_le_2pct": metrics["blind_accuracy"] <= 0.02,
        "target_ge_95pct": metrics["target_page_accuracy"] >= 0.95,
        "stale_le_5pct": metrics["stale_page_rate"] <= 0.05,
        "paired_both_correct_ge_90pct": metrics["paired_both_correct"] >= 0.90,
        "unrelated_degradation_le_2pp": metrics["unrelated_degradation_pp"] <= 2.0,
        "interchange_ge_90pct": metrics["interchange_success"] >= 0.90,
        "offset_variation_le_5pp": sweep["primary"]["offset_range_pp"] <= 5.0,
        "rank_one_control": (
            compatible["max_score_shift_rank"] == 1
            and incompatible["max_score_shift_rank"] == 1
            and compatible["all_targets_both_worlds"] >= 0.90
            and incompatible["target_accuracy"] > 0.0
            and incompatible["all_targets_both_worlds"] == 0
        ),
    }
    return {**checks, "all": all(checks.values())}


@torch.no_grad()
def geometry(model: ReMapKV) -> dict[str, float]:
    # For a fresh address a the effective linear map before normalization
    # is P_Q W_b U_obj. Its alignment with identity is invariant to gain.
    obj = mixing_matrices(model.config.dim)[2].to(model.P_Q)
    transport = model.P_Q.double() @ model.W_b.double() @ obj.double()
    alignment = transport.trace() / (math.sqrt(model.config.dim) * transport.norm()).clamp_min(EPS)
    return {"gamma": model.gamma.item(), "object_to_address_alignment": alignment.item()}


def run_seed(args: argparse.Namespace, config: BenchmarkConfig, seed: int) -> dict:
    torch.manual_seed(seed)
    model = ReMapKV(config, args.mode, args.support, init_mode="random").to(args.device)
    training = config
    if args.smoke:
        training = replace(config, seq_len=config.num_pages * config.page_size + 64)
    # Regenerate the very same held-out episodes with a local RNG at both
    # checkpoints. These ranges and iteration order do not depend on weights.
    base = seed * 10_000_000
    primary = (base + 1_000_000, args.eval_pairs, args.eval_batch_size)
    start = time.perf_counter()

    def evaluate(stage: str) -> dict:
        metrics = evaluate_primary(model, *primary)
        stress = stress_suite(model, base + 2_000_000, args.stress_pairs)
        sweep = offset_sweep(model, base + 3_000_000, args.eval_batch_size, args.sweep_repeats)
        checks = gate1_pass(metrics, sweep, stress)
        print(json.dumps({"seed": seed, "stage": stage, "primary": metrics,
                          "gate1_pass": checks, "seconds": time.perf_counter() - start},
                         allow_nan=False), flush=True)
        return {
            "init_mode": model.init_mode, "geometry": geometry(model),
            "primary": metrics, "offset_and_lag_sweep": sweep, "stress": stress,
            "gate1_pass": checks, "scope": sweep["primary"]["scope"],
        }

    initial = {name: param.detach().clone() for name, param in model.named_parameters()}
    step0 = evaluate("step0_untrained")
    history = train(model, training, base, args.steps, args.batch_size, args.lambda_a, args.lambda_e)
    trained = evaluate("trained")
    changes = {name: (param.detach() - initial[name]).norm().item()
               for name, param in model.named_parameters()}
    # Keep the learned geometry and replace only the MLP. Fit on the same
    # warm-up batches, then score the same held-out episodes as both checkpoints.
    model._graphs.clear()
    probe_steps = min(args.steps, WARMUP_STEPS)
    model.admission = fit_admission_probes(training, base, args.batch_size, probe_steps).to(args.device)
    stump = evaluate("single_coordinate_stump")
    stump["admission"] = {"fit_training_steps": probe_steps, **model.admission.report()}
    model._graphs.clear()
    # Freeze the same initial admission head and change only the geometry.
    torch.manual_seed(seed)
    control = ReMapKV(config, args.mode, args.support, init_mode="analytic").to(args.device)
    analytic = {"init_mode": control.init_mode, "admission": "same untrained MLP",
                "geometry": geometry(control), "primary": evaluate_primary(control, *primary)}
    return {
        "seed": seed, "train_stream_len": training.stream_len,
        "held_out_seeds": {"primary": primary[0], "stress": base + 2_000_000,
                           "offset_and_lag_sweep": base + 3_000_000},
        "step0_untrained": step0, "training": history, "parameter_change_norms": changes,
        "trained": trained, "analytic_init_control": analytic,
        "single_coordinate_stump": stump,
        "seconds": time.perf_counter() - start,
    }


def protocol_status(args: argparse.Namespace, config: BenchmarkConfig, runs: list[dict]) -> dict:
    complete = (not args.smoke and len(runs) >= 3 and args.eval_pairs >= 2048
                and len({r["seed"] for r in runs}) == len(runs)
                and config.seq_len == 4096 and config.num_pages == 128
                and config.chunk_size == 16 and config.num_aliases == 8
                and config.page_size == 16 and config.local_window == 128
                and args.mode == "S" and args.support == "full")
    learned = complete and all(not r["step0_untrained"]["gate1_pass"]["all"]
                               and r["trained"]["gate1_pass"]["all"] for r in runs)
    return {"primary_protocol_complete": complete, "gate1_initial_3seed_passed": learned,
            "gate1_confirmed": learned and len(runs) >= 5}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    run = parser.add_mutually_exclusive_group(required=True)
    run.add_argument("--smoke", action="store_true")
    run.add_argument("--gate1", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mode", choices=("S", "W"), default="S")
    parser.add_argument("--support", choices=("full", "diagonal"), default="full")
    parser.add_argument("--chunk-size", type=int, choices=(1, 4, 16, 32), default=16)
    parser.add_argument("--seeds")
    parser.add_argument("--seq-len", type=int)
    parser.add_argument("--num-pages", type=int)
    parser.add_argument("--eval-pairs", type=int)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--stress-pairs", type=int)
    parser.add_argument("--sweep-repeats", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lambda-a", type=float, default=0.2)
    parser.add_argument("--lambda-e", type=float, default=0.5)
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    args.seeds = [int(x) for x in (args.seeds or ("0" if args.smoke else "0,1,2")).split(",")]
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Use distinct nonnegative seeds")
    if args.seq_len is None:
        args.seq_len = 2304 if args.smoke else 4096
        if args.smoke and args.num_pages is None:
            args.num_pages = 128
    for name, smoke, full in (
        ("steps", 100, 200), ("eval_pairs", 256, 2048),
        ("stress_pairs", 32, 128), ("sweep_repeats", 1, 8),
    ):
        if getattr(args, name) is None:
            setattr(args, name, smoke if args.smoke else full)
    if min(args.steps, args.batch_size, args.eval_pairs, args.eval_batch_size,
           args.stress_pairs, args.sweep_repeats) < 1:
        parser.error("All step, pair and batch counts must be positive")
    return args


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    config = BenchmarkConfig(seq_len=args.seq_len, num_pages=args.num_pages,
                             chunk_size=args.chunk_size)
    if config.num_pages < 2 * config.num_aliases:
        raise ValueError("The full stress suite needs at least two pages per global-rule query")
    root = Path(__file__).resolve().parent
    # A failed mathematical contract blocks the entire training run.
    checks = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider",
         str(root / "tests" / "test_gate0_math.py")],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    print(checks.stdout, flush=True)
    checks.check_returncode()
    torch.set_num_threads(1)
    runs = []
    for seed in args.seeds:
        runs.append(run_seed(args, config, seed))

    aggregate = {}
    for stage in ("step0_untrained", "trained", "analytic_init_control"):
        aggregate[stage] = {}
        for key in runs[0][stage]["primary"]:
            values = [r[stage]["primary"][key] for r in runs]
            aggregate[stage][key] = {
                "mean": statistics.mean(values),
                "sample_std": statistics.stdev(values) if len(values) > 1 else None,
            }
    passed = {key: all(r["trained"]["gate1_pass"][key] for r in runs)
              for key in runs[0]["trained"]["gate1_pass"]}
    report = {
        "run_type": "smoke" if args.smoke else "gate1",
        "config": asdict(config), "arguments": vars(args),
        "torch_version": torch.__version__,
        "device": (torch.cuda.get_device_name(args.device)
                   if args.device.startswith("cuda") else args.device),
        "gate0": {"passed": True, "output": checks.stdout.splitlines()},
        "runs": runs, "across_training_seeds": aggregate,
        "max_frob_norm": MAX_FROB_NORM, "d_ctx": D_CTX,
        "training_schedule": {"warmup_stream_len": 64,
                              "warmup_steps": min(args.steps, WARMUP_STEPS),
                              "optimizer": "AdamW", "lr": BASE_LR, "gamma_lr": GAIN_LR,
                              "schedule": "cosine", "weight_decay": 0.0},
        "gate1_pass": passed, **protocol_status(args, config, runs),
        "seconds": time.perf_counter() - start,
    }
    directory = root / "runs" / "phase1_gate1"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{report['run_type']}_{args.mode}_{args.support}.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Saved {path} in {report['seconds']:.2f}s")


if __name__ == "__main__":
    main()
