"""Shared causal execution for the MEIS v3 role hooks.

The writer scans sequence rows once. Directory rows, editable read states and
frontiers use flattened (sequence, query) indices. Raw archive embeddings stay
outside both the hook interface and snapshots.
"""
from __future__ import annotations

import math
from collections import ChainMap
from dataclasses import dataclass, replace
from itertools import repeat
from typing import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .interface import (
    REQUIRED_PEAK_KEYS, REQUIRED_TOTAL_KEYS, Config, DependencyStamp, EdgeBank,
    ForwardResult, Kind, NodeBank, PublicBatch, Slate, Snapshot, Swap, Telemetry, Trace,
)
from .reopen import certify_or_reopen


def _mv(m: Tensor, x: Tensor) -> Tensor:
    return (m @ x.unsqueeze(-1)).squeeze(-1)


def _masked_softmax(scores: Tensor, mask: Tensor) -> Tensor:
    # Empty rows must have zero mass, including in the backward pass.
    return scores.masked_fill(~mask, torch.finfo(scores.dtype).min).softmax(-1) * mask


class _CausalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.depthwise = nn.Conv1d(width, width, 3, dilation=dilation, groups=width)
        self.pointwise = nn.Linear(width, width)

    def forward(self, x):
        past = F.pad(x.transpose(1, 2), (2 * self.depthwise.dilation[0], 0))
        update = self.depthwise(past).transpose(1, 2)
        return x + 0.5 * self.pointwise(F.silu(update))


class _DeltaMemory(nn.Module):
    block = 32

    def __init__(self, cfg: Config):
        super().__init__()
        self.d = cfg.state_dim
        self.mix = nn.Linear(2 * self.d, self.d, bias=False)

    def init_state(self, batch_size, device, dtype):
        return {name: torch.zeros(batch_size, self.d, self.d, device=device, dtype=dtype)
                for name in ("memory.fast", "memory.slow")}

    @staticmethod
    def rates(gate):
        return torch.stack((0.8 * gate[..., 0], 0.15 * gate[..., -1]), -1)

    def update(self, state, event_k, event_v, event_ctx, gate):
        k = F.normalize(event_k, dim=-1, eps=1e-6)
        out = {}
        for name, rate in zip(("memory.fast", "memory.slow"), self.rates(gate).unbind(-1)):
            m = state[name]
            error = (event_v - _mv(m, k)) * rate[:, None]
            out[name] = m + error.unsqueeze(-1) * k.unsqueeze(-2)
        return out, k.new_zeros(()), {}

    def scan(self, k, v, gate, counts):
        """Fixed-gate WY solve in blocks. Read only the requested prefixes.

        E[t] = rate[t] * (v[t] - M0 k[t] - sum_{s<t} E[s] <k[s],k[t]>).
        The two shells share the Gram matrix but have different triangular factors.
        """
        n, length, d = k.shape
        if length == 0:
            return self.init_state(counts.numel(), k.device, k.dtype)
        with torch.autocast(device_type=k.device.type, enabled=False):
            dtype = torch.float64 if k.dtype == torch.float64 else torch.float32
            k = F.normalize(k.to(dtype), dim=-1, eps=1e-6)
            rates = self.rates(gate.to(dtype)).transpose(1, 2)
            m = k.new_zeros(n, 2, d, d)
            starts, errors = [], []
            block = self.block
            for start in range(0, length, block):
                x = k[:, None, start:start + block]
                alpha = rates[:, :, start:start + block, None]
                lower = (x @ x.mT).tril(-1) * alpha
                rhs = (v[:, None, start:start + block].to(dtype) - x @ m.mT) * alpha
                err = torch.linalg.solve_triangular(lower, rhs, upper=False, unitriangular=True)
                starts.append(m)
                errors.append(err)
                m = m + err.mT @ x
            # One gather across all cuts, avoiding a device sync per block.
            b = (counts - 1).clamp_min(0) // block
            rows = torch.arange(n, device=k.device)[:, None]
            pos = b[..., None] * block + torch.arange(min(block, length), device=k.device)
            ix = (rows[..., None], pos.clamp_max(length - 1))
            keys = k[ix].masked_fill((pos >= counts[..., None])[..., None], 0)
            errors = torch.cat(errors, 2).transpose(1, 2)[ix].transpose(2, 3)
            result = torch.stack(starts, 1)[rows, b] + errors.mT @ keys[:, :, None]
        fast, slow = result.to(v.dtype).flatten(0, 1).unbind(1)
        return {"memory.fast": fast, "memory.slow": slow}

    def remap(self, state, q, scope_ctx=None):
        key = F.normalize(q, dim=-1, eps=1e-6)
        reads = [_mv(state[name], key) for name in ("memory.fast", "memory.slow")]
        return q + self.mix(torch.cat(reads, -1)).tanh(), {}


class _Trigger(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.project = nn.Linear(3 * cfg.state_dim, cfg.shells + 1)

    def init_state(self, batch_size, device, dtype):
        return {}

    def trigger(self, event_k, event_v, event_ctx, state, probes):
        values = self.project(torch.cat((event_k, event_v, event_ctx), -1))
        raw = values[..., 0]
        gate = raw.sigmoid()[..., None] * values[..., 1:].sigmoid()
        return gate, raw, {}, raw.new_zeros(())


class _Directory(nn.Module):
    """Leaves first, followed by contiguous levels of pooled, visible children."""

    def __init__(self, cfg, flat, stops, lateral=False):
        super().__init__()
        self.cfg, self.flat = cfg, flat
        self.lateral = lateral and not flat and cfg.degree > 0
        self.key = nn.Linear(cfg.state_dim, cfg.state_dim, bias=False)
        self.stop = nn.Linear(cfg.state_dim, 1) if stops and not flat else None
        if self.stop is not None:
            nn.init.constant_(self.stop.bias, -1.0)

    def index(self, redacted_pages, complete):
        cfg = self.cfg
        n, p, d = redacted_pages.shape
        f = cfg.fanout
        start = torch.arange(p, device=complete.device).expand(n, -1) * cfg.page
        end = (start + cfg.page).masked_fill(~complete, 0)
        child = start.new_full((n, p, f), -1)
        summary = redacted_pages.masked_fill(~complete[..., None], 0)
        key = self.key(summary)
        radius = key.new_zeros(n, p, 2)
        levels = []
        offset = 0
        while True:
            ids = (torch.arange(p, device=start.device) + offset).expand(n, -1)
            ids = ids.masked_fill(end == 0, -1)
            span = torch.stack((start.masked_fill(end == 0, 0), end), -1)
            levels.append((ids, span, child, key, summary, radius))
            if self.flat or p <= 1:
                break
            pad = -p % f
            child = F.pad(ids, (0, pad), value=-1).view(n, -1, f)
            live = child >= 0
            starts = F.pad(start, (0, pad)).view(n, -1, f)
            start = starts.masked_fill(~live, torch.iinfo(start.dtype).max).amin(-1)
            end = F.pad(end, (0, pad)).view(n, -1, f).amax(-1)
            vectors = F.pad(torch.stack((key, summary), 2), (0, 0, 0, 0, 0, pad))
            vectors = vectors.view(n, -1, f, 2, d)
            mean = vectors.sum(2) / live.sum(2).clamp_min(1)[..., None, None]
            key, summary = mean.unbind(2)
            distances = (vectors - mean.unsqueeze(2)).norm(dim=-1)
            radius = (distances + F.pad(radius, (0, 0, 0, pad)).view(n, -1, f, 2))
            radius = radius.masked_fill(~live[..., None], 0).amax(2)
            offset, p = offset + p, child.size(1)
        ids, span, children, key, summary, radius = (torch.cat(x, 1) for x in zip(*levels))
        roles = F.pad(summary, (0, -d % cfg.roles)).unflatten(-1, (cfg.roles, -1))
        return NodeBank(ids, span, children, key, summary, roles, radius), None, key.new_zeros(())

    def revise(self, bank, edges, event_k, event_v, event_ctx, state):
        return edges, bank.ids.new_full((len(event_k), 1), -1), {}

    def propose(self, bank, edges, frontier, q):
        row, node = frontier.unbind(-1)
        if self.flat:
            ids = bank.ids[row]
        else:
            ids = bank.children[row, node]
            # A one-page directory is already at its leaf.
            first = torch.where((ids < 0).all(-1), bank.ids[row, node], ids[:, 0])
            ids = torch.cat((first[:, None], ids[:, 1:]), 1)
        valid = ids >= 0
        idx = ids.clamp_min(0)
        feat = bank.key[row[:, None], idx]
        leaf = (bank.children[row[:, None], idx] < 0).all(-1)
        kinds = torch.where(leaf, int(Kind.LEAF), int(Kind.CHILD))
        bias = feat.new_zeros(ids.shape)
        if self.stop is not None:
            parent = bank.summary[row, node]
            ids = torch.cat((ids, bank.ids[row, node, None]), 1)
            valid = torch.cat((valid, (bank.children[row, node] >= 0).any(-1, keepdim=True)), 1)
            kinds = F.pad(kinds, (0, 1), value=int(Kind.STOP))
            feat = torch.cat((feat, parent[:, None]), 1)
            bias = torch.cat((bias, self.stop(parent)), 1)
        params = {}
        if self.lateral:
            # Levels are contiguous. Look back at most D peers, matching the
            # span and branching pattern without constructing a U x U graph.
            degree = self.cfg.degree
            donor = node[:, None] - torch.arange(1, degree + 1, device=node.device)
            peer = (row[:, None], donor.clamp_min(0))
            start, end = bank.span[row, node].unbind(-1)
            lo, hi = bank.span[peer].unbind(-1)
            live = (donor >= 0) & (bank.ids[peer] >= 0) & (hi <= start[:, None])
            live &= (hi - lo == (end - start)[:, None])
            live &= ((bank.children[peer] >= 0) == (bank.children[row, node, None] >= 0)).all(-1)
            source = bank.key[peer].masked_fill(~live[..., None], 0)
            ids = torch.cat((ids, donor.masked_fill(~live, -1)), 1)
            valid = torch.cat((valid, live), 1)
            kinds = F.pad(kinds, (0, degree), value=int(Kind.EDGE))
            feat = torch.cat((feat, source), 1)
            bias = F.pad(bias, (0, degree))
            # Query pullback runs from the current recipient to its donor.
            edge = (kinds == Kind.EDGE) & valid
            a = bank.key[row, node, None] * edge[..., None]
            b = feat * edge[..., None]
            err = (a - b).norm(dim=-1) / math.sqrt(feat.size(-1))
            params = dict(anchor_a=a, anchor_b=b, err=err, err_eps=err,
                          lip_L=torch.ones_like(err), scale=torch.ones_like(feat),
                          shift=torch.zeros_like(feat), is_edge=edge)
        deps = DependencyStamp(ids[..., None], torch.zeros_like(ids[..., None]),
                               valid[..., None], torch.zeros_like(valid))
        purchase = ((kinds == Kind.LEAF) | (kinds == Kind.STOP)).to(feat.dtype)
        cost = torch.stack((purchase, purchase * self.cfg.page), -1)
        return Slate(ids, kinds, valid, feat, cost, params, deps, bias)


class _Geometry(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.q_proj = nn.Linear(cfg.state_dim, cfg.state_dim, bias=False)

    def score(self, q, slate):
        projected = self.q_proj(q)
        scores = (projected[:, None] * slate.features).sum(-1) / math.sqrt(q.size(-1))
        tq = q[:, None].expand_as(slate.features)
        params = slate.edge_params
        if "scale" in params and "shift" in params:
            pulled = tq
            if "perm" in params:
                roles = params["perm"].size(-1)
                slots = F.pad(tq, (0, -q.size(-1) % roles)).unflatten(-1, (roles, -1))
                pulled = (params["perm"] @ slots).flatten(-2)[..., :q.size(-1)]
            pulled = pulled * params["scale"] + params["shift"]
            tq = torch.where((slate.kinds == Kind.EDGE)[..., None], pulled, tq)
        return scores, tq, torch.zeros_like(scores), q.new_zeros(())


class _Views(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.state_dim
        self.goals = nn.Embedding(cfg.n_goals, d)
        self.conditioner = nn.Linear(d + 3, d)
        self.adapter = nn.Linear(d, d)
        self.k = max(cfg.beam, cfg.top_pages)

    def condition(self, q, goals, preferences):
        return self.conditioner(torch.cat((q, preferences), -1)) + self.goals(goals)

    def allocate(self, slate, scores, goals, preferences, groups, remaining):
        k = min(self.k, scores.size(1))
        fits = (slate.resource_cost <= remaining[:, None]).all(-1) & slate.valid
        ranked = scores.masked_fill(~fits, -torch.inf)
        idx = torch.argsort(ranked, descending=True, stable=True)[:, :k]
        rank = ranked.gather(1, idx)
        mask = fits.gather(1, idx)
        row = torch.arange(len(idx), device=idx.device)[:, None]
        cost = slate.resource_cost[row, idx] * mask[..., None]
        # Offer one choice per request before second choices. Within a round
        # the best score has priority. Only goals at the same cut compete.
        order = rank.mT.argsort(dim=1, descending=True, stable=True)
        group = groups[order]
        cost = cost[order, torch.arange(k, device=idx.device)[:, None]].flatten(0, 1)
        # Segmented cumulative costs in priority order, linear space in A*K.
        labels, perm = group.flatten().sort(stable=True)
        prefix = F.pad(cost[perm].double().cumsum(0), (0, 0, 1, 0))
        starts = torch.searchsorted(labels, labels)
        spent = torch.empty_like(prefix[1:])
        spent[perm] = prefix[1:] - prefix[starts]
        accepted = (spent <= remaining[order.flatten()]).all(-1).view_as(order)
        mask = mask & torch.zeros_like(mask.T).scatter(1, order, accepted).T
        dep = slate.provenance
        first = idx[:, 0]
        stamps = DependencyStamp(*(x[row[:, 0], first] for x in
                                  (dep.ids, dep.versions, dep.valid, dep.overflow)))
        return idx, mask, stamps, scores.new_zeros(())

    def adapt(self, features, goals, preferences):
        return self.adapter(features)


@dataclass
class _Archive:
    bank: NodeBank
    complete: Tensor
    payload: Tensor
    redacted: Tensor
    tokens: Tensor | None
    visible: Tensor
    leaf: Tensor
    page: Tensor


@dataclass
class _Prefill:
    archive: _Archive
    query: Tensor
    prompt: Tensor | None
    state: Snapshot
    event_logits: Tensor
    event_pos: Tensor
    changed_ids: Tensor
    aux: Tensor
    telemetry: Telemetry


def _nbytes(*tensors):
    return sum(x.numel() * x.element_size() for x in tensors)


def _duplicate_purchases(items):
    """Mask all but the first attachment of each physical item."""
    keys, order = items.sort(stable=True)
    duplicate = torch.zeros_like(keys, dtype=torch.bool)
    duplicate[order[1:]] = keys[1:] == keys[:-1]
    return duplicate


def _push(value, params):
    """Apply one donor-to-recipient map in the public latent space."""
    if "out_low_rank_u" in params and "out_low_rank_v" in params:
        u, v = params["out_low_rank_u"], params["out_low_rank_v"]
        value = value + _mv(u, _mv(v.mT, value))
    return value + params.get("out_bias", 0) + params.get("delta_shift", 0)


def _snapshot(state: Snapshot) -> Snapshot:
    def clone(x):
        return x.detach().clone()

    edges = state.edges
    if edges is not None:
        edges = EdgeBank(clone(edges.endpoints), clone(edges.live), clone(edges.version),
                         {k: clone(v) for k, v in edges.params.items()})
    return Snapshot(state.layout, clone(state.cut), clone(state.stable_ids),
                    {k: clone(v) for k, v in state.memory.items()}, edges, clone(state.versions))


def _check_alignment(host: Snapshot, source: Snapshot):
    if (host.layout != source.layout or not torch.equal(host.cut, source.cut)
            or not torch.equal(host.stable_ids, source.stable_ids)
            or host.memory.keys() != source.memory.keys()
            or any(v.shape != source.memory[k].shape for k, v in host.memory.items())
            or (host.edges is None) != (source.edges is None)):
        raise ValueError("unalignable snapshot layout, stable IDs or exclusive cuts")


def _align_interchange(target: Snapshot, source: Snapshot) -> Snapshot:
    """Reindex the donor ledger on shared stable spans of an adaptive tree."""
    if not torch.equal(target.stable_ids, source.stable_ids):
        edges = source.edges
        if edges is not None:
            def locate(bank, ids):
                ordered, positions = bank.sort(dim=1, stable=True)
                at = torch.searchsorted(ordered, ids.contiguous()).clamp_max(bank.size(1) - 1)
                found = (ids >= 0) & (ordered.gather(1, at) == ids)
                return positions.gather(1, at).masked_fill(~found, -1)

            # M2 stores local pointers in the ledger. Only links for which
            # both endpoints have an exact counterpart can be executed.
            slot = locate(source.stable_ids, target.stable_ids)
            to_target = locate(target.stable_ids, source.stable_ids)
            row = torch.arange(len(slot), device=slot.device)[:, None]
            select = (row, slot.clamp_min(0))
            old = edges.endpoints[select]
            if (old >= to_target.size(1)).any():
                raise ValueError("unalignable edge pointers")
            endpoints = to_target[row[:, :, None, None], old.clamp_min(0)]
            matched = (slot >= 0)[..., None] & ((old >= 0) & (endpoints >= 0)).all(-1)
            edges = EdgeBank(endpoints.masked_fill(~matched[..., None], -1),
                             edges.live[select] & matched, edges.version[select].masked_fill(~matched, 0),
                             {k: v[select] for k, v in edges.params.items()})
        # Memory is a pre-routing variable independent of packed node order.
        source = replace(source, stable_ids=target.stable_ids, edges=edges)
    _check_alignment(target, source)
    return source


class HegelKVExecutor(nn.Module):
    def __init__(
        self,
        cfg: Config,
        *,
        memory: nn.Module | None = None,
        topology: nn.Module | None = None,
        trigger: nn.Module | None = None,
        geometry: nn.Module | None = None,
        views: nn.Module | None = None,
        flat_mode: bool = False,
        use_reopen: bool = False,
        allow_early_stop: bool = True,
        enable_lateral_scaffold: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.flat_mode = flat_mode
        self.use_reopen = use_reopen
        self.allow_early_stop = allow_early_stop
        d, w = cfg.state_dim, cfg.width
        self.embedding = nn.Embedding(cfg.vocab_size, w)
        self.conv = nn.Sequential(*(_CausalBlock(w, rate) for rate in (1, 2, 4)), nn.LayerNorm(w))
        self.context = nn.Linear(w, d, bias=False)
        self.events = nn.Linear(w, 3 * d)
        self.local_q = nn.Linear(d, 2 * d)
        self.local_k = nn.Linear(d, 2 * d, bias=False)
        self.local_out = nn.Linear(2 * d, d, bias=False)
        # Start with a narrow and a broader recency head. The last column
        # always corresponds to the token just before the exclusive cut.
        lag = torch.arange(cfg.local_window, 0, -1, dtype=torch.float)
        self.local_bias = nn.Parameter(-torch.stack(((lag - 2.5).square(),
                                                    ((lag - 4) / 2).square())).log1p())
        self.query_norm = nn.LayerNorm(d)
        self.page_pool = nn.Parameter(-(torch.arange(cfg.page, dtype=torch.float) - 2).square().log1p())
        self.page_gate = nn.Linear(w, 1, bias=False)
        self.address = nn.Linear(w, d, bias=False)
        self.page_norm = nn.LayerNorm(d)
        self.public = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, cfg.n_classes))
        self.public_q = nn.Linear(d, d)
        self.public_value = nn.Linear(w, d, bias=False)
        self.mode_gate = nn.Linear(d, 1)
        self.match_bias = nn.Parameter(torch.zeros(d))
        self.reader = nn.Linear(w, d, bias=False)
        self.position = nn.Parameter(torch.randn(cfg.page, d) * 0.25)
        self.slot = nn.Parameter(torch.randn(cfg.n_slots, d))
        self.slot_bias = nn.Linear(d, d, bias=False)
        self.copy = nn.Sequential(nn.Linear(w, w, bias=False), nn.GELU())
        self.copy_proj = nn.Linear(w, cfg.n_classes, bias=False)
        self.memory = memory if memory is not None else _DeltaMemory(cfg)
        self.trigger = trigger if trigger is not None else _Trigger(cfg)
        self.geometry = geometry if geometry is not None else _Geometry(cfg)
        self.views = views if views is not None else _Views(cfg)
        self.topology = topology if topology is not None else _Directory(
            cfg, flat_mode, allow_early_stop, enable_lateral_scaffold)
        # Start with residual paths for both heads and the default view.
        # The default dot-product projections start in the same basis.
        with torch.no_grad():
            eye = torch.eye(d)
            self.local_out.weight.add_(torch.cat((eye, eye), 1))
            if topology is None and geometry is None:
                self.topology.key.weight.copy_(self.geometry.q_proj.weight)
            if views is None:
                self.views.conditioner.weight[:, :d].add_(eye)

    def _frozen_features(self, x):
        # Frozen backbone width is independent of the trainable control width.
        x = x.to(self.context.weight.dtype)
        if x.size(-1) == self.cfg.width:
            return x
        return F.adaptive_avg_pool1d(x.reshape(-1, 1, x.size(-1)), self.cfg.width).view(
            *x.shape[:-1], self.cfg.width)

    def _frontend(self, batch):
        if batch.frozen is not None:
            f = batch.frozen
            writer = self._frozen_features(f.writer)
            neutral = self._frozen_features(f.neutral_address)
            questions = self._frozen_features(f.questions)
            questions = questions.masked_fill(~f.question_valid[..., None], 0).sum(2)
            questions = questions / f.question_valid.sum(2, keepdim=True).clamp_min(1)
            return writer, neutral, neutral, self.context(questions)

        tokens = batch.tokens
        # The native public vocabulary ends at 191. Higher IDs encode private
        # nibbles or bytes, including the v2 byte band starting at 256.
        private = tokens >= 192
        raw = self.embedding(tokens)
        safe = raw.masked_fill(private[..., None], 0)
        return safe, safe, raw, None

    def _event_stream(self, batch, h_ctrl, cut):
        """One sample per page plus public post-archive record completions.

        The latter retain short A -> B -> A sequences inside a page. Sampling
        also includes quoted, rejected and observational records. Only the
        trigger decides how much to write.
        """
        n = len(h_ctrl)
        t = batch.tokens.size(1) if batch.tokens is not None else batch.frozen.writer.size(1)
        page = self.cfg.page
        pos = torch.arange(t, device=cut.device)
        boundary = ((pos + 1) % page == 0).expand(n, -1)
        reinstate = None
        if batch.tokens is not None and t:
            tokens = batch.tokens
            # Public v3 BIND_CLOSE, EXCEP_CLOSE, VALUE and REVOKED records.
            record = ((tokens == 5) | (tokens == 18) | ((tokens >= 128) & (tokens < 192))
                      | F.pad(tokens[:, :-1] == 12, (1, 0)))
            boundary = boundary | (record & (pos >= batch.archive_end[:, None]))
            if callable(getattr(self.memory, "reinstate_scope", None)):
                from . import bench_suite

                marker = getattr(bench_suite, "REINSTATE", None)
                if marker is not None:
                    reinstate = tokens == marker
                    boundary = boundary | reinstate
        eligible = boundary & (pos < cut.amax(1, keepdim=True))
        prefix = F.pad(eligible.long().cumsum(1), (1, 0))
        counts = prefix.gather(1, cut)
        rows, times = eligible.nonzero(as_tuple=True)
        event_pos = cut.new_full((n, int(counts.max())), -1)
        event_pos[rows, prefix[rows, times]] = times
        resets = {}
        if reinstate is not None:
            # Materialize just the sparse event schedule once, avoiding a
            # host sync at every step of the chronological recurrence.
            r, p = (eligible & reinstate).nonzero(as_tuple=True)
            for row, step in torch.stack((r, prefix[r, p]), 1).tolist():
                resets.setdefault(step, []).append(row)
        # Gather a causal endpoint feature for each event and add the pooled
        # context of a full page only when the endpoint completes that page.
        features = h_ctrl[torch.arange(n, device=cut.device)[:, None], event_pos.clamp_min(0)]
        full = t // page
        if full:
            pooled = h_ctrl[:, :full * page].unflatten(1, (full, page)).mean(2)
            r, p = eligible[:, page - 1::page].nonzero(as_tuple=True)
            col = prefix[r, (p + 1) * page] - 1
            features[r, col] += pooled[r, p]
        features = features.masked_fill((event_pos < 0)[..., None], 0)
        # A suffix can change the number of events. Even before the WY solve,
        # a different GEMM shape can change CUDA rounding on earlier events.
        # Project full blocks and discard padding before any stateful hook.
        block = _DeltaMemory.block
        features = F.pad(features, (0, 0, 0, -features.size(1) % block))
        if features.size(1) > block:
            projected = torch.cat([self.events(x.contiguous()) for x in features.split(block, 1)], 1)
        else:
            projected = self.events(features)
        if type(self.memory) is not _DeltaMemory or type(self.trigger) is not _Trigger:
            projected = projected[:, :event_pos.size(1)]
        return projected.chunk(3, -1), event_pos, counts, resets

    def _write(self, events, counts, resets):
        """Chronological recurrence for stateful hooks, WY for fixed default gates."""
        k, v, ctx = events
        n, length, d = k.shape
        aux = k.new_zeros(())
        if type(self.memory) is _DeltaMemory and type(self.trigger) is _Trigger:
            def project(chunk):
                gate, logit, _, _ = self.trigger.trigger(
                    *(x.flatten(0, 1) for x in chunk), {}, None)
                return gate.view(n, -1, self.cfg.shells), logit.view(n, -1)

            block = self.memory.block
            if length > block:
                chunks = zip(*(x.split(block, 1) for x in events))
                gates, raw = zip(*map(project, chunks))
                gate, logits = torch.cat(gates, 1), torch.cat(raw, 1)
            else:
                gate, logits = project(events)
            memory = self.memory.scan(k, v, gate, counts)
        else:
            memory = self.memory.init_state(n, k.device, k.dtype)
            trigger = self.trigger.init_state(n, k.device, k.dtype)
            # Only cuts need stored states. In particular avoid materializing
            # [N, E, d, d] histories for every plugin tensor at long lengths.
            checkpoints, lookup = torch.unique(counts, sorted=True, return_inverse=True)
            wanted = set(checkpoints.tolist())
            history = []
            gates, raw = [], []
            schedule = {step: torch.as_tensor(rows, device=k.device, dtype=torch.long)
                        for step, rows in resets.items()}
            # An overlapping view of the previous four keys is safe for
            # backward even when a trigger saves its input probes.
            probes = repeat(None)
            if type(self.trigger) is not _Trigger:
                windows = F.pad(k, (0, 0, 4, 0)).unfold(1, 4, 1).transpose(2, 3)
                probes = windows[:, :length].unbind(1)
            steps = zip(k.unbind(1), v.unbind(1), ctx.unbind(1), probes)
            for step, (ek, ev, ec, probe) in enumerate(steps):
                if step in wanted:
                    # Hooks return new state, so a checkpoint can retain this one.
                    history.append(memory)
                affected = schedule.get(step)
                if affected is not None:
                    restored, _ = self.memory.reinstate_scope(
                        {name: value[affected] for name, value in memory.items()}, ec[affected])
                    memory = {name: value.index_copy(0, affected, restored[name])
                              for name, value in memory.items()}
                state = ChainMap(memory, trigger) if trigger else memory
                gate, logit, trigger, loss = self.trigger.trigger(ek, ev, ec, state, probe)
                memory, update_loss, _ = self.memory.update(memory, ek, ev, ec, gate)
                gates.append(gate)
                raw.append(logit)
                aux = aux + loss + update_loss
            rows = torch.arange(n, device=k.device)[:, None]
            history.append(memory)
            memory = {name: torch.stack([m[name] for m in history], 1)[rows, lookup].flatten(0, 1)
                      for name in memory}
            aux = aux / max(length, 1)
            logits = torch.stack(raw, 1) if raw else k.new_empty(n, 0)
            gate = torch.stack(gates, 1) if gates else k.new_empty(n, 0, self.cfg.shells)
        return memory, logits, gate, aux

    def _prefill(self, batch: PublicBatch) -> _Prefill:
        batch.check_shapes()
        n, q = batch.cut.shape
        cfg, page = self.cfg, self.cfg.page
        device = batch.cut.device
        writer, neutral, raw, question = self._frontend(batch)
        t = writer.size(1)
        cut = batch.cut.clamp(0, t).masked_fill(~batch.valid, 0)
        rows = torch.arange(n, device=device)[:, None]
        # A dummy zero key makes even a length-zero stream indexable.
        if t:
            h_ctrl = self.conv(writer)
        else:
            h_ctrl = writer.new_zeros(n, 1, cfg.width)
        local = self.context(h_ctrl)
        if question is None:
            question = local[rows, (cut - 1).clamp_min(0)].masked_fill((cut == 0)[..., None], 0)
        window = min(t, cfg.local_window)
        offset = torch.arange(window, device=device) - window
        pos = cut[..., None] + offset
        tail = local[rows[:, :, None], pos.clamp_min(0)]
        heads = self.local_q(question).unflatten(-1, (2, cfg.state_dim))
        keys = self.local_k(tail).unflatten(-1, (2, cfg.state_dim))
        scores = (heads.unsqueeze(2) * keys).sum(-1).transpose(-1, -2) / math.sqrt(cfg.state_dim)
        weights = _masked_softmax(scores + self.local_bias[:, cfg.local_window - window:].to(scores.dtype),
                                  (pos >= 0).unsqueeze(2))
        query = self.query_norm(question + self.local_out((weights @ tail).flatten(2))).flatten(0, 1)
        # Carry a short public suffix of this same window for matching
        # literal phrases on purchased pages. It stays with the host on KV swaps.
        prompt = None
        if batch.tokens is not None:
            recent = pos[..., -4:]
            ids = batch.tokens[rows[:, :, None], recent.clamp_min(0)]
            prompt = ids.masked_fill((recent < 0) | (ids >= 192), -1).flatten(0, 1)

        events, event_pos, count, resets = self._event_stream(batch, h_ctrl, cut)
        memory, logits, gates, aux = self._write(events, count, resets)
        length = event_pos.size(1)
        logits, gates = logits[:, :length], gates[:, :length]
        events = tuple(x[:, :length] for x in events)
        eligible = event_pos >= 0
        writes = (gates != 0).any(-1) & eligible
        epochs = F.pad(writes.long().cumsum(1), (1, 0)).gather(1, count)

        # Build independently masked public banks, never pool a future sibling
        # into a visible ancestor. The private tensor is not replicated per cut.
        capacity = max(0, min(neutral.size(1), int(batch.archive_end.max()), t) // page)
        p = max(1, capacity)
        valid_end = torch.minimum(cut, batch.archive_end[:, None])
        complete = (torch.arange(p, device=device) + 1) * page <= valid_end[..., None]
        if batch.frozen is not None:
            barred = batch.frozen.excluded[:, :p]
            complete = complete & ~F.pad(barred, (0, p - barred.size(1)), value=True)[:, None]
        complete = complete.flatten(0, 1)
        # Reset the causal stack at each archive boundary so excluded pages
        # cannot affect the next address. Frozen streams use the independent
        # directive-neutral prefix. The writer and local context stay continuous.
        if capacity > 0:
            records = self.conv(neutral[:, :p * page].reshape(n * p, page, cfg.width))
            records = records.view(n, p, page, cfg.width)
            redacted = records.flatten(1, 2)
            pool = (self.page_gate(records).squeeze(-1) + self.page_pool).softmax(-1)
            pages = self.page_norm(self.address((pool[..., None] * records).sum(2)))
        else:
            redacted = h_ctrl[:, :0]
            pages = local.new_zeros(n, 1, cfg.state_dim)
            complete = torch.zeros_like(complete)
        pages = pages[:, None].expand(-1, q, -1, -1).flatten(0, 1)
        bank, edges, loss = self.topology.index(pages.masked_fill(~complete[..., None], 0), complete)
        # Check physical visibility independently of the proposer. Some
        # topologies use page spans, others absolute token extents.
        start, end = bank.span.unbind(-1)
        leaf = (bank.children < 0).all(-1)
        unit_pages = (leaf & (bank.ids >= 0) & (end - start == 1)).any(1, keepdim=True)
        ordinal = torch.where(unit_pages, start, start // page)
        visible = (bank.ids >= 0) & (start >= 0) & (end > start)
        visible &= torch.where(unit_pages, end * page, end) <= valid_end.reshape(-1, 1)
        visible &= complete.any(-1, keepdim=True)
        visible &= ~leaf | ((ordinal < p) & complete.gather(1, ordinal.clamp(0, p - 1)))
        tokens = None if batch.tokens is None else batch.tokens[:, :capacity * page]
        archive = _Archive(bank, complete, raw[:, :capacity * page], redacted, tokens,
                           visible, leaf, ordinal)
        aux = aux + loss

        # The revision hook receives the causal post-archive evidence at this
        # cut, and can only revise its own ledger row.
        edit = ((event_pos[:, None] >= batch.archive_end[:, None, None])
                & (event_pos[:, None] < cut[..., None]))
        weight = edit.to(logits.dtype) / edit.sum(-1, keepdim=True).clamp_min(1)
        revision = [(weight.to(x.dtype) @ x).flatten(0, 1) for x in events]
        edges, changed, diag = self.topology.revise(bank, edges, *revision, memory)
        edited = (changed >= 0).sum(1)
        layout = f"MEIS-v3/{type(self.topology).__name__}/{cfg.page}/{cfg.state_dim}/{self.flat_mode}"
        state = Snapshot(layout, batch.cut, bank.ids, memory, edges, epochs + edited.view(n, q))
        totals = {k: cut.new_zeros(()) for k in REQUIRED_TOTAL_KEYS}
        peaks = {k: cut.new_zeros(()) for k in REQUIRED_PEAK_KEYS}
        extra = {k: value.detach().float().mean() for k, value in diag.items()
                 if isinstance(value, Tensor) and value.numel()}
        extra["gate_mean"] = (gates.detach().float() * eligible[..., None]).sum() / (
            eligible.sum().clamp_min(1) * gates.size(-1))
        inspected = int(diag.get("inspected_nodes", 0))
        per_query_rev_width = min(inspected, cfg.edge_proposals) if inspected > 0 else 0
        peaks["joint_route"] = cut.new_tensor(per_query_rev_width)
        totals.update(queries=batch.valid.sum(), eligible=eligible.sum(), writes=writes.sum(),
                      token_reads=cut.clamp_max(window).sum(), edited=edited.sum(),
                      revision_population=edit.sum(), inspected=edit.sum() + inspected)
        bank_bytes = _nbytes(*vars(bank).values(), archive.payload, redacted, complete, visible, leaf, ordinal)
        if tokens is not None:
            bank_bytes += _nbytes(tokens)
        edge_bytes = 0 if edges is None else _nbytes(edges.endpoints, edges.live, edges.version,
                                                    *edges.params.values())
        state_bytes = _nbytes(*memory.values(), state.versions)
        peaks["persistent_bytes"] = cut.new_tensor(bank_bytes + edge_bytes + state_bytes)
        totals["build_bytes"] = peaks["persistent_bytes"]
        totals["edit_bytes"] = writes.sum() * (_nbytes(*memory.values()) // (n * q))
        if edges is not None:
            totals["edit_bytes"] += edited.sum() * (edge_bytes // max(1, edges.live.numel()))
        totals["read_bytes"] = totals["token_reads"] * (cfg.state_dim * local.element_size())
        if prompt is not None:
            totals["read_bytes"] += cut.clamp_max(prompt.size(1)).sum() * prompt.element_size()
        peaks["joint_local"] = cut.clamp_max(window).amax()
        peaks["executed_tile"] = cut.new_tensor(max(window, page if capacity else 0))
        peaks["scratch_bytes"] = cut.new_tensor(_nbytes(tail, keys, scores, weights, *events))
        return _Prefill(archive, query, prompt, state, logits.masked_fill(~eligible, 0), event_pos, changed, aux,
                        Telemetry(totals, peaks, extra))

    def _candidates(self, archive, state, rows, node, path_q, visited, hops, path_err, price):
        """Score packed paths once, then join sibling frontiers for global beam pruning."""
        bank = archive.bank
        frontier = torch.stack((rows, node), 1)
        slate = self.topology.propose(bank, state.edges, frontier, path_q)
        ids, kinds = slate.ids, slate.kinds
        if ids.size(1) == 0:
            # A hook may represent exhaustion by a zero-capacity slate.
            ids = node.new_full((len(node), 1), -1)
            kinds = torch.zeros_like(ids)
            valid = ids >= 0
            stamp = DependencyStamp(ids[..., None], kinds[..., None], valid[..., None], valid)
            slate = Slate(ids, kinds, valid, torch.zeros_like(path_q[:, None]),
                          path_q.new_zeros(*ids.shape, price.size(1)), {}, stamp, path_q.new_zeros(ids.shape))
        # Some plugins propose stable span IDs, others local child pointers.
        # Resolve stable children against the bounded fanout, not all U nodes.
        target = ids
        # An edge landing directly on a leaf still needs a separate payload
        # purchase. Such a frontier has no vertical children to propose.
        at_leaf = archive.leaf[rows, node] & (hops > 0)
        insert = at_leaf
        if not isinstance(self.topology, _Directory):
            child = bank.children[rows, node]
            stable = bank.ids[rows[:, None], child.clamp_min(0)]
            match = (ids[..., None] == stable[:, None]) & (child[:, None] >= 0)
            local = child.gather(1, match.long().argmax(2))
            direct = (ids[..., None] == child[:, None]).any(2)
            vertical = (kinds == Kind.CHILD) | (kinds == Kind.LEAF)
            # Resolve a whole row in one namespace. A stable ID can happen
            # to equal the local pointer of a different sibling.
            stable_row = (match.any(2) | ~vertical).all(1, keepdim=True)
            target = torch.where(match.any(2) & vertical & (stable_row | ~direct), local, ids)
            # A tree with one visible page has no child pointer to propose.
            # Use its root as the leaf when the topology only emits children.
            root_leaf = (child < 0).all(1) & (bank.ids[rows, node] >= 0)
            insert = insert | (root_leaf & (archive.complete[rows].sum(1) == 1) & ~vertical.any(1))
        first = insert[:, None] & (torch.arange(ids.size(1), device=ids.device) == 0)
        target = torch.where(first | (kinds == Kind.STOP), node[:, None], target)
        kinds = torch.where(first, int(Kind.LEAF), kinds)
        slate = replace(slate, valid=(slate.valid & ~at_leaf[:, None]) | first,
                        features=torch.where(first[..., None], bank.key[rows, node, None], slate.features),
                        score_bias=slate.score_bias.masked_fill(first, 0))
        valid = slate.valid & (target >= 0) & (target < bank.ids.size(1))
        target = target.clamp(0, bank.ids.size(1) - 1)
        index = (rows[:, None], target)
        leaf = archive.leaf[index]
        kinds = torch.where(leaf & (kinds == Kind.CHILD), int(Kind.LEAF), kinds)
        page = archive.page[index]
        valid = valid & archive.visible[index] & (leaf | (kinds != Kind.LEAF))
        if not self.allow_early_stop:
            valid = valid & (kinds != Kind.STOP)
        edge = kinds == Kind.EDGE
        params = slate.edge_params
        eps = params.get("err_eps", params.get("err"))
        lip = params.get("lip_L")
        prev = path_err[:, None]
        if eps is None:
            eps = torch.zeros_like(slate.score_bias)
        if lip is None:
            lip = torch.ones_like(eps)
        next_err = torch.where(edge, eps.reshape_as(ids) + lip.reshape_as(ids).clamp_min(1) * prev, prev)
        over_budget = next_err > getattr(self.topology, "err_budget", 1.5)
        cycle = (target[..., None] == visited[:, None]).any(-1)
        blocked = valid & edge & (cycle | (hops[:, None] >= self.cfg.max_hops) | over_budget)
        truncated = blocked.sum()
        if "lip_truncated" in slate.edge_params:
            truncated = truncated + slate.edge_params["lip_truncated"].sum()
        valid = valid & ~blocked & (kinds != Kind.PAD)
        terminal = (kinds == Kind.LEAF) | (kinds == Kind.STOP)
        cost = terminal[..., None] * price[rows, None]
        # Geometry prices the work of a lateral hop against a local descent.
        # Only terminal purchases enter the allocator and the budget ledger.
        work = cost.clone()
        work[..., 0] += edge
        slate = replace(slate, valid=valid, kinds=kinds, resource_cost=work)
        geo, tq, guard, aux = self.geometry.score(path_q, slate)
        scores = geo + slate.score_bias
        scores = torch.where(edge, scores + F.logsigmoid(guard.clamp(-12., 12.)), scores)
        scores = scores.masked_fill(~valid, 0)
        # Keep leaf IDs as physical page ordinals in the route trace.
        stable = torch.where(leaf, page, bank.ids[index])
        active, inverse, sizes = torch.unique_consecutive(rows, return_inverse=True, return_counts=True)
        width = int(sizes.max())
        path = torch.arange(len(rows), device=rows.device)
        slot = path - (sizes.cumsum(0) - sizes)[inverse]
        slots = inverse * width + slot

        def pack(t, fill=0):
            if width == 1:
                return t
            padded = t.new_full((len(active) * width, *t.shape[1:]), fill)
            return padded.index_copy(0, slots, t).view(len(active), width * t.size(1), *t.shape[2:])

        dep = slate.provenance
        stamp = DependencyStamp(pack(dep.ids, -1), pack(dep.versions), pack(dep.valid), pack(dep.overflow))
        joined = Slate(pack(stable, -1), pack(kinds), pack(valid), pack(slate.features), pack(cost),
                       {k: pack(v) for k, v in slate.edge_params.items()}, stamp, pack(slate.score_bias))
        parent = pack(path[:, None].expand_as(ids))
        return (active, joined, pack(scores), pack(tq), parent, pack(target), pack(next_err),
                aux, truncated, ids.numel())

    def _pricing(self, batch):
        # Group labels are local to both the sequence and the exclusive cut.
        n, nq = batch.cut.shape
        sequence = torch.arange(n, device=batch.cut.device).repeat_interleave(nq)
        group = batch.group_id.flatten().masked_fill(~batch.valid.flatten(), 0)
        namespace = torch.stack((sequence, batch.cut.flatten(), group), 1)
        _, groups = torch.unique(namespace, dim=0, return_inverse=True)
        budget = batch.budget[sequence, group]
        # Native ceilings are (purchases, tokens). Replicated unit ceilings
        # in generic ABI batches count purchases in each resource dimension.
        price = torch.ones_like(budget)
        if budget.size(1) == 2:
            price[:, 1] = torch.where(budget[:, 0] == budget[:, 1], 1, self.cfg.page)
        return sequence, groups, budget, price

    def _route(self, batch, archive, state, requests, q, prompt, telemetry, rounds, corrections, history, pricing):
        cfg = self.cfg
        bank = archive.bank
        totals, peaks = telemetry.totals, telemetry.peaks
        size = batch.cut.numel()
        goals = batch.goal_id.flatten().masked_fill(~batch.valid.flatten(), 0)
        pref = batch.preference.flatten(0, 1).to(q.dtype)
        conditioned = self.views.condition(q[requests], goals[requests], pref[requests])
        memory = state.memory if len(requests) == size else {k: v[requests] for k, v in state.memory.items()}
        remapped, _ = self.memory.remap(memory, conditioned, q[requests])
        aux = q.new_zeros(())
        sequence, groups, budget, price = pricing
        spent = torch.zeros_like(budget)
        paid = groups.new_empty(0)
        rows = requests
        span = bank.span[rows, :, 1] - bank.span[rows, :, 0]
        node = span.masked_fill(~archive.visible[rows], -1).argmax(1)
        path_q = remapped
        visited = node[:, None]
        hops = torch.zeros_like(node)
        path_err = q.new_zeros(len(rows), dtype=torch.float32)
        evidence = torch.zeros_like(q)
        pages = rows.new_full((size, cfg.top_pages), -1)
        returns = []
        last_step = rows.new_zeros(size)
        depth = 0
        # Each vertical step must descend the directory, each lateral step
        # consumes a hop. A malformed cyclic plugin cannot loop indefinitely.
        limit = (cfg.max_hops + 1) * (math.ceil(math.log2(max(1, bank.ids.size(1)))) + 2)
        while rows.numel():
            depth += 1
            (active, slate, scores, tq, parent, targets, next_err,
             loss, blocked, physical) = self._candidates(
                archive, state, rows, node, path_q, visited, hops, path_err, price)
            aux = aux + loss
            valid, kinds = slate.valid, slate.kinds
            last_step[active] = depth
            remaining = budget[active] - spent[groups[active]]
            # A shared page or summary may be reached at different depths.
            # Keep physical pages and public stops in disjoint namespaces.
            terminal = (kinds == Kind.LEAF) | (kinds == Kind.STOP)
            page_count = archive.complete.size(1)
            item = torch.where(kinds == Kind.STOP, targets + page_count, slate.ids)
            item = item + groups[active, None] * (page_count + bank.ids.size(1))
            if paid.numel():
                free = terminal & torch.isin(item, paid)
                slate = replace(slate, resource_cost=slate.resource_cost.masked_fill(free[..., None], 0))
            choices, mask, stamps, loss = self.views.allocate(
                slate, scores, goals[active], pref[active], groups[active], remaining)
            if history is not None:
                history.append((active, stamps))
            alloc_cols = int(getattr(self.views, "last_alloc_cols", 0))
            for key in ("joint_route", "executed_tile"):
                peaks[key] = peaks[key].clamp_min(alloc_cols)
            aux = aux + loss
            a, c = scores.shape
            ar = torch.arange(a, device=q.device)[:, None]
            idx = choices.clamp(0, c - 1)
            chosen = mask & (choices >= 0) & valid[ar, idx]
            kind = kinds[ar, idx]
            stop = kind == Kind.STOP
            # A stop competes with the best continuation of the query.
            first = chosen.long().cumsum(1) == 1
            stopping = (chosen & first & stop).any(1, keepdim=True)
            chosen = chosen & torch.where(stopping, first & stop, ~stop)
            is_leaf = kind == Kind.LEAF
            left = (pages[active] < 0).sum(1, keepdim=True)
            rank = (chosen & is_leaf).long().cumsum(1)
            take = chosen & is_leaf & (rank <= left)
            keep = chosen & ~is_leaf & ~stop
            keep = keep & (keep.long().cumsum(1) <= cfg.beam) & (take.sum(1, keepdim=True) < left)
            if depth >= limit:
                totals["truncations"] += keep.sum()
                keep = torch.zeros_like(keep)
            chosen = take | keep | (chosen & stop)
            selected = torch.zeros_like(valid)
            selected[ar.expand_as(idx)[chosen], idx[chosen]] = True
            failed = ~selected.any(1)
            page_row, page_col = take.nonzero(as_tuple=True)
            dest = cfg.top_pages - left[page_row, 0] + rank[page_row, page_col] - 1
            pages[active[page_row], dest] = slate.ids[page_row, idx[page_row, page_col]]
            # Assign the physical charge to the first attachment only. Other
            # views retain their decision and their own attention weights.
            buyers = selected & terminal
            keys = item[buyers]
            if keys.numel():
                duplicate = torch.zeros_like(buyers)
                duplicate[buyers] = _duplicate_purchases(keys)
                slate = replace(slate, resource_cost=slate.resource_cost.masked_fill(duplicate[..., None], 0))
                paid = torch.cat((paid, keys))
            cost = (slate.resource_cost * selected[..., None]).sum(1)
            spent.index_add_(0, groups[active], cost.to(spent.dtype))

            # The forward read is hard. In training an additional soft path
            # carries answer gradients to all feasible preselection scores.
            hard = selected.to(scores.dtype) / selected.sum(1, keepdim=True).clamp_min(1)
            if self.training:
                feasible = valid & (slate.resource_cost <= remaining[:, None]).all(-1)
                soft = _masked_softmax(scores, feasible)
                hard = hard + (soft - soft.detach())
            features = slate.features.masked_fill(~valid[..., None], 0)
            params = {key: slate.edge_params[key] for key in
                      ("out_low_rank_u", "out_low_rank_v", "out_bias", "delta_shift")
                      if key in slate.edge_params}
            if params or returns:
                # Pullbacks were performed by geometry. Push only terminal
                # public features back through the traversed maps, in reverse.
                returned = torch.where((kinds == Kind.EDGE)[..., None],
                                       _push(features, params), features)
                for layer in reversed(returns):
                    returned = _push(returned, {k: v[parent] for k, v in layer.items()})
                features = torch.where(terminal[..., None], returned, features)
            update = (hard[..., None] * features).sum(1)
            evidence = evidence.index_add(0, active, update.to(evidence.dtype))
            stops = (stop & chosen).sum()
            terminals = take.sum() + stops + failed.sum()
            totals["terminal_count"] += terminals
            totals["terminal_depth_sum"] += terminals * depth
            totals["terminal_depth_sq_sum"] += terminals * depth**2
            totals["stops"] += stops
            totals["hops"] += ((kind == Kind.EDGE) & chosen).sum()
            totals["truncations"] += blocked
            totals["edge_scores"] += (valid & (kinds == Kind.EDGE)).sum()
            totals["node_scores"] += (valid & (kinds != Kind.EDGE)).sum() + failed.sum()
            totals["padded_scores"] += physical - valid.sum()
            totals["read_bytes"] += valid.sum() * (cfg.state_dim * slate.features.element_size())
            peaks["joint_route"] = torch.maximum(peaks["joint_route"], (valid.sum(1) + failed).amax())
            peaks["executed_tile"] = peaks["executed_tile"].clamp_min(c)
            peaks["scratch_bytes"] = peaks["scratch_bytes"].clamp_min(_nbytes(scores, tq, slate.features))
            if rounds is not None:
                rounds.append((active, slate, scores, selected, failed, depth - 1))

            next_row, col = keep.nonzero(as_tuple=True)
            pick = (next_row, idx[next_row, col])
            previous = parent[pick]
            if params or returns:
                returns = [{k: v[previous] for k, v in layer.items()} for layer in returns]
                is_edge = kinds[pick] == Kind.EDGE
                returns.append({k: v[pick] * is_edge.view(-1, *([1] * (v.ndim - 2)))
                                for k, v in params.items()})
            rows = active[next_row]
            node = targets[pick]
            path_q = tq[pick]
            visited = torch.cat((visited[previous], node[:, None]), 1)
            hops = hops[previous] + (kinds[pick] == Kind.EDGE).long()
            path_err = next_err[pick]

        peaks["steps"] = peaks["steps"].clamp_min(depth)
        if self.use_reopen:
            old = torch.zeros_like(q).index_copy(0, requests, conditioned)
            new = torch.zeros_like(q).index_copy(0, requests, remapped)
            corrections.extend(self._reopen(archive, pages, old, new, last_step, telemetry, pricing, spent))
        feature = self.views.adapt(remapped + evidence[requests], goals[requests], pref[requests])
        feature, copy, available = self._gather(
            archive, pages[requests], feature, groups[requests], sequence[requests], telemetry,
            None if prompt is None else prompt[requests])
        # Slot zero is shared. Mix distributions so the public vocabulary
        # cannot veto a byte. No payload means a purely public prediction.
        public = self.public(feature)
        mode = self.mode_gate(feature)
        if self.training or archive.tokens is None:
            mixed = torch.logaddexp(F.logsigmoid(-mode) + public.log_softmax(-1),
                                    F.logsigmoid(mode) + copy[:, 0].log_softmax(-1))
            first = torch.where(available, mixed.to(public.dtype), public)
        else:
            # Weight the two actions by their answer lengths, as in the
            # per-slot training loss. A scalar decision has no copy tail.
            use_copy = available & (mode + math.log(cfg.n_slots) >= 0)
            first = torch.where(use_copy, copy[:, 0], public)
        return torch.cat((first[:, None], copy[:, 1:]), 1), aux

    @staticmethod
    def _trace(rounds, batch, corrections, pricing):
        n, q = batch.cut.shape
        width = max((s.ids.size(1) for _, s, *_ in rounds), default=1)
        # Reserve a separate fallback slot only when it is used, preserving
        # every scored candidate in a budget-exhausted trace.
        if rounds and any(bool(f.any()) for *_, f, _ in rounds):
            width += 1
        depth = max((step + 1 for *_, step in rounds), default=0)
        shape = (n * q, depth + int(bool(corrections)), width)
        ids = batch.cut.new_full(shape, -1)
        kind = batch.cut.new_full(shape, int(Kind.PAD))
        valid = batch.valid.new_zeros(shape)
        chosen = torch.zeros_like(valid)
        scores = batch.budget.new_zeros(shape)
        cost = batch.budget.new_zeros(*shape, batch.budget.size(-1))
        for active, slate, raw, selected, failed, step in rounds:
            at = (active, step, slice(0, raw.size(1)))
            ids[at] = slate.ids.masked_fill(~slate.valid, -1)
            kind[at] = slate.kinds.masked_fill(~slate.valid, int(Kind.PAD))
            valid[at] = slate.valid
            chosen[at] = selected
            scores[at] = raw.to(scores.dtype)
            cost[at] = slate.resource_cost.to(cost.dtype).masked_fill(~slate.valid[..., None], 0)
            fallback = (active[failed], step, -1)
            kind[fallback] = int(Kind.FALLBACK)
            valid[fallback] = True
            chosen[fallback] = True
        # A replaced nominee was scored but did not incur a payload read.
        # Transfer its selection and resource charge to the corrected page.
        for row, nominee, winner, value in corrections:
            old = chosen[row] & (ids[row] == nominee) & (kind[row] == Kind.LEAF)
            chosen[row, old] = False
            ids[row, -1, 0] = winner
            kind[row, -1, 0] = int(Kind.LEAF)
            scores[row, -1, 0] = value
            cost[row, old] = 0
            valid[row, -1, 0] = chosen[row, -1, 0] = True
        if corrections:
            # Reopening can split or merge shared purchases, changing which
            # attachment owns the physical cost of a page.
            _, groups, _, price = pricing
            at = (chosen & (kind == Kind.LEAF)).nonzero(as_tuple=True)
            page = ids[at]
            key = groups[at[0]] * (page.max() + 1) + page
            cost[at] = price[at[0]] * ~_duplicate_purchases(key)[:, None]
        return Trace(*(x.unflatten(0, (n, q)) for x in (ids, kind, valid, scores, chosen, cost)))

    @torch.no_grad()
    def _reopen(self, archive, pages, old, new, last_step, telemetry, pricing, spent):
        """Certify the linear page winner only. No decoder result is reused."""
        if isinstance(self.geometry, _Geometry):
            old, new = self.geometry.q_proj(old), self.geometry.q_proj(new)
        totals, peaks, extra = telemetry.totals, telemetry.peaks, telemetry.extra
        for name in ("reopened_count", "exact_fallback", "certified", "bound_count", "queue_count"):
            extra.setdefault(name, pages.new_zeros(()))
        corrections = []
        _, groups, budget, price = pricing
        for row in (pages[:, 0] >= 0).nonzero().flatten().tolist():
            allowed = archive.complete[row].nonzero().flatten()
            # A plug-in directory may store internal nodes before the leaves.
            bank = archive.bank
            leaves = archive.leaf[row] & archive.visible[row]
            spans = bank.span[row, leaves]
            keys = bank.key[row, leaves][spans[:, 0].argsort(stable=True)]
            if keys.size(0) != allowed.numel():
                raise ValueError("reopening needs one fixed address per eligible page")
            group = groups[row]
            bought = pages[groups == group]
            shared = (bought == pages[row, 0]).sum() > 1
            if shared and (spent[group] + price[row] > budget[row]).any():
                # Replacing only this attachment would require a new page.
                feasible = torch.isin(allowed, bought)
                keys, allowed = keys[feasible], allowed[feasible]
            incumbent = (allowed == pages[row, 0]).nonzero().item()
            result = certify_or_reopen(
                keys, keys.new_zeros(len(keys)), old[row].double(), new[row].double() - old[row].double(), incumbent,
                scale=self.cfg.state_dim ** -0.5, fanout=self.cfg.fanout)
            winner = allowed[result["winner_idx"]]
            # Preserve the read budget if a lower-ranked page wins.
            if winner != pages[row, 0]:
                if not (pages[row] == winner).any():
                    corrections.append((row, pages[row, 0].clone(), winner, result["winner_score"]))
                    spent[group] += price[row] * (shared.long() - (bought == winner).any().long())
                pages[row] = torch.where(pages[row] == winner, pages[row, 0], pages[row])
                pages[row, 0] = winner
            for name in ("reopened_count", "exact_fallback", "certified", "bound_count", "queue_count"):
                extra[name] += result[name]
            totals["node_scores"] += result["scored_count"]
            totals["verified"] += result["certified"]
            totals["inspected"] += result["bound_count"]
            totals["read_bytes"] += _nbytes(keys) + result["scored_count"] * _nbytes(keys[0])
            for key in ("joint_route", "executed_tile"):
                peaks[key] = torch.maximum(peaks[key], result["max_width"])
            peaks["scratch_bytes"] = torch.maximum(peaks["scratch_bytes"], result["bound_bytes"])
            steps = last_step[row] + result["reopened_count"] + 1 + result["exact_fallback"]
            peaks["steps"] = torch.maximum(peaks["steps"], steps)
        return corrections

    def _copy_bytes(self, tokens, weights, remote):
        # Decode only after attention. A high/low pair must be adjacent
        # inside the same purchased page, never across two attachments.
        following = F.pad(tokens[..., 1:], (0, 1))
        pair = ((tokens >= 192) & (tokens < 208) & (following >= 208) & (following < 224))
        high = (tokens - 192) * 16 + following - 208
        decoded = torch.where(pair, high, tokens - 256)
        low = F.pad(pair[..., :-1], (1, 0))
        decoded = torch.where(low, F.pad(high[..., :-1], (1, 0)), decoded)
        ids = decoded.flatten(1)[:, None].long()
        valid = (ids >= 0) & (ids < min(256, self.cfg.n_classes))
        probs = weights.new_zeros(*weights.shape[:2], self.cfg.n_classes, dtype=torch.float32)
        probs.scatter_add_(2, ids.masked_fill(~valid, 0).expand_as(weights), (weights * valid).float())
        residual = self.copy_proj(remote)
        # Center the uniform floor at zero, including for public-only reads.
        return torch.log1p(probs * 1e4).to(residual.dtype) + 0.1 * residual

    def _gather(self, archive, pages, feature, groups, sequence, telemetry, prompt):
        cfg = self.cfg
        rows, rank = (pages >= 0).nonzero(as_tuple=True)
        if not rows.numel():
            return (feature, feature.new_zeros(len(pages), cfg.n_slots, cfg.n_classes),
                    pages.new_zeros(len(pages), 1, dtype=torch.bool))
        reads = torch.stack((sequence[rows], groups[rows], pages[rows, rank]), 1)
        unique, attachment = torch.unique(reads, dim=0, return_inverse=True)
        offsets = unique[:, 2, None] * cfg.page + torch.arange(cfg.page, device=pages.device)
        physical = (unique[:, 0, None], offsets)
        raw, redacted = archive.payload[physical], archive.redacted[physical]
        keys = self.reader(redacted)

        # Project each physical purchase once. Every attached view can attend
        # only to the at most top_pages * page positions in its own read.
        def attach(x):
            packed = x.new_zeros(*pages.shape, *x.shape[1:])
            packed[rows, rank] = x[attachment]
            return packed

        k = attach(keys + self.position.to(keys.dtype)).flatten(1, 2)
        mask = (pages >= 0).repeat_interleave(cfg.page, 1)
        tokens = None if archive.tokens is None else attach(archive.tokens[physical])
        private = mask if tokens is None else tokens.flatten(1) >= 192
        public = mask if tokens is None else mask & ~private
        values = attach(raw).flatten(1, 2)
        public_scores = (self.public_q(feature)[:, None] @ k.mT) / math.sqrt(cfg.state_dim)
        public_weights = _masked_softmax(public_scores, public[:, None])
        safe = values.masked_fill(~public[..., None], 0)
        feature = feature + self.public_value((public_weights @ safe).squeeze(1))
        if tokens is not None and prompt is not None and prompt.size(1) >= 2:
            # A shared public bigram is evidence of a matching record.
            # Never match a redacted token, padding, or a pair across pages.
            public_ids = tokens.masked_fill(~public.view_as(tokens), -2)
            same = prompt[:, :, None, None] == public_ids[:, None]
            match = (same[:, 1:, :, 1:] & same[:, :-1, :, :-1]).any((1, 2, 3))
            feature = feature + match[:, None] * self.match_bias.to(feature.dtype)

        slot_q = self.slot + 0.1 * self.slot_bias(feature)[:, None]
        scores = (slot_q.to(k.dtype) @ k.mT) / math.sqrt(cfg.state_dim)
        weights = _masked_softmax(scores, private[:, None])
        remote = weights @ values
        if tokens is None:
            copy = self.copy_proj(self.copy(remote))
        else:
            copy = self._copy_bytes(tokens, weights, remote)
        peaks, totals = telemetry.peaks, telemetry.totals
        peaks["joint_remote"] = torch.maximum(peaks["joint_remote"], mask.sum(1).amax())
        peaks["executed_tile"] = peaks["executed_tile"].clamp_min(scores.size(-1))
        peaks["scratch_bytes"] = peaks["scratch_bytes"].clamp_min(
            _nbytes(k, values, safe, scores, weights, public_scores, public_weights, remote, copy))
        totals["token_reads"] += unique.size(0) * cfg.page
        totals["read_bytes"] += _nbytes(raw, redacted)
        if tokens is not None:
            totals["read_bytes"] += offsets.numel() * tokens.element_size()
        return feature, copy, private.any(1, keepdim=True)

    def _view_plan(self, batch, changed_ids):
        """Match repeated public requests by scene, group and goal, in cut order."""
        cold = batch.valid.flatten().clone()
        chains = []
        if not callable(getattr(self.views, "compute_invalidated_mask", None)):
            return cold, chains
        from . import bench_suite as bench

        # The same goal number is also used by unrelated single-answer
        # prompts. Only a repeated request can reuse its previous decision.
        q = batch.cut.size(1)
        groups = {}
        # Transfer the small schedule together instead of synchronizing the
        # device for every field of every query.
        ready = batch.valid & (batch.cut >= batch.archive_end[:, None])
        schedule = torch.stack((batch.cut, batch.group_id, batch.goal_id), -1)
        for i, (cut, group, goal) in zip(ready.flatten().nonzero().flatten().tolist(),
                                        schedule[ready].tolist()):
            slots = groups.setdefault((i // q, group), {})
            slots.setdefault(cut, []).append((goal, i))
        preferences = batch.preference.flatten(0, 1).tolist()
        changed = (changed_ids >= 0).any(1).tolist()

        for (row, _), slots in groups.items():
            chain = []
            cuts = sorted(slots)
            if len(cuts) < 2:
                continue
            if batch.tokens is not None:
                # The longest native prompt contains three key tokens.
                offset = max(0, cuts[0] - 5)
                tokens = batch.tokens[row, offset:cuts[-1]].clamp_max(bench.NIBBLE).tolist()

                def prompt(cut):
                    tail = tokens[max(0, cut - offset - 5):cut - offset]
                    if tail and tail[-1] == bench.QUERY_CLOSE and bench.QUERY_OPEN in tail:
                        return tail[tail.index(bench.QUERY_OPEN):]
                    return None

            for before, after in zip(cuts, cuts[1:]):
                by_goal = dict(slots[before])
                prior = [by_goal.get(goal) for goal, _ in slots[after]]
                indices = [i for _, i in slots[after]]
                if None in prior or len(set(prior)) != len(indices) or len(by_goal) != len(slots[before]):
                    continue
                if any(preferences[i] != preferences[j] for i, j in zip(prior, indices)):
                    continue
                previous, current = batch.cut.new_tensor(prior), batch.cut.new_tensor(indices)
                bumps = []
                if batch.tokens is not None:
                    if prompt(before) != prompt(after):
                        continue
                    # A quoted or incomplete record cannot change a premise.
                    quoted = (bench.MOD_B, bench.HYPOTHETICAL, bench.REJECTED)
                    pending = None
                    stop = min(after - offset, len(tokens))
                    for i in range(before - offset, stop):
                        token = tokens[i]
                        if token in (bench.EXCEP_OPEN, bench.BIND_OPEN):
                            pending = token
                            if (i and tokens[i - 1] in quoted) or (i + 1 < stop and tokens[i + 1] in quoted):
                                pending = None
                        elif pending == bench.EXCEP_OPEN and token == bench.EXCEP_CLOSE:
                            bumps.append("bump_exception_epoch")
                            pending = None
                        elif pending == bench.BIND_OPEN and token == bench.BIND_CLOSE:
                            bumps.append("bump_base_epoch")
                            pending = None
                else:
                    f = batch.frozen
                    if any(not torch.equal(x.flatten(0, 1)[previous], x.flatten(0, 1)[current])
                           for x in (f.questions, f.question_valid)):
                        continue
                revised = bool(bumps) or any(changed[i] for i in indices)
                if len(current) == 1 and not revised:
                    continue  # An ordinary scalar query may have new local evidence.
                cold[current] = False
                chain.append((previous, current, bumps, changed_ids[current], revised))
            if chain:
                chains.append(chain)
        return cold, chains

    @staticmethod
    def _cached_stamps(history, owners):
        """Retain every allocation on the path, including intermediate links."""
        ids, versions, valid, overflow = [], [], [], []
        for active, stamp in history:
            # Each routing step packs a sorted subset of the original slots.
            at = torch.searchsorted(active, owners).clamp_max(len(active) - 1)
            present = active[at] == owners
            ids.append(stamp.ids[at])
            versions.append(stamp.versions[at])
            valid.append(stamp.valid[at] & present[:, None])
            overflow.append(stamp.overflow[at] & present)
        return DependencyStamp(torch.cat(ids, 1), torch.cat(versions, 1),
                               torch.cat(valid, 1), torch.stack(overflow).any(0))

    def _read(self, batch, host, archive, state, return_trace=False, return_snapshot=False):
        n, q = batch.cut.shape
        tel = host.telemetry
        telemetry = Telemetry({k: v.clone() for k, v in tel.totals.items()},
                              dict(tel.peaks), dict(tel.extra))
        snapshot = _snapshot(state) if return_snapshot else None
        cold, chains = self._view_plan(batch, host.changed_ids)
        rounds, corrections = [] if return_trace else None, []
        history = [] if chains else None
        pricing = self._pricing(batch)
        totals = telemetry.totals
        source = torch.arange(n * q, device=batch.cut.device)

        def evaluate(requests):
            return self._route(batch, archive, state, requests, host.query, host.prompt, telemetry,
                               rounds, corrections, history, pricing)

        requests = cold.nonzero().flatten()
        values, loss = evaluate(requests)
        aux = host.aux + loss
        logits = values.new_zeros(n * q, *values.shape[1:]).index_copy(0, requests, values)
        for chain in chains:
            # Plugin epochs are scalar buffers. Isolate each scene's timeline
            # from other batch rows and from subsequent forward/swap calls.
            epochs = [getattr(self.views, name, None) for name in ("base_epoch", "exception_epoch")]
            saved = [(x, x.clone()) for x in epochs if isinstance(x, Tensor)]
            initial_steps = len(history)
            try:
                for previous, current, bumps, edits, revised in chain:
                    owners = source[previous]
                    invalid = torch.zeros_like(current, dtype=torch.bool)
                    if revised:
                        for name in bumps:
                            bump = getattr(self.views, name, None)
                            if callable(bump):
                                bump()
                        stamps = self._cached_stamps(history, owners)
                        invalid = self.views.compute_invalidated_mask(stamps, edits)
                    totals["revision_population"] += len(current)
                    totals["inspected"] += len(current)
                    totals["verified"] += (~invalid).sum()
                    totals["edited"] += invalid.sum()
                    source[current] = torch.where(invalid, current, owners)
                    fresh = current[invalid]
                    if fresh.numel():
                        values, loss = evaluate(fresh)
                        logits = logits.index_copy(0, fresh, values)
                        aux = aux + loss
            finally:
                del history[initial_steps:]
                for epoch, original in saved:
                    epoch.copy_(original)
        # Indexing the cached tensor keeps all repeated task losses connected
        # to the original computation, including in training.
        logits = logits[source].unflatten(0, (n, q))
        trace = self._trace(rounds, batch, corrections, pricing) if return_trace else None
        return ForwardResult(logits, trace, host.event_logits, host.event_pos, aux, telemetry, snapshot)

    def forward(
        self, batch: PublicBatch, *, state_override: Snapshot | None = None,
        return_snapshot: bool = False, return_trace: bool = False,
    ) -> ForwardResult:
        host = self._prefill(batch)
        state = host.state
        if state_override is not None:
            _check_alignment(state, state_override)
            state = _snapshot(state_override)
        return self._read(batch, host, host.archive, state, return_trace, return_snapshot)

    @torch.no_grad()
    def compute_interchange(
        self, host: PublicBatch, donor: PublicBatch, *, mode: Swap = "state",
    ) -> Mapping[str, Tensor]:
        """Cross immutable archives with detached pre-read states at a fixed host request."""
        if mode not in ("identity", "state", "kv", "state+kv", "edge", "zero", "sham"):
            raise ValueError(f"unknown intervention {mode!r}")
        training = self.training
        try:
            self.eval()
            h, d = self._prefill(host), self._prefill(donor)
            if (not torch.equal(host.cut, donor.cut)
                    or not torch.equal(h.archive.complete, d.archive.complete)):
                raise ValueError("unalignable physical pages or exclusive cuts")
            hs, ds = _snapshot(h.state), _snapshot(d.state)
            donor_on_host = _align_interchange(hs, ds)
            host_on_donor = _align_interchange(ds, hs)

            def read(archive, state):
                return self._read(host, h, archive, _snapshot(state)).logits

            result = {"host": read(h.archive, hs), "state": read(h.archive, donor_on_host),
                      "kv": read(d.archive, host_on_donor), "state+kv": read(d.archive, ds)}
            result["identity"] = result["host"]
            if mode == "edge":
                result[mode] = read(h.archive, replace(hs, edges=donor_on_host.edges))
            elif mode == "zero":
                edges = hs.edges
                if edges is not None:
                    edges = replace(edges, live=torch.zeros_like(edges.live),
                                    version=torch.zeros_like(edges.version),
                                    params={k: torch.zeros_like(v) for k, v in edges.params.items()})
                result[mode] = read(h.archive, replace(
                    hs, memory={k: torch.zeros_like(v) for k, v in hs.memory.items()},
                    edges=edges, versions=torch.zeros_like(hs.versions)))
            elif mode == "sham":
                # Prefer the next pair. A caller may have reordered the four
                # rows so that this rotation exactly reconstructs the host.
                n, q = host.cut.shape
                slots = torch.arange(n * q, device=host.cut.device).view(n, q)
                order = slots.clone()
                aligned = torch.zeros_like(host.valid)
                if host.tokens is not None and donor.tokens is not None:
                    a, b = host.tokens.clamp_max(192), donor.tokens.clamp_max(192)
                elif host.frozen is not None and donor.frozen is not None:
                    a, b = host.frozen.neutral_address, donor.frozen.neutral_address
                else:
                    raise ValueError("unalignable sham frontends")
                length = min(a.size(1), b.size(1))
                shifts = (2, 1, *range(3, n), 0) if n > 2 else (1, 0)
                for shift in shifts:
                    candidate = slots.roll(shift, 0)
                    match = (ds.cut.roll(shift, 0) == hs.cut) & ~aligned
                    end = torch.minimum(host.archive_end, donor.archive_end.roll(shift))
                    prefix = torch.minimum(hs.cut, end[:, None]).clamp(0, length)
                    different = a[:, :length] != b[:, :length].roll(shift, 0)
                    if different.ndim == 3:
                        different = different.any(-1)
                    match &= F.pad(different.long().cumsum(1), (1, 0)).gather(1, prefix) > 0
                    order = torch.where(match, candidate, order)
                    aligned |= match
                    if aligned.all():
                        break
                order, aligned = order.flatten(), aligned.flatten()
                memory = {k: torch.where(aligned.view(-1, *([1] * (v.ndim - 1))),
                                         v[order], hs.memory[k]) for k, v in ds.memory.items()}
                result[mode] = read(h.archive, replace(hs, memory=memory))
            result["logits"] = result[mode]
            return result
        finally:
            self.train(training)
