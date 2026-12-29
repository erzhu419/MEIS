"""Shared causal execution for the MEIS v3 role hooks.

The writer scans sequence rows once. Directory rows, editable read states and
frontiers use flattened (sequence, query) indices. Raw archive embeddings stay
outside both the hook interface and snapshots.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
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

    def __init__(self, cfg, flat, stops):
        super().__init__()
        self.cfg, self.flat = cfg, flat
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
        deps = DependencyStamp(ids[..., None], torch.zeros_like(ids[..., None]),
                               valid[..., None], torch.zeros_like(valid))
        # A unit of the default budget buys a physical payload page. Directory
        # comparisons are metered separately, even when no page is bought.
        cost = (kinds == Kind.LEAF).to(feat.dtype).unsqueeze(-1)
        return Slate(ids, kinds, valid, feat, cost, {}, deps, bias)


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
        rank, idx = scores.masked_fill(~fits, -torch.inf).topk(k)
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
    visible: Tensor
    leaf: Tensor
    page: Tensor


@dataclass
class _Prefill:
    archive: _Archive
    query: Tensor
    state: Snapshot
    event_logits: Tensor
    event_pos: Tensor
    aux: Tensor
    telemetry: Telemetry


def _nbytes(*tensors):
    return sum(x.numel() * x.element_size() for x in tensors)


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
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.flat_mode = flat_mode
        self.use_reopen = use_reopen
        self.allow_early_stop = allow_early_stop
        d, w = cfg.state_dim, cfg.width
        self.embedding = nn.Embedding(cfg.vocab_size, w)
        self.conv = nn.Conv1d(w, w, 3, groups=w)
        self.control = nn.Linear(w, w)
        self.context = nn.Linear(w, d)
        self.events = nn.Linear(w, 3 * d)
        self.page_pool = nn.Parameter(torch.randn(cfg.page, w) / math.sqrt(cfg.page))
        self.address = nn.Linear(w, d, bias=False)
        self.public = nn.Linear(d, cfg.n_classes)
        self.reader = nn.Linear(w, 2 * d, bias=False)
        self.position = nn.Parameter(torch.randn(cfg.page, d))
        self.slot = nn.Parameter(torch.randn(cfg.n_slots, d))
        self.copy = nn.Linear(d, cfg.n_classes, bias=False)
        self.memory = memory if memory is not None else _DeltaMemory(cfg)
        self.trigger = trigger if trigger is not None else _Trigger(cfg)
        self.geometry = geometry if geometry is not None else _Geometry(cfg)
        self.views = views if views is not None else _Views(cfg)
        self.topology = topology if topology is not None else _Directory(cfg, flat_mode, allow_early_stop)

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
        if batch.tokens is not None and t:
            tokens = batch.tokens
            # Public v3 BIND_CLOSE, EXCEP_CLOSE, VALUE and REVOKED records.
            record = ((tokens == 5) | (tokens == 18) | ((tokens >= 128) & (tokens < 192))
                      | F.pad(tokens[:, :-1] == 12, (1, 0)))
            boundary = boundary | (record & (pos >= batch.archive_end[:, None]))
        eligible = boundary & (pos < cut.amax(1, keepdim=True))
        prefix = F.pad(eligible.long().cumsum(1), (1, 0))
        counts = prefix.gather(1, cut)
        rows, times = eligible.nonzero(as_tuple=True)
        event_pos = cut.new_full((n, int(counts.max())), -1)
        event_pos[rows, prefix[rows, times]] = times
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
        if type(self.memory) is _DeltaMemory and type(self.trigger) is _Trigger:
            # Even the last WY block must have fixed geometry. A longer
            # suffix must not change rounding in the leading triangular solve.
            pad = -features.size(1) % self.memory.block
            features = F.pad(features, (0, 0, 0, pad))
        return self.events(features).chunk(3, -1), event_pos, counts

    def _write(self, events, counts):
        """Chronological recurrence for stateful hooks, WY for fixed default gates."""
        k, v, ctx = events
        n, length, d = k.shape
        aux = k.new_zeros(())
        if type(self.memory) is _DeltaMemory and type(self.trigger) is _Trigger:
            gate, logits, _, aux = self.trigger.trigger(
                *(x.flatten(0, 1) for x in events), {}, None)
            gate = gate.view(n, length, self.cfg.shells)
            logits = logits.view(n, length)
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
            probes = k.new_zeros(n, 4, d)
            for step, (ek, ev, ec) in enumerate(zip(*[x.unbind(1) for x in events])):
                if step in wanted:
                    history.append({name: value.clone() for name, value in memory.items()})
                gate, logit, trigger, loss = self.trigger.trigger(
                    ek, ev, ec, {**trigger, **memory}, probes)
                memory, update_loss, _ = self.memory.update(memory, ek, ev, ec, gate)
                probes = torch.cat((probes[:, 1:], ek[:, None]), 1)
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
            conv = self.conv(F.pad(writer.transpose(1, 2), (2, 0))).transpose(1, 2)
            h_ctrl = writer + self.control(F.silu(conv))
        else:
            h_ctrl = writer.new_zeros(n, 1, cfg.width)
        local = self.context(h_ctrl)
        if question is None:
            question = local[rows, (cut - 1).clamp_min(0)].masked_fill((cut == 0)[..., None], 0)
        window = min(t, cfg.local_window)
        offset = torch.arange(window, device=device) - window
        pos = cut[..., None] + offset
        tail = local[rows[:, :, None], pos.clamp_min(0)]
        weights = _masked_softmax((tail * question[:, :, None]).sum(-1) / math.sqrt(cfg.state_dim), pos >= 0)
        query = (question + (weights[..., None] * tail).sum(2)).flatten(0, 1)

        events, event_pos, count = self._event_stream(batch, h_ctrl, cut)
        memory, logits, gates, aux = self._write(events, count)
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
        if capacity > 0:
            records = neutral[:, :p * page].reshape(n, p, page, cfg.width)
            pages = self.address((records * self.page_pool).sum(2))
        else:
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
        archive = _Archive(bank, complete, raw[:, :capacity * page], visible, leaf, ordinal)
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
        totals.update(queries=batch.valid.sum(), eligible=eligible.sum(), writes=writes.sum(),
                      token_reads=cut.clamp_max(window).sum(), edited=edited.sum(),
                      revision_population=edit.sum(), inspected=edit.sum())
        bank_bytes = _nbytes(*vars(bank).values(), archive.payload, complete, visible, leaf, ordinal)
        edge_bytes = 0 if edges is None else _nbytes(edges.endpoints, edges.live, edges.version,
                                                    *edges.params.values())
        state_bytes = _nbytes(*memory.values(), state.versions)
        peaks["persistent_bytes"] = cut.new_tensor(bank_bytes + edge_bytes + state_bytes)
        totals["build_bytes"] = peaks["persistent_bytes"]
        totals["edit_bytes"] = writes.sum() * (_nbytes(*memory.values()) // (n * q))
        if edges is not None:
            totals["edit_bytes"] += edited.sum() * (edge_bytes // max(1, edges.live.numel()))
        totals["read_bytes"] = totals["token_reads"] * (cfg.state_dim * local.element_size())
        peaks["joint_local"] = cut.clamp_max(window).amax()
        peaks["executed_tile"] = cut.new_tensor(window)
        peaks["scratch_bytes"] = cut.new_tensor(_nbytes(tail, weights, *events))
        return _Prefill(archive, query, state, logits.masked_fill(~eligible, 0), event_pos, aux,
                        Telemetry(totals, peaks, extra))

    def _candidates(self, archive, state, rows, node, path_q, visited, hops, resources):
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
                          path_q.new_zeros(*ids.shape, resources), {}, stamp, path_q.new_zeros(ids.shape))
        # Some plugins propose stable span IDs, others local child pointers.
        # Resolve stable children against the bounded fanout, not all U nodes.
        target = ids
        if not isinstance(self.topology, _Directory):
            child = bank.children[rows, node]
            stable = bank.ids[rows[:, None], child.clamp_min(0)]
            match = (ids[..., None] == stable[:, None]) & (child[:, None] >= 0)
            local = child.gather(1, match.long().argmax(2))
            direct = (ids[..., None] == child[:, None]).any(2)
            vertical = (kinds == Kind.CHILD) | (kinds == Kind.LEAF)
            target = torch.where(match.any(2) & vertical & ~direct, local, ids)
            # A tree with one visible page has no child pointer to propose.
            # Use its root as the leaf when the topology only emits children.
            root_leaf = (child < 0).all(1) & (bank.ids[rows, node] >= 0)
            insert = root_leaf & (archive.complete[rows].sum(1) == 1) & ~vertical.any(1)
            first = insert[:, None] & (torch.arange(ids.size(1), device=ids.device) == 0)
            target = torch.where(first, node[:, None], target)
            kinds = torch.where(first, int(Kind.LEAF), kinds)
            slate = replace(
                slate, valid=slate.valid | first,
                features=torch.where(first[..., None], bank.key[rows, node, None], slate.features),
                score_bias=slate.score_bias.masked_fill(first, 0),
                resource_cost=slate.resource_cost.masked_fill(first[..., None], 1))
        target = torch.where(kinds == Kind.STOP, node[:, None], target)
        valid = slate.valid & (target >= 0) & (target < bank.ids.size(1))
        target = target.clamp(0, bank.ids.size(1) - 1)
        index = (rows[:, None], target)
        leaf = archive.leaf[index]
        kinds = torch.where(leaf & (kinds == Kind.CHILD), int(Kind.LEAF), kinds)
        page = archive.page[index]
        valid = valid & archive.visible[index]
        if not self.allow_early_stop:
            valid = valid & (kinds != Kind.STOP)
        edge = kinds == Kind.EDGE
        cycle = (target[..., None] == visited[:, None]).any(-1)
        blocked = valid & edge & (cycle | (hops[:, None] >= self.cfg.max_hops))
        truncated = blocked.sum()
        if "lip_truncated" in slate.edge_params:
            truncated = truncated + slate.edge_params["lip_truncated"].sum()
        valid = valid & ~blocked & (kinds != Kind.PAD)
        cost = slate.resource_cost
        if cost.size(-1) == 1:
            cost = cost.expand(-1, -1, resources)
        elif cost.size(-1) != resources:
            cost = F.pad(cost, (0, resources - cost.size(-1)))
        slate = replace(slate, valid=valid, kinds=kinds, resource_cost=cost)
        geo, tq, guard, aux = self.geometry.score(path_q, slate)
        scored = valid
        valid = scored & (~edge | (guard >= 0))
        scores = (geo + slate.score_bias).masked_fill(~valid, 0)
        # Keep leaf IDs as physical page ordinals in the route trace.
        stable = torch.where(leaf, page, bank.ids[index])
        slate = replace(slate, ids=stable, valid=valid)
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
        return (active, joined, pack(scores), pack(tq), parent, pack(target), pack(leaf),
                aux, truncated, pack(scored), ids.numel())

    def _route(self, batch, archive, state, q, aux, telemetry, return_trace):
        cfg = self.cfg
        bank = archive.bank
        totals, peaks = telemetry.totals, telemetry.peaks
        n, nq = batch.cut.shape
        size = n * nq
        goals = batch.goal_id.flatten().masked_fill(~batch.valid.flatten(), 0)
        pref = batch.preference.flatten(0, 1).to(q.dtype)
        conditioned = self.views.condition(q, goals, pref)
        remapped, _ = self.memory.remap(state.memory, conditioned, q)
        # Group labels are local to both the sequence and the exclusive cut.
        sequence = torch.arange(n, device=q.device).repeat_interleave(nq)
        group = batch.group_id.flatten().masked_fill(~batch.valid.flatten(), 0)
        namespace = torch.stack((sequence, batch.cut.flatten(), group), 1)
        _, groups = torch.unique(namespace, dim=0, return_inverse=True)
        budget = batch.budget[sequence, group]
        spent = torch.zeros_like(budget)
        rows = batch.valid.flatten().nonzero().flatten()
        span = bank.span[..., 1] - bank.span[..., 0]
        node = span.masked_fill(~archive.visible, -1).argmax(1)[rows]
        path_q = remapped[rows]
        visited = node[:, None]
        hops = torch.zeros_like(node)
        evidence = torch.zeros_like(remapped)
        pages = rows.new_full((size, cfg.top_pages), -1)
        rounds = []
        returns = []
        last_step = rows.new_zeros(size)
        depth = 0
        # Each vertical step must descend the directory, each lateral step
        # consumes a hop. A malformed cyclic plugin cannot loop indefinitely.
        limit = (cfg.max_hops + 1) * (math.ceil(math.log2(max(1, bank.ids.size(1)))) + 2)
        while rows.numel():
            depth += 1
            (active, slate, scores, tq, parent, targets, leaves,
             loss, blocked, scored, physical) = self._candidates(
                archive, state, rows, node, path_q, visited, hops, budget.size(1))
            aux = aux + loss
            valid, kinds = slate.valid, slate.kinds
            last_step[active] = depth
            remaining = budget[active] - spent[groups[active]]
            choices, mask, _, loss = self.views.allocate(
                slate, scores, goals[active], pref[active], groups[active], remaining)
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
            is_leaf = leaves[ar, idx] & ~stop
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
                features = torch.where((leaves | (kinds == Kind.STOP))[..., None], returned, features)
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
            totals["edge_scores"] += (scored & (kinds == Kind.EDGE)).sum()
            totals["node_scores"] += (scored & (kinds != Kind.EDGE)).sum() + failed.sum()
            totals["padded_scores"] += physical - scored.sum()
            totals["read_bytes"] += scored.sum() * (cfg.state_dim * slate.features.element_size())
            peaks["joint_route"] = torch.maximum(peaks["joint_route"], (scored.sum(1) + failed).amax())
            peaks["executed_tile"] = peaks["executed_tile"].clamp_min(c)
            peaks["scratch_bytes"] = peaks["scratch_bytes"].clamp_min(_nbytes(scores, tq, slate.features))
            if return_trace:
                rounds.append((active, slate, scores, selected, failed))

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

        peaks["steps"] = pages.new_tensor(depth)
        corrections = []
        if self.use_reopen:
            corrections = self._reopen(archive, pages, conditioned, remapped, last_step, telemetry)
        feature = self.views.adapt(remapped + evidence, goals, pref)
        trace = self._trace(rounds, batch, corrections) if return_trace else None
        return feature, pages, aux, trace

    @staticmethod
    def _trace(rounds, batch, corrections):
        n, q = batch.cut.shape
        width = max((s.ids.size(1) for _, s, *_ in rounds), default=1)
        # Reserve a separate fallback slot only when it is used, preserving
        # every scored candidate in a budget-exhausted trace.
        if rounds and any(bool(f.any()) for *_, f in rounds):
            width += 1
        shape = (n * q, len(rounds) + int(bool(corrections)), width)
        ids = batch.cut.new_full(shape, -1)
        kind = batch.cut.new_full(shape, int(Kind.PAD))
        valid = batch.valid.new_zeros(shape)
        chosen = torch.zeros_like(valid)
        scores = batch.budget.new_zeros(shape)
        cost = batch.budget.new_zeros(*shape, batch.budget.size(-1))
        for step, (active, slate, raw, selected, failed) in enumerate(rounds):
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
            cost[row, -1, 0] = cost[row, old].sum(0)
            valid[row, -1, 0] = chosen[row, -1, 0] = True
        return Trace(*(x.unflatten(0, (n, q)) for x in (ids, kind, valid, scores, chosen, cost)))

    @torch.no_grad()
    def _reopen(self, archive, pages, old, new, last_step, telemetry):
        """Certify the linear page winner only. No decoder result is reused."""
        if isinstance(self.geometry, _Geometry):
            old, new = self.geometry.q_proj(old), self.geometry.q_proj(new)
        totals, peaks, extra = telemetry.totals, telemetry.peaks, telemetry.extra
        for name in ("reopened_count", "exact_fallback", "certified", "bound_count", "queue_count"):
            extra[name] = pages.new_zeros(())
        corrections = []
        for row in (pages[:, 0] >= 0).nonzero().flatten().tolist():
            allowed = archive.complete[row].nonzero().flatten()
            # A plug-in directory may store internal nodes before the leaves.
            bank = archive.bank
            leaves = archive.leaf[row] & archive.visible[row]
            spans = bank.span[row, leaves]
            keys = bank.key[row, leaves][spans[:, 0].argsort()]
            incumbent = (allowed == pages[row, 0]).nonzero().item()
            if keys.size(0) != allowed.numel():
                raise ValueError("reopening needs one fixed address per eligible page")
            result = certify_or_reopen(
                keys, keys.new_zeros(len(keys)), old[row].double(), new[row].double() - old[row].double(), incumbent,
                scale=self.cfg.state_dim ** -0.5, fanout=self.cfg.fanout)
            winner = allowed[result["winner_idx"]]
            # Preserve the read budget if a lower-ranked page wins.
            if winner != pages[row, 0]:
                if not (pages[row] == winner).any():
                    corrections.append((row, pages[row, 0].clone(), winner, result["winner_score"]))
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

    def _gather(self, archive, pages, feature, nq, telemetry):
        cfg = self.cfg
        rows, rank = (pages >= 0).nonzero(as_tuple=True)
        if not rows.numel():
            return feature.new_zeros(len(pages), cfg.n_slots, cfg.state_dim)
        tokens = pages[rows, rank, None] * cfg.page + torch.arange(cfg.page, device=pages.device)
        raw = archive.payload[rows[:, None] // nq, tokens]
        keys, values = self.reader(raw).chunk(2, -1)
        # Only selected pages pass through the private KV projection. Packed
        # pages are scattered into a bounded slot attention, never all P pages.
        count = pages.size(0)
        shape = (count, cfg.top_pages, cfg.page, cfg.state_dim)
        k, v = keys.new_zeros(shape), values.new_zeros(shape)
        k[rows, rank] = (keys + self.position).to(k.dtype)
        v[rows, rank] = values
        slot_q = feature[:, None] + self.slot
        scores = (slot_q @ k.flatten(1, 2).mT) / math.sqrt(cfg.state_dim)
        mask = (pages >= 0).repeat_interleave(cfg.page, 1)
        weights = _masked_softmax(scores, mask[:, None])
        remote = weights @ v.flatten(1, 2)
        peaks, totals = telemetry.peaks, telemetry.totals
        peaks["joint_remote"] = mask.sum(1).amax()
        peaks["executed_tile"] = peaks["executed_tile"].clamp_min(scores.size(-1))
        peaks["scratch_bytes"] = peaks["scratch_bytes"].clamp_min(_nbytes(k, v, scores, weights))
        totals["token_reads"] += mask.sum()
        totals["read_bytes"] += _nbytes(raw)
        return remote

    def _read(self, batch, host, archive, state, return_trace=False, return_snapshot=False):
        n, q = batch.cut.shape
        tel = host.telemetry
        telemetry = Telemetry({k: v.clone() for k, v in tel.totals.items()},
                              dict(tel.peaks), dict(tel.extra))
        snapshot = _snapshot(state) if return_snapshot else None
        feature, pages, aux, trace = self._route(
            batch, archive, state, host.query, host.aux, telemetry, return_trace)
        remote = self._gather(archive, pages, feature, q, telemetry)
        # Slot zero also serves scalar tasks. A summary-only route contributes
        # exactly zero private logits in every slot.
        public = self.public(feature).unsqueeze(1)
        logits = self.copy(remote) + F.pad(public, (0, 0, 0, self.cfg.n_slots - 1))
        logits = logits.unflatten(0, (n, q)).masked_fill(~batch.valid[..., None, None], 0)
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
            _check_alignment(h.state, d.state)
            hs, ds = _snapshot(h.state), _snapshot(d.state)

            def read(archive, state):
                return self._read(host, h, archive, _snapshot(state)).logits

            result = {"host": read(h.archive, hs), "state": read(h.archive, ds),
                      "kv": read(d.archive, hs), "state+kv": read(d.archive, ds)}
            result["identity"] = result["host"]
            if mode == "edge":
                result[mode] = read(h.archive, replace(hs, edges=ds.edges))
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
                # Unrelated donor rows at identical cuts only. With a single
                # scene no unrelated row exists, so use an identity control.
                n, q = host.cut.shape
                order = torch.arange(n * q, device=host.cut.device).view(n, q).roll(2, 0).flatten()
                aligned = (ds.cut.roll(2, 0) == hs.cut).flatten() & (n > 2)
                aligned &= (ds.stable_ids[order] == hs.stable_ids).all(-1)
                memory = {k: torch.where(aligned.view(-1, *([1] * (v.ndim - 1))),
                                         v[order], hs.memory[k]) for k, v in ds.memory.items()}
                result[mode] = read(h.archive, replace(hs, memory=memory))
            result["logits"] = result[mode]
            return result
        finally:
            self.train(training)
