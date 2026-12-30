"""Shared causal execution for the MEIS v3 role hooks.

The writer scans sequence rows once. Directory rows, editable read states and
frontiers use flattened (sequence, query) indices. Raw archive embeddings stay
outside both the hook interface and snapshots.
"""
from __future__ import annotations

import math
from collections import ChainMap
from dataclasses import dataclass, replace
from itertools import permutations, repeat
from typing import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import bench_suite as syntax
from .interface import (
    REQUIRED_PEAK_KEYS, REQUIRED_TOTAL_KEYS, Config, DependencyStamp, EdgeBank,
    ForwardResult, Kind, NodeBank, PublicBatch, Slate, Snapshot, Swap, Telemetry, Trace,
)
from .reopen import certify_or_reopen


def _mv(m: Tensor, x: Tensor) -> Tensor:
    return (m @ x.unsqueeze(-1)).squeeze(-1)


def reverse_bound(offset, gain, eps, L):
    """Append an inner donor hop to the outer answer map's error bound."""
    return offset + gain * eps, gain * (L.clamp_min(1) if isinstance(L, Tensor) else max(1, L))


def _masked_softmax(scores: Tensor, mask: Tensor) -> Tensor:
    # Empty rows must have zero mass, including in the backward pass.
    return scores.masked_fill(~mask, torch.finfo(scores.dtype).min).softmax(-1) * mask


def _entity(x):
    return (x >= syntax.ENTITY) & (x < syntax.REL)


def _address_bits(name, relation, valid):
    """Hash public fields only. Bit 255 is reserved for invalid addresses."""
    valid = valid & _entity(name) & (relation >= syntax.REL) & (relation < syntax.VALUE)
    e, r = name - syntax.ENTITY, relation - syntax.REL
    bits = torch.stack(((17 * e + r) % 128, 128 + (e + 31 * r) % 127), -1)
    return bits.masked_fill(~valid[..., None], 255)


def _address_sketch(tokens, complete, visible, start, end, *, flat):
    """OR redacted, page-local headers over each visible node's physical span."""
    n, pages = len(tokens), complete.size(1)
    public = tokens.masked_fill(tokens >= syntax.NIBBLE, -1).unflatten(1, (pages, -1))
    outer, opener, name, relation = F.pad(public, (3, 0), value=-1).unfold(-1, 4, 1).unbind(-1)
    # R1 and R5 records use (entity, relation), including R5 exceptions.
    # R4 leaf addresses use (root, mid, relation). Ignore unmarked bigrams.
    header = ((opener == syntax.REC_OPEN) | (opener == syntax.EXCEP_OPEN)
              | ((outer == syntax.REC_OPEN) & _entity(opener)))
    bits = _address_bits(name, relation, header)
    sketch = public.new_zeros(n, pages, 256, dtype=torch.bool)
    sketch.scatter_(2, bits.flatten(2), True)
    sketch[..., 255] = False

    if flat:
        return (sketch[:, None] & visible.view(n, -1, pages, 1)).flatten(0, 1)

    # Native pages complete in prefix order. Positive per-bit counts over
    # each visible span give the child OR even for root-first adaptive trees.
    # Share the prefix across requests, clipping to each exclusive cut.
    prefix = F.pad(sketch.cumsum(1, dtype=torch.int32), (0, 0, 1, 0))
    row = torch.arange(n, device=tokens.device).repeat_interleave(len(complete) // n)[:, None]
    end = torch.minimum(end.clamp_min(0), complete.sum(1, keepdim=True))
    start = torch.minimum(start.clamp_min(0), end)
    present = prefix[row, end] > prefix[row, start]
    return present & visible[..., None]


def _query_address(batch, prompt, sequence):
    tail = prompt[:, -5:]
    if tail.size(1) < 5:
        # The public query can be longer than the learned attention window.
        cut = batch.cut.flatten().clamp(0, batch.tokens.size(1))
        pos = cut[:, None] + torch.arange(-5, 0, device=cut.device)
        ids = batch.tokens[sequence[:, None], pos.clamp_min(0)]
        tail = ids.masked_fill((pos < batch.archive_end[sequence, None]) | (ids >= syntax.NIBBLE), -1)
    outer, opener, name, relation, close = tail.unbind(-1)
    query = (opener == syntax.QUERY_OPEN) | ((outer == syntax.QUERY_OPEN) & _entity(opener))
    return _address_bits(name, relation, query & (close == syntax.QUERY_CLOSE))


def _revision_mask(tokens):
    """Positions at which a public revision is complete, including observations."""
    a, b, c, d = F.pad(tokens, (3, 0), value=-1).unfold(1, 4, 1).unbind(-1)
    directive = ((b == syntax.MOD_A) | (b == syntax.MOD_B) | (b == syntax.HYPOTHETICAL)
                 | (b == syntax.REJECTED) | (b == syntax.OBSERVE))
    local = (a == syntax.LOCAL) & _entity(b) & (c >= syntax.REL) & (c < syntax.VALUE)
    permission = ((b == syntax.LIVE_REF) | (b == syntax.COPY_SNAP)) & _entity(c) & _entity(d)
    return (permission | ((c == syntax.REVOKED) & _entity(d))
            | (d == syntax.BIND_CLOSE) | (d == syntax.EXCEP_CLOSE)
            | ((directive | local) & (d >= syntax.VALUE) & (d < syntax.NIBBLE)))


def _relation_links(tail):
    """Two completed public (source, destination, permission) entries in dependency order."""
    windows = F.pad(tail, (3, 0), value=-1).unfold(1, 3, 1)
    mode, dst, src = windows.unbind(-1)
    valid = ((mode == syntax.LIVE_REF) | (mode == syntax.COPY_SNAP)) & _entity(src) & _entity(dst)
    pos = torch.arange(valid.size(1), device=tail.device).expand_as(mode)
    last = pos.masked_fill(~valid, -1).amax(1, keepdim=True)
    other = valid & (dst != dst.gather(1, last.clamp_min(0)))
    prev = pos.masked_fill(~other, -1).amax(1, keepdim=True)
    index = torch.cat((last, prev), 1)
    entries = torch.stack((src, dst, mode == syntax.LIVE_REF), -1)
    links = entries.gather(1, index.clamp_min(0)[..., None].expand(-1, -1, 3))
    links = links.masked_fill((index < 0)[..., None], -1)
    reverse = (links[:, 0, 0] == links[:, 1, 1]) & (prev[:, 0] >= 0)
    return torch.where(reverse[:, None, None], links.flip(1), links)


def _with_links(edges, links):
    # Public logical links have their own sparse namespace. They do not
    # point to (or require inspecting) any physical page. COPY still needs
    # to buy the source anchor, so traversal eligibility is independent.
    fields = edges.endpoints.new_full((*edges.live.shape, 3), -1)
    slots = fields.flatten(1, 2)
    count = min(links.size(1), slots.size(1))
    slots[:, :count] = links[:, :count]
    return replace(edges, params=dict(edges.params, relation_links=fields))


def fit_compact(d, y0, y1, temperature=0.08):
    """Marginalize signed scales and all 24 permutations of observed steps."""
    with torch.autocast(device_type=d.device.type, enabled=False):
        d, y0, y1 = d.float(), y0.float(), y1.float()
        scales = d.new_tensor([-2., -1., 1., 2.])
        perms = torch.tensor(list(permutations(range(4))), device=d.device)
        diff = (y1 - y0)[:, None, :, None] - d[:, perms, None] * scales
        z = -diff.square() / temperature
        posterior = z.logsumexp(-1).sum(-1).softmax(-1)
        scale = (z.softmax(-1) * scales).sum(-1)
        u = (posterior[..., None, None] * scale[..., None] * F.one_hot(perms, 4)).sum(1)
        return u, y0 - 7 * u.sum(-1), posterior


def fit_seven(x, y, fit_mask, ridge=1e-5):
    """Fit only SEP supports and return independent calibration error."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        x, y = x.float(), y.float()
        design = torch.cat((x, torch.ones_like(x[..., :1])), -1)
        weight = fit_mask.float().unsqueeze(-1)
        lhs, rhs = design.mT @ (weight * design), design.mT @ (weight * y)
        theta, info = torch.linalg.solve_ex(lhs + ridge * torch.eye(5, device=x.device), rhs)
        err = (design @ theta - y).square().mean(-1)
        held = 1 - weight.squeeze(-1)
        witness = (err * held).sum(-1) / held.sum(-1).clamp_min(1)
        # Reject ill-conditioned supports even if their witnesses agree.
        invalid = (info != 0) | (torch.linalg.cond(lhs) > 1e5)
        return theta[:, :4].mT, theta[:, 4], witness.masked_fill(invalid, torch.inf)


def revise_chain(x0, x1, b0, e0, ab, be, delta_local_b, live_b, live_e):
    with torch.autocast(device_type=x0.device.type, enabled=False):
        b = b0.float() + live_b[:, None] * _mv(ab.float(), x1.float() - x0.float()) + delta_local_b.float()
        e = e0.float() + live_e[:, None] * _mv(be.float(), b - b0.float())
        return b, e


def circular_add(px, py):
    """Convolution on the cyclic group of the last dimension."""
    m = px.size(-1)
    j = torch.arange(m, device=px.device)
    return (px.float().unsqueeze(-2) * py.float()[..., (j[:, None] - j[None, :]) % m]).sum(-1)


class _PaidRecords:
    """Window public IDs in physical order, never joining across an unpaid gap."""

    def __init__(self, ids, pages):
        page = ids.size(-1)
        pages, order = pages.sort(1)
        self.tokens = ids.gather(1, order[..., None].expand_as(ids)).flatten(1)
        offsets = torch.arange(page, device=pages.device)
        self.pos = (pages[..., None] * page + offsets).flatten(1)

    def windows(self, width):
        if self.tokens.size(1) < width:
            return self.tokens.new_full((len(self.tokens), 1, width), -1)
        complete = self.pos[:, width - 1:] - self.pos[:, :1 - width] == width - 1
        return self.tokens.unfold(1, width, 1).masked_fill(~complete[..., None], -1)


def _last(records, valid):
    """Last completed match, with -1 denoting missing evidence."""
    positions = torch.arange(valid.size(1), device=valid.device)
    at = positions.expand_as(valid).masked_fill(~valid, -1).amax(1)
    record = records[torch.arange(len(at), device=at.device), at]
    return record.masked_fill((at < 0)[:, None], -1)


def _coord_tokens(x):
    return ((x >= syntax.VALUE) & (x <= syntax.VALUE + 60)).all(-1)


def _coordinates(x):
    return x.float() - (syntax.VALUE + 30)


def _vector_observation(paid, name):
    plain = paid.windows(7)
    ok = ((plain[..., 0] == syntax.REC_OPEN) & (plain[..., 1] == name[:, None])
          & _coord_tokens(plain[..., 2:6]) & (plain[..., 6] == syntax.REC_CLOSE))
    vector = _last(plain, ok)[:, 2:6]
    # An independent default may include a second, borrowed name.
    default = paid.windows(8)
    ok = ((default[..., 0] == syntax.REC_OPEN) & (default[..., 1] == name[:, None])
          & _entity(default[..., 2]) & _coord_tokens(default[..., 3:7])
          & (default[..., 7] == syntax.REC_CLOSE))
    vector = torch.where(ok.any(1, keepdim=True), _last(default, ok)[:, 3:7], vector)
    source = paid.windows(12)
    ok = ((source[..., 0] == syntax.REC_OPEN) & (source[..., 1] == name[:, None])
          & _coord_tokens(source[..., 2:6]) & (source[..., 6] == syntax.CALIBRATE)
          & _coord_tokens(source[..., 7:11]) & (source[..., 11] == syntax.REC_CLOSE))
    record = _last(source, ok)
    vector = torch.where(ok.any(1, keepdim=True), record[:, 2:6], vector)
    return _coordinates(vector), _coordinates(record[:, 7:11]), vector[:, 0] >= 0


def _edit_vector(tail, name, original, *, local):
    # Each edit replaces a coordinate. The last assignment also covers undo.
    if local:
        record = tail.unfold(1, 4, 1)
        valid = (record[..., 0] == syntax.LOCAL) & (record[..., 1] == name[:, None])
        role, value = record[..., 2], record[..., 3]
    else:
        record = F.pad(tail, (2, 0), value=-1).unfold(1, 6, 1)
        valid = ((record[..., 0] == syntax.BIND_OPEN) & _entity(record[..., 1])
                 & (record[..., 2] == name[:, None]) & (record[..., 5] == syntax.BIND_CLOSE))
        role, value = record[..., 3], record[..., 4]
    valid &= (value >= syntax.VALUE) & (value <= syntax.VALUE + 60)
    which = role[..., None] == syntax.REL + torch.arange(4, device=tail.device)
    position = torch.arange(value.size(1), device=tail.device)[None, :, None]
    at = position.masked_fill(~(which & valid[..., None]), -1).amax(1)
    return torch.where(at >= 0, _coordinates(value.gather(1, at.clamp_min(0))), original)


def _fit_observed(paid, links, steps):
    """Fit endpoint-matched records. Neither witness contributes to the regression."""
    src, dst, _ = links.unbind(-1)
    shape = (*src.shape, 4)
    matrix = steps.new_zeros(*shape, 4)
    bias, residual = steps.new_zeros(shape), steps.new_zeros(shape)
    accepted = torch.zeros_like(src, dtype=torch.bool)

    def select(records):
        match = ((records[:, :, None, 0] == src[:, None]) & (records[:, :, None, 1] == dst[:, None])
                 & _entity(src[:, None]) & _entity(dst[:, None]))
        index = match.long().argmax(1)
        chosen = records[torch.arange(len(src), device=src.device)[:, None], index]
        return chosen, match.sum(1) == 1

    compact = paid.windows(16)
    good = ((compact[..., 0] == syntax.BIND_OPEN) & (compact[..., -1] == syntax.BIND_CLOSE)
            & _coord_tokens(compact[..., 3:15]))
    packet, present = select(compact[..., 1:-1].masked_fill(~good[..., None], -1))
    witness = paid.windows(14)
    good = (witness[..., 0] == syntax.CALIBRATE) & (witness[..., -1] == syntax.BIND_CLOSE)
    pairs = witness[..., 1:-1].masked_fill(~good[..., None], -1).reshape(len(src), -1, 6)
    check, found = select(pairs)
    d_ok = (steps.sort(1).values == steps.new_tensor([1, 3, 5, 7])).all(1)
    row, slot = (present & found & d_ok[:, None] & _coord_tokens(check[..., 2:])).nonzero(as_tuple=True)
    if row.numel():
        r, y0, y1 = _coordinates(packet[row, slot, 2:]).chunk(3, -1)
        u, c, _ = fit_compact(steps[row], y0, y1)
        pred = c - 7 * u.sum(-1)
        witness_err = (pred - _coordinates(check[row, slot, 2:])).abs().amax(-1)
        support_err = (y1 - y0 - _mv(u, steps[row])).abs().amax(-1)
        accepted[row, slot] = (witness_err < .05) & (support_err < .05)
        matrix[row, slot], bias[row, slot], residual[row, slot] = u, c, r

    if paid.tokens.size(1) >= 71:
        block = paid.windows(71)
        good = ((block[..., 0] == syntax.BIND_OPEN) & (block[..., -1] == syntax.BIND_CLOSE)
                & _coord_tokens(block[..., 3:7]))
        packet, present = select(block[..., 1:-1].masked_fill(~good[..., None], -1))
        pairs = packet[..., 6:].unflatten(-1, (7, 9))
        support = pairs[..., 4] == syntax.SEP
        witness = pairs[..., 4] == syntax.CALIBRATE
        good = (_coord_tokens(pairs[..., :4]) & _coord_tokens(pairs[..., 5:])).all(-1)
        good &= (support.sum(-1) == 5) & (witness.sum(-1) == 2)
        row, slot = (present & good).nonzero(as_tuple=True)
        if row.numel():
            samples = pairs[row, slot]
            u, c, error = fit_seven(_coordinates(samples[..., :4]), _coordinates(samples[..., 5:]),
                                    support[row, slot])
            accepted[row, slot] = error < 1e-3
            matrix[row, slot], bias[row, slot] = u, c
            residual[row, slot] = _coordinates(packet[row, slot, 2:6])
    return matrix, bias, residual, accepted


def _relation_observation(paid, tail, links, name, role):
    direct, _, valid = _vector_observation(paid, name)
    value = _edit_vector(tail, name, direct, local=True)
    if paid.tokens.size(1) >= 16:
        if links is None:
            links = _relation_links(tail)
        if links.size(1) < 2:
            links = F.pad(links, (0, 0, 0, 2 - links.size(1)), value=-1)
        src, dst, live = links.unbind(-1)
        a, b, e = src[:, 0], dst[:, 0], dst[:, 1]
        x0, d, observed = _vector_observation(paid, a)
        matrix, bias, residual, ok = _fit_observed(paid, links, d)
        revoked = (tail[:, :-1, None] == syntax.REVOKED) & (tail[:, 1:, None] == dst[:, None])
        ok &= ~revoked.any(1)
        ab, be = matrix.unbind(1)
        rb, re = residual.unbind(1)
        b0 = _mv(ab, x0) + bias[:, 0] + rb
        e0 = _mv(be, b0) + bias[:, 1] + re
        x1 = _edit_vector(tail, a, x0, local=False)
        delta = _edit_vector(tail, b, rb, local=True) - rb
        bv, ev = revise_chain(x0, x1, b0, e0, ab, be, delta, live[:, 0], live[:, 1])
        use_b = observed & ok[:, 0] & (name == b)
        use_e = observed & ok.all(1) & (src[:, 1] == b) & (name == e)
        value = torch.where(use_b[:, None], bv, torch.where(use_e[:, None], ev, value))
        valid |= use_b | use_e
    coordinate = value.gather(1, role.clamp(0, 3)[:, None]) + 30
    valid &= (role >= 0) & (role < 4) & (coordinate[:, 0] >= -.1) & (coordinate[:, 0] <= 60.1)
    bins = torch.arange(61, device=tail.device)
    probs = (-8 * (coordinate - bins).square()).softmax(-1)
    return probs.masked_fill(~valid[:, None], 0)


def _modular_observation(paid, tail, key, goals):
    def matches(records, start, end):
        return ((records[..., 0] == start) & (records[..., -1] == end)
                & (records[..., 1:3] == key[:, None]).all(-1))

    packed = paid.windows(8)
    together = (matches(packed, syntax.REC_OPEN, syntax.REC_CLOSE)
                & (packed[..., 3] == syntax.BASE) & (packed[..., 5] == syntax.SHARED))
    pair = _last(packed, together)
    single = paid.windows(6)
    found = matches(single, syntax.REC_OPEN, syntax.REC_CLOSE)
    # The prefix of an edit must be operative. Quoted edits never supply
    # a missing premise or supersede a purchased value.
    edits = F.pad(tail, (3, 0), value=-1).unfold(1, 7, 1)
    active = (edits[..., 0] == syntax.MOD_A) & matches(edits[..., 1:], syntax.BIND_OPEN, syntax.BIND_CLOSE)

    def premise(kind, index):
        base = _last(single, found & (single[..., 3] == kind))[:, 4]
        base = torch.where(together.any(1), pair[:, index], base)
        edit = _last(edits, active & (edits[..., 4] == kind))[:, 5]
        return torch.where((edit >= syntax.VALUE) & (base >= syntax.VALUE), edit, base) - syntax.VALUE

    x, y = premise(syntax.BASE, 4), premise(syntax.SHARED, 6)
    exception = paid.windows(5)
    delta = _last(exception, matches(exception, syntax.EXCEP_OPEN, syntax.EXCEP_CLOSE))[:, 3]
    updates = F.pad(tail, (2, 0), value=-1).unfold(1, 6, 1)
    active = ((updates[..., 0] == syntax.MOD_A)
              & matches(updates[..., 1:], syntax.EXCEP_OPEN, syntax.EXCEP_CLOSE))
    delta = torch.where(active.any(1), _last(updates, active)[:, 4], delta)
    delta = torch.where(delta == syntax.REVOKED, 0, delta - syntax.VALUE)
    valid = (x >= 0) & (y >= 0)
    px = F.one_hot(x.clamp_min(0), 64).float()
    py = F.one_hot(y.clamp_min(0), 64).float()
    total = circular_add(px, py)
    lo = circular_add(total.unflatten(1, (2, 32)).sum(1), F.one_hot(delta.clamp(0, 31), 32))
    status = torch.cat((lo * (delta == 0)[:, None], lo * (delta > 0)[:, None]), 1)
    valid &= (goals == 1) | ((goals == 2) & (delta >= 0) & (delta < 32))
    return torch.where((goals == 1)[:, None], total, status).masked_fill(~valid[:, None], 0)


def _public_observations(ids, pages, tail, links, goals, classes):
    """Return zero on missing evidence. Inputs are paid public IDs and a causal public suffix."""
    result = ids.new_zeros(len(ids), classes, dtype=torch.float32)
    start, name, relation, close = tail[:, -4:].unbind(-1)
    query = ((start == syntax.QUERY_OPEN) & _entity(name) & (relation >= syntax.REL)
             & (relation < syntax.VALUE) & (close == syntax.QUERY_CLOSE))
    with torch.autocast(device_type=ids.device.type, enabled=False):
        if classes >= 61:
            # A direct fact or the first link of a chain always needs a
            # vector observation. No fitted value can bypass that purchase.
            possible = (ids == syntax.REC_OPEN).any((1, 2))
            row = (query & possible & (goals == 0) & (relation < syntax.REL + 4)).nonzero().flatten()
            if row.numel():
                paid = _PaidRecords(ids[row], pages[row])
                result[row, :61] = _relation_observation(
                    paid, tail[row], None if links is None else links[row], name[row], relation[row] - syntax.REL)
        if classes >= 64:
            row = (query & (goals > 0) & (ids == syntax.BASE).any((1, 2))).nonzero().flatten()
            if row.numel():
                paid = _PaidRecords(ids[row], pages[row])
                result[row, :64] = _modular_observation(paid, tail[row], tail[row, -3:-1], goals[row])
    return result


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
        # Autocast would otherwise downcast even a float input to linear.
        # Keep small nonzero writes intact through the default FP32 scan.
        with torch.autocast(device_type=event_k.device.type, enabled=False):
            events = torch.cat((event_k, event_v, event_ctx), -1).float()
            values = F.linear(events, self.project.weight.float(), self.project.bias.float())
            raw = values[..., 0]
            gate = raw.sigmoid()[..., None] * values[..., 1:].sigmoid()
        return gate, raw, {}, raw.new_zeros(())


class _Directory(nn.Module):
    """Leaves first, followed by contiguous levels of pooled, visible children."""

    def __init__(self, cfg, flat=False, allow_stop=False, lateral=False,
                 normalize_interior_keys: bool = False):
        super().__init__()
        self.cfg, self.flat = cfg, flat
        self.normalize_interior_keys = normalize_interior_keys
        self.lateral = lateral and not flat and cfg.degree > 0
        if self.lateral:
            self.edge_bias = nn.Parameter(torch.tensor(-0.75))
        self.key = nn.Linear(cfg.state_dim, cfg.state_dim, bias=False)
        self.stop = nn.Linear(cfg.state_dim, 1) if allow_stop and not flat else None
        if self.stop is not None:
            # A pooled summary is naturally closer than its children in
            # distance geometry. Give descent room before learning to stop.
            nn.init.constant_(self.stop.bias, -3.0 if self.lateral else -1.0)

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
            if self.normalize_interior_keys:
                key_norm = key.norm(dim=-1, keepdim=True)
                key = torch.where(key_norm > 1e-3, key / key_norm.clamp_min(1e-3) * math.sqrt(d), key)
                mean = torch.stack((key, summary), 2)  # Radii use the stored parent key.
            distances = (vectors - mean.unsqueeze(2)).norm(dim=-1)
            radius = (distances + F.pad(radius, (0, 0, 0, pad)).view(n, -1, f, 2))
            radius = radius.masked_fill(~live[..., None], 0).amax(2)
            offset, p = offset + p, child.size(1)
        ids, span, children, key, summary, radius = (torch.cat(x, 1) for x in zip(*levels))
        roles = F.pad(summary, (0, -d % cfg.roles)).unflatten(-1, (cfg.roles, -1))
        bank = NodeBank(ids, span, children, key, summary, roles, radius)
        edges = self._peers(bank, levels) if self.lateral else None
        return bank, edges, key.new_zeros(())

    def _peers(self, bank, levels):
        """Link visible neighbors on each level in O(rows * nodes * degree)."""
        ids = bank.ids
        # Compact gaps from exclusions. Both endpoints have already closed
        # at this cut, so either archive order is admissible. Alternate
        # left and right, giving the unpaired slot to the left at odd D.
        rank = (ids >= 0).long().cumsum(1) - 1
        posting = torch.full_like(ids, -1).scatter_reduce_(1, rank.clamp_min(0), ids, "amax")
        slot = torch.arange(self.cfg.degree, device=ids.device)
        step = (slot // 2 + 1) * (2 * (slot % 2) - 1)
        at = rank[..., None] + step
        row = torch.arange(len(ids), device=ids.device)[:, None, None]
        donor = posting[row, at.clamp(0, ids.size(1) - 1)]
        receiver = ids[..., None].expand_as(donor)
        level = torch.cat([ids.new_full((x[0].size(1),), i) for i, x in enumerate(levels)])
        live = ((at >= 0) & (at < ids.size(1)) & (receiver >= 0) & (donor >= 0)
                & (level[donor] == level[receiver]))
        endpoints = torch.stack((donor, receiver), -1).masked_fill(~live[..., None], -1)
        # These anchors run in query pullback order, recipient to donor.
        a = bank.key[:, :, None].masked_fill(~live[..., None], 0)
        b = bank.key[row, donor.clamp_min(0)].masked_fill(~live[..., None], 0)
        eps = (a.float() - b.float()).norm(dim=-1) / math.sqrt(a.size(-1))
        params = dict(anchor_a=a, anchor_b=b, err_eps=eps, lip_L=torch.ones_like(eps),
                      scale=torch.ones_like(a), shift=torch.zeros_like(a),
                      standalone_peer=torch.ones_like(live))
        return EdgeBank(endpoints, live, live.long(), params)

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
        versions = torch.zeros_like(ids)
        if self.lateral and edges is not None:
            donor, receiver = edges.endpoints[row, node].unbind(-1)
            peer = (row[:, None], donor.clamp(0, bank.ids.size(1) - 1))
            live = (edges.live[row, node] & (receiver == node[:, None])
                    & (donor >= 0) & (donor < bank.ids.size(1)) & (bank.ids[peer] >= 0))
            width, degree = ids.size(1), donor.size(1)
            source = bank.key[peer].masked_fill(~live[..., None], 0)
            ids = torch.cat((ids, donor.masked_fill(~live, -1)), 1)
            valid = torch.cat((valid, live), 1)
            versions = torch.cat((versions, edges.version[row, node]), 1)
            kinds = F.pad(kinds, (0, degree), value=int(Kind.EDGE))
            feat = torch.cat((feat, source), 1)
            bias = torch.cat((bias, self.edge_bias.to(bias).expand_as(donor)), 1)
            for name in ("anchor_a", "anchor_b", "err_eps", "lip_L", "scale", "shift"):
                value = edges.params[name][row, node]
                pad = (0, 0) * (value.ndim - 2) + (width, 0)
                params[name] = F.pad(value, pad, value=int(name in ("scale", "lip_L")))
            if "standalone_peer" in edges.params:
                params["standalone_peer"] = F.pad(edges.params["standalone_peer"][row, node], (width, 0))
            params.update(err=params["err_eps"], is_edge=(kinds == Kind.EDGE) & valid)
        deps = DependencyStamp(ids[..., None], versions[..., None],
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
    address_sketch: Tensor | None = None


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
            links = edges.params.get("relation_links")
            edges = EdgeBank(endpoints.masked_fill(~matched[..., None], -1),
                             edges.live[select] & matched, edges.version[select].masked_fill(~matched, 0),
                             {k: v[select] for k, v in edges.params.items() if k != "relation_links"})
            if links is not None:
                edges = _with_links(edges, links.flatten(1, 2)[:, :2])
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
        use_address_sketch: bool = False,
        allow_early_stop: bool = True,
        enable_lateral_scaffold: bool = False,
        stop_cost: float = 0.0,
        uniform_page_pool: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.flat_mode = flat_mode
        self.use_reopen = use_reopen
        self.use_address_sketch = use_address_sketch
        self.allow_early_stop = allow_early_stop
        self.stop_cost = float(stop_cost)
        self.uniform_page_pool = bool(uniform_page_pool)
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
        if uniform_page_pool:
            self.page_pool = nn.Parameter(torch.zeros(cfg.page, dtype=torch.float))
        else:
            self.page_pool = nn.Parameter(-(torch.arange(cfg.page, dtype=torch.float) - 2).square().log1p())
        self.page_gate = nn.Linear(w, 1, bias=False)
        self.address = nn.Linear(w, d, bias=False)
        self.page_norm = nn.LayerNorm(d)
        self.public = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, cfg.n_classes))
        self.observation_gain = nn.Parameter(torch.tensor(8.0))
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
            if getattr(self.topology, "lateral", False):
                # Start redacted pages and local context in a common basis.
                # These are initial values only, not shared parameters.
                self.address.weight.copy_(self.context.weight)
                if isinstance(self.topology, _Directory):
                    self.topology.key.weight.copy_(eye)
                else:
                    self.events.weight[:d].copy_(self.address.weight)
                if geometry is None:
                    self.geometry.q_proj.weight.copy_(eye)
            elif topology is None and geometry is None:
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
        private = tokens >= syntax.NIBBLE
        # The permission bit has one authoritative path. Keep the public
        # endpoint names in the writer, but do not duplicate live/copy in
        # the local query or memory where an edge intervention cannot reach it.
        post = torch.arange(tokens.size(1), device=tokens.device) >= batch.archive_end[:, None]
        copy = post & (tokens == syntax.COPY_SNAP)
        raw = self.embedding(tokens.masked_fill(copy, syntax.LIVE_REF))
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
            record = _revision_mask(tokens) | ((tokens >= syntax.VALUE) & (tokens < syntax.NIBBLE))
            boundary = boundary | (record & (pos >= batch.archive_end[:, None]))
            if callable(getattr(self.memory, "reinstate_scope", None)):
                cue, name, close = F.pad(tokens, (2, 0), value=-1).unfold(1, 3, 1).unbind(-1)
                reinstate = (cue == syntax.REINSTATE) & _entity(name) & (close == syntax.BIND_CLOSE)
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

    def _revise_events(self, bank, edges, memory, events, edit):
        """Fold only complete events, never revising a row after its cut."""
        n, q, count = edit.shape
        empty = bank.ids.new_full((n * q, 1), -1)
        if type(self.topology) is _Directory:
            return edges, empty, {}
        # Keep a bounded chronological prefix even on long churn streams.
        size = min(int(edit.sum(-1).max()), 64)
        if not size:
            return edges, empty, {}
        ticks = torch.arange(count, device=edit.device).expand_as(edit)
        schedule = ticks.masked_fill(~edit, count).topk(size, largest=False).values.flatten(0, 1)
        diagnostics, changes = {}, []
        for tick in schedule.unbind(1):
            active = (tick < count).nonzero().flatten()
            full = len(active) == n * q

            def subset(t):
                return t if full else t.index_select(0, active)

            subbank = bank if full else replace(bank, **{
                k: subset(v) for k, v in vars(bank).items() if isinstance(v, Tensor)})
            subedges = edges
            if edges is not None and not full:
                subedges = EdgeBank(subset(edges.endpoints), subset(edges.live), subset(edges.version),
                                    {k: subset(v) for k, v in edges.params.items()})
            at = (active // q, tick[active])
            updated, changed, diag = self.topology.revise(
                subbank, subedges, *(x[at] for x in events), {k: subset(v) for k, v in memory.items()})
            if full:
                edges = updated
            elif updated is not None:
                def merge(original, before, after):
                    return original if before is after else original.index_copy(0, active, after)

                edges = EdgeBank(
                    merge(edges.endpoints, subedges.endpoints, updated.endpoints),
                    merge(edges.live, subedges.live, updated.live),
                    merge(edges.version, subedges.version, updated.version),
                    {k: merge(edges.params[k], subedges.params[k], v) for k, v in updated.params.items()})
            changes.append(changed.new_full((n * q, changed.size(1)), -1).index_copy(0, active, changed))
            for key, value in diag.items():
                if isinstance(value, Tensor):
                    diagnostics[key] = diagnostics.get(key, 0) + value.detach().sum()
        return edges, torch.cat(changes, 1), diagnostics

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
        # The public edit and question window stays with the host on KV
        # swaps. Never let an unpaid archive token enter the syntax reader.
        prompt = None
        if batch.tokens is not None:
            ids = batch.tokens[rows[:, :, None], pos.clamp_min(0)]
            hidden = (pos < batch.archive_end[:, None, None]) | (ids >= syntax.NIBBLE)
            prompt = ids.masked_fill(hidden, -1).flatten(0, 1)

        events, event_pos, count, resets = self._event_stream(batch, h_ctrl, cut)
        memory, logits, gates, aux = self._write(events, count, resets)
        length = event_pos.size(1)
        logits, gates = logits[:, :length], gates[:, :length]
        events = tuple(x[:, :length] for x in events)
        eligible = event_pos >= 0
        writes = (gates != 0).any(-1) & eligible
        effective_writes = (gates.detach().float().abs().amax(-1) > 1e-4) & eligible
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
            redacted = neutral[:, :0]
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
        sketch = None
        if self.use_address_sketch and tokens is not None and capacity:
            sketch = _address_sketch(tokens, complete, visible, ordinal, torch.where(unit_pages, end, end // page),
                                     flat=isinstance(self.topology, _Directory) and self.topology.flat)
        archive = _Archive(bank, complete, raw[:, :capacity * page], redacted, tokens,
                           visible, leaf, ordinal, sketch)
        aux = aux + loss

        # The revision hook receives the causal post-archive evidence at this
        # cut, and can only revise its own ledger row.
        if type(self.topology) is _Directory:
            edit = batch.valid.new_empty(n, q, 0)
        else:
            edit = ((event_pos[:, None] >= batch.archive_end[:, None, None])
                    & (event_pos[:, None] < cut[..., None]))
            if batch.tokens is not None and length:
                committed = _revision_mask(batch.tokens).gather(1, event_pos.clamp_min(0))
                edit &= committed[:, None]
        edges, changed, diag = self._revise_events(bank, edges, memory, events, edit)
        if edges is not None and prompt is not None:
            edges = _with_links(edges, _relation_links(prompt))
        edited = (changed >= 0).sum(1)
        layout = f"MEIS-v3/{type(self.topology).__name__}/{cfg.page}/{cfg.state_dim}/{self.flat_mode}"
        state = Snapshot(layout, batch.cut, bank.ids, memory, edges, epochs + edited.view(n, q))
        totals = {k: cut.new_zeros(()) for k in REQUIRED_TOTAL_KEYS}
        peaks = {k: cut.new_zeros(()) for k in REQUIRED_PEAK_KEYS}
        extra = {k: value.detach().float().mean() for k, value in diag.items()
                 if isinstance(value, Tensor) and value.numel()}
        if edges is not None and "postings_overflow" in edges.params:
            # This is a property of the index, independent of edit count.
            # The metrics accumulator weights batch means by valid queries.
            extra["postings_overflow"] = edges.params["postings_overflow"].sum() / batch.valid.sum().clamp_min(1)
        extra["gate_mean"] = (gates.detach().float() * eligible[..., None]).sum() / (
            eligible.sum().clamp_min(1) * gates.size(-1))
        inspected = int(diag.get("inspected_nodes", 0))
        per_query_rev_width = min(inspected, cfg.edge_proposals) if inspected > 0 else 0
        peaks["joint_route"] = cut.new_tensor(per_query_rev_width)
        totals.update(queries=batch.valid.sum(), eligible=eligible.sum(), writes=writes.sum(),
                      effective_writes_1e4=effective_writes.sum(),
                      token_reads=cut.clamp_max(window).sum(), edited=edited.sum(),
                      revision_population=edit.sum(), inspected=edit.sum() + inspected)
        extra["effective_write_rate_1e4"] = totals["effective_writes_1e4"] / totals["eligible"].clamp_min(1)
        bank_bytes = _nbytes(*vars(bank).values(), archive.payload, redacted, complete, visible, leaf, ordinal)
        if tokens is not None:
            bank_bytes += _nbytes(tokens)
        if sketch is not None:
            bank_bytes += _nbytes(sketch)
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

    def _candidates(self, archive, state, rows, node, path_q, visited, hops, path_err, path_gain, price,
                    address=None):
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
        # Reserve a separate purchase slot on multi-page gateway paths.
        # Even a proposer exposing an edge in slot zero retains that edge.
        continuation = (kinds == Kind.EDGE) & (self.cfg.top_pages > 1)
        if self.cfg.top_pages > 1 and visited.size(1) > 1 and (state.edges is not None or at_leaf.any()):
            def prepend(x, value=0):
                return F.pad(x, (0, 0) * (x.ndim - 2) + (1, 0), value=value)

            dep = slate.provenance
            dep = DependencyStamp(prepend(dep.ids, -1), prepend(dep.versions),
                                  prepend(dep.valid), prepend(dep.overflow))
            dep.ids[:, 0, 0] = bank.ids[rows, node]
            dep.valid[:, 0, 0] = insert
            slate = replace(slate, valid=prepend(slate.valid), features=prepend(slate.features),
                            score_bias=prepend(slate.score_bias), provenance=dep,
                            edge_params={k: prepend(v) for k, v in slate.edge_params.items()})
            target, kinds, ids = prepend(target, -1), prepend(kinds), prepend(ids, -1)
            continuation = prepend(continuation)
        first = insert[:, None] & (torch.arange(ids.size(1), device=ids.device) == 0)
        target = torch.where(first | (kinds == Kind.STOP), node[:, None], target)
        kinds = torch.where(first, int(Kind.LEAF), kinds)
        # An edge landing on a leaf must offer the same key scale as descent.
        leaf_key = bank.key[rows, node, None]
        if hasattr(self.topology, "key_scale"):
            leaf_key = leaf_key * self.topology.key_scale
        slate = replace(slate, ids=torch.where(first, node[:, None], ids),
                        valid=(slate.valid & (~at_leaf[:, None] | continuation)) | first,
                        features=torch.where(first[..., None], leaf_key, slate.features),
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
        if eps is None:
            eps = torch.zeros_like(slate.score_bias)
        if lip is None:
            lip = torch.ones_like(eps)
        # Answers traverse the selected path in reverse. Outer gains amplify
        # the next donor's residual, while descent leaves both values intact.
        offset, gain = path_err[:, None], path_gain[:, None]
        next_err, next_gain = reverse_bound(offset, gain, eps.reshape_as(ids).float(),
                                            lip.reshape_as(ids).float())
        next_err = torch.where(edge, next_err, offset)
        next_gain = torch.where(edge, next_gain, gain)
        over_budget = ~(next_err <= getattr(self.topology, "err_budget", 1.5))
        cycle = (target[..., None] == visited[:, None]).any(-1)
        exhausted = hops[:, None] >= self.cfg.max_hops
        # M2 may already have masked a local bound failure. Count each
        # offered edge once, giving cycle and hop limits precedence.
        local = params.get("lip_truncated", torch.zeros_like(valid)).bool()
        offered = edge & (valid | local)
        blocked = offered & (cycle | exhausted | over_budget | local)
        truncated = dict(trunc_cycle=(offered & cycle).sum(),
                         trunc_hops=(offered & ~cycle & exhausted).sum(),
                         trunc_err=(blocked & ~cycle & ~exhausted).sum())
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
        if address is not None:
            # Look up just the two bits for each candidate, using the host
            # question even when the archive comes from a KV interchange.
            match = archive.address_sketch[rows[:, None, None], target[..., None], address[rows, None]].all(-1)
            vertical = (kinds == Kind.CHILD) | (kinds == Kind.LEAF)
            if self.stop_cost > 0:
                vertical = vertical | (kinds == Kind.STOP)
            scores = scores + (vertical & match).to(scores.dtype) * 8.0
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

        # Count all scores for each request before pruning peer destinations.
        scored_peak = torch.zeros_like(active).index_add_(0, inverse, valid.sum(dim=1)).amax()
        if width > 1 and self.cfg.top_pages > 1 and state.edges is not None:
            # A peer already being expanded cannot add a new destination.
            # Compare only against this query's bounded beam of live parents.
            frontier = pack(node[:, None].masked_fill(~valid.any(1, keepdim=True), -1), -1)
            redundant = (target[..., None] == frontier[inverse, None]).any(-1)
            valid = valid & ~(edge & redundant)
        dep = slate.provenance
        stamp = DependencyStamp(pack(dep.ids, -1), pack(dep.versions), pack(dep.valid), pack(dep.overflow))
        joined = Slate(pack(stable, -1), pack(kinds), pack(valid), pack(slate.features), pack(cost),
                       {k: pack(v) for k, v in slate.edge_params.items()}, stamp, pack(slate.score_bias))
        parent = pack(path[:, None].expand_as(ids))
        return (active, joined, pack(scores), pack(tq), parent, pack(target), pack(next_err), pack(next_gain),
                aux, truncated, ids.numel(), scored_peak)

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
        # The no-share ablation keeps the joint budget but makes each
        # request pay for and fetch its own physical attachment.
        owners = groups if getattr(self.views, "share_reads", True) else torch.arange(
            len(groups), device=groups.device)
        return sequence, groups, budget, price, owners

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
        sequence, groups, budget, price, owners = pricing
        address = _query_address(batch, prompt, sequence) if archive.address_sketch is not None else None
        spent = torch.zeros_like(budget)
        paid = groups.new_empty(0)
        rows = requests
        span = bank.span[rows, :, 1] - bank.span[rows, :, 0]
        node = span.masked_fill(~archive.visible[rows], -1).argmax(1)
        path_q = remapped
        visited = node[:, None]
        hops = torch.zeros_like(node)
        path_err = q.new_zeros(len(rows), dtype=torch.float32)
        path_gain = torch.ones_like(path_err)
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
            (active, slate, scores, tq, parent, targets, next_err, next_gain,
             loss, blocked, physical, scored_peak) = self._candidates(
                archive, state, rows, node, path_q, visited, hops, path_err, path_gain, price, address)
            aux = aux + loss
            valid, kinds = slate.valid, slate.kinds
            peaks["joint_route"] = torch.maximum(
                peaks["joint_route"], torch.maximum(scored_peak, valid.sum(dim=1).amax()))
            if cfg.top_pages > 1 and (depth > 1 or state.edges is not None):
                # Keep the highest scoring path to each node. Stops are
                # separate purchases and an attached leaf cannot be rebought.
                leaf = valid & (kinds == Kind.LEAF)
                attached = (slate.ids[..., None] == pages[active, None]).any(-1)
                rank = scores.argsort(dim=1, descending=True, stable=True)
                route = valid & (kinds != Kind.STOP)
                offers = targets.masked_fill(~route, -1).gather(1, rank)
                ordered, order = offers.sort(dim=1, stable=True)
                repeat = F.pad(ordered[:, 1:] == ordered[:, :-1], (1, 0))
                duplicate = torch.zeros_like(leaf).scatter_(1, rank.gather(1, order), repeat)
                valid = valid & ~((leaf & attached) | (route & duplicate))
                slate = replace(slate, valid=valid)
            last_step[active] = depth
            remaining = budget[active] - spent[groups[active]]
            # A shared page or summary may be reached at different depths.
            # Keep physical pages and public stops in disjoint namespaces.
            terminal = (kinds == Kind.LEAF) | (kinds == Kind.STOP)
            page_count = archive.complete.size(1)
            item = torch.where(kinds == Kind.STOP, targets + page_count, slate.ids)
            item = item + owners[active, None] * (page_count + bank.ids.size(1))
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
            if cfg.top_pages > 1:
                # Even with sharing, one view cannot attach to more
                # distinct pages than its entire group can afford.
                next_count = cfg.top_pages - left + take.sum(1, keepdim=True) + 1
                keep &= (next_count * price[active] <= budget[active]).all(1, keepdim=True)
            if depth >= limit:
                blocked["trunc_depth_fuse"] = keep.sum()
                keep = torch.zeros_like(keep)
            chosen = take | keep | (chosen & stop)
            if "first_edge" in telemetry.extra:
                # Record only hops surviving the allocator, beam and depth caps.
                # Packed parent and target pointers are local to the ledger in
                # both M2 and M4, even when the trace exposes stable span IDs.
                first_edge = telemetry.extra["first_edge"]
                hop = chosen & (kind == Kind.EDGE) & (first_edge[active, None] < 0)
                r, j = (hop & (hop.long().cumsum(1) == 1)).nonzero(as_tuple=True)
                pick = (r, idx[r, j])
                request, recipient, donor = active[r], node[parent[pick]], targets[pick]
                edges = state.edges
                matches = edges.live[request, recipient] & (
                    edges.endpoints[request, recipient, :, 0] == donor[:, None])
                slot = matches.long().argmax(1)
                first_edge[request] = (recipient * matches.size(1) + slot).masked_fill(~matches.any(1), -1)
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
                if self.stop_cost > 0:
                    stop_ok = feasible & (kinds == Kind.STOP)
                    other_ok = feasible & (kinds != Kind.STOP)
                    both = stop_ok.any(-1) & other_ok.any(-1)
                    if both.any():
                        non_stop_prob = (soft * (kinds != Kind.STOP).to(soft.dtype)).sum(-1)
                        aux = aux + self.stop_cost * non_stop_prob[both].mean()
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
            for reason, count in blocked.items():
                totals["truncations"] += count
                telemetry.extra[reason] = telemetry.extra.get(reason, 0) + count
            totals["edge_scores"] += (valid & (kinds == Kind.EDGE)).sum()
            totals["node_scores"] += (valid & (kinds != Kind.EDGE)).sum() + failed.sum()
            totals["padded_scores"] += physical - valid.sum()
            totals["read_bytes"] += valid.sum() * (cfg.state_dim * slate.features.element_size())
            if address is not None:
                totals["read_bytes"] += 2 * physical * archive.address_sketch.element_size()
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
            if self.training and "standalone_peer" in slate.edge_params:
                # Direct donor scores bypass transport. Extend the soft
                # training path to unchosen peer queries so transport can
                # learn from subsequent decisions even before a peer wins.
                peer = slate.edge_params["standalone_peer"] & feasible & (kinds == Kind.EDGE) & ~selected
                weight = soft.detach().masked_fill(~peer, 0)
                transported = (weight[..., None] * tq).sum(1)
                path_q = path_q + (transported - transported.detach())[next_row].to(path_q.dtype)
            visited = torch.cat((visited[previous], node[:, None]), 1)
            hops = hops[previous] + (kinds[pick] == Kind.EDGE).long()
            path_err = next_err[pick]
            path_gain = next_gain[pick]

        peaks["steps"] = peaks["steps"].clamp_min(depth)
        if self.use_reopen:
            old = torch.zeros_like(q).index_copy(0, requests, conditioned)
            new = torch.zeros_like(q).index_copy(0, requests, remapped)
            corrections.extend(self._reopen(archive, pages, old, new, last_step, telemetry, pricing, spent, address))
        feature = self.views.adapt(remapped + evidence[requests], goals[requests], pref[requests])
        tail = None if prompt is None else prompt[requests]
        feature, copy, available, observed, record_page = self._gather(
            archive, pages[requests], feature, owners[requests], sequence[requests], telemetry,
            tail, budget_groups=groups[requests] if owners is not groups else None)
        # Slot zero is shared. Mix distributions so the public vocabulary
        # cannot veto a byte. No payload means a purely public prediction.
        public = self.public(feature)
        if observed is not None and tail is not None and tail.size(1) >= 4:
            links = None if state.edges is None else state.edges.params.get("relation_links")
            if links is not None:
                links = links.flatten(1, 2)[requests, :2]
            residual = _public_observations(observed, pages[requests], tail, links, goals[requests], cfg.n_classes)
            public = public + (self.observation_gain * residual).to(public.dtype)
        mode = self.mode_gate(feature)
        if self.training or archive.tokens is None:
            mixed = torch.logaddexp(F.logsigmoid(-mode.float()) + public.float().log_softmax(-1),
                                    F.logsigmoid(mode.float()) + copy[:, 0].float().log_softmax(-1))
            first = torch.where(available, mixed.to(public.dtype), public)
        else:
            # Weight the two actions by their answer lengths, as in the
            # per-slot training loss. A scalar decision has no copy tail.
            use_copy = available & (mode + math.log(cfg.n_slots) >= 0)
            first = torch.where(use_copy, copy[:, 0], public)
            if rounds is not None:
                telemetry.extra["paid_pages"][requests] = pages[requests]
                telemetry.extra["type_private"][requests] = use_copy[:, 0]
                telemetry.extra["record_page"][requests] = record_page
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
            _, _, _, price, owners = pricing
            at = (chosen & (kind == Kind.LEAF)).nonzero(as_tuple=True)
            page = ids[at]
            key = owners[at[0]] * (page.max() + 1) + page
            cost[at] = price[at[0]] * ~_duplicate_purchases(key)[:, None]
        return Trace(*(x.unflatten(0, (n, q)) for x in (ids, kind, valid, scores, chosen, cost)))

    @torch.no_grad()
    def _reopen(self, archive, pages, old, new, last_step, telemetry, pricing, spent, address=None):
        """Certify the linear page winner only. No decoder result is reused."""
        if isinstance(self.geometry, _Geometry):
            old, new = self.geometry.q_proj(old), self.geometry.q_proj(new)
        totals, peaks, extra = telemetry.totals, telemetry.peaks, telemetry.extra
        for name in ("reopened_count", "exact_fallback", "certified", "bound_count", "queue_count"):
            extra.setdefault(name, pages.new_zeros(()))
        corrections = []
        _, groups, budget, price, owners = pricing
        for row in (pages[:, 0] >= 0).nonzero().flatten().tolist():
            allowed = archive.complete[row].nonzero().flatten()
            # A plug-in directory may store internal nodes before the leaves.
            bank = archive.bank
            leaves = archive.leaf[row] & archive.visible[row]
            spans = bank.span[row, leaves]
            order = spans[:, 0].argsort(stable=True)
            keys = bank.key[row, leaves][order]
            priors = keys.new_zeros(len(keys))
            if address is not None:
                match = archive.address_sketch[row, :, address[row]].all(-1)
                priors = match[leaves][order].to(keys.dtype) * 8.0
            if keys.size(0) != allowed.numel():
                raise ValueError("reopening needs one fixed address per eligible page")
            group = groups[row]
            bought = pages[owners == owners[row]]
            shared = (bought == pages[row, 0]).sum() > 1
            if shared and (spent[group] + price[row] > budget[row]).any():
                # Replacing only this attachment would require a new page.
                feasible = torch.isin(allowed, bought)
                keys, allowed, priors = keys[feasible], allowed[feasible], priors[feasible]
            incumbent = (allowed == pages[row, 0]).nonzero().item()
            result = certify_or_reopen(
                keys, priors, old[row].double(), new[row].double() - old[row].double(), incumbent,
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

    def _record_weights(self, public_ids, pages, scores, public_scores):
        """Choose a DETAIL position jointly, before reading any payload identity."""
        cfg = self.cfg
        n, slots, length = scores.shape
        stride = 1 if cfg.vocab_size >= syntax.BYTE + 256 else 2
        marker = torch.arange(length, device=scores.device)
        byte = marker[None, :] + 1 + stride * torch.arange(slots, device=scores.device)[:, None]
        pos = byte.clamp_max(length - 1)[None].expand(n, -1, -1)
        # -2 represents a redacted position. A record cannot cross pages.
        legal = (public_ids.flatten(1) == syntax.DETAIL) & (marker % cfg.page + slots * stride < cfg.page)
        for delta in range(stride):
            legal &= (public_ids.flatten(1)[:, (byte + delta).clamp_max(length - 1)] == -2).all(1)
        score = scores.float().gather(2, pos).mean(1) + public_scores[:, 0].float()
        winner = score.masked_fill(~legal, -torch.inf).argmax(1, keepdim=True)
        ok = legal.any(1, keepdim=True)
        selected = pages.gather(1, winner // cfg.page).masked_fill(~ok, -1)
        if self.training:
            mass = _masked_softmax(score, legal)
        else:
            mass = torch.zeros_like(score).scatter(1, winner, ok.float())
        weights = torch.zeros_like(scores, dtype=torch.float32).scatter_add(
            2, pos, mass[:, None].expand_as(pos))
        return weights, selected[:, 0]

    def _gather(self, archive, pages, feature, owners, sequence, telemetry, prompt, *, budget_groups=None):
        cfg = self.cfg
        record_page = pages.new_full((len(pages),), -1)
        rows, rank = (pages >= 0).nonzero(as_tuple=True)
        if not rows.numel():
            return (feature, feature.new_zeros(len(pages), cfg.n_slots, cfg.n_classes),
                    pages.new_zeros(len(pages), 1, dtype=torch.bool), None, record_page)
        reads = torch.stack((sequence[rows], owners[rows], pages[rows, rank]), 1)
        unique, attachment = torch.unique(reads, dim=0, return_inverse=True)
        # Shared reads already use the (sequence, cut, group) namespace.
        # In no-share mode the same group-page can be fetched by several owners.
        distinct = len(unique)
        if budget_groups is not None:
            distinct = torch.unique(budget_groups[rows] * archive.complete.size(1) + pages[rows, rank]).numel()
        telemetry.extra["leaf_attachments"] += len(rows)
        telemetry.extra["distinct_group_pages"] += distinct
        telemetry.extra["fetched_pages"] += len(unique)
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
        private = mask if tokens is None else tokens.flatten(1) >= syntax.NIBBLE
        public = mask if tokens is None else mask & ~private
        values = attach(raw).flatten(1, 2)
        public_scores = (self.public_q(feature)[:, None] @ k.mT) / math.sqrt(cfg.state_dim)
        public_weights = _masked_softmax(public_scores, public[:, None])
        safe = values.masked_fill(~public[..., None], 0)
        feature = feature + self.public_value((public_weights @ safe).squeeze(1))
        public_ids = None if tokens is None else tokens.masked_fill(~public.view_as(tokens), -2)
        if public_ids is not None and prompt is not None and prompt.size(1) >= 2:
            # A shared public bigram is evidence of a matching record.
            # Never match a redacted token, padding, or a pair across pages.
            same = prompt[:, -4:, None, None] == public_ids[:, None]
            match = (same[:, 1:, :, 1:] & same[:, :-1, :, :-1]).any((1, 2, 3))
            feature = feature + match[:, None] * self.match_bias.to(feature.dtype)

        slot_q = self.slot + 0.1 * self.slot_bias(feature)[:, None]
        scores = (slot_q.to(k.dtype) @ k.mT) / math.sqrt(cfg.state_dim)
        weights = _masked_softmax(scores, private[:, None])
        available = private.any(1, keepdim=True)
        if tokens is not None:
            joint, record_page = self._record_weights(public_ids, pages, scores, public_scores)
            # Retain the learned single-page reader for legacy unmarked inputs.
            if cfg.top_pages == 1:
                weights = torch.where((record_page >= 0)[:, None, None], joint, weights.float())
            else:
                weights, available = joint, (record_page >= 0)[:, None]
        remote = weights.to(values.dtype) @ values
        if tokens is None:
            copy = self.copy_proj(self.copy(remote))
        else:
            # No learned value residual can change a selected record's bytes.
            remote = remote.masked_fill((record_page >= 0)[:, None, None], 0)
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
        return feature, copy, available, public_ids, record_page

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
                    if prompt(before) is None or prompt(before) != prompt(after):
                        # A different multi-view prompt needs a fresh read.
                        # Keep it in its own round so changing a future prompt
                        # cannot change the GEMM shape at the earlier cut.
                        if len(current) > 1:
                            cold[current] = False
                            chain.append((None, current, (), None, False))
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
        for key in ("trunc_cycle", "trunc_hops", "trunc_err", "trunc_depth_fuse",
                    "leaf_attachments", "distinct_group_pages", "fetched_pages"):
            telemetry.extra[key] = batch.cut.new_zeros(())
        observations = return_trace and not self.training and archive.tokens is not None
        if observations:
            telemetry.extra.update(paid_pages=batch.cut.new_full((n * q, self.cfg.top_pages), -1),
                                   type_private=batch.valid.new_zeros(n * q),
                                   record_page=batch.cut.new_full((n * q,), -1))
            if state.edges is not None and state.edges.live.size(-1):
                telemetry.extra["first_edge"] = batch.cut.new_full((n * q,), -1)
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
                    if previous is None:
                        values, loss = evaluate(current)
                        logits = logits.index_copy(0, current, values)
                        aux = aux + loss
                        continue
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
        if observations:
            for key in ("paid_pages", "type_private", "record_page"):
                telemetry.extra[key] = telemetry.extra[key][source].unflatten(0, (n, q))
            if "first_edge" in telemetry.extra:
                telemetry.extra["first_edge"] = telemetry.extra["first_edge"].view(n, q)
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
    def compute_physical_edge_drop(self, host: PublicBatch) -> Mapping[str, Tensor] | None:
        """Replay R3 reads with the first traversed edge removed, then with all edges off."""
        training = self.training
        try:
            self.eval()
            h = self._prefill(host)
            edges = h.state.edges
            if edges is None or not edges.live.size(-1):
                return None

            def read(live, trace):
                # Change physical eligibility only. Logical permissions, fitted
                # maps, revisions, memory and the archive stay with the host.
                state = replace(h.state, edges=replace(edges, live=live))
                result = self._read(host, h, h.archive, state, return_trace=trace)
                return result.logits[:, :, 0].argmax(-1), result.telemetry.extra

            before, base = read(edges.live, True)
            first = base["first_edge"]
            rows = (first.flatten() >= 0).nonzero().flatten()
            index = first.flatten()[rows]
            live = edges.live.clone()
            degree = live.size(-1)
            live[rows, index // degree, index % degree] = False
            after, dropped = read(live, True)
            all_off, _ = read(torch.zeros_like(live), False)
            paid = base["paid_pages"].sort(-1).values
            changed = paid.ne(dropped["paid_pages"].sort(-1).values).any(-1)
            return dict(before=before, after=after, all_off=all_off, has_hop=first >= 0,
                        paid_changed=changed)
        finally:
            self.train(training)

    @torch.no_grad()
    def compute_edge_single(self, host: PublicBatch) -> Mapping[str, Tensor] | None:
        """Replay the host twice, changing just one logical permission per replay."""
        training = self.training
        try:
            self.eval()
            h = self._prefill(host)
            if h.state.edges is None or "relation_links" not in h.state.edges.params:
                return None
            results = {}
            for slot, name in enumerate(("ab", "be")):
                state = _snapshot(h.state)
                links = state.edges.params["relation_links"].flatten(1, 2)
                if slot < links.size(1):
                    permission = links[:, slot, 2]
                    permission.copy_(torch.where(permission >= 0, 1 - permission, permission))
                # All dependent anchors and revisions are recomputed at read
                # time, using only this ledger and the host's paid records.
                results[name] = self._read(host, h, h.archive, state).logits
            return results
        finally:
            self.train(training)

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

    @torch.no_grad()
    def prepare_direct_frozen_space(self) -> None:
        """Initialize the built-in routing projections in the frozen address frame."""
        if isinstance(self.topology, _Directory):
            if not self.topology.flat:
                self.topology.normalize_interior_keys = True
            nn.init.eye_(self.topology.key.weight)
        if isinstance(self.geometry, _Geometry):
            nn.init.eye_(self.geometry.q_proj.weight)
        if isinstance(self.views, _Views):
            nn.init.eye_(self.views.conditioner.weight)  # Trailing preference columns are zero.
            self.views.conditioner.bias.zero_()
            self.views.goals.weight.zero_()

    def forward_preencoded(
        self, batch: PublicBatch, query: Tensor, pages: Tensor, *, return_trace: bool = False,
    ) -> ForwardResult:
        """Route already-remapped queries over public page descriptors, without a payload read."""
        from types import SimpleNamespace

        batch.check_shapes()
        n, q = batch.cut.shape
        cfg, device = self.cfg, batch.cut.device
        if query.shape != (n, q, cfg.state_dim):
            raise ValueError("expected query [N, Q, state_dim]")
        if pages.ndim != 3 or pages.size(0) != n or pages.size(-1) != cfg.state_dim:
            raise ValueError("expected pages [N, P, state_dim]")

        # Mask before indexing so no parent can include a future or excluded sibling.
        page = cfg.page
        capacity = max(0, min(pages.size(1), int(batch.archive_end.max()) // page))
        p = max(1, capacity)
        length = batch.frozen.writer.size(1) if batch.frozen is not None else batch.tokens.size(1)
        cut = batch.cut.clamp(0, length).masked_fill(~batch.valid, 0)
        valid_end = torch.minimum(cut, batch.archive_end[:, None])
        complete = (torch.arange(p, device=device) + 1) * page <= valid_end[..., None]
        if batch.frozen is not None:
            barred = batch.frozen.excluded[:, :p]
            complete = complete & ~F.pad(barred, (0, p - barred.size(1)), value=True)[:, None]
        if not capacity:
            pages = pages.new_zeros(n, 1, cfg.state_dim)
            complete = torch.zeros_like(complete)
        complete = complete.flatten(0, 1)
        expanded = pages[:, None, :p].expand(-1, q, -1, -1).flatten(0, 1)
        bank, edges, topo_aux = self.topology.index(expanded.masked_fill(~complete[..., None], 0), complete)

        # As in _prefill, enforce physical visibility for both page and token span plugins.
        start, end = bank.span.unbind(-1)
        leaf = (bank.children < 0).all(-1)
        unit_pages = (leaf & (bank.ids >= 0) & (end - start == 1)).any(1, keepdim=True)
        ordinal = torch.where(unit_pages, start, start // page)
        visible = (bank.ids >= 0) & (start >= 0) & (end > start)
        visible &= torch.where(unit_pages, end * page, end) <= valid_end.reshape(-1, 1)
        visible &= complete.any(-1, keepdim=True)
        visible &= ~leaf | ((ordinal < p) & complete.gather(1, ordinal.clamp(0, p - 1)))
        empty = pages.new_empty(n, 0, cfg.width)
        archive = _Archive(bank, complete, empty, empty, None, visible, leaf, ordinal)
        state = Snapshot("direct-frozen", batch.cut, bank.ids, {}, edges, torch.zeros_like(cut))

        totals = {k: cut.new_zeros(()) for k in REQUIRED_TOTAL_KEYS}
        peaks = {k: cut.new_zeros(()) for k in REQUIRED_PEAK_KEYS}
        extra = {k: cut.new_zeros(()) for k in (
            "trunc_cycle", "trunc_hops", "trunc_err", "trunc_depth_fuse",
            "leaf_attachments", "distinct_group_pages", "fetched_pages",
        )}
        totals["queries"] = batch.valid.sum()
        size = _nbytes(*vars(bank).values(), complete, visible, leaf, ordinal, state.versions)
        if edges is not None:
            size += _nbytes(edges.endpoints, edges.live, edges.version, *edges.params.values())
            if "postings_overflow" in edges.params:
                extra["postings_overflow"] = edges.params["postings_overflow"].sum() / totals["queries"].clamp_min(1)
        totals["build_bytes"] = peaks["persistent_bytes"] = cut.new_tensor(size)
        telemetry = Telemetry(totals, peaks, extra)

        # _route owns beam pruning, resource charges and telemetry. Give it call-local
        # no-op read hooks so the executor and its registered modules never change.
        def no_read(archive, selected, feature, *args, **kwargs):
            zero = feature.new_zeros(len(feature), 1)
            return zero, zero[:, None], zero.bool(), None, None

        router = SimpleNamespace(
            cfg=cfg, training=self.training, views=self.views, _candidates=self._candidates,
            use_reopen=self.use_reopen, _reopen=self._reopen, stop_cost=0.0,
            memory=SimpleNamespace(remap=lambda state, conditioned, context: (conditioned, {})),
            _gather=no_read, public=nn.Identity(), mode_gate=nn.Identity(),
        )
        requests = batch.valid.flatten().nonzero().flatten()
        rounds, corrections = [] if return_trace else None, []
        pricing = self._pricing(batch)
        _, route_aux = HegelKVExecutor._route(
            router, batch, archive, state, requests, query.flatten(0, 1), None,
            telemetry, rounds, corrections, None, pricing)
        trace = self._trace(rounds, batch, corrections, pricing) if return_trace else None
        logits = query.new_zeros(n, q, cfg.n_slots, cfg.n_classes)
        return ForwardResult(logits, trace, None, None, topo_aux + route_aux, telemetry)
