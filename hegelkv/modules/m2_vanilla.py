"""Boundary-driven semantic merges with a bounded, vertical-only directory."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hegelkv.interface import Config, DependencyStamp, EdgeBank, Kind, NodeBank, Slate

ROLE = "topology"


@dataclass(frozen=True)
class _TreeBank(NodeBank):
    """Keep routing decisions with their immutable bank, including the soft path."""

    can_stop: Tensor
    split: Tensor


def _compact(
    spans: list[Tensor], children: list[Tensor], stops: list[Tensor]
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Pack each row with the root at zero and unambiguous child pointers."""
    span = torch.cat(spans, 1)
    start, end = span.unbind(-1)
    live = start >= 0
    size = live.sum(1, keepdim=True)
    # Route supervision decodes these triangular span IDs. The executor also
    # accepts local pointers, so reserve each in-range ID for its own node.
    # Zero is safe for the root because no child can point back to the root.
    ids = (end * (end - 1) // 2 + start).masked_fill(~live, -1)
    rank = ids.masked_fill((ids <= 0) | (ids >= size), -1)
    rank.masked_fill_(live & (live.cumsum(1) == size), 0)
    order = span.new_full((span.size(0), max(1, int(size.max()))), -1)
    row, old = (rank >= 0).nonzero(as_tuple=True)
    order[row, rank[row, old]] = old

    # Pair the remaining nodes and free slots in row-major order.
    slots = torch.arange(order.size(1), device=span.device)
    row, old = (live & (rank < 0)).nonzero(as_tuple=True)
    _, free = ((order < 0) & (slots < size)).nonzero(as_tuple=True)
    rank[row, old] = free
    order[row, free] = old
    rows = torch.arange(span.size(0), device=span.device)[:, None]
    ids = ids[rows, order].masked_fill(order < 0, -1)
    span = span[rows, order].masked_fill(order[..., None] < 0, 0)
    stop = torch.cat(stops, 1)[rows, order] & (order >= 0)
    kids = torch.cat(children, 1)[rows, order]
    kids = rank[rows[..., None], kids].masked_fill((kids < 0) | (order[..., None] < 0), -1)
    return ids, span, kids, stop


class DynamicVertTree(nn.Module):
    """Page spans are half-open. Slot zero is the root, or padding for an empty row."""

    def __init__(
        self, cfg: Config, *, force_uniform: bool = False, allow_stop: bool = True
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.force_uniform = force_uniform
        self.allow_stop = allow_stop
        d = cfg.state_dim
        self.boundary_net = nn.Linear(2 * d + 1, 1)
        self.merge_gate = nn.Linear(2, 1)
        self.key_proj = nn.Linear(d, d, bias=False)
        self.role_proj = nn.Linear(d, cfg.roles * max(4, d // cfg.roles), bias=False)
        self.query_proj = nn.Linear(d, d, bias=False)
        # Start from angular change and positive dispersion weights. Identical
        # and opposite pages then have predictable cuts even before training.
        with torch.no_grad():
            self.boundary_net.weight.zero_()
            self.boundary_net.weight[0, -1] = -0.5
            self.boundary_net.bias.fill_(0.5)
            self.merge_gate.weight.fill_(1.0)
            self.merge_gate.bias.fill_(-0.8)

    def _signals(self, pages: Tensor, keys: Tensor, complete: Tensor) -> Tensor:
        left = F.pad(pages[:, :-1], (0, 0, 1, 0))
        adjacent = complete & F.pad(complete[:, :-1], (1, 0))
        cosine = F.cosine_similarity(pages, left, dim=-1, eps=1e-6)
        boundary = self.boundary_net(torch.cat((pages, pages - left, cosine[..., None]), -1))
        # Disagreement in the learned address space complements raw dispersion.
        delta = keys - F.pad(keys[:, :-1], (0, 0, 1, 0))
        disagreement = delta.norm(dim=-1) * 0.5
        signals = torch.stack((boundary.squeeze(-1), disagreement), -1)
        return signals.masked_fill(~adjacent[..., None], 0)

    def _split(
        self, signals: Tensor, start: Tensor, end: Tensor, variance: Tensor
    ) -> Tensor:
        # The midpoint is the junction of the two candidate children. A
        # single sharp transition must survive even in a 32-page span.
        row = torch.arange(signals.size(0), device=signals.device)[:, None]
        boundary, disagreement = signals[row, (start + end) // 2].unbind(-1)
        stats = torch.stack((variance.log1p(), disagreement), -1)
        logits = boundary + self.merge_gate(stats).squeeze(-1)
        return torch.sigmoid(logits / 0.5).masked_fill(end - start <= 1, 0)

    def _layout(
        self, pages: Tensor, complete: Tensor, signals: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Build bottom-up using (local index, start, end) at each live span's start."""
        n, p = complete.shape
        f = self.cfg.fanout
        pos = torch.arange(p, device=pages.device).expand(n, -1)
        active = torch.stack((pos, pos, pos + 1), -1).masked_fill(~complete[..., None], -1)
        spans = [active[..., 1:].clone()]
        children = [pos.new_full((n, p, f), -1)]
        stops = [torch.zeros_like(complete)]
        offset = p

        def add_level(span: Tensor, kids: Tensor, live: Tensor, semantic: bool) -> Tensor:
            nonlocal offset
            slots = offset + pos[:, :live.size(1)]
            offset += live.size(1)
            span = span.masked_fill(~live[..., None], -1)
            spans.append(span)
            children.append(F.pad(kids, (0, f - kids.size(-1)), value=-1))
            stops.append(live if semantic else torch.zeros_like(live))
            return torch.cat((slots[..., None], span), -1)

        # Rejected spans leave their children in place. A wider semantic merge
        # is possible only if every aligned child was itself accepted.
        arity = f if self.force_uniform else 2
        width = arity
        total = count = uncertainty = pages.new_zeros(())
        while width <= min(p, 32):
            groups = p // width
            blocks = active[:, :groups * width].unflatten(1, (groups, width))
            child_width = width // arity
            kids = blocks[:, :, ::child_width]
            eligible = ((kids[..., 2] - kids[..., 1]) == child_width).all(-1)
            start = pos[:, :groups] * width
            end = start + width
            merge = eligible
            if not self.force_uniform:
                data = pages[:, :groups * width].unflatten(1, (groups, width))
                variance = data.var(dim=2, correction=0).mean(-1)
                split = self._split(signals, start, end, variance)
                merge = eligible & (split < 0.5)
                total = total + (split * eligible).sum()
                count = count + eligible.sum()
                uncertainty = uncertainty + (split * (1 - split) * eligible).sum()
            parent = add_level(torch.stack((start, end), -1), kids[..., 0].clone(), merge, True)
            blocks.masked_fill_(merge[..., None, None], -1)
            blocks[:, :, 0] = torch.where(merge[..., None], parent, blocks[:, :, 0])
            width *= arity

        # Encourage confident decisions while penalizing collapse of the split rate.
        denom = count.clamp_min(1)
        aux = 0.01 * (((total - 0.25 * count) / denom).square() + 0.1 * uncertainty / denom)

        # Group neighboring slots, carrying singletons up without unary nodes.
        # Dense regions get the full directory even when no merge succeeded.
        while active.size(1) > 1:
            padded = F.pad(active, (0, 0, 0, -active.size(1) % f), value=-1)
            blocks = padded.reshape(n, -1, f, 3)
            kids, starts, ends = blocks.unbind(-1)
            join = (kids >= 0).sum(-1) > 1
            start = starts.masked_fill(kids < 0, p).amin(-1)
            span = torch.stack((start, ends.amax(-1)), -1)
            kids = kids.gather(-1, (kids < 0).long().argsort(dim=-1, stable=True))
            parent = add_level(span, kids, join, False)
            active = torch.where(join[..., None], parent, blocks.amax(2))

        return (*_compact(spans, children, stops), aux)

    def index(
        self, redacted_pages: Tensor, complete: Tensor
    ) -> tuple[_TreeBank, None, Tensor]:
        pages = redacted_pages.masked_fill(~complete[..., None], 0)
        keys = F.normalize(self.key_proj(pages), dim=-1, eps=1e-6)
        signals = self._signals(pages, keys, complete)
        ids, span, children, can_stop, aux = self._layout(pages, complete, signals)
        start, end = span.unbind(-1)

        # Pool the actual leaves, so a shallow summary and a singleton have
        # their respective page weights. Radii are RMS distances to the means.
        row = torch.arange(pages.size(0), device=pages.device)[:, None]

        def span_sum(x: Tensor) -> Tensor:
            prefix = F.pad(x.cumsum(1), (0, 0, 1, 0))
            return prefix[row, end] - prefix[row, start]

        # Widen before accumulating squared norms to avoid half overflow
        # and cancellation when extracting short spans late in the prefix.
        vectors = torch.stack((keys, pages), dim=2)
        if pages.device.type == "cpu":
            vectors = vectors.double()
        elif vectors.dtype in (torch.float16, torch.bfloat16):
            vectors = vectors.float()
        count = span_sum(complete[..., None]).clamp_min(1)
        sums = span_sum(vectors.flatten(2))
        means = (sums / count).unflatten(-1, (2, self.cfg.state_dim))
        key, summary = means.to(pages.dtype).unbind(2)
        squares = span_sum(vectors.square().sum(-1))
        spread = (squares / count - means.square().sum(-1)).clamp_min(0)
        spread = spread.masked_fill(count <= 1, 0)
        radius = spread.clamp_min(1e-12).sqrt().masked_fill(spread == 0, 0).to(pages.dtype)
        variance = (spread[..., 1] / self.cfg.state_dim).to(pages.dtype)
        split = self._split(signals, start, end, variance)
        roles = self.role_proj(summary).unflatten(-1, (self.cfg.roles, -1))
        bank = _TreeBank(ids, span, children, key, summary, roles, radius, can_stop, split)
        return bank, None, aux

    def propose(
        self, bank: _TreeBank, edges: EdgeBank | None, frontier: Tensor, q: Tensor
    ) -> Slate:
        row, node = frontier.unbind(1)
        target = bank.children[row, node]
        kinds = torch.full_like(target, Kind.CHILD)
        # A singleton tree has no parent from which to buy its only page.
        singleton = (node == 0) & (bank.ids[row, node] >= 0) & (target < 0).all(-1)
        target[:, 0] = torch.where(singleton, node, target[:, 0])
        kinds[:, 0].masked_fill_(singleton, Kind.LEAF)
        if self.allow_stop:
            stop = node.masked_fill(~bank.can_stop[row, node], -1)
            target = torch.cat((target, stop[:, None]), 1)
            kinds = F.pad(kinds, (0, 1), value=Kind.STOP)
        valid = target >= 0
        ids = bank.ids[row[:, None], target].masked_fill(~valid, -1)
        kinds.masked_fill_(~valid, Kind.PAD)

        key = bank.key[row[:, None], target]
        summary = bank.summary[row[:, None], target]
        features = (key + summary).masked_fill(~valid[..., None], 0)
        match = (self.query_proj(q)[:, None] * features).sum(-1) / self.cfg.state_dim**0.5
        split = bank.split[row, node, None]
        preference = torch.where(kinds == Kind.STOP, 1 - split, split)
        bias = (preference + (1 + preference) * match).masked_fill(~valid, 0)
        leaf = (bank.children[row[:, None], target] < 0).all(-1)
        terminal = valid & (leaf | (kinds == Kind.STOP))
        cost = terminal[..., None] * q.new_tensor([1.0, float(self.cfg.page)])
        stamp = DependencyStamp(
            ids=ids[..., None], versions=valid.long()[..., None], valid=valid[..., None],
            overflow=torch.zeros_like(valid),
        )
        # A singleton has no child pointers for stable-ID resolution. Route
        # directly to its local slot and preserve its span ID in the stamp.
        ids = torch.where(kinds == Kind.LEAF, target, ids)
        return Slate(ids, kinds, valid, features, cost, {}, stamp, bias)

    def revise(
        self, bank: NodeBank, edges: EdgeBank | None, event_k: Tensor, event_v: Tensor,
        event_ctx: Tensor, state: Mapping[str, Tensor],
    ) -> tuple[None, Tensor, dict[str, float]]:
        return None, bank.ids.new_full((bank.ids.size(0), 1), -1), {"lateral_edits": 0.0}


def build(cfg: Config, **kwargs) -> nn.Module:
    return DynamicVertTree(cfg, **kwargs)
