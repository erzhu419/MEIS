"""Adaptive public summaries and a bounded, editable answer-flow graph.

Nodes are packed bottom up, with the root last among each row's valid nodes.
Slate IDs are local traversal indices. Dependency IDs use stable page spans.
An edge lives at B, pulls queries back to A and returns public answers A -> B.
Only the executor can read a private payload.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import permutations
from typing import Mapping, NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hegelkv.interface import Config, DependencyStamp, EdgeBank, Kind, NodeBank, Slate

ROLE = "topology"

# Low bits identify the first page, then the span length. A directory
# and a reopenable semantic summary of the same span are different premises.
_DIRECTORY = 1 << 48
_NAMESPACE = 1 << 60
# Keep the derivative at a zero descriptor representable in half precision.
_NORM_FLOOR = 1e-4


@dataclass(frozen=True)
class _TreeBank(NodeBank):
    postable: Tensor  # [N, U] every page in the span is complete


@dataclass(frozen=True)
class _IndexedBank(_TreeBank):
    revision_candidates: Tensor  # [N, 8, K] local node indices for each structural hash


class _Level(NamedTuple):
    index: Tensor
    span: Tensor
    count: Tensor
    key: Tensor
    summary: Tensor
    route: Tensor  # Unnormalized descriptor, needed only while building the directory.
    radius: Tensor

    def take(self, indices: Tensor) -> _Level:
        rows = torch.arange(len(indices), device=indices.device)[:, None]
        return _Level(*(x[rows, indices] for x in self))


def _concat(levels: list[_Level]) -> _Level:
    return _Level(*(torch.cat(parts, 1) for parts in zip(*levels)))


def _pack(mask: Tensor, order: Tensor) -> Tensor:
    """Stable compacting permutation, with room for one empty sentinel."""
    width = max(1, int(mask.sum(1).max()))
    return order.masked_fill(~mask, torch.iinfo(torch.long).max).argsort(stable=True)[:, :width]


def _push(x: Tensor, u: Tensor, v: Tensor) -> Tensor:
    """Apply the identity plus a low-rank correction without forming a d x d map."""
    return x + (u * (v * x.unsqueeze(-1)).sum(-2, keepdim=True)).sum(-1)


class HegelWormholeTree(nn.Module):
    # The ledger uses the same public coordinates for queries, page keys
    # and edit keys. Keep that initialization for the edges-off control.
    lateral = True

    def __init__(
        self,
        cfg: Config,
        *,
        delta_transport: bool = True,
        edges_off: bool = False,
        shuffle_gauge: bool = False,
        shuffle_answer_gauge: bool = False,
        allow_stop: bool = True,
        err_budget: float = 1.5,
        exact_permutations: bool = False,
    ):
        super().__init__()
        self.cfg = cfg
        self.delta_transport = delta_transport
        self.edges_off = edges_off
        self.shuffle_gauge = shuffle_gauge
        self.shuffle_answer_gauge = shuffle_answer_gauge
        self.allow_stop = allow_stop
        self.err_budget = err_budget
        d, r = cfg.state_dim, cfg.roles
        self.key_scale = d**0.5
        h = self.slot_dim = max(4, d // r)
        self.rank = min(4, d)
        self.boundary = nn.Sequential(nn.Linear(2 * d + 1, d), nn.SiLU(), nn.Linear(d, 1))
        self.predictor = nn.Linear(d, d)
        self.split_weights = nn.Parameter(torch.tensor([1.5, 1.0]))
        self.split_bias = nn.Parameter(torch.tensor(0.65))
        self.residual = nn.Linear(d, d, bias=False)
        self.stop_guard = nn.Linear(2 * d + 2, 1)
        nn.init.constant_(self.stop_guard.bias, -2.0)
        self.role_proj = nn.Linear(d, r * h)
        self.sinkhorn_scorer = nn.Linear(h, h, bias=False)
        self.relation = nn.Sequential(nn.Linear(2 * d + h, d), nn.SiLU())
        self.input_gauge = nn.Linear(d, 2 * d)
        self.output_gauge = nn.Linear(d, (2 * self.rank + 1) * d)
        self.scope_guard = nn.Linear(d, 1)
        self.error_head = nn.Linear(d, 1)
        self.edge_bias = nn.Parameter(torch.tensor(-0.75))

        # Fixed hyperplanes keep lookup deterministic across interventions.
        sketch_dim = h + r * (r - 1) // 2
        self.register_buffer("planes", torch.randn(sketch_dim, 3))
        # Independent of the hash planes so even a collapsed hash retains
        # content ordering. This fixed projection needs no checkpoint entry.
        self.register_buffer("rank_weights", torch.arange(1, sketch_dim + 1), persistent=False)
        self.register_buffer("pairs", torch.triu_indices(r, r, 1), persistent=False)
        if exact_permutations and r != 4:
            raise ValueError("exact_permutations requires four roles")
        perms = torch.eye(4)[torch.tensor(list(permutations(range(4))))] if exact_permutations else None
        self.register_buffer("permutations", perms, persistent=False)

    def _merge(
        self, level: _Level, offset: int, *, semantic: bool
    ) -> tuple[_Level, Tensor, Tensor, Tensor]:
        """Build paired semantic summaries or group the remaining directory fringe."""
        n, width = level.index.shape
        f = 2 if semantic else self.cfg.fanout
        groups = (width + f - 1) // f
        pos = torch.arange(groups * f, device=level.index.device)
        items = level.take(pos.clamp_max(width - 1).expand(n, -1))
        ids, span, count, keys, facts, routes, radii = (x.unflatten(1, (groups, f)) for x in items)
        present = (pos.view(groups, f) < width) & (count > 0)
        count = count * present
        size = count.sum(-1)
        weights = (count.to(facts.dtype) / size.clamp_min(1).unsqueeze(-1)).unsqueeze(-1)
        summary = (weights * facts).sum(2)
        child_count = present.sum(-1)
        keep = child_count >= 2
        aux = summary.new_zeros(())
        if semantic:
            left, right = facts.unbind(2)
            diff = right - left
            cosine = F.cosine_similarity(left, right, dim=-1, eps=_NORM_FLOOR)
            boundary = self.boundary(torch.cat((right, diff, cosine[..., None]), -1)).squeeze(-1)
            variance = diff.square().mean(-1) / 4
            predictions = self.predictor(facts).tanh()
            disagreement = (predictions[:, :, 0] - predictions[:, :, 1]).square().mean(-1)
            evidence = torch.stack((variance, disagreement), -1)
            split = boundary.tanh() + evidence @ F.softplus(self.split_weights) - self.split_bias
            # A detached dispersion target trains even rejected boundaries. Within
            # accepted pairs the soft gate also modulates the retained detail.
            target = 1 - torch.exp(-evidence.detach().sum(-1))
            loss = F.binary_cross_entropy_with_logits(split, target, reduction="none")
            aux = (loss * keep).sum() / keep.sum().clamp_min(1)
            keep = keep & (split < 0)
            summary = summary + 0.1 * split.sigmoid()[..., None] * self.residual(diff).tanh()
            route = summary
        else:
            # Each live child contributes once, retaining its descriptor's magnitude.
            child_weights = present.to(routes.dtype) / child_count.clamp_min(1).unsqueeze(-1)
            route = (child_weights[..., None] * routes).sum(2)

        key = F.normalize(route, dim=-1, eps=_NORM_FLOOR)
        distance = torch.stack(((keys - key[:, :, None]).norm(dim=-1),
                                (facts - summary[:, :, None]).norm(dim=-1)), -1)
        radius = ((radii + distance) * present[..., None]).amax(2)
        extent = torch.stack((span[:, :, 0, 0], (span[..., 1] * present).amax(-1)), -1)
        index = offset + torch.arange(groups, device=ids.device).expand(n, -1)
        parent = _Level(index, extent, size * keep, key, summary, route, radius)
        children = ids.masked_fill(~present | ~keep[..., None], -1)
        children = F.pad(children, (0, self.cfg.fanout - f), value=-1)
        return parent, children, keep, aux

    def _tree(self, pages: Tensor, complete: Tensor) -> tuple[_TreeBank, Tensor]:
        n, p, _ = pages.shape
        if p == 0:
            pages, complete = F.pad(pages, (0, 0, 0, 1)), F.pad(complete, (0, 1))
            p = 1
        x = pages.masked_fill(~complete[..., None], 0)
        idx = torch.arange(p, device=x.device).expand(n, -1)
        level = _Level(idx, torch.stack((idx, idx + 1), -1), complete.long(),
                       F.normalize(x, dim=-1, eps=_NORM_FLOOR), x, x, x.new_zeros(n, p, 2))
        layers = [level]
        pointers = [idx.new_full((n, p, self.cfg.fanout), -1)]
        fringe = []
        offset = p
        aux = x.new_zeros(())
        for _ in range(5):  # 2, 4, 8, 16, 32 pages
            width = level.index.size(1)
            if width < 2:
                break
            parent, children, merged, loss = self._merge(level, offset, semantic=True)
            fringe.append((level.count > 0) & ~merged.repeat_interleave(2, 1)[:, :width])
            layers.append(parent)
            pointers.append(children)
            offset += parent.index.size(1)
            level = parent
            aux = aux + 0.01 * loss

        # Only the maximal accepted spans and unresolved leaves enter the
        # directory. All their descendants stay in the bank as fallbacks.
        fringe.append(level.count > 0)
        active = torch.cat(fringe, 1)
        bottom = _concat(layers)
        order = _pack(active, bottom.span[..., 0])
        level = bottom.take(order)
        level = level._replace(count=level.count * active.gather(1, order))
        directory_start = offset
        while level.index.size(1) > 1:
            parent, children, merged, _ = self._merge(level, offset, semantic=False)
            layers.append(parent)
            pointers.append(children)
            offset += parent.index.size(1)
            # A partial tail containing a single node passes through unchanged.
            tail = (x[:, ::self.cfg.fanout] for x in level)
            level = _Level(*(torch.where(merged if x.ndim == 2 else merged[..., None], x, prev)
                             for x, prev in zip(parent, tail)))

        nodes = _concat(layers)
        valid = nodes.count > 0
        order = _pack(valid, nodes.index)
        packed = nodes.take(order)
        present = packed.count > 0
        children = torch.cat(pointers, 1).gather(1, order[..., None].expand(-1, -1, self.cfg.fanout))
        local = valid.long().cumsum(1) - 1
        children = local.gather(1, children.clamp_min(0).flatten(1)).view_as(children).masked_fill(children < 0, -1)
        start, end = packed.span.unbind(-1)
        stable = start + ((end - start) << 24) + (packed.index >= directory_start) * _DIRECTORY
        key, summary, radius = (x.masked_fill(~present[..., None], 0)
                                for x in (packed.key, packed.summary, packed.radius))
        roles = self.role_proj(summary).unflatten(-1, (self.cfg.roles, self.slot_dim))
        # A directory may bridge an excluded page. Keep its vertical children
        # reachable, but never post that incomplete span as a lateral endpoint.
        postable = present & (packed.count == end - start)
        return _TreeBank(stable.masked_fill(~present, -1),
                         (packed.span * self.cfg.page).masked_fill(~present[..., None], -1),
                         children, key, summary, roles * present[..., None, None], radius, postable), aux

    def _sketch(self, roles: Tensor) -> Tensor:
        slots = F.normalize(roles, dim=-1, eps=_NORM_FLOOR)
        gram = slots @ slots.transpose(-1, -2)
        pairs = gram[..., self.pairs[0], self.pairs[1]].sort(-1).values
        # Sorting before reduction also fixes the summation order at hash boundaries.
        return torch.cat((slots.sort(-2).values.mean(-2), pairs), -1)

    def _hash(self, sketch: Tensor) -> Tensor:
        bits = (sketch.detach() @ self.planes > 0).long()
        return (bits * bits.new_tensor([1, 2, 4])).sum(-1)

    def _candidates(self, bank: _TreeBank, sketch: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Probe K public neighbors across buckets in increasing Hamming distance."""
        n, u = bank.ids.shape
        idx = torch.arange(u, device=bank.ids.device).expand(n, -1)
        code = self._hash(sketch)
        # Sort within a hash by continuous signature, using local index only
        # to break exact ties. Bucket 8 is a sentinel outside all probe ranges.
        signature = (sketch.detach().float() * self.rank_weights).sum(-1)
        order = signature.argsort(dim=1, stable=True)
        bucket = code.masked_fill(~bank.postable, 8)
        sorted_code, by_code = bucket.gather(1, order).sort(dim=1, stable=True)
        postings = order.gather(1, by_code)
        rank = torch.empty_like(postings).scatter_(1, postings, idx)
        hashes = torch.arange(9, device=idx.device).expand(n, -1).contiguous()
        offsets = torch.searchsorted(sorted_code, hashes)
        masks = idx.new_tensor([0, 1, 2, 4, 3, 5, 6, 7])
        probes = hashes[:, :8, None] ^ masks
        rows = torch.arange(n, device=idx.device)[:, None, None]
        start = offsets[rows, probes]
        stop = offsets[rows, probes + 1]
        cumulative = (stop - start).cumsum(-1)
        k = self.cfg.edge_proposals
        slots = torch.arange(k, device=idx.device)

        def lookup(entries: Tensor, keys: Tensor, slot: Tensor) -> Tensor:
            # Translate ranks in the concatenated probe ranges to posting
            # positions. Gather only K indices per node, even on collisions.
            select = (rows.squeeze(-1), keys)
            probe = torch.searchsorted(cumulative[select], slot, right=True)
            pos = (stop - cumulative)[select].gather(-1, probe.clamp_max(7)) + slot
            hits = entries.gather(1, pos.clamp(0, u - 1).flatten(1)).view_as(slot)
            return hits.masked_fill(probe == 8, -1)

        # Center the window in the exact bucket, skipping self without using
        # a proposal. Smaller buckets leave room for neighboring hashes.
        own = rank - offsets.gather(1, code)
        peers = (offsets[:, 1:] - offsets[:, :-1]).gather(1, code) - 1
        # Count a crowded bucket once, at its first posting. Its excess
        # width still limits how far each recipient can slide the window.
        overflow = (bank.postable & (own == 0) & (peers > k)).long()
        first = torch.minimum((own - k // 2).clamp_min(0), (peers - k).clamp_min(0))
        slot = first[..., None] + slots
        slot = slot + (slot >= own[..., None]).long()
        donor = lookup(postings, code, slot).masked_fill(~bank.postable[..., None], -1)
        # Events have no recipient rank. Keep the bottom-up (leaves first)
        # order within each hash in the bounded revision cache.
        revision = lookup(bucket.argsort(dim=1, stable=True), hashes[:, :8],
                          slots.expand(n, 8, -1).contiguous())
        return donor, revision, overflow

    def _alignment(self, a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
        """Rows are donor roles, columns recipient roles (query pullback)."""
        left = F.normalize(self.sinkhorn_scorer(a), dim=-1, eps=_NORM_FLOOR)
        right = F.normalize(b, dim=-1, eps=_NORM_FLOOR)
        logits = left @ right.transpose(-1, -2)
        if self.permutations is None:
            perm = (logits.float() if logits.element_size() < 4 else logits).exp()
            for _ in range(8):
                perm = perm / perm.sum(-1, keepdim=True)
                perm = perm / perm.sum(-2, keepdim=True)
            perm = perm.to(logits.dtype)
        else:
            assignments = self.permutations.flatten(1)
            posterior = (logits.flatten(-2) @ assignments.T).softmax(-1)
            perm = (posterior @ assignments).view_as(logits)
        return perm, (perm * logits).sum((-2, -1)) / self.cfg.roles

    def _edges(self, bank: _TreeBank) -> tuple[EdgeBank, Tensor, Tensor]:
        n, u = bank.ids.shape
        d, degree = self.cfg.state_dim, self.cfg.degree
        rows = torch.arange(n, device=bank.ids.device)[:, None, None]
        sketch = self._sketch(bank.roles)
        candidates, revision, overflow = self._candidates(bank, sketch)
        safe = candidates.clamp_min(0)
        distance = (sketch[rows, safe] - sketch[:, :, None]).square().mean(-1)
        # Even ties between identical pages cannot depend on the reduction
        # order of the slot matcher.
        scores = (-distance).masked_fill(candidates < 0, -torch.inf)
        # A pooled ancestor often resembles its own children, yet going
        # back to it after descent would immediately trip the cycle guard.
        # Prefer peers at discovery without changing the selected map scores.
        lo, hi = bank.span.unbind(-1)
        length = hi - lo
        cross_scale = length[rows, safe] != length[:, :, None]
        ancestor = (lo[rows, safe] <= lo[..., None]) & (hi[rows, safe] >= hi[..., None])
        priority = scores.float() - cross_scale * torch.finfo(torch.float32).eps
        priority = priority - 0.75 * ancestor
        top = priority.topk(degree, -1).indices
        score = scores.gather(2, top)
        donor = candidates.gather(2, top)
        live = donor >= 0
        recipient = torch.arange(u, device=rows.device)[None, :, None].expand_as(donor)
        endpoints = torch.stack((donor, recipient), -1).masked_fill(~live[..., None], -1)
        donor_roles = bank.roles[rows, donor.clamp_min(0)]
        perm, match = self._alignment(donor_roles, bank.roles[:, :, None])

        # Aligned role products are invariant to renaming either side. Ordered
        # slots survive separately in the executable permutation.
        a = bank.summary[rows, donor.clamp_min(0)].masked_fill(~live[..., None], 0)
        b = bank.summary[:, :, None].expand_as(a).masked_fill(~live[..., None], 0)
        aligned = perm @ bank.roles[:, :, None]
        agreement = (aligned * donor_roles).mean(-2)
        relation = self.relation(torch.cat((a, b, agreement), -1))
        scale, shift = self.input_gauge(relation).chunk(2, -1)
        scale = 2.5 * scale.tanh()
        factors = self.output_gauge(relation)
        left, right, bias = factors.split((d * self.rank, d * self.rank, d), dim=-1)
        left = left.unflatten(-1, (d, self.rank)) / d**0.5
        right = right.unflatten(-1, (d, self.rank)) / d**0.5
        # Keep the error ledger at least FP32 even under mixed precision.
        guard_dtype = torch.promote_types(left.dtype, torch.float32)

        # Bound the residual itself before certifying the returned map.
        # With ||U||_F, ||V||_F <= 1/2 its gain is at most 1 + 1/4.
        def bounded(factor: Tensor) -> Tensor:
            norm = factor.to(guard_dtype).norm(dim=(-2, -1), keepdim=True)
            return factor / (2 * norm).clamp_min(1).to(factor.dtype)

        left, right = bounded(left), bounded(right)
        lip = (1 + left.to(guard_dtype).norm(dim=(-2, -1))
               * right.to(guard_dtype).norm(dim=(-2, -1)))
        eps = F.softplus(self.error_head(relation).squeeze(-1).to(guard_dtype) - 2)
        guard = self.scope_guard(relation).squeeze(-1) + 1
        score = score.masked_fill(~live, 0) + match + F.logsigmoid(guard)

        # Public anchor reconstruction trains both gauges without a payload read.
        pad = (-d) % self.cfg.roles
        blocks = F.pad(b, (0, pad)).unflatten(-1, (self.cfg.roles, -1))
        pulled = (perm @ blocks).flatten(-2)[..., :d] * scale + shift
        fit = (pulled - a).square().mean(-1) + (_push(a, left, right) + bias - b).square().mean(-1)
        calibration = (eps - fit.detach().sqrt()).square()
        aux = 0.01 * ((fit + calibration - score) * live).sum() / live.sum().clamp_min(1)

        params = dict(
            perm=perm, scale=scale, shift=shift, out_low_rank_u=left, out_low_rank_v=right,
            out_bias=bias, guard_logit=guard, score=score, lip_L=lip, err_eps=eps,
            anchor_a=a, anchor_b=b, map_version=live.long(), src_version=torch.zeros_like(donor),
            delta_cache=torch.zeros_like(a), last_source=a, accum_err=torch.zeros_like(eps),
            revoked=torch.zeros_like(live), source_slot=torch.full_like(donor, -1),
            # Store each bucket marker in a single degree slot.
            postings_overflow=F.pad(overflow[..., None], (0, degree - 1)),
        )
        return self._shuffle(EdgeBank(endpoints, live, live.long(), params)), aux, revision

    def _shuffle(self, edges: EdgeBank, *, undo: bool = False) -> EdgeBank:
        """Rotate executable maps within each row, leaving discovery and guards fixed."""
        if not (self.shuffle_gauge or self.shuffle_answer_gauge):
            return edges
        p = dict(edges.params)
        if undo:
            p.pop("return_bias")
        else:
            # Center BEFORE rotating. Re-centering a shuffled map at the host
            # anchors would cancel the intervention for an unedited answer.
            p["return_bias"] = self._return_map(p)[1]
        at = edges.live.nonzero(as_tuple=True)
        counts = edges.live.sum((1, 2))
        start = (counts.cumsum(0) - counts)[at[0]]
        order = torch.arange(len(start), device=start.device)
        source = start + (order - start + (-1 if undo else 1)) % counts[at[0]]
        names = ["out_low_rank_u", "out_low_rank_v", "out_bias", "delta_cache"]
        if not undo:
            names.append("return_bias")
        if self.shuffle_gauge:
            names.extend(("perm", "scale", "shift"))
        for name in names:
            value = p[name]
            p[name] = value.index_put(at, value[at][source])
        return replace(edges, params=p)

    def index(self, redacted_pages: Tensor, complete: Tensor) -> tuple[NodeBank, EdgeBank | None, Tensor]:
        bank, aux = self._tree(redacted_pages, complete)
        if self.edges_off or self.cfg.degree == 0:
            return bank, None, aux
        edges, fit, revision = self._edges(bank)
        bank = _IndexedBank(**vars(bank), revision_candidates=revision)
        return bank, edges, aux + fit

    def _stamps(
        self, node: Tensor, valid: Tensor, edge: Tensor, edge_id: Tensor,
        source: Tensor, mapping: Tensor, version: Tensor,
    ) -> DependencyStamp:
        # Source and map epochs are local to a link. Its aggregate epoch
        # changes on either event, so a single changed ID invalidates both.
        ids = torch.stack((node, _NAMESPACE + edge_id, 2 * _NAMESPACE + edge_id,
                           3 * _NAMESPACE + edge_id), -1)
        versions = torch.stack((torch.ones_like(node), source, mapping, version), -1)
        use = torch.stack((valid, edge & valid, edge & valid, edge & valid), -1)
        h = self.cfg.max_deps
        overflow = use.sum(-1) > h
        return DependencyStamp(
            F.pad(ids.masked_fill(~use, -1), (0, h - 4), value=-1),
            F.pad(versions.masked_fill(~use, 0), (0, h - 4)),
            F.pad(use, (0, h - 4)), overflow,
        )

    def _return_map(self, p: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
        """Center the executor's W x + bias + delta at the public anchors.

        Direct edits read the immutable A0. Inherited edits can receive A1
        from the inner return map. Centering at that already incorporated
        value prevents adding its difference twice on a composed return.
        """
        inherited = p["source_slot"] >= 0
        reference = torch.where(inherited[..., None], p["last_source"], p["anchor_a"])
        if "return_bias" in p:
            return reference, p["return_bias"]
        offset = p["anchor_b"] - _push(reference, p["out_low_rank_u"], p["out_low_rank_v"])
        if not self.delta_transport:
            # After an absolute edit the cache already includes the intercept
            # and the subtraction of B0. Before it, use the fitted affine map.
            edited = p["src_version"] > 0
            offset = torch.where(edited[..., None], offset, p["out_bias"])
        return reference, offset

    @staticmethod
    def compose_hop_error(prev_err: Tensor, eps: Tensor, lip_L: Tensor) -> Tensor:
        """Forward revision from an edited donor to its recipient."""
        return eps + lip_L.clamp_min(1.0) * prev_err

    @staticmethod
    def reverse_bound(offset: Tensor, gain: Tensor, eps: Tensor, lip_L: Tensor) -> tuple[Tensor, Tensor]:
        """Append an inner return map during lookup, starting at (0, 1)."""
        return offset + gain * eps, gain * lip_L.clamp_min(1.0)

    def propose(
        self, bank: NodeBank, edges: EdgeBank | None, frontier: Tensor, q: Tensor,
        *, path_err: Tensor | None = None, path_gain: Tensor | None = None,
    ) -> Slate:
        """Pass (path_err, path_gain) for reverse traversal or path_err alone for the legacy guard."""
        row, node = frontier.unbind(-1)
        here = bank.ids[row, node]
        active = (here >= 0) & (node >= 0)
        children = bank.children[row, node]
        f, r = self.cfg.fanout, self.cfg.roles
        stop = int(self.allow_stop)
        count = len(row)
        if path_gain is not None:
            gain = path_gain.reshape(count, 1)
            offset = torch.zeros_like(gain) if path_err is None else path_err.reshape(count, 1)
        degree = 0 if edges is None or self.edges_off else edges.live.size(2)
        end = f + degree
        ids = node.new_full((count, end + stop), -1)
        kinds = torch.full_like(ids, Kind.PAD)
        valid = torch.zeros_like(ids, dtype=torch.bool)
        ids[:, :f] = children
        kinds[:, :f] = torch.where(children >= 0, Kind.CHILD, Kind.PAD)
        valid[:, :f] = active[:, None] & (children >= 0)
        # The only page of a singleton tree has no parent to offer it for purchase.
        singleton = active & (node == 0)
        if bank.ids.size(1) > 1:
            singleton &= bank.ids[row, 1] < 0
        ids[:, 0].masked_fill_(singleton, 0)
        kinds[:, 0].masked_fill_(singleton, Kind.LEAF)
        valid[:, 0] |= singleton
        params = {}
        edge_id = torch.zeros_like(ids)
        src, mapping, version = (torch.zeros_like(ids) for _ in range(3))
        edge_score = q.new_zeros(count, degree)
        summary = bank.summary[row, node]
        reference = summary[:, None, :].expand(-1, degree, -1)
        if edges is not None and degree:
            p = edges.params
            donor, recipient = edges.endpoints[row, node].unbind(-1)
            live = edges.live[row, node]
            raw = active[:, None] & (live | (donor >= 0))
            safe = donor.clamp(0, bank.ids.size(1) - 1)
            scoped = (raw & live & ~p["revoked"][row, node] & (recipient == node[:, None])
                      & (donor == safe) & (bank.ids[row[:, None], safe] >= 0)
                      & (p["guard_logit"][row, node] >= 0))
            if isinstance(bank, _TreeBank):
                scoped &= bank.postable[row, node, None] & bank.postable[row[:, None], safe]
            cycle = scoped & (donor == node[:, None])
            hops = scoped & ~cycle & (self.cfg.max_hops == 0)
            alive = scoped & ~cycle & ~hops
            eps = p["err_eps"][row, node].clamp_min(0).masked_fill(~alive, 0)
            lip = p["lip_L"][row, node].clamp_min(1).masked_fill(~alive, 1)
            local = eps * lip
            revision = p["accum_err"][row, node].masked_fill(~alive, 0)
            bound = torch.maximum(local, revision)
            if path_gain is not None:
                bound = torch.maximum(bound, offset + gain * eps)
            elif path_err is not None:
                bound = torch.maximum(bound, self.compose_hop_error(path_err.reshape(count, 1), eps, lip))
            # Disjoint first-rejection reasons. Keep lip_truncated as the
            # aggregate consumed by the executor, without counting scope twice.
            local_bad = alive & (local > self.err_budget)
            revision_bad = alive & ~local_bad & (revision > self.err_budget)
            truncated = alive & ~(bound <= self.err_budget)
            params.update(raw_offers=raw, trunc_scope=raw & ~scoped, trunc_cycle=cycle, trunc_hops=hops,
                          trunc_local_amp=local_bad, trunc_rev_err=revision_bad,
                          trunc_path_err=truncated & ~local_bad & ~revision_bad,
                          postings_overflow=p["postings_overflow"][row, node])
            ids[:, f:end] = donor.masked_fill(~alive, -1)
            kinds[:, f:end] = torch.where(alive, Kind.EDGE, Kind.PAD)
            valid[:, f:end] = alive & ~truncated
            edge_score = (p["score"][row, node] + self.edge_bias).masked_fill(~alive, 0)
            edge_id[:, f:end] = here[:, None] * degree + torch.arange(degree, device=q.device)
            src[:, f:end] = p["src_version"][row, node]
            mapping[:, f:end] = p["map_version"][row, node]
            version[:, f:end] = edges.version[row, node]

            # Mask operands before the affine products. Even a zero upstream
            # gradient cannot cancel a NaN in a withdrawn map.
            def selected(key: str) -> Tensor:
                value = p[key][row, node]
                mask = alive.view(*alive.shape, *([1] * (value.ndim - 2)))
                return value.masked_fill(~mask, 0)

            output = {name: selected(name) for name in
                      ("anchor_a", "anchor_b", "last_source", "out_low_rank_u", "out_low_rank_v")}
            output["source_slot"] = p["source_slot"][row, node]
            if "return_bias" in p:
                output["return_bias"] = selected("return_bias")
            elif not self.delta_transport:
                output.update(src_version=src[:, f:end], out_bias=selected("out_bias"))
            reference, params["out_bias"] = self._return_map(output)
            # Geometry travels B -> A, the reverse of the ledger's answer anchors.
            for name in ("scale", "shift", "perm", "guard_logit"):
                params[name] = selected(name)
            params.update(anchor_a=output["anchor_b"], anchor_b=output["anchor_a"],
                          out_low_rank_u=output["out_low_rank_u"], out_low_rank_v=output["out_low_rank_v"],
                          delta_shift=selected("delta_cache"))
            params.update(err_eps=eps, lip_L=lip, accum_err=bound, lip_truncated=truncated)
        if stop:
            ids[:, end] = node
            kinds[:, end] = Kind.STOP
            valid[:, end] = active & (here < _DIRECTORY)

        is_edge = kinds == Kind.EDGE
        target = ids.clamp_min(0)
        keys = bank.key[row[:, None], target].masked_fill((ids < 0)[..., None], 0)
        # Unit directions are useful for lookup. The geometry compares
        # them to layer-normalized donor features with norm about sqrt(d).
        vertical = keys[:, :f] * self.key_scale
        features = torch.cat((vertical, reference, summary[:, None, :][:, :stop]), 1)
        similarity = (F.normalize(q, dim=-1, eps=_NORM_FLOOR)[:, None] * keys).sum(-1)
        bias = similarity.clone()
        bias[:, f:end] = similarity[:, f:end] + edge_score
        if stop:
            radius = bank.radius[row, node]
            context = torch.cat((q, bank.summary[row, node], radius), -1)
            bias[:, end] = similarity[:, end] + self.stop_guard(context).squeeze(-1) - radius.sum(-1)

        # Identity input transform on vertical choices, zero output correction.
        # Keep candidate axes aligned even on disabled and all-padding rows.
        payload = {}
        for name, value in params.items():
            fill = int(name in ("scale", "lip_L"))
            padded = value.new_full((*ids.shape, *value.shape[2:]), fill)
            if name == "perm":
                padded[:] = torch.eye(r, device=q.device, dtype=value.dtype)
            padded[:, f:end] = value
            payload[name] = padded
        if not degree:
            payload.update(scale=torch.ones_like(features), shift=torch.zeros_like(features),
                           perm=torch.eye(r, device=q.device, dtype=q.dtype).expand(*ids.shape, r, r),
                           err_eps=torch.zeros_like(bias), lip_L=torch.ones_like(bias),
                           accum_err=torch.zeros_like(bias), lip_truncated=torch.zeros_like(valid),
                           anchor_a=torch.zeros_like(features), anchor_b=torch.zeros_like(features),
                           delta_shift=torch.zeros_like(features))
            for key in ("raw_offers", "trunc_scope", "trunc_cycle", "trunc_hops",
                        "trunc_local_amp", "trunc_rev_err", "trunc_path_err"):
                payload[key] = torch.zeros_like(valid)
            payload["postings_overflow"] = torch.zeros_like(ids)
        if path_gain is not None:
            # Vertical descent preserves the outer return maps unchanged.
            payload["path_err"], payload["path_gain"] = self.reverse_bound(
                offset, gain, payload["err_eps"], payload["lip_L"])
        payload["err"] = payload["err_eps"]
        payload["is_edge"] = is_edge
        provenance = self._stamps(bank.ids[row[:, None], target], valid, is_edge, edge_id,
                                  src, mapping, version)
        # Lateral navigation stays free even when the donor is a leaf.
        leaf = (bank.children[row[:, None], target] < 0).all(-1)
        terminal = valid & ((kinds == Kind.LEAF) | (kinds == Kind.STOP) | ((kinds == Kind.CHILD) & leaf))
        cost = terminal[..., None] * q.new_tensor([1.0, float(self.cfg.page)])
        return Slate(ids, kinds, valid, features, cost, payload, provenance, bias)

    @torch.no_grad()
    def _revision_source(self, bank: _IndexedBank, event_k: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Compare only actual postings, excluding all padding from the count."""
        roles = self.role_proj(event_k).unflatten(-1, (self.cfg.roles, self.slot_dim))
        code = self._hash(self._sketch(roles))
        candidates = bank.revision_candidates[torch.arange(len(code), device=code.device), code]
        present = candidates >= 0
        row, slot = present.nonzero(as_tuple=True)
        keys = bank.key[row, candidates[row, slot]]
        similarity = F.cosine_similarity(event_k[row], keys, dim=-1, eps=_NORM_FLOOR)
        scores = similarity.new_full(candidates.shape, -torch.inf)
        scores[row, slot] = similarity
        support, best = scores.max(1)
        source = candidates.gather(1, best[:, None]).squeeze(1)
        return source, support, present.sum()

    def revise(
        self, bank: NodeBank, edges: EdgeBank | None, event_k: Tensor, event_v: Tensor,
        event_ctx: Tensor, state: Mapping[str, Tensor],
    ) -> tuple[EdgeBank | None, Tensor, dict[str, Tensor]]:
        """Edit the graph by copy-on-write, keeping the evidence bank immutable.

        A matching key selects one premise per row. event_v is its new absolute
        public value. Opposite context polarity withdraws support. An optional
        state["src_version"] supplies monotone event epochs [N]. Without it,
        compare with the last incorporated value to recognize replays.
        """
        n, u = bank.ids.shape
        changed = bank.ids.new_full((n, self.cfg.max_deps), -1)
        zero = event_v.new_zeros(())
        diag = dict(inspected_nodes=zero.long(), lip_truncated=zero.long(),
                    trunc_local_amp=zero.long(), trunc_rev_err=zero.long(),
                    edges_revised=zero.long(), edges_revoked=zero.long(),
                    delta_transport_norm=zero, crossed_interaction_norm=zero)
        if edges is None or self.edges_off:
            return edges, changed, diag
        if not self.cfg.max_hops:
            return edges, changed, diag

        degree = edges.live.size(2)
        assert isinstance(bank, _IndexedBank)
        source, support, inspected = self._revision_source(bank, event_k)
        diag["inspected_nodes"] = inspected
        b = (support >= 0.5).nonzero(as_tuple=True)[0]
        if not b.numel():
            return edges, changed, diag
        # Revisions use the fitted maps. Rotate again over surviving links,
        # including their updated deltas, only after resolving the edit.
        edges = self._shuffle(edges, undo=True)
        p = edges.params
        i = source[b]
        active = torch.zeros_like(bank.ids, dtype=torch.bool)
        active[b, i] = True
        negative = F.cosine_similarity(event_ctx, event_k, dim=-1, eps=_NORM_FLOOR) < -0.5
        values = event_v[:, None].expand(-1, u, -1)
        prior = p["accum_err"].new_zeros(n, u)
        visited = active
        epoch = state.get("src_version")
        src, dest = edges.endpoints.unbind(-1)
        donor = src.clamp(0, u - 1)
        eligible = (edges.live & ~p["revoked"] & (src == donor) & (src != dest)
                    & (dest == torch.arange(u, device=src.device)[:, None])
                    & bank.postable[..., None]
                    & bank.postable.gather(1, donor.flatten(1)).view_as(donor))
        revised = torch.zeros_like(eligible)
        revoke = torch.zeros_like(eligible)
        truncated = torch.zeros_like(eligible)
        cache = p["delta_cache"].clone()
        last = p["last_source"].clone()
        accumulated = p["accum_err"].clone()
        source_slot = p["source_slot"].clone()
        via = torch.full_like(bank.ids, -1)
        interactions = []

        # A public update at B can differ continuously from its prediction.
        # Only a contradiction withdraws A -> B. Still process B -> E below.
        current = p["anchor_b"][b, i] + cache[b, i]
        incoming = event_v[b, None]
        defined = (current.norm(dim=-1) > _NORM_FLOOR) & (incoming.norm(dim=-1) > _NORM_FLOOR)
        opposite = F.cosine_similarity(current, incoming, dim=-1, eps=_NORM_FLOOR) < -0.5
        conflict = negative[b, None] | (defined & opposite)
        if epoch is not None:
            conflict &= epoch[b, None] > p["src_version"][b, i]
        revoke[b, i] = eligible[b, i] & conflict

        for _ in range(self.cfg.max_hops):
            # Reverse lookup uses only the bounded endpoint columns. Gather
            # d-dimensional values and maps exclusively for the active edges.
            affected = eligible & ~visited[..., None] & active.gather(1, donor.flatten(1)).view_as(donor)
            b, i, j = affected.nonzero(as_tuple=True)
            if not b.numel():
                break
            a = donor[b, i, j]
            value = values[b, a]
            broken = negative[b] | (p["guard_logit"][b, i, j] < 0)
            if epoch is None:
                fresh = broken | (value != p["last_source"][b, i, j]).any(-1)
                fresh |= via[b, a] != p["source_slot"][b, i, j]
            else:
                fresh = epoch[b] > p["src_version"][b, i, j]
            revoke[b, i, j] = broken & fresh
            lip, eps = p["lip_L"][b, i, j].clamp_min(1), p["err_eps"][b, i, j].clamp_min(0)
            error = self.compose_hop_error(prior[b, a], eps, lip)
            local_bad = eps * lip > self.err_budget
            revision_bad = ~local_bad & (error > self.err_budget)
            blocked = local_bad | revision_bad
            usable = fresh & ~broken
            diag["trunc_local_amp"] += (usable & local_bad).sum()
            diag["trunc_rev_err"] += (usable & revision_bad).sum()
            truncated[b, i, j] = usable & blocked
            accumulated[b, i, j] = torch.where(usable, error, p["accum_err"][b, i, j])
            ok = usable & ~blocked
            if not ok.any():
                break

            b, i, j, value, error = (x[ok] for x in (b, i, j, value, error))
            slot = (b, i, j)
            left, right = p["out_low_rank_u"][slot], p["out_low_rank_v"][slot]
            a0, b0 = p["anchor_a"][slot], p["anchor_b"][slot]
            # Cross the source edit with inclusion of B's local exception.
            # The absolute control discards that exception on replacement.
            h00 = _push(a0, left, right) + p["out_bias"][slot]
            h10 = _push(value, left, right) + p["out_bias"][slot]
            delta = _push(value - a0, left, right) if self.delta_transport else h10 - b0
            h01, h11 = b0, b0 + delta
            interactions.append(h11 - h10 - h01 + h00)
            cache[slot] = delta.to(cache.dtype)
            last[slot] = value.to(last.dtype)
            revised[slot] = True
            source_slot[slot] = via[b, donor[slot]]

            # Two incoming maps may describe the same changed premise. Carry
            # only the highest ranked answer forward and visit each node once.
            scores = p["score"][b, i].masked_fill(~revised[b, i], -torch.inf)
            forward = scores.argmax(-1) == j
            dest = b[forward], i[forward]
            active = torch.zeros_like(active)
            active[dest] = True
            visited = visited | active
            via[dest] = j[forward]
            values = torch.zeros_like(values).index_put(dest, h11[forward].to(values.dtype))
            prior = torch.zeros_like(prior).index_put(dest, error[forward].to(prior.dtype))

        # Invalidate cached descendants of a withdrawn map. Only the actual
        # parent slot used for their last edit is a dependency. An independent
        # edit at the same node therefore survives the withdrawal.
        invalid = revoke | truncated
        parent = donor * degree + source_slot.clamp_min(0)
        for _ in range(self.cfg.max_hops - 1):
            if not invalid.any():
                break
            inherited = invalid.flatten(1).gather(1, parent.flatten(1)).view_as(parent)
            invalid = inherited & eligible & (source_slot >= 0) & ~revised & ~revoke
            revoke |= invalid

        updated = revised | revoke | (truncated & (accumulated != p["accum_err"]))
        src_version = p["src_version"] + revised.long()
        if epoch is not None:
            src_version = torch.where(revised, epoch[:, None, None], src_version)
        params = dict(p, delta_cache=cache, last_source=last, accum_err=accumulated, source_slot=source_slot,
                      src_version=src_version, map_version=p["map_version"] + revoke.long(),
                      revoked=p["revoked"] | revoke)
        new = EdgeBank(edges.endpoints, edges.live & ~revoke, edges.version + updated.long(), params)

        # Keep the complete invalidation set even for a high-fanout edit.
        b, i, j = updated.nonzero(as_tuple=True)
        counts = updated.sum((1, 2))
        extra = max(0, int(counts.max()) - self.cfg.max_deps)
        changed = F.pad(changed, (0, extra), value=-1)
        column = torch.arange(len(b), device=b.device) - (counts.cumsum(0) - counts)[b]
        changed[b, column] = 3 * _NAMESPACE + bank.ids[b, i] * degree + j
        diag.update(edges_revised=revised.sum(), edges_revoked=revoke.sum(),
                    lip_truncated=truncated.sum(), delta_transport_norm=(cache - p["delta_cache"]).norm(),
                    crossed_interaction_norm=torch.cat(interactions).norm() if interactions else zero)
        return self._shuffle(new), changed, diag


def build(cfg: Config, **kwargs) -> nn.Module:
    return HegelWormholeTree(cfg, **kwargs)
