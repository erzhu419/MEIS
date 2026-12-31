"""Wave 3 Track 8B public address sketches, R5 allocation and scene metrics."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hegelkv import bench_suite as syntax
from hegelkv.executor import HegelKVExecutor, _nbytes
from hegelkv.interface import Config, Kind, PublicBatch
from hegelkv.metrics import pareto_hypervolume_3d
from hegelkv.modules.m5_hegel import _top_distinct
from hegelkv.v4.track3b_moe_curvature import (
    MultiCenterMoEViewRouter, NeuralBloomSketch, _BloomRead,
)


ARMS = ("original_soft128", "T256", "H256", "U", "J", "Exact1024", "H256_A", "J_A")
MEMBERSHIP_WEIGHT = 0.1


def reduce_dh15(by_preference_15: Sequence) -> dict:
    """Compare the full R5 front with all 105 pairs, retaining the legacy seven-point gap."""
    points = [
        tuple(map(float, row["accuracy"] if isinstance(row, Mapping) else row))
        for row in by_preference_15
    ]
    if len(points) != 15 or any(len(p) != 3 for p in points):
        raise ValueError("expected exactly 15 preference accuracy triples")
    hv7 = pareto_hypervolume_3d(points[:7])
    hv15 = pareto_hypervolume_3d(points)
    pairs = {
        (i, j): pareto_hypervolume_3d([points[i], points[j]])
        for i, j in combinations(range(15), 2)
    }
    best = max(pairs, key=pairs.get)
    best7 = max((ij for ij in pairs if ij[1] < 7), key=pairs.get)

    # Redundant slab boundaries can shift an identical volume by a few ulps.
    def gap(full: float, count: int, pair: tuple[int, int]) -> float:
        if all(min(p) == 0 or any(all(x <= y for x, y in zip(p, points[i])) for i in pair)
               for p in points[:count]):
            return 0.0
        return max(0.0, full - pairs[pair])

    return {
        "HV7": hv7, "HV15": hv15, "best_pair_HV15": pairs[best],
        "best_pair_indices": list(best), "pairs_checked": len(pairs),
        "dH15": gap(hv15, 15, best), "delta_H": gap(hv7, 7, best7),
    }


def bootstrap_dh15(scene_hits: Tensor, reps: int = 200, seed: int = 401) -> dict:
    """Percentile CI over paired scenes, refitting the best pair in each draw."""
    hits = torch.as_tensor(scene_hits, dtype=torch.float64, device="cpu")
    if hits.shape[1:] != (2, 2, 15, 3) or not len(hits):
        raise ValueError("expected [scene, 2 worlds, 2 cuts, 15 preferences, 3 goals]")
    if reps < 0 or not ((hits >= 0) & (hits <= 1)).all():
        raise ValueError("reps must be nonnegative and scene hits must be in [0, 1]")
    if not reps:
        return {"reps": reps, "seed": seed, "ci95": None}
    # Both worlds and cuts have equal weights. Reduce them once inside each
    # scene, then use the same sampled scene indices across all preferences.
    scenes = hits.mean((1, 2))
    generator = torch.Generator().manual_seed(seed)
    samples = torch.empty(reps, dtype=torch.float64)
    for i in range(reps):
        draw = torch.randint(len(scenes), (len(scenes),), generator=generator)
        samples[i] = reduce_dh15(scenes.index_select(0, draw).mean(0).tolist())["dH15"]
    bounds = torch.quantile(samples, samples.new_tensor([0.025, 0.975])).tolist()
    return {"reps": reps, "seed": seed, "ci95": bounds}


def parse_public_headers(tokens: Tensor, cfg: Config, complete: Tensor, visible: Tensor) -> Tensor:
    """Packed R5 has one aligned record per page. Return zero-based pairs or (-1, -1).

    Check the public framing at its prescribed offsets. Never scan a payload
    for openers, infer a length from its contents or consult a target field.
    """
    rows, pages = complete.shape
    if cfg.page < 16 or rows % len(tokens) or tokens.shape[1] < pages * cfg.page:
        raise ValueError("expected aligned packed R5 pages and per-request masks")
    live = complete & visible[:, :pages]
    row, page = live.nonzero(as_tuple=True)
    seq, start = row // (rows // len(tokens)), page * cfg.page
    opener = tokens[seq, start]
    entity = tokens[seq, start + 1] - syntax.ENTITY
    relation = tokens[seq, start + 2] - syntax.REL
    exception = opener == syntax.EXCEP_OPEN
    framed = torch.zeros_like(exception)
    framed[exception] = tokens[seq[exception], start[exception] + 4] == syntax.EXCEP_CLOSE
    rec = opener == syntax.REC_OPEN
    i, pos = seq[rec], start[rec]
    tag = tokens[i, pos + 3]
    detail = tag == syntax.DETAIL
    base = tag == syntax.BASE
    closed = torch.zeros_like(detail)
    end = 8 if cfg.vocab_size >= syntax.BYTE + 256 else 12
    closed[detail] = tokens[i[detail], pos[detail] + end] == syntax.REC_CLOSE
    closed[base] = ((tokens[i[base], pos[base] + 5] == syntax.SHARED)
                    & (tokens[i[base], pos[base] + 7] == syntax.REC_CLOSE))
    framed[rec] = closed
    valid = framed & (entity >= 0) & (entity < 64) & (relation >= 0) & (relation < 16)
    pairs = tokens.new_full((rows, pages, 2), -1)
    pairs[row[valid], page[valid]] = torch.stack((entity[valid], relation[valid]), -1)
    return pairs


def query_headers(batch: PublicBatch) -> Tensor:
    """Parse only the four tokens ending at each exclusive question cut."""
    seq = torch.arange(len(batch.cut), device=batch.cut.device).repeat_interleave(batch.cut.size(1))
    pos = batch.cut.flatten()[:, None] + seq.new_tensor([-4, -3, -2, -1])
    valid = batch.valid.flatten() & (pos[:, 0] >= batch.archive_end[seq])
    valid &= pos[:, -1] < batch.tokens.size(1)
    header = batch.tokens[seq[:, None], pos.clamp(0, batch.tokens.size(1) - 1)]
    start, e, r, end = header.unbind(1)
    valid &= (start == syntax.QUERY_OPEN) & (end == syntax.QUERY_CLOSE)
    valid &= (e >= syntax.ENTITY) & (e < syntax.REL) & (r >= syntax.REL) & (r < syntax.VALUE)
    return torch.stack((e - syntax.ENTITY, r - syntax.REL), 1).masked_fill(~valid[:, None], -1)


def pack_bits(bits: Tensor) -> Tensor:
    """Little-endian within a byte. Each hard bit occupies exactly one bit."""
    shift = torch.arange(8, device=bits.device, dtype=torch.uint8)
    return (bits.to(torch.uint8).unflatten(-1, (-1, 8)) << shift).sum(-1, dtype=torch.uint8)


def unpack_bits(data: Tensor) -> Tensor:
    shift = torch.arange(8, device=data.device, dtype=torch.uint8)
    return ((data[..., None] >> shift) & 1).flatten(-2).float()


def _levels(leaves: Tensor, visible: Tensor, fanout: int) -> list[Tensor]:
    """Pool only visible children, including at intermediate levels."""
    level = leaves.masked_fill(~visible[:, :leaves.size(1), None], 0)
    levels = [level]
    offset = 0
    while level.size(1) > 1:
        offset += level.size(1)
        children = F.pad(level, (0, 0, 0, -level.size(1) % fanout)).unflatten(1, (-1, fanout))
        if level.dtype == torch.uint8:
            level = children[:, :, 0].clone()
            for child in children.unbind(2)[1:]:
                level.bitwise_or_(child)
        else:
            level = children.amax(2)
        level = level.masked_fill(~visible[:, offset:offset + level.size(1), None], 0)
        levels.append(level)
    if offset + level.size(1) != visible.size(1):
        raise ValueError("visibility must follow the balanced directory order")
    return levels


def _hard_topk(logits: Tensor, k: int, training: bool) -> Tensor:
    # Stable tie break on bit index, shared by the writer and query encoder.
    idx = logits.argsort(dim=-1, descending=True, stable=True)[..., :k]
    hard = torch.zeros_like(logits).scatter_(-1, idx, 1)
    if training:
        soft = k * logits.softmax(-1)
        hard = hard + (soft - soft.detach())
    return hard


def membership_examples(present: Tensor) -> tuple[Tensor, Tensor]:
    """Return parent indices and [positive, crossed, wrong-relation] addresses.

    Prefer a missing intersection of two observed fields. A one-scope
    parent has no such intersection, so use two different near misses.
    """
    present = present.view(-1, 64, 16)
    has_e, has_r = present.any(2, keepdim=True), present.any(1, keepdim=True)
    wrong = ~present & has_e
    crossed = wrong & has_r
    # Prefer a distinct wrong relation on the positive entity. Fall back to
    # another absent pair only for a parent with saturated entity rows.
    positive = present.flatten(1).byte().argmax(1, keepdim=True)
    rank = (~present).byte() + wrong.byte()
    first = (rank + crossed.byte()).flatten(1).argmax(1, keepdim=True)
    same = torch.arange(64, device=present.device)[None, :] == positive // 16
    second_rank = rank + (wrong & ~has_r).byte() + 2 * (wrong & same[..., None]).byte()
    score, second = second_rank.flatten(1).scatter_(1, first, 0).max(1, keepdim=True)
    rows = (has_e.any((1, 2)) & (score[:, 0] > 0)).nonzero().flatten()
    return rows, torch.cat((positive, first, second), 1)[rows]


class JointBloomSketch(nn.Module):
    """A shared public codebook for packed R5 archive and query addresses."""

    def __init__(self, cfg: Config, arm: str):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}")
        self.cfg, self.arm = cfg, arm.removesuffix("_A")
        self.B_bits = {"original_soft128": 128, "Exact1024": 1024}.get(self.arm, 256)
        self.learned = self.arm in ("U", "J")
        if self.arm == "original_soft128":
            self.soft = NeuralBloomSketch(cfg)
        if self.learned:
            d = cfg.state_dim
            self.entity = nn.Embedding(64, d)
            self.relation = nn.Embedding(16, d)
            self.residual = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.LayerNorm(d),
                                          nn.Linear(d, 128))
        # Public tabulation hashes, one bit in each disjoint 32-bit lane.
        # The same seed and first four joint lanes are used in U and J.
        if self.B_bits == 256:
            gen = torch.Generator().manual_seed(803)
            if self.arm == "T256":
                e = torch.randint(32, (64, 4), generator=gen).repeat_interleave(16, 0)
                r = torch.randint(32, (16, 4), generator=gen).repeat(64, 1)
                hashes = torch.cat((e, r), 1)
            else:
                hashes = torch.randint(32, (1024, 8), generator=gen)[:, :4 if self.learned else 8]
            hashes = hashes + 32 * torch.arange(hashes.size(1))
            self.register_buffer("hashes", hashes, persistent=False)

    @property
    def node_bytes(self) -> int:
        return 512 if self.arm == "original_soft128" else self.B_bits // 8

    def _fixed_indices(self, address: Tensor) -> Tensor:
        if self.arm == "Exact1024":
            return address[..., None]
        return self.hashes[address]

    def encode(self, pairs: Tensor) -> Tensor:
        """Produce unpacked codes. Missing headers never set a bit."""
        e, r = pairs.unbind(-1)
        valid = (e >= 0) & (e < 64) & (r >= 0) & (r < 16)
        e, r = e.masked_fill(~valid, 0), r.masked_fill(~valid, 0)
        address = 16 * e + r
        if self.arm == "original_soft128":
            ids = torch.stack((e + syntax.ENTITY, r + syntax.REL), -1)
            codes = self.soft._pool(ids.reshape(-1, 2)).view(*address.shape, 128)
        else:
            indices = self._fixed_indices(address)
            codes = torch.zeros(*address.shape, 128 if self.learned else self.B_bits, device=e.device)
            codes.scatter_(-1, indices, 1)
            if self.learned:
                with torch.autocast(device_type=e.device.type, enabled=False):
                    x, y = self.entity(e), self.relation(r)
                    if self.arm == "J":
                        logits = self.residual(torch.cat((x, y, x * y), -1))
                        extra = _hard_topk(logits, 4, self.training)
                    else:
                        # Apply the same MLP independently. Separate half-planes
                        # guarantee two distinct bits per token, four per pair.
                        def token(z, start):
                            logits = self.residual(torch.cat((z, z.tanh(), z.square()), -1))
                            return _hard_topk(logits[..., start:start + 64], 2, self.training)

                        extra = torch.cat((token(x, 0), token(y, 64)), -1)
                    codes = torch.cat((codes, extra), -1)
        return codes.masked_fill(~valid[..., None], 0)

    def directory(self, tokens: Tensor, complete: Tensor, visible: Tensor) -> Tensor:
        headers = parse_public_headers(tokens, self.cfg, complete, visible)
        if not self.learned and self.arm != "original_soft128":
            # Fixed codes never need a gradient or a dense [pages,1024]
            # temporary. Their disjoint lanes write distinct bytes.
            address = 16 * headers[..., 0] + headers[..., 1]
            pos = self._fixed_indices(address.clamp_min(0))
            leaves = torch.zeros(*address.shape, self.node_bytes, dtype=torch.uint8, device=pos.device)
            values = (1 << (pos % 8)).byte().masked_fill((address < 0)[..., None], 0)
            leaves.scatter_(-1, pos // 8, values)
        else:
            leaves = self.encode(headers)
            if self.learned and not self.training:
                leaves = pack_bits(leaves)
        return torch.cat(_levels(leaves, visible, self.cfg.fanout), 1)

    def delete(self, nodes: Tensor, complete: Tensor, visible: Tensor, deleted: Tensor) -> Tensor:
        """Recompute ancestor ORs bottom-up, preserving bits supplied by siblings."""
        leaves = nodes[:, :complete.size(1)].masked_fill((~complete | deleted)[..., None], 0)
        return torch.cat(_levels(leaves, visible, self.cfg.fanout), 1)

    def membership_loss(self, headers: Tensor, nodes: Tensor, visible: Tensor) -> Tensor:
        address = 16 * headers[..., 0] + headers[..., 1]
        truth = torch.zeros(*address.shape, 1024, dtype=torch.bool, device=address.device)
        truth.scatter_(2, address.clamp_min(0)[..., None], (address >= 0)[..., None])
        parents = _levels(truth, visible, self.cfg.fanout)[1:]
        if not parents:
            return nodes.sum() * 0
        rows, examples = membership_examples(torch.cat(parents, 1))
        if not len(rows):
            return nodes.sum() * 0
        keys = torch.stack((examples // 16, examples % 16), -1)
        query = self.encode(keys)
        parent = nodes[:, headers.size(1):].flatten(0, 1)[rows]
        containment = (query * parent[:, None]).sum(-1) / 8
        labels = torch.zeros_like(containment)
        labels[:, 0] = 1
        return F.binary_cross_entropy_with_logits(12 * (containment - 0.875), labels)


@dataclass(kw_only=True)
class _JointRead(_BloomRead):
    requests: Tensor
    goals: Tensor


@dataclass
class _ReadContext:
    sequence: Tensor
    cached_base: Tensor
    local_override: Tensor


@dataclass
class _SetTrial:
    sequence: Tensor
    pages: Tensor                   # [group, set, goal, attachment]
    feasible: Tensor
    cached_base: Tensor
    local_override: Tensor
    prediction: Tensor


def counterfactual_rewards(pages: Tensor, roles: Tensor, cached_base: Tensor,
                           local_override: Tensor) -> Tensor:
    """Training labels for additional grounded R5 goals over the empty purchase.

    The training harness joins target roles *after* the forward pass. Score
    each executable attachment, including the B prerequisite of G2.
    """
    d, b, o = roles[:, None, None, :].unbind(-1)
    detail = (pages[:, :, 0] == d).any(-1)
    base = (pages[:, :, 1] == b).any(-1)
    status_b = (pages[:, :, 2] == b).any(-1) | cached_base[:, None]
    status_o = (pages[:, :, 2] == o).any(-1) | local_override[:, None]
    status = status_b & status_o & ~(cached_base & local_override)[:, None]
    return torch.stack((detail, base & ~cached_base[:, None], status), -1).float()


class ConditionalAllocator(MultiCenterMoEViewRouter):
    """Navigate the same balanced tree, then optimize a physical four-page shortlist."""

    def __init__(self, cfg: Config):
        super().__init__(cfg, decouple_budget=False)
        with torch.random.fork_rng(devices=[]):
            # Per member: public key, three route bids and a presence flag.
            self.utility = nn.Sequential(nn.Linear(2 * (cfg.state_dim + 4) + 5, 64),
                                         nn.GELU(), nn.Linear(64, 3))
        options = [pair + (4,) * (2 - k) for k in range(3) for pair in combinations(range(4), k)]
        self.register_buffer("options", torch.tensor(options), persistent=False)
        self.trials: list[_SetTrial] = []
        self.context: _ReadContext | None = None
        self.shortlist_bytes = self.shortlist_pages = 0

    def counterfactual_loss(self, training_roles: Tensor) -> Tensor:
        if not self.training:
            raise RuntimeError("counterfactual labels are training-only")
        losses = []
        for trial in self.trials:
            labels = counterfactual_rewards(trial.pages, training_roles[trial.sequence],
                                            trial.cached_base, trial.local_override)
            losses.append((trial.prediction - labels).square()[trial.feasible])
        return torch.cat(losses).mean() if losses else self.utility[-1].weight.sum() * 0

    def allocate(self, slate, scores, goals, preferences, groups, remaining):
        leaf = slate.valid & (slate.kinds == Kind.LEAF)
        if not leaf.any():
            # All balanced R5 paths reach the leaf slate together. STOP is
            # available as the empty physical set at that final decision.
            navigation = replace(slate, valid=slate.valid & (slate.kinds == Kind.CHILD))
            return super().allocate(navigation, scores, goals, preferences, groups, remaining)

        labels, group = groups.unique(return_inverse=True)
        n, width = len(labels), scores.size(1)
        valid = leaf & (slate.ids >= 0) & torch.isfinite(scores) & torch.isfinite(slate.features).all(-1)
        valid &= (torch.isfinite(slate.resource_cost) & (slate.resource_cost >= 0)).all(-1)
        ids = slate.ids.new_full((n, 3, width), -1)
        bids = scores.new_full(ids.shape, -torch.inf, dtype=torch.float32)
        ids[group, goals] = slate.ids.masked_fill(~valid, -1)
        bids[group, goals] = scores.detach().float().masked_fill(~valid, -torch.inf)
        ids, bids = ids.flatten(1), bids.flatten(1)
        cols, present = _top_distinct(ids, bids, ids >= 0, 4)
        candidates = ids.gather(1, cols).masked_fill(~present, -1)
        # Retain the actual attachments of each view, even when its beam
        # omitted a page that another view reached.
        match = valid[:, None] & (slate.ids[:, None] == candidates[group, :, None])
        offered = match.any(2)
        pos = scores.detach()[:, None].masked_fill(~match, -torch.inf).argmax(2)
        row = torch.arange(len(group), device=group.device)[:, None]
        goal_bids = bids.new_zeros(n, 4, 3)
        goal_bids[group, :, goals] = scores.detach()[row, pos].float().masked_fill(~offered, 0)
        source = groups.new_zeros(n, 3)
        source[group, goals] = row[:, 0]
        proposer = source.gather(1, cols // width)
        keys = slate.features.detach()[proposer, cols % width].float().masked_fill(~present[..., None], 0)
        member = torch.cat((keys, goal_bids, present[..., None].float()), -1)
        left, right = F.pad(member, (0, 0, 0, 1))[:, self.options].unbind(2)

        cap = remaining.float().new_full((n, remaining.size(1)), torch.inf)
        cap.scatter_reduce_(0, group[:, None].expand_as(remaining), remaining.float(), "amin")
        cost = slate.resource_cost[row, pos].float().masked_fill(~offered[..., None], 0)
        if cost.size(-1) == 2:
            native = remaining[:, :1] != remaining[:, 1:]
            cost[..., 1].masked_fill_(native & (cost == 1).all(-1), self.cfg.page)
        prices = cost.new_zeros(n, 5, cost.size(-1))
        prices[:, :4].scatter_reduce_(0, group[:, None, None].expand_as(cost), cost, "amax")
        charges = prices[:, self.options].sum(2)
        feasible = F.pad(present, (0, 1), value=True)[:, self.options].all(2)
        feasible &= (charges <= cap[:, None]).all(-1)

        active = present.new_zeros(n, 3)
        active[group, goals] = True
        cached = override = present.new_zeros(n)
        if self.context is not None:
            cached = self.context.cached_base[labels]
            override = self.context.local_override[labels]
        context = torch.cat((active, cached[:, None], override[:, None]), 1).float()
        features = torch.cat((left + right, left * right, context[:, None].expand(-1, len(self.options), -1)), -1)
        with torch.autocast(device_type=scores.device.type, enabled=False):
            prediction = self.utility(features.detach())
        marginal = prediction - prediction[:, :1]
        can_gain = active.clone()
        can_gain[:, 1] &= ~cached
        can_gain[:, 2] &= ~(cached & override)
        pref = preferences.new_zeros(n, 3)
        pref[group] = preferences
        utility = (marginal * (pref.float() * can_gain)[:, None]).sum(-1)
        winner = utility.masked_fill(~feasible, -torch.inf).argmax(1)
        chosen = self.options[winner[group]]
        mask = F.pad(offered, (0, 1)).gather(1, chosen)
        idx = F.pad(pos, (0, 1)).gather(1, chosen).masked_fill(~mask, 0)
        stamps = self._stamps(slate.provenance, idx, mask, goals, groups)
        self.last_alloc_cols = len(self.options)
        self.last_unique_phys_cost = charges[torch.arange(n, device=groups.device), winner]
        self.shortlist_bytes += _nbytes(candidates, member, prices[:, :4])
        self.shortlist_pages += present.sum()
        if self.training:
            attached = candidates.new_full((n, 3, 5), -1)
            attached[group, goals, :4] = candidates[group].masked_fill(~offered, -1)
            pages = attached[:, :, self.options].transpose(1, 2)
            seq = labels if self.context is None else self.context.sequence[labels]
            self.trials.append(_SetTrial(seq, pages, feasible, cached, override, prediction))
        return idx, mask, stamps, scores.new_zeros(())


def _operative_override(prompt: Tensor) -> Tensor:
    """R5 suffix: an unquoted complete exception immediately before the query."""
    edit = prompt[:, -10:-4]
    if edit.size(1) != 6:
        return prompt.new_zeros(len(prompt), dtype=torch.bool)
    return ((edit[:, 0] == syntax.MOD_A) & (edit[:, 1] == syntax.EXCEP_OPEN)
            & (edit[:, 2:4] == prompt[:, -3:-1]).all(-1) & (edit[:, 5] == syntax.EXCEP_CLOSE))


class JointBloomExecutor(HegelKVExecutor):
    """Use the frozen R5 writer, routing loop, dependency stamps and paid reader."""

    def __init__(self, cfg: Config, arm: str):
        if cfg.top_pages != 2 or cfg.n_goals != 3:
            raise ValueError("packed R5 requires top_pages=2 and three goals")
        views = ConditionalAllocator(cfg) if arm.endswith("_A") else MultiCenterMoEViewRouter(cfg)
        super().__init__(cfg, views=views, use_address_sketch=False)
        with torch.no_grad():
            self.address.weight.copy_(self.context.weight)
            nn.init.eye_(self.topology.key.weight)
        with torch.random.fork_rng(devices=[]):
            self.bloom = JointBloomSketch(cfg, arm)

    def _prefill(self, batch):
        host = super()._prefill(batch)
        archive = host.archive
        nodes = self.bloom.directory(archive.tokens, archive.complete, archive.visible)
        archive.address_sketch = nodes
        if self.training and self.bloom.learned:
            pairs = parse_public_headers(archive.tokens, self.cfg, archive.complete, archive.visible)
            loss = self.bloom.membership_loss(pairs, nodes, archive.visible)
            host.aux = host.aux + MEMBERSHIP_WEIGHT * loss
        tel = host.telemetry
        size = _nbytes(nodes)
        host.telemetry = replace(
            tel, totals={**tel.totals, "build_bytes": tel.totals["build_bytes"] + size},
            peaks={**tel.peaks, "persistent_bytes": tel.peaks["persistent_bytes"] + size},
        )
        return host

    def _read(self, batch, host, archive, state, return_trace=False, return_snapshot=False):
        self.views.reset_center_stats()
        conditional = isinstance(self.views, ConditionalAllocator)
        if conditional:
            self.views.trials.clear()
            self.views.shortlist_bytes = 0
            self.views.shortlist_pages = batch.cut.new_zeros(())
            # This cache exists only for one preference replay. It contains
            # matching G1 pages from the paid reader, never the archive index.
            self._base = batch.cut.new_full((len(batch.cut), self.cfg.page), -1)
            self._base_epoch = batch.cut.new_full((len(batch.cut),), -1)
        try:
            result = super()._read(batch, host, archive, state, return_trace, return_snapshot)
            if conditional:
                extra = result.telemetry.extra
                extra["shortlist_bytes"] = batch.cut.new_tensor(self.views.shortlist_bytes)
                extra["shortlist_pages"] = self.views.shortlist_pages
                result.telemetry.totals["read_bytes"] += self.views.shortlist_bytes
            return result
        finally:
            if conditional:
                self._base = self._base_epoch = None
                self.views.context = None

    def _route(self, batch, archive, state, requests, q, prompt, telemetry, rounds,
               corrections, history, pricing):
        sequence, groups = pricing[:2]
        goals = batch.goal_id.flatten()[requests]
        extra = telemetry.extra
        if "paid_pages" in extra and "base_available_to_g2" not in extra:
            extra["base_available_to_g2"] = batch.valid.new_zeros(batch.cut.shape)
        if isinstance(self.views, ConditionalAllocator):
            views = self.views
            seq, group = sequence[requests], groups[requests]
            sequences = torch.zeros_like(groups)
            sequences[group] = seq
            local_override = torch.zeros_like(groups, dtype=torch.bool)
            local_override[group] = _operative_override(prompt[requests])
            # An invalidated G1 always reroutes. In addition to this stamp
            # check, require an actual matching, previously paid base record.
            fresh_base = torch.zeros_like(groups, dtype=torch.bool)
            fresh_base[group[goals == 1]] = True
            same_key = (self._base[seq, 1:3] == prompt[requests, -3:-1]).all(-1)
            cached_base = torch.zeros_like(fresh_base)
            cached_base[group] = (~fresh_base[group] & same_key & (self._base_epoch[seq] == views.base_epoch))
            views.context = _ReadContext(sequences, cached_base, local_override)

        read = _JointRead(
            **vars(replace(archive, address_sketch=None)), node_bits=archive.address_sketch,
            query_bits=self.bloom.encode(query_headers(batch)), read_bytes=batch.cut.new_zeros(()),
            requests=requests, goals=goals,
        )
        result = super()._route(batch, read, state, requests, q, prompt, telemetry, rounds,
                                corrections, history, pricing)
        telemetry.totals["read_bytes"] += read.read_bytes
        extra["sketch_read_bytes"] = extra.get("sketch_read_bytes", 0) + read.read_bytes
        return result

    def _candidates(self, archive, *args, **kwargs):
        result = super()._candidates(archive, *args, **kwargs)
        active, slate, scores, _, _, targets = result[:6]
        vertical = ((slate.kinds == Kind.CHILD) | (slate.kinds == Kind.LEAF)) & slate.valid
        row, col = vertical.nonzero(as_tuple=True)
        bits = archive.node_bits[active[row], targets[row, col]]
        archive.read_bytes.add_(_nbytes(bits))
        if bits.dtype == torch.uint8:
            bits = unpack_bits(bits)
        query = archive.query_bits[active[row]]
        fraction = torch.minimum(bits, query).sum(-1) / query.sum(-1).clamp_min(1e-7)
        bonus = torch.zeros_like(scores, dtype=torch.float32)
        bonus[row, col] = 8 * fraction.square()
        return active, slate, scores + bonus, *result[3:]

    def _gather(self, archive, pages, feature, owners, sequence, telemetry, prompt, *, budget_groups=None):
        result = super()._gather(archive, pages, feature, owners, sequence, telemetry, prompt,
                                 budget_groups=budget_groups)
        features, copy, available, observed, record = result
        conditional = isinstance(self.views, ConditionalAllocator)
        flags = telemetry.extra.get("base_available_to_g2")
        if not conditional and (flags is None or observed is None):
            return result
        if observed is None:
            observed = pages.new_full((*pages.shape, self.cfg.page), -2)
        # Match BASE only among this request's actual reader inputs.
        base = ((observed[..., 0] == syntax.REC_OPEN) & (observed[..., 3] == syntax.BASE)
                & (observed[..., 5] == syntax.SHARED) & (observed[..., 7] == syntax.REC_CLOSE)
                & (observed[..., 1:3] == prompt[:, None, -3:-1]).all(-1))
        has_base = base.any(1)
        g2 = archive.goals == 2
        if conditional:
            row, col = (base & (archive.goals == 1)[:, None]).nonzero(as_tuple=True)
            self._base[sequence[row]] = observed[row, col]
            self._base_epoch[sequence[row]] = self.views.base_epoch
            # Feed cached public B to the syntax reader only. Keep page charges
            # and copying unchanged, preserving a matching O in the other slot.
            use = self.views.context.cached_base[owners] & g2 & ~has_base
            override = ((observed[..., 0] == syntax.EXCEP_OPEN)
                        & (observed[..., 1:3] == prompt[:, None, -3:-1]).all(-1))
            slot = override.long().argmin(1)
            observed[use, slot[use]] = self._base[sequence[use]]
            has_base |= use
        if flags is not None:
            flags.view(-1)[archive.requests] = g2 & has_base
        return features, copy, available, observed, record


def build_t8b_arm(arm: str, cfg: Config) -> JointBloomExecutor:
    return JointBloomExecutor(cfg, arm)


@torch.no_grad()
def subtree_counts(sketch: JointBloomSketch, batch: PublicBatch, archive) -> dict[int, Tensor]:
    """Offline numerator and denominator per root-relative depth, before beam pruning."""
    pairs = parse_public_headers(archive.tokens, sketch.cfg, archive.complete, archive.visible)
    keys = query_headers(batch)
    exact = (pairs == keys[:, None]).all(-1) & (keys[:, :1] >= 0)
    truth = _levels(exact[..., None], archive.visible, sketch.cfg.fanout)
    nodes = archive.address_sketch
    query = sketch.encode(keys)[:, None]
    if nodes.dtype == torch.uint8:
        query = pack_bits(query)
        matched = ((nodes & query) == query).all(-1)
    else:
        matched = (nodes >= query).all(-1)
    negative = archive.visible & (keys[:, :1] >= 0) & ~torch.cat(truth, 1).squeeze(-1)
    result = {}
    start = 0
    for index, level in enumerate(truth):
        end = start + level.size(1)
        absent = negative[:, start:end]
        result[len(truth) - 1 - index] = torch.stack(((matched[:, start:end] & absent).sum(), absent.sum()))
        start = end
    return result


ACTIONS = ("DB", "BO", "DO", "STOP", "OTHER")
ROLES = ("detail", "base", "override")


def audit_pages(result, role_pages: Tensor) -> dict[str, Tensor]:
    """Join target IDs only after inference. Each output has [world, cut, ...] axes.

    The trace retains pre-remap resource costs. The reader's paid_pages
    includes cached attachments, including copies shared by multiple goals.
    """
    trace = result.route
    extra = result.telemetry.extra
    n = len(role_pages)
    debit = (trace.chosen & trace.valid & (trace.kind == Kind.LEAF) & (trace.cost[..., 0] > 0))
    charged = trace.ids.masked_fill(~debit, -1).reshape(n, 2, -1)
    paid = (charged >= 0).sum(-1)
    if (paid > 2).any() or paid.sum() != extra["fetched_pages"]:
        raise RuntimeError("physical fetch count or two-page cap violated")
    paid_hits = (charged[..., None] == role_pages[:, None, None]).any(2)
    reused = ~trace.valid.any((-1, -2))
    carried = extra["paid_pages"].masked_fill(~reused[..., None], -1).view(n, 2, 3, -1)
    ordered = carried.flatten(2).sort(-1).values
    unique = (ordered >= 0) & (ordered != F.pad(ordered[..., :-1], (1, 0), value=-1))
    cached_hits = (carried[..., None] == role_pages[:, None, None, None]).any(3)
    # Only G1/G2 stamp B and only G2 stamps O. In particular an incidental
    # B page on a reused detail request cannot survive a base revision.
    d = cached_hits[:, :, 0, 0]
    b = cached_hits[:, :, 1:, 1].any(2)
    o = cached_hits[:, :, 2, 2]
    carried_hits = torch.stack((d, b, o), -1)
    base_available_to_g2 = extra["base_available_to_g2"].view(n, 2, 3)[:, :, 2]
    detail, base, override = paid_hits.unbind(2)
    db, bo, do = detail & base, base & override, detail & override
    stop = paid == 0
    actions = torch.stack((db, bo, do, stop, ~(db | bo | do | stop)), -1)
    return {
        "newly_paid_pages": paid, "carried_pages": unique.sum(-1),
        "paid_hits": paid_hits, "carried_hits": carried_hits,
        "role_hits": paid_hits | carried_hits, "actions": actions,
        "do_without_cached_base": do & ~base_available_to_g2,
    }
