"""Regime S models sharing one causal decoder and one structured-memory interface."""

from __future__ import annotations

import hashlib
import random
from dataclasses import replace
from itertools import combinations
from math import log, sqrt
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .atms import compute_record_eligibility
from .backbone import SharedBackbone, _segments
from .config import (
    ALL_ARMS, ANS_ID, PAD_ID, QUERY_SEP_ID, REC_HDR_ID, REC_VAL_ID, ModelConfig,
)
from .contracts import BatchSample, ForwardOutput, MemoryContext, StructuredRecord


def c3_scan_sequential_ref(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Inclusive prefixes of x -> a*x + b, with time on the penultimate axis."""
    scale, shift = torch.ones_like(a[..., 0, :]), torch.zeros_like(b[..., 0, :])
    scales, shifts = [], []
    for ai, bi in zip(a.unbind(-2), b.unbind(-2)):
        scale, shift = ai * scale, ai * shift + bi
        scales.append(scale)
        shifts.append(shift)
    return torch.stack(scales, -2), torch.stack(shifts, -2)


def _dyadic_states(a: Tensor, b: Tensor, levels: int) -> Tensor:
    """Pack the chronological disjoint blocks for each prefix into fixed storage.

    A slot below the top holds one complete block of length 2**level, or
    identity. The top slot folds all older complete blocks when capacity is
    reached. The time axis batches independent snapshots for teacher forcing.
    """
    n = a.size(-2)
    counts = torch.arange(1, n + 1, device=a.device)
    slots = []
    for level in range(levels):
        top = level == levels - 1
        if top:
            # Inclusive prefix scan over the remaining coarse blocks.
            stride = 1
            while stride < a.size(-2):
                right = a[..., stride:, :]
                b = torch.cat((b[..., :stride, :], right * b[..., :-stride, :] + b[..., stride:, :]), -2)
                a = torch.cat((a[..., :stride, :], right * a[..., :-stride, :]), -2)
                stride *= 2
        # Entry zero is the empty interval. The most recent complete
        # block is live precisely when its bit is set in the prefix length.
        index = counts if top else counts * (counts % 2)
        scales = F.pad(a, (0, 0, 1, 0), value=1).index_select(-2, index)
        shifts = F.pad(b, (0, 0, 1, 0)).index_select(-2, index)
        slots.append(torch.stack((scales, shifts), -2))
        if not top:
            right = a[..., 1::2, :]
            b = right * b[..., :-1:2, :] + b[..., 1::2, :]
            a = right * a[..., :-1:2, :]
            counts = counts // 2
    return torch.stack(slots, -3)


def _compose_slots(states: Tensor) -> tuple[Tensor, Tensor]:
    # The highest occupied level is the oldest map. Apply newer maps on the left.
    scale, shift = states[..., -1, :, :].unbind(-2)
    for i in range(states.size(-3) - 2, -1, -1):
        a, b = states[..., i, :, :].unbind(-2)
        scale, shift = a * scale, a * shift + b
    return scale, shift


def c3_scan_parallel(a: Tensor, b: Tensor, num_levels: int | None = None) -> tuple[Tensor, Tensor]:
    """Inclusive parallel affine scan, preserving the order of all updates."""
    return _compose_slots(_dyadic_states(a, b, num_levels or a.size(-2).bit_length()))


class _OrderedMemory(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.update = nn.Linear(cfg.d_model, 2 * cfg.c3_state_dim, bias=False)
        self.read = nn.Linear(cfg.c3_state_dim, cfg.d_model, bias=False)

    def forward(
        self, x: Tensor, segments: Tensor | None, memory: MemoryContext | None,
        backbone: SharedBackbone,
    ) -> tuple[Tensor, int]:
        size = self.cfg.chunk_size
        # Structured memory has a single entrance into the isolated query.
        # Reconstruct its chronological stream even for query-only inputs.
        structured = memory is not None and bool(memory.records)
        if structured:
            stream = [
                token
                for record in sorted(memory.records, key=lambda r: r.physical_pos)
                for token in (REC_HDR_ID, *record.header_token_ids, REC_VAL_ID, *record.payload_token_ids)
            ]
            ids = torch.tensor([stream], device=x.device)
            source = backbone.encode_chunks(ids)
        else:
            source = x
        length = source.size(1)
        ends = torch.arange(0, length, size, device=x.device).add(size - 1).clamp_max(length - 1)
        a, b = self.update(source[:, ends]).float().chunk(2, -1)
        a = a.sigmoid()
        if not structured and segments is not None:
            docs = segments[:, ends]
            same = F.pad(docs[:, 1:] == docs[:, :-1], (1, 0), value=False)
            a = a * same.unsqueeze(-1)
        states = _dyadic_states(a, b, self.cfg.c3_num_levels)
        # Count the actual FP32 (A,B) slots for one stream at one boundary.
        bits = states[0, 0].numel() * states.element_size() * 8
        if structured:
            _, final = _compose_slots(states[:, -1:])
            delta = self.read(final.to(x.dtype))
            start = memory.query_start_idx
            if segments is not None:
                delta = delta * (segments[:, start:] == segments[:, start:start + 1]).unsqueeze(-1)
            return torch.cat((x[:, :start], x[:, start:] + delta), dim=1), bits

        # A chunk can only read the state *before* that chunk. Within a page
        # containing a boundary, suppress the previous state from the cut on.
        _, prefixes = _compose_slots(states)
        prior = F.pad(self.read(prefixes[:, :-1].to(x.dtype)), (0, 0, 1, 0))
        delta = prior.repeat_interleave(size, dim=1)[:, :length]
        if segments is not None:
            prev_doc = F.pad(docs[:, :-1], (1, 0), value=-1)
            aligned = prev_doc.repeat_interleave(size, dim=1)[:, :length]
            delta = delta * (segments == aligned).unsqueeze(-1)
        return x + delta, bits


def _masked_log_probs(scores: Tensor, mask: Tensor) -> Tensor:
    """Return log probabilities with zero mass, including for an empty row."""
    masked = scores.float().masked_fill(~mask, -torch.inf)
    safe = torch.where(mask.any(-1, keepdim=True), masked, 0.0)
    return F.log_softmax(safe, dim=-1).masked_fill(~mask, -torch.inf)


class _ValueAttention(nn.Module):
    """One full-width MHA block. Differential heads split their Q and K in half."""

    def __init__(self, cfg: ModelConfig, differential: bool):
        super().__init__()
        self.heads = cfg.n_heads
        self.q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.diff_lambda = nn.Parameter(torch.tensor(cfg.diff_lambda_init)) if differential else None

    def forward(
        self, query: Tensor, values: Tensor, eligible: Tensor, distractors: Tensor | None = None,
        log_prior: Tensor | None = None, reduce_sensitivity: bool = True,
    ) -> tuple[Tensor, Tensor | None]:
        def heads(x: Tensor) -> Tensor:
            return x.unflatten(-1, (self.heads, -1)).transpose(-3, -2)

        q, k, v = heads(self.q(query)), heads(self.k(values)), heads(self.v(values))
        sensitivity = None
        if self.diff_lambda is None and log_prior is None:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=eligible[..., None, None, :])
        elif self.diff_lambda is None:
            # The native C1 prior carries answer gradients back to the header scorer.
            with torch.autocast(query.device.type, enabled=False):
                scores = (q.float() @ k.float().transpose(-1, -2)) / sqrt(q.size(-1))
                scores = scores + log_prior.float()[..., None, None, :]
                alpha = _masked_log_probs(scores, eligible[..., None, None, :]).exp()
                y = alpha @ v.float()
            y = y.to(v.dtype)
        else:
            q1, q2 = q.chunk(2, -1)
            k1, k2 = k.chunk(2, -1)

            def weights(q: Tensor, k: Tensor) -> Tensor:
                scores = q @ k.transpose(-1, -2) / sqrt(q.size(-1))
                if log_prior is not None:
                    scores = scores + log_prior[..., None, None, :]
                return _masked_log_probs(scores, eligible[..., None, None, :]).exp()

            alpha = weights(q1, k1) - self.diff_lambda * weights(q2, k2)
            y = alpha.to(v.dtype) @ v
            if distractors is not None:
                per_token = (alpha.abs() * distractors[..., None, None, :]).sum(-1)
                sensitivity = per_token.mean() if reduce_sensitivity else per_token.mean(dim=(-1, -2))
        return self.o(y.transpose(-3, -2).flatten(-2)), sensitivity


def _validity_targets(records, inspected, device) -> Tensor:
    """Gather training labels only after the natural route has been committed."""
    return torch.tensor([records[i].is_valid_gt for i in inspected], device=device, dtype=torch.float32)


def _policy_eligible(memory: MemoryContext, ablation: str | None) -> tuple[bool, ...]:
    records, graph = memory.records, memory.graph
    verified = memory.eligible_mask or compute_record_eligibility(records, graph)
    if ablation in ("no_quarantine", "lww"):
        return (True,) * len(records)
    if ablation == "shuffle_proofs":
        if graph and graph.proofs:
            # A deterministic permutation changes the incoming dependencies,
            # preserving the number and arity of the proof clauses.
            shift = dict(zip(graph.nodes, graph.nodes[1:] + graph.nodes[:1]))
            proofs = {
                node: tuple(tuple(shift[p] for p in clause) for clause in clauses)
                for node, clauses in graph.proofs.items()
            }
            return compute_record_eligibility(records, replace(graph, proofs=proofs))
        return verified[1:] + verified[:1]
    return verified


def _pool_ids(rows: list[tuple[int, ...]], embedding: nn.Embedding) -> Tensor:
    """Pool ragged public token sequences with the tied embedding table."""
    device = embedding.weight.device
    lengths = torch.tensor([len(row) for row in rows], device=device)
    ids = torch.tensor([token for row in rows for token in row], dtype=torch.long, device=device)
    return F.embedding_bag(ids, embedding.weight, lengths.cumsum(0) - lengths, mode="mean")


def _page_sort_key(family_id: str, record: StructuredRecord) -> tuple[bytes, str]:
    digest = hashlib.blake2b(
        f"meis_v5_page:{family_id}:{record.record_id}".encode("utf-8"), digest_size=8,
    ).digest()
    return (digest, record.record_id)


def _proto_sort_key(family_id: str, record: StructuredRecord) -> tuple[bytes, str]:
    digest = hashlib.blake2b(
        f"meis_v5_proto:{family_id}:{record.record_id}".encode("utf-8"), digest_size=8,
    ).digest()
    return (digest, record.record_id)


def _normalize_layout_and_ablation(
    ablation: str | None, page_layout: str | None,
) -> tuple[str | None, str | None]:
    if page_layout not in (None, "sorted", "random_balanced", "rank_stratified"):
        raise ValueError(f"Unknown page_layout: {page_layout!r}")
    aliases = {
        "random_balanced_pages": (None, "random_balanced"),
        "rank_stratified_pages": (None, "rank_stratified"),
        "force_gold_page_only_random": ("force_gold_page_only", "random_balanced"),
    }
    if ablation not in aliases:
        return ablation, page_layout
    action, layout = aliases[ablation]
    if page_layout is not None and page_layout != layout:
        raise ValueError(f"Conflicting ablation {ablation!r} and page_layout {page_layout!r}")
    return action, layout


class _PageSummaries(NamedTuple):
    vectors: Tensor
    valid_mask: Tensor


_BALANCED_SIGNS: dict[tuple[int, str], Tensor] = {}
_BALANCED_BINARY_PARTITIONS: dict[tuple[int, str], Tensor] = {}
_BALANCED_PROTO_INDEX: dict[tuple[int, int, str], Tensor] = {}


def _balanced_sign_matrix(page_size: int, device: torch.device) -> Tensor:
    """Fix index zero on the positive page to enumerate each unordered split once."""
    key = (page_size, str(device))
    if key not in _BALANCED_SIGNS:
        # A diagnostic under inference_mode may populate the cache before training.
        with torch.inference_mode(False):
            positive = torch.tensor(
                [(0, *rest) for rest in combinations(range(1, 2 * page_size), page_size - 1)],
                device=device,
            )
            signs = torch.full((len(positive), 2 * page_size), -1.0, dtype=torch.float32, device=device)
            _BALANCED_SIGNS[key] = signs.scatter_(1, positive, 1.0)
    return _BALANCED_SIGNS[key]


def _balanced_binary_matrix(page_size: int, device: torch.device) -> Tensor:
    """Return the positive-page membership mask for each balanced split."""
    key = (page_size, str(device))
    if key not in _BALANCED_BINARY_PARTITIONS:
        with torch.inference_mode(False):
            _BALANCED_BINARY_PARTITIONS[key] = 0.5 * (_balanced_sign_matrix(page_size, device) + 1.0)
    return _BALANCED_BINARY_PARTITIONS[key]


def _balanced_partition_indices(page_size: int, num_prototypes: int, device: torch.device) -> Tensor:
    """Split the two ascending pages in each balanced sign row into equal groups."""
    if num_prototypes < 1 or page_size % num_prototypes:
        raise ValueError("num_prototypes must be positive and divide page_size")
    key = (page_size, num_prototypes, str(device))
    if key not in _BALANCED_PROTO_INDEX:
        with torch.inference_mode(False):
            rows = []
            for rest in combinations(range(1, 2 * page_size), page_size - 1):
                pos = (0, *rest)
                pos_set = set(pos)
                neg = tuple(j for j in range(2 * page_size) if j not in pos_set)
                rows.append((pos, neg))
            g = page_size // num_prototypes
            _BALANCED_PROTO_INDEX[key] = torch.tensor(rows, dtype=torch.long, device=device).reshape(
                len(rows), 2, num_prototypes, g,
            )
    return _BALANCED_PROTO_INDEX[key]


def _has_scope_entity(header: tuple[int, ...]) -> bool:
    return len(header) >= 5 and header[4] in (9, 10, 12)  # ROOT, PROOF, RESTORE


def _public_header_roles(header: tuple[int, ...]) -> tuple[int, ...]:
    """Parse the public serialization, keeping premise and group roles distinct."""
    if not _has_scope_entity(header):
        return (0,) * len(header)
    roles = [1, 2, 3, 4, 5]  # scope, entity, node, epoch, kind
    pos = len(roles)
    while pos < len(header):
        if header[pos] == 13 and pos + 2 < len(header):  # EDGE, premise, group
            roles.extend((6, 7, 8))
            pos += 3
        elif header[pos] == 14 and pos + 1 < len(header):  # DELETE, deleted node
            roles.extend((9, 10))
            pos += 2
        else:
            roles.append(11 if header[pos] == 11 else 0)  # REVOKE or unknown
            pos += 1
    return tuple(roles)


def _query_public_fields(sample: BatchSample) -> tuple[int, ...]:
    start = sample.memory.query_start_idx
    tokens = sample.input_ids[0, start:].tolist()
    if ANS_ID in tokens:
        tokens = tokens[:tokens.index(ANS_ID)]
    if tokens and tokens[0] == QUERY_SEP_ID:
        tokens = tokens[1:]
    if tokens and tokens[0] == 15:  # CONFIRM
        tokens = tokens[1:]
    return tuple(tokens)


class _RelationalHeaderLayer(nn.Module):
    """One pre-norm layer with a shared equality relation inside each header."""

    def __init__(self, d: int, nhead: int, d_ff: int):
        super().__init__()
        self.nhead = nhead
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.norm2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d, bias=False)
        self.eq_bias = nn.Parameter(torch.zeros(nhead))
        self.eq_val = nn.Parameter(torch.empty(nhead, d // nhead))
        self.eq_resid = nn.Parameter(torch.empty(d))
        nn.init.normal_(self.eq_val, std=0.02)
        nn.init.normal_(self.eq_resid, std=0.02)

    def forward(self, x: Tensor, R: Tensor, keep: Tensor) -> Tensor:
        x = x + R.amax(dim=-1, keepdim=True).to(x.dtype) * self.eq_resid
        q, k, v = (t.unflatten(-1, (self.nhead, -1)).transpose(1, 2)
                   for t in self.qkv(self.norm1(x)).chunk(3, dim=-1))
        with torch.autocast(x.device.type, enabled=False):
            scores = (q.float() @ k.float().transpose(-1, -2)) / sqrt(q.size(-1))
            scores = scores + self.eq_bias.float()[None, :, None, None] * R[:, None]
            scores = scores.masked_fill(~keep[:, None, None, :], -torch.inf)
            attn = F.softmax(scores, dim=-1).masked_fill(~keep[:, None, :, None], 0.0)
            # Factor the shared relation value out of the sum over keys.
            mass = (attn * R[:, None]).sum(-1, keepdim=True)
            y = (attn @ v.float()) + mass * self.eq_val.float()[None, :, None, :]
        x = x + self.out(y.to(x.dtype).transpose(1, 2).flatten(-2))
        return x + self.fc2(F.silu(self.fc1(self.norm2(x))))


class _MemoryReader(nn.Module):
    def __init__(self, arm: str, cfg: ModelConfig):
        super().__init__()
        self.arm, self.cfg = arm, cfg
        self.addr = nn.Linear(cfg.d_model, cfg.address_dim, bias=False)
        self.valid = nn.Linear(cfg.d_model, cfg.address_dim, bias=False)
        self.q1 = nn.Linear(cfg.d_model, cfg.address_dim, bias=False)
        if arm in ("c4_rtr", "c2_fixed", "direct_ptr"):
            self.q2 = nn.Linear(cfg.d_model, cfg.address_dim, bias=False)
            self.binding = nn.Linear(cfg.address_dim, cfg.address_dim, bias=False)
        self.cross_attention = _ValueAttention(cfg, arm == "c1_diff")

        d = cfg.address_dim
        self.hdr_pos = nn.Embedding(64, d)
        nn.init.normal_(self.hdr_pos.weight, std=0.02)
        if cfg.header_encoder_mode == "attn":
            self.hdr_attn = nn.TransformerEncoderLayer(
                d, nhead=4, dim_feedforward=2 * d, dropout=0.0, activation=F.silu,
                batch_first=True, norm_first=True, bias=False,
            )
        elif cfg.header_encoder_mode == "rel_attn":
            self.hdr_rel_attn = _RelationalHeaderLayer(d, nhead=4, d_ff=2 * d)
        else:
            self.hdr_local = nn.Conv1d(d, d, 3, padding=1, bias=False)
        self.hdr_norm = nn.LayerNorm(d)
        self.relations = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d, nhead=4, dim_feedforward=2 * d, dropout=0.0, activation=F.silu,
                batch_first=True, norm_first=True, bias=False,
            ) for _ in range(2)
        )
        self.null_key = nn.Parameter(torch.zeros(d))
        # Initially prefer an eligible record. The validity log-gate starts near -log(2).
        self.null_bias = nn.Parameter(torch.tensor(-4.0))
        self.null_value = nn.Parameter(torch.empty(1, cfg.d_model))
        nn.init.normal_(self.null_value, std=0.02)
        if arm == "c4_rtr" and cfg.page_directory_mode == "norm_additive":
            dir_dim = cfg.address_dim if cfg.page_directory_dim is None else cfg.page_directory_dim
            self.page_key = nn.Linear(cfg.d_model, dir_dim, bias=False)
            self.q_bucket = nn.Linear(d, dir_dim, bias=False)
            self.page_log_tau = nn.Parameter(torch.tensor(log(cfg.page_directory_tau_init), dtype=torch.float32))
        if cfg.role_specific_matching:
            self.field_scope = nn.Linear(cfg.d_model, d, bias=False)
            self.field_entity = nn.Linear(cfg.d_model, d, bias=False)
            self.lambda_scope = nn.Parameter(torch.tensor(4.0, dtype=torch.float32))
            self.lambda_entity = nn.Parameter(torch.tensor(4.0, dtype=torch.float32))

    def encode_addresses(self, records: tuple[StructuredRecord, ...], embedding: nn.Embedding) -> Tensor:
        """Project only newly opened headers, retaining local premise/group order."""
        headers = [r.header_token_ids for r in records]
        width = max(map(len, headers))
        device = embedding.weight.device
        pos = torch.arange(width, device=device)
        lengths = torch.tensor([len(h) for h in headers], device=device)
        keep = pos < lengths[:, None]
        ids = torch.tensor([h + (PAD_ID,) * (width - len(h)) for h in headers], device=device)
        x = self.addr(embedding(ids)) + self.hdr_pos(pos.clamp_max(self.hdr_pos.num_embeddings - 1))
        if self.cfg.header_encoder_mode == "rel_attn":
            roles = torch.tensor([_public_header_roles(h) + (0,) * (width - len(h)) for h in headers],
                                 device=device)
            R = ((pos[:, None] != pos[None, :]) & keep[:, :, None] & keep[:, None, :]
                 & (ids[:, :, None] == ids[:, None, :]) & (roles[:, :, None] == roles[:, None, :]))
            x = self.hdr_rel_attn(x, R.float(), keep)
        elif self.cfg.header_encoder_mode == "attn":
            x = self.hdr_attn(x, src_key_padding_mask=~keep)
        else:
            local = self.hdr_local((x * keep[..., None]).transpose(1, 2)).transpose(1, 2)
            x = x + F.silu(local)
        return self.hdr_norm((x * keep[..., None]).sum(1) / lengths[:, None])

    def _field_match_penalty(self, indices, records, q_fields, embedding: nn.Embedding) -> Tensor:
        device = embedding.weight.device
        penalty = torch.zeros(len(indices), device=device, dtype=torch.float32)
        if not self.cfg.role_specific_matching or len(q_fields) != 2 or not indices:
            return penalty

        # Filling an absent field with its query ID gives exactly zero cost.
        scopes, entities = [], []
        for i in indices:
            h = records[i].header_token_ids
            both = _has_scope_entity(h)
            scopes.append(h[0] if both or len(h) == 3 else q_fields[0])
            entities.append(h[1] if both else q_fields[1])

        with torch.autocast(device.type, enabled=False):
            for query, keys, project, weight in (
                (q_fields[0], scopes, self.field_scope, self.lambda_scope),
                (q_fields[1], entities, self.field_entity, self.lambda_entity),
            ):
                if all(key == query for key in keys):
                    continue
                ids = torch.tensor([query, *keys], device=device)
                vectors = F.normalize(project(embedding(ids)).float(), dim=-1)
                distance = (1.0 - (vectors[0] * vectors[1:]).sum(-1)).clamp_min(0.0)
                # Avoid roundoff on exact matches, preserving their score relative to NULL.
                distance = distance.masked_fill(ids[1:] == query, 0.0)
                penalty = penalty + weight.float().clamp(0.0, 8.0) * distance
        return penalty

    def _partition_live_terminals(
        self, live_phys, t_limit, sample, ablation, training, eval_only, records,
        page_layout: str | None = None,
    ) -> list[tuple[int, ...]]:
        """Assign public keys to physical pages before any route supervision."""
        ablation, layout = _normalize_layout_and_ablation(ablation, page_layout)
        live = list(live_phys)
        if (training and not eval_only and self.cfg.page_directory_train_layout == "random_balanced"
                and layout is None):
            live = [live[i] for i in torch.randperm(len(live)).tolist()]
        elif layout == "random_balanced":
            live.sort(key=lambda i: _page_sort_key(sample.family_id, records[i]))
        else:
            live.sort(key=lambda i: (records[i].header_token_ids[-1], records[i].record_id))
        if layout == "rank_stratified":
            if len(live) == 2 * t_limit and t_limit % 2 == 0:
                low, high = live[:t_limit], live[t_limit:]
                rng = random.Random(f"rank_strat:{sample.family_id}")
                rng.shuffle(low)
                rng.shuffle(high)
                half = t_limit // 2
                return [tuple(low[:half] + high[:half]), tuple(low[half:] + high[half:])]
            # Alternate ranks within each pair of pages, including a partial pair.
            pages = []
            for j in range(0, len(live), 2 * t_limit):
                pair = live[j:j + 2 * t_limit]
                pages.extend(tuple(pair[k::2]) for k in range(min(2, len(pair))))
            return pages
        return [tuple(live[j:j + t_limit]) for j in range(0, len(live), t_limit)]

    def _build_page_summaries(
        self, pages, records, embedding: nn.Embedding, *, family_id: str = "",
        directory_bf16: bool = False,
    ) -> Tensor | _PageSummaries:
        """Sum unit public keys, scaling each group by its actual occupancy."""
        device = embedding.weight.device
        k = self.cfg.page_directory_num_prototypes
        with torch.autocast(device.type, enabled=False):
            if k == 1:
                width = max(map(len, pages))
                page_sizes = torch.tensor([len(page) for page in pages], device=device)
                page_mask = torch.arange(width, device=device) < page_sizes[:, None]
                token_ids = torch.tensor([
                    [records[i].header_token_ids[-1] for i in page] + [PAD_ID] * (width - len(page))
                    for page in pages
                ], device=device)
                key = F.normalize(self.page_key(embedding(token_ids)).float(), dim=-1)
                vectors = (key * page_mask.unsqueeze(-1)).sum(1) / page_sizes.float().clamp_min(1.0).sqrt()[:, None]
                return vectors.bfloat16() if directory_bf16 else vectors

            vectors = torch.zeros(len(pages), k, self.page_key.out_features, device=device, dtype=torch.float32)
            valid_mask = torch.zeros(len(pages), k, device=device, dtype=torch.bool)
            # Batch groups of equal occupancy so full pages need just one projection.
            by_size = {}
            for p, page in enumerate(pages):
                ordered = sorted(page, key=lambda i: _proto_sort_key(family_id, records[i]))
                q, r = divmod(len(ordered), k)
                start = 0
                for j in range(k):
                    size = q + (j < r)
                    if not size:
                        break
                    ids = [records[i].header_token_ids[-1] for i in ordered[start:start + size]]
                    by_size.setdefault(size, []).append((p, j, ids))
                    start += size
            for size, groups in by_size.items():
                rows, slots, ids = zip(*groups)
                keys = F.normalize(self.page_key(embedding(torch.tensor(ids, device=device))).float(), dim=-1)
                vectors[rows, slots] = keys.sum(dim=1) / sqrt(size)
                valid_mask[rows, slots] = True
            return _PageSummaries(vectors.bfloat16() if directory_bf16 else vectors, valid_mask)

    def _page_tau(self) -> Tensor:
        return self.page_log_tau.float().exp().clamp(
            self.cfg.page_directory_tau_min, self.cfg.page_directory_tau_max,
        )

    def _score_pages(self, summaries: Tensor | _PageSummaries, query_vec: Tensor) -> Tensor:
        if isinstance(summaries, _PageSummaries):
            vectors, valid = summaries
            with torch.autocast(vectors.device.type, enabled=False):
                u = F.normalize(self.q_bucket(query_vec.float()).float(), dim=-1)
                scores = (self._page_tau() * (vectors.float() @ u)).masked_fill(~valid, -torch.inf)
                counts = valid.sum(dim=-1)
                # Avoid undefined gradients through logsumexp of an empty page.
                safe_scores = scores.masked_fill(counts[:, None] == 0, 0.0)
                logits = torch.logsumexp(safe_scores, dim=-1) - counts.float().clamp_min(1.0).log()
                return logits.masked_fill(counts == 0, -torch.inf)
        with torch.autocast(summaries.device.type, enabled=False):
            if self.cfg.page_directory_mode == "legacy":
                return (query_vec.float() @ summaries.float().T).float() / sqrt(self.cfg.address_dim)
            u = F.normalize(self.q_bucket(query_vec.float()).float(), dim=-1)
            return self._page_tau() * (summaries.float() @ u)

    def _exhaustive_margins(
        self, live_phys, t_pos, records, embedding, address, t_limit, *, family_id: str = "",
    ) -> Tensor:
        """Gold-page logit minus the other page's logit for every balanced split."""
        return self._exhaustive_margins_and_scores(
            live_phys, t_pos, records, embedding, address, t_limit, family_id=family_id,
        )[0]

    def _exhaustive_margins_and_scores(
        self, live_phys, t_pos, records, embedding, address, t_limit, *, family_id: str = "",
    ) -> tuple[Tensor, Tensor, int]:
        """Return balanced margins, the underlying key scores and the target in score order."""
        device = embedding.weight.device
        k = self.cfg.page_directory_num_prototypes
        if k > 1:
            if t_limit % k or len(live_phys) != 2 * t_limit:
                raise ValueError("Exhaustive prototypes require two full pages divisible by K")
            live_canon = sorted(live_phys, key=lambda i: _proto_sort_key(family_id, records[i]))
            t_canon = live_canon.index(live_phys[t_pos])
        else:
            live_canon = live_phys
        with torch.autocast(device.type, enabled=False):
            key_ids = torch.tensor([records[i].header_token_ids[-1] for i in live_canon], device=device)
            E = F.normalize(self.page_key(embedding(key_ids)).float(), dim=-1)
            u = F.normalize(self.q_bucket(address.float()).float(), dim=-1)
            z = E @ u
            if k > 1 and k == t_limit:
                # Singleton groups share one set of weights across all balanced splits.
                P = _balanced_binary_matrix(t_limit, device)
                x = self._page_tau() * z
                shift = 0.5 * (x.max() + x.min())
                w = torch.exp(x - shift)
                left = P @ w
                right = (1.0 - P) @ w
                sign = 2.0 * P[:, t_canon] - 1.0
                margins = sign * (left.log() - right.log())
                return margins, z, t_canon
            S = _balanced_sign_matrix(t_limit, device)
            if k > 1:
                I = _balanced_partition_indices(t_limit, k, device)
                g = t_limit // k
                pair_scores = (self._page_tau() / sqrt(g)) * z[I].sum(dim=-1)
                page_logits = torch.logsumexp(pair_scores, dim=-1) - log(k)
                margins = S[:, t_canon] * (page_logits[:, 0] - page_logits[:, 1])
                return margins, z, t_canon
            delta = (self._page_tau() / sqrt(t_limit)) * (S @ z)
            return delta * S[:, t_pos], z, t_pos

    def encode_values(
        self, records: list[StructuredRecord], backbone: SharedBackbone, replay: bool,
    ) -> tuple[Tensor, Tensor]:
        """Encode only authorized spans. A mixed history page is never a value."""
        device = backbone.embedding.weight.device
        payloads = [r.payload_token_ids[:self.cfg.max_payload_tokens_per_record] for r in records]
        width = max(map(len, payloads))
        ids = torch.tensor([p + (PAD_ID,) * (width - len(p)) for p in payloads], device=device)
        lengths = torch.tensor([len(p) for p in payloads], device=device)
        keep = torch.arange(width, device=device) < lengths[:, None]
        # Public role names use the same byte vocabulary in tiny and full runs.
        roles = _pool_ids([tuple(8 + c for c in r.canonical_role.encode()) for r in records],
                          backbone.embedding)
        encode = backbone.encode_spans_from_raw_ids if replay else backbone.encode_chunks
        spans = encode(ids) + roles[:, None, :]
        return spans[keep], keep

    def _first_query(self, q: Tensor) -> Tensor:
        first = self.q1(q)
        if self.arm == "direct_ptr":
            # Equal projection allowance, with no data-dependent second address.
            first = self.q2(q) + self.binding(F.silu(first))
        return first

    @staticmethod
    def _binding_vectors(records, bindings, keys, allowed):
        """Include public continuation links from the same inspected binding set."""
        links = {records[i].entity_id: i for i in bindings
                 if allowed[i] and records[i].role == "binding"}
        vectors = {}
        for i in bindings:
            path = [i]
            while (link := links.get(records[path[-1]].binding_key)) is not None and link not in path:
                path.append(link)
            vectors[i] = keys[i]
            for link in path[1:]:
                vectors[i] = vectors[i] + keys[link]
        return vectors

    def _resolve(
        self, q: Tensor, embedding: nn.Embedding, sample: BatchSample, ablation: str | None, k: int,
        *, precomputed: tuple | None = None, eval_only: bool = False,
        supervise_fine_on_gold_bucket: bool = False, page_layout: str | None = None,
        directory_bf16: bool = False,
    ) -> dict:
        """Commit the natural route before computing any of its training objectives."""
        ablation, layout = _normalize_layout_and_ablation(ablation, page_layout)
        memory = sample.memory
        records = memory.records
        # Learned revision has no host authorization policy. Typed revision
        # retains its existing closure and public query constraints.
        if self.cfg.role_specific_matching and sample.kind == "f3_atms" and memory.graph is None:
            allowed = (True,) * len(records)
        else:
            allowed = _policy_eligible(memory, ablation)
        q_fields = _query_public_fields(sample) if self.cfg.role_specific_matching else ()
        terminal_allowed = allowed
        if (memory.graph is not None and memory.query_scope_id is not None
                and memory.query_entity_id is not None
                and ablation not in ("no_quarantine", "lww", "shuffle_proofs")):
            terminal_allowed = tuple(
                ok and r.scope_id == memory.query_scope_id and r.entity_id == memory.query_entity_id
                for ok, r in zip(allowed, records)
            )
        scale = sqrt(self.cfg.address_dim)
        two_pass = self.arm in ("c4_rtr", "c2_fixed")
        adaptive = self.arm == "c4_rtr"
        competing = sample.kind == "f2_interference" and self.arm in ("c1_sparse", "c1_diff")
        # Benchmark worlds keep their registered header budgets on the tiny decoder.
        benchmark = sample.kind in ("f1_binding", "f2_interference") or "tier" in sample.meta
        limits = ModelConfig if benchmark else self.cfg
        b_limit, t_limit = limits.binding_header_budget, limits.terminal_header_budget
        budget = b_limit + t_limit
        bindings = memory.pass1_candidate_indices
        if bindings is None:
            bindings = tuple(i for i, r in enumerate(records) if r.is_binding_header or r.role == "binding")
        terminals = tuple(i for i, r in enumerate(records)
                          if r.is_terminal_record or r.role in ("terminal", "neutral", "distractor"))
        oracle = ablation == "oracle_route" and not competing
        if oracle:
            live = {r.record_id for i, r in enumerate(records) if allowed[i]}
            oracle_b = set(memory.valid_binding_ids)
            oracle_t = set(memory.valid_terminal_ids)
            if two_pass and memory.valid_paths:
                pair = next(((b, t) for b, t in memory.valid_paths if b in live and t in live), None)
                oracle_b, oracle_t = ({pair[0]}, {pair[1]}) if pair else (set(), set())

        def directory(indices, limit):
            indices = tuple(dict.fromkeys(indices))
            if ablation == "lww":
                indices = sorted(indices, key=lambda i: (records[i].epoch, records[i].physical_pos),
                                 reverse=True)
            elif oracle:
                indices = sorted(indices, key=lambda i: records[i].record_id not in oracle_b | oracle_t)
            elif len(indices) > limit:
                indices = sorted(indices, key=lambda i: not allowed[i])
            return tuple(indices[:limit])

        if adaptive:
            initial = directory(bindings, b_limit)
        elif two_pass and ablation != "force_k16":
            initial = directory(bindings + terminals, budget)
        else:
            initial = directory(terminals + bindings, budget)
        extras = {"shortlist": initial, "inspected_headers_pass1": len(initial),
                  "fine_bucket_aux_used": False}
        out = {"extras": extras}
        if precomputed is None:
            first, valid_query, pre_q2 = self._first_query(q), self.valid(q), None
        else:
            first, valid_query, pre_q2 = precomputed

        def inspect(opened, indices):
            fresh = tuple(i for i in indices if i not in opened)
            if fresh:
                raw = self.encode_addresses(tuple(records[i] for i in fresh), embedding)
                opened.update(zip(fresh, raw.unbind()))
            return len(fresh)

        def relate(opened):
            # A second pass can change the representation of previously seen headers.
            indices = tuple(sorted(opened))
            if not indices:
                return {}, {}
            h = torch.stack([opened[i] for i in indices])
            block = None
            if ablation == "no_binding":
                # Suppress the indirect binding -> terminal path through self-attention too.
                is_binding = torch.tensor([records[i].role == "binding" for i in indices], device=q.device)
                block = ~is_binding[:, None] & is_binding[None, :]
            for layer in self.relations:
                h = layer(h, src_mask=block)
            z = (h @ valid_query).float() / scale
            return dict(zip(indices, h.unbind())), dict(zip(indices, z.unbind()))

        def fine_log_probs(indices, address, state, *, terminal=False):
            keys, validity = state
            policy = terminal_allowed if terminal else allowed
            mask = [policy[i] for i in indices]
            scores = address.new_empty(0, dtype=torch.float32)
            if indices:
                headers = torch.stack([keys[i] for i in indices])
                z = torch.stack([validity[i] for i in indices])
                scores = (address @ headers.T).float() / scale + (z.sigmoid() + 1e-6).log()
                if terminal and self.cfg.role_specific_matching:
                    scores = scores - self._field_match_penalty(indices, records, q_fields, embedding)
            if terminal and not competing:
                null = (address @ self.null_key).float() / scale + self.null_bias
                scores = torch.cat((scores, null.view(1)))
                mask.append(True)
            return _masked_log_probs(scores, torch.tensor(mask, dtype=torch.bool, device=q.device))

        def distribution(indices, address, state, stage, *, terminal=False):
            lp = fine_log_probs(indices, address, state, terminal=terminal)
            extras[f"pass{stage}_indices"] = indices
            out[f"pass{stage}_probs"] = lp.exp()
            policy = terminal_allowed if terminal else allowed
            order = list(range(len(indices))) if ablation == "lww" else lp.argsort(descending=True).tolist()
            ranked = tuple(indices[j] for j in order if j < len(indices) and policy[indices[j]])
            null_first = bool(order) and order[0] == len(indices)
            return lp, ranked, null_first

        opened = {}
        inspect(opened, initial)
        state = relate(opened)
        conditional = first
        if two_pass:
            bindings = tuple(i for i in initial if i in bindings)
            genuine_bindings = (tuple(i for i in bindings if records[i].role == "binding")
                                if self.cfg.gate_genuine_bindings else bindings)
            extras["genuine_binding_active"] = bool(genuine_bindings)
            log_b, ranked_b, _ = distribution(genuine_bindings, first, state, 1)
            binding_idx = next(iter(ranked_b), None)
            if oracle:
                binding_idx = next((i for i in ranked_b if records[i].record_id in oracle_b), None)
            out["selected_binding_idx"] = binding_idx
            base = self.q2(q) if pre_q2 is None else pre_q2
            conditional = base
            vectors = self._binding_vectors(records, genuine_bindings, state[0], allowed)
            if binding_idx is not None and ablation != "no_binding":
                conditional = base + self.binding(vectors[binding_idx])
            elif (not adaptive and initial and not bindings and not self.cfg.gate_genuine_bindings
                  and ablation != "no_binding"):
                weights = fine_log_probs(initial, first, state).exp()
                headers = torch.stack([state[0][i] for i in initial])
                conditional = base + self.binding(weights.to(headers.dtype) @ headers)

        page_summaries = None
        all_terminals = terminals
        if adaptive:
            if len(terminals) > t_limit or ablation == "flat_top8":
                extras["directory_bf16"] = bool(directory_bf16)
            if ablation == "lww" or oracle:
                terminals = directory(terminals, t_limit)
            elif len(terminals) > t_limit:
                # The directory uses only public address tokens. Fine keys
                # and validity scores are unavailable until a page is opened.
                live_phys = [i for i in terminals if terminal_allowed[i]]
                args = (live_phys, t_limit, sample, ablation, self.training, eval_only, records)
                if layout is None:
                    pages = self._partition_live_terminals(*args)
                else:
                    pages = self._partition_live_terminals(*args, page_layout=layout)
                terminals = pages[0] if pages else ()
                if len(pages) > 1 and ablation == "flat_top8":
                    if (self.cfg.page_directory_mode != "norm_additive"
                            or self.cfg.page_directory_num_prototypes != t_limit
                            or len(live_phys) != 2 * t_limit):
                        raise ValueError("flat_top8 requires two full norm_additive pages with K = page size")
                    with torch.autocast(embedding.weight.device.type, enabled=False):
                        key_ids = torch.tensor([records[i].header_token_ids[-1] for i in live_phys],
                                               device=embedding.weight.device)
                        E = F.normalize(self.page_key(embedding(key_ids)).float(), dim=-1)
                        if directory_bf16:
                            E = E.bfloat16()
                        u = F.normalize(self.q_bucket(conditional.float()).float(), dim=-1)
                        z = E.float() @ u
                        top_idx = z.topk(t_limit).indices.tolist()
                    terminals = tuple(live_phys[j] for j in top_idx)
                    extras.update(flat_top8_active=True, flat_top8_indices=terminals)
                elif len(pages) > 1:
                    if self.cfg.page_directory_mode == "norm_additive":
                        options = {}
                        if self.cfg.page_directory_num_prototypes > 1:
                            options["family_id"] = sample.family_id
                        if directory_bf16:
                            options["directory_bf16"] = True
                        page_summaries = self._build_page_summaries(pages, records, embedding, **options)
                    else:
                        summaries = [tuple(records[i].header_token_ids[-1] for i in page) for page in pages]
                        with torch.autocast(embedding.weight.device.type, enabled=False):
                            page_summaries = self.q1(_pool_ids(summaries, embedding))
                            if directory_bf16:
                                page_summaries = page_summaries.bfloat16()
                    bucket_logits = self._score_pages(page_summaries, conditional)
                    chosen = int(bucket_logits.argmax())
                    extras.update(bucket_index=chosen, bucket_probs=bucket_logits.softmax(-1))
                    if self.cfg.page_directory_mode == "norm_additive":
                        top2 = bucket_logits.detach().topk(2).values
                        margin = (top2[0] - top2[1]).item()
                        extras.update(bucket_logits=bucket_logits.detach(), bucket_margin=margin,
                                      bucket_tie=margin <= 1e-6, bucket_tau=self._page_tau().item())
                    if ablation == "force_gold_page_only":
                        # Keep the natural directory diagnostics and change only the page opened.
                        targets = set(memory.valid_terminal_ids)
                        for j, page in enumerate(pages):
                            if any(records[i].record_id in targets for i in page):
                                chosen = j
                                extras.update(forced_gold_page=True, forced_bucket_index=j)
                                break
                    terminals = pages[chosen]
        else:
            terminals = tuple(i for i in initial if i in terminals)

        fresh = inspect(opened, terminals)
        if fresh:
            state = relate(opened)
        inspected = tuple(sorted(opened))
        extras.update(inspected_headers_pass2=len(terminals) if two_pass else 0,
                      inspected_headers_pass2_new=fresh, inspected_headers_total=len(inspected),
                      inspected_header_indices=inspected)
        extras["terminal_shortlist_indices"] = terminals
        log_t, ranked, null_first = distribution(
            terminals, conditional, state, 2 if two_pass else 1, terminal=True,
        )
        if two_pass and genuine_bindings and binding_idx is None:
            ranked = ()
        if competing:
            k = 16
            # A permutation of all values alone would erase the key swap in M7.
            extras["value_log_prior"] = log_t[[terminals.index(i) for i in ranked]]
        elif ablation == "force_k16" and adaptive:
            ranked += tuple(i for i in all_terminals if terminal_allowed[i] and i not in ranked)
        elif oracle:
            ranked = tuple(i for i in ranked if records[i].record_id in oracle_t)
        extras["terminal_shortlist"] = ranked
        if null_first and not oracle and ablation != "force_k16":
            ranked = ()
        out["selected_terminal_indices"] = ranked[:k]
        out["selected_null"] = extras["selected_null"] = not ranked
        if eval_only:
            return out

        # From here on, labels can affect losses only. Neither the opened set
        # nor the committed binding, page or terminal is changed by supervision.
        out["valid_logits"] = torch.stack([state[1][i] for i in inspected]) if inspected else q.new_empty(0)
        out["valid_targets"] = _validity_targets(records, inspected, q.device)
        stages = extras["route_stage_losses"] = {}
        address = conditional
        if two_pass:
            gold_b = [j for j, i in enumerate(genuine_bindings) if allowed[i] and records[i].role == "binding"
                      and records[i].record_id in memory.valid_binding_ids]
            if gold_b:
                stages["bind"] = -torch.logsumexp(log_b[gold_b], 0)
                if ablation != "no_binding":
                    address = base + self.binding(vectors[genuine_bindings[gold_b[0]]])

        targets = set(memory.valid_terminal_ids)
        fine_page = terminals
        fine_state = state
        if page_summaries is not None and targets:
            gold_pages = [j for j, page in enumerate(pages)
                          if any(records[i].record_id in targets for i in page)]
            if gold_pages:
                exhaustive = (self.cfg.page_directory_supervision == "exhaustive_balanced"
                              and self.cfg.page_directory_mode == "norm_additive")
                live_phys = [i for page in pages for i in page] if exhaustive else []
                gold_positions = [j for j, i in enumerate(live_phys) if records[i].record_id in targets]
                if len(live_phys) == 2 * t_limit and len(gold_positions) == 1:
                    w_sing = self.cfg.page_directory_singleton_ce_weight
                    if w_sing > 0.0:
                        margins, z_gold, t_canon = self._exhaustive_margins_and_scores(
                            live_phys, gold_positions[0], records, embedding, address, t_limit,
                            family_id=sample.family_id,
                        )
                    else:
                        margins = self._exhaustive_margins(
                            live_phys, gold_positions[0], records, embedding, address, t_limit,
                            family_id=sample.family_id,
                        )
                    with torch.autocast(embedding.weight.device.type, enabled=False):
                        loss_exh = F.softplus(-margins.float()).mean()
                        if w_sing > 0.0:
                            sing_scale = self.cfg.page_directory_singleton_ce_scale
                            loss_sing = F.cross_entropy(
                                (sing_scale * z_gold.float()).unsqueeze(0),
                                torch.tensor([t_canon], dtype=torch.long, device=z_gold.device),
                            )
                            stages["bucket"] = loss_exh + w_sing * loss_sing
                            extras["dir_exh_softplus"] = float(loss_exh.detach().item())
                            extras["dir_sing_ce"] = float(loss_sing.detach().item())
                        else:
                            stages["bucket"] = loss_exh
                        nat_margins = (
                            margins.detach() if address is conditional else
                            self._exhaustive_margins(
                                live_phys, gold_positions[0], records, embedding, conditional.detach(), t_limit,
                                family_id=sample.family_id,
                            ).detach()
                        )
                        extras["exhaustive_dir_acc"] = (nat_margins > 0).float().mean().item()
                        extras["exhaustive_dir_mean_margin"] = nat_margins.mean().item()
                else:
                    logits = self._score_pages(page_summaries, address)
                    stages["bucket"] = -torch.logsumexp(logits.log_softmax(-1)[gold_pages], 0)
                if supervise_fine_on_gold_bucket and chosen not in gold_pages:
                    fine_page = pages[gold_pages[0]]
                    auxiliary = {i: opened[i] for i in initial}
                    inspect(auxiliary, fine_page)
                    fine_state = relate(auxiliary)
                    extras["fine_bucket_aux_used"] = True

        gold_t = [j for j, i in enumerate(fine_page)
                  if terminal_allowed[i] and records[i].record_id in targets]
        if gold_t:
            fine_lp = log_t
            if address is not conditional or fine_page is not terminals:
                fine_lp = fine_log_probs(fine_page, address, fine_state, terminal=True)
            stages["terminal"] = -torch.logsumexp(fine_lp[gold_t], 0)
        elif not targets and not competing:
            stages["terminal"] = -log_t[-1]
        out["route_loss"] = torch.stack(list(stages.values())).mean() if stages else None

        # The single-sample diagnostic reports joint path mass for incomplete
        # and ambiguous paths. Evaluate each branch on its own binding plus the
        # open terminals, reusing the same projections and inspection budget.
        if not supervise_fine_on_gold_bucket and adaptive and "bind" in stages:
            if "bucket" in stages and "terminal" not in stages:
                extras["path_nll"] = stages["bind"] + stages["bucket"]
            elif len(memory.valid_paths) > 1 and page_summaries is None:
                paths = []
                for j in gold_b:
                    i = genuine_bindings[j]
                    ts = [t for t in gold_t if (records[i].record_id, records[terminals[t]].record_id)
                          in memory.valid_paths]
                    if not ts:
                        continue
                    branch = {i: opened[i]}
                    addr = base
                    if ablation != "no_binding":
                        addr = addr + self.binding(relate(branch)[0][i])
                    branch.update((t, opened[t]) for t in terminals)
                    lp = fine_log_probs(terminals, addr, relate(branch), terminal=True)
                    paths.append(log_b[j] + torch.logsumexp(lp[ts], 0))
                if paths:
                    extras["path_nll"] = -torch.logsumexp(torch.stack(paths), 0)
        return out

    @staticmethod
    def _value_indices(memory, info, teacher_route):
        if not teacher_route:
            return info["selected_terminal_indices"]
        if not memory.valid_terminal_ids:
            return ()
        target = memory.valid_terminal_ids[0]
        return (next(i for i, r in enumerate(memory.records) if r.record_id == target),)

    def structured(
        self, x: Tensor, backbone: SharedBackbone, sample: BatchSample,
        ablation: str | None, k: int, replay: bool, teacher_route: bool,
        page_layout: str | None = None, *, directory_bf16: bool = False,
    ) -> tuple[Tensor, dict]:
        memory = sample.memory
        start = memory.query_start_idx
        query_ids = sample.input_ids[0, start:].tolist()
        # Commit once, using only the prefix ending immediately before <ans>.
        # Earlier logits cannot depend on that decision or on an answer token.
        if ANS_ID in query_ids:
            read_at = start + query_ids.index(ANS_ID)
            anchor = max(start, read_at - 1)
        else:
            anchor = read_at = x.size(1) - 1
        out = self._resolve(x[0, anchor], backbone.embedding, sample, ablation, k,
                            supervise_fine_on_gold_bucket=teacher_route, page_layout=page_layout,
                            directory_bf16=directory_bf16)
        out.pop("selected_null")  # ForwardOutput carries this in extras.
        if "path_nll" in out["extras"]:
            out["route_loss"] = out["extras"]["path_nll"]
        if sample.answer_mask is None and memory.graph is not None:
            # Unlabeled graph probes report the host closure before intervention.
            verified = _policy_eligible(memory, None)
            indices = out["extras"]["inspected_header_indices"]
            out["valid_targets"] = out["valid_targets"].new_tensor([verified[i] for i in indices])
        selected = [memory.records[i] for i in self._value_indices(memory, out, teacher_route)]
        cross = self.cross_attention
        if selected:
            values, keep = self.encode_values(selected, backbone, replay)
        else:
            values = self.null_value
        eligible = torch.ones(values.size(0), device=x.device, dtype=torch.bool)
        distractors = None
        if cross.diff_lambda is not None:
            out["diff_lambda"] = cross.diff_lambda.item()
            distractors = torch.zeros_like(eligible)
            if selected:
                targets = memory.valid_terminal_ids
                labels = [r.role == "distractor" or (bool(targets) and r.record_id not in targets)
                          for r in selected]
                distractors = torch.tensor(labels, device=x.device)[:, None].expand_as(keep)[keep]
        prior = None if teacher_route or not selected else out["extras"].get("value_log_prior")
        if prior is not None:
            prior = prior[:, None].expand_as(keep)[keep]
        delta, sensitivity = cross(x[0, read_at:], values, eligible, distractors, prior)
        if sample.doc_ids is not None:
            docs = sample.doc_ids[0, read_at:]
            delta = delta * (docs == docs[0]).unsqueeze(-1)
        out["distractor_sensitivity"] = sensitivity
        return torch.cat((x[:, :read_at], x[:, read_at:] + delta), dim=1), out

    def text(
        self, x: Tensor, lower: Tensor, backbone: SharedBackbone, sample: BatchSample,
        k: int, replay: bool, ablation: str | None,
    ) -> Tensor:
        """Route each text block from the preceding boundary, in one batched lookup."""
        size = self.cfg.chunk_size
        length = x.size(1)
        n = (length - 1) // size
        if not n:
            return x
        # BatchSample has a single stream. Text has no public header, so the
        # last causal encoding of each complete page serves as its directory key.
        keys = self.addr(lower if replay else lower[0, size - 1:-1:size])
        query = x[0, size - 1:-1:size]
        scale = sqrt(self.cfg.address_dim)
        bias = ((self.valid(query) @ keys.T / scale).float().sigmoid() + 1e-6).log()
        live = torch.ones((n, n), device=x.device, dtype=torch.bool).tril()
        segments = _segments(sample.input_ids, sample.doc_ids, False, 0)
        if segments is not None:
            segments = segments[0]
            page_docs = segments[:n * size].reshape(n, size)
            end_docs = page_docs[:, -1]
            live = live & (end_docs[:, None] == end_docs)

        scores = (self._first_query(query) @ keys.T / scale + bias).masked_fill(~live, -torch.inf)
        if self.arm in ("c4_rtr", "c2_fixed"):
            binding = scores.argmax(-1)
            if self.arm == "c2_fixed":
                budget = self.cfg.binding_header_budget + self.cfg.terminal_header_budget
                top = scores.topk(min(budget, n), -1).indices
                live = live & torch.zeros_like(live).scatter_(1, top, True)
                binding = top[:, 0]
            conditional = self.q2(query)
            if ablation != "no_binding":
                conditional = conditional + self.binding(keys[binding])
            if self.arm == "c2_fixed":
                # Evaluate the second address only on S0, including when scores tie.
                candidates = torch.where(live.gather(1, top), top, binding[:, None])
                reranked = (conditional[:, None] * keys[candidates]).sum(-1) / scale
                reranked = reranked + bias.gather(1, top)
                scores = torch.full_like(scores, -torch.inf).scatter(1, top, reranked)
            else:
                scores = conditional @ keys.T / scale + bias
            scores = scores.masked_fill(~live, -torch.inf)
        selected = scores.topk(min(k, n), -1).indices
        authorized = live.gather(1, selected)
        # Never dereference a future page in an unfilled top-k slot.
        selected = torch.where(authorized, selected, selected[:, :1])
        eligible = authorized[:, :, None].expand(-1, -1, size)
        if segments is not None:
            eligible = eligible & (page_docs[selected] == end_docs[:, None, None])
        if replay:
            raw = sample.input_ids[0, :n * size].reshape(n, size)[selected]
            docs = None if segments is None else page_docs[selected]
            values = backbone.encode_spans_from_raw_ids(raw, docs)
        else:
            values = lower[0, :n * size].unflatten(0, (n, size))[selected]
        blocks = F.pad(x[0, size:], (0, 0, 0, -length % size)).unflatten(0, (n, size))
        delta, _ = self.cross_attention(blocks, values.flatten(1, 2), eligible.flatten(1))
        delta = delta.flatten(0, 1)[:length - size]
        if segments is not None:
            prev = end_docs.repeat_interleave(size)[:length - size]
            delta = delta * (prev == segments[size:]).unsqueeze(-1)
        return torch.cat((x[:, :size], x[:, size:] + delta), dim=1)


class _Row(NamedTuple):
    sample: BatchSample
    ids: Tensor
    segments: Tensor
    docs: Tensor | None
    positions: list[int]
    targets: list[int]
    read_at: int
    anchor: int


class _ReadJob(NamedTuple):
    row: int
    selected: tuple[int, ...]
    prior: Tensor | None


class _RegimeS(nn.Module):
    def __init__(self, arm: str, cfg: ModelConfig):
        super().__init__()
        self.arm, self.cfg = arm, cfg
        self.backbone = SharedBackbone(cfg)
        self.mode = arm if arm in ("full_causal", "swa_256") else "local4_swa12"
        self.ordered = _OrderedMemory(cfg) if arm == "c3_loglinear" else None
        self.reader = _MemoryReader(arm, cfg) if arm in (
            "c1_sparse", "c1_diff", "c2_fixed", "direct_ptr", "c4_rtr"
        ) else None

    def count_params(self) -> dict[str, int]:
        backbone = sum(p.numel() for p in self.backbone.parameters())
        total = sum(p.numel() for p in self.parameters())
        return {"backbone": backbone, "extra": total - backbone, "total": total}

    def forward_sample(
        self, sample: BatchSample, ablation: str | None = None, payload_budget: int | None = None,
        force_expansion: bool = False, replay_raw_ids: bool = False, *, teacher_route: bool = False,
        page_layout: str | None = None, directory_bf16: bool = False,
    ) -> ForwardOutput:
        memory = sample.memory
        start = memory.query_start_idx if memory else 0
        isolate = memory is not None and (
            memory.isolate_query_segment or self.reader is not None or self.ordered is not None
        )
        if memory and not start:
            sep = (sample.input_ids[0] == QUERY_SEP_ID).nonzero()
            if sep.numel():
                start = int(sep[0, 0])
                memory = replace(memory, query_start_idx=start)
                sample = replace(sample, memory=memory)
        k = self.cfg.terminal_payload_budget if payload_budget is None else payload_budget
        if not 1 <= k <= self.cfg.maximum_payload_budget:
            raise ValueError(f"payload_budget must be between 1 and {self.cfg.maximum_payload_budget}")
        if ablation == "force_k16":
            k = 16
        # Regime S always expands both passes to their fixed header budgets,
        # including during forced-expansion warmup. Hard value reads stay at k.
        diagnostics = {}
        lower = None

        def after_encoder(x: Tensor) -> Tensor:
            nonlocal lower
            if self.ordered is not None:
                segments = _segments(sample.input_ids, sample.doc_ids, isolate, start)
                x, bits = self.ordered(x, segments, memory, self.backbone)
                diagnostics["state_bits"] = bits
            elif memory is None:
                # Physical replay retains only the page directory for retrieval.
                lower = x[0, self.cfg.chunk_size - 1:-1:self.cfg.chunk_size].clone() if replay_raw_ids else x
            return x

        def after_cross_layer(x: Tensor) -> Tensor:
            if memory is None:
                return self.reader.text(x, lower, self.backbone, sample, k, replay_raw_ids, ablation)
            if not memory.records:
                return x
            x, info = self.reader.structured(x, self.backbone, sample, ablation, k, replay_raw_ids,
                                             teacher_route, page_layout=page_layout, directory_bf16=directory_bf16)
            diagnostics.update(info)
            return x

        logits = self.backbone(
            sample.input_ids, sample.doc_ids, mode=self.mode, isolate_query_segment=isolate,
            query_start_idx=start, after_encoder=after_encoder if self.ordered or self.reader else None,
            after_cross_layer=after_cross_layer if self.reader else None,
            replay_raw_ids=replay_raw_ids and self.reader is None,
        )
        return ForwardOutput(logits=logits, **diagnostics)

    def _build_row(self, sample: BatchSample) -> _Row:
        ids_1d = sample.input_ids[0].cpu()
        tgt_1d = sample.target_ids[0].cpu()
        mask_1d = sample.answer_mask[0].cpu() & tgt_1d.ne(-100)
        length = int(ids_1d.numel())
        ans_pos = mask_1d.nonzero().flatten().tolist()
        if not ans_pos:
            raise ValueError(f"Missing answer in {sample.family_id}")
        gold = tgt_1d[ans_pos].tolist()
        memory = sample.memory
        start = memory.query_start_idx if memory else 0
        isolate = memory is not None and (
            memory.isolate_query_segment or self.reader is not None or self.ordered is not None
        )
        if memory and not start:
            sep = (ids_1d == QUERY_SEP_ID).nonzero()
            if sep.numel():
                start = int(sep[0, 0])
                memory = replace(memory, query_start_idx=start)
                sample = replace(sample, memory=memory)
        read_at = anchor = length - 1
        if memory is not None and memory.records:
            q_ids = ids_1d[start:].tolist()
            if ANS_ID in q_ids:
                read_at = start + q_ids.index(ANS_ID)
                anchor = max(start, read_at - 1)
        docs = sample.doc_ids.cpu() if sample.doc_ids is not None else None
        segments = _segments(ids_1d[None], docs, isolate, start)
        segs_1d = segments[0] if segments is not None else torch.zeros_like(ids_1d)
        return _Row(sample, ids_1d, segs_1d, docs[0] if docs is not None else None,
                    ans_pos, gold, read_at, anchor)

    def _batch_prefix(self, rows: list[_Row]):
        device = self.backbone.embedding.weight.device
        width = max(len(row.ids) for row in rows)
        ids = torch.full((len(rows), width), PAD_ID, dtype=torch.long)
        segments = torch.empty_like(ids)
        for b, row in enumerate(rows):
            n = len(row.ids)
            ids[b, :n] = row.ids
            segments[b, :n] = row.segments
            segments[b, n:] = row.segments[-1] + 1
        stop = None
        if self.reader is not None:
            stop = self.cfg.cross_attention_after_layer
        elif self.ordered is not None:
            stop = self.cfg.encoder_layers
        segments = segments.to(device)
        x, plan, layer = self.backbone.encode_prefix_batch(
            ids.to(device), segments, mode=self.mode, stop_after_layer=stop,
        )
        if self.ordered is not None:
            x = self._ordered_batch(x, rows, segments)
        return x, plan, layer

    def _ordered_batch(self, x: Tensor, rows: list[_Row], segments: Tensor) -> Tensor:
        """C3 reads one chronological archive per row at the encoder boundary."""
        streams = {}
        for b, row in enumerate(rows):
            memory = row.sample.memory
            if memory and memory.records:
                streams[b] = [
                    token
                    for r in sorted(memory.records, key=lambda r: r.physical_pos)
                    for token in (REC_HDR_ID, *r.header_token_ids, REC_VAL_ID, *r.payload_token_ids)
                ]
        if not streams:
            return x
        width = max(map(len, streams.values()))
        ids = torch.tensor([s + [PAD_ID] * (width - len(s)) for s in streams.values()], device=x.device)
        sources = self.backbone.encode_chunks(ids)
        size = self.cfg.chunk_size
        result = x.clone()
        for source, (b, stream) in zip(sources, streams.items()):
            ends = torch.arange(0, len(stream), size, device=x.device).add(size - 1).clamp_max(len(stream) - 1)
            a, shift = self.ordered.update(source[None, ends]).float().chunk(2, -1)
            states = _dyadic_states(a.sigmoid(), shift, self.cfg.c3_num_levels)
            _, final = _compose_slots(states[:, -1:])
            delta = self.ordered.read(final.to(x.dtype))
            start = rows[b].sample.memory.query_start_idx
            seg = segments[b:b + 1, start:]
            result[b:b + 1, start:] = x[b:b + 1, start:] + delta * (seg == seg[:, :1]).unsqueeze(-1)
        return result

    def _batch_queries(self, x: Tensor, rows: list[_Row]):
        """Only query projections are shared across variants. Open headers inside _resolve."""
        positions = torch.tensor([row.anchor for row in rows], device=x.device)
        anchors = x[torch.arange(len(rows), device=x.device), positions]
        first = self.reader._first_query(anchors)
        valid = self.reader.valid(anchors)
        second = self.reader.q2(anchors) if self.arm in ("c4_rtr", "c2_fixed") else [None] * len(rows)
        return anchors, list(zip(first, valid, second))

    def _read_batch(self, x: Tensor, rows: list[_Row], jobs: list[_ReadJob]):
        """Encode each authorized span once, then attend independently for each job."""
        cross = self.reader.cross_attention
        records = {(b, i): rows[b].sample.memory.records[i]
                   for b, selected, _ in jobs for i in selected}
        spans = {}
        if records:
            values, _ = self.reader.encode_values(list(records.values()), self.backbone, replay=False)
            sizes = [min(len(r.payload_token_ids), self.cfg.max_payload_tokens_per_record)
                     for r in records.values()]
            spans = dict(zip(records, values.split(sizes)))

        post = [x[job.row] for job in jobs]
        sensitivity = [None] * len(jobs)
        groups = {}
        for j, job in enumerate(jobs):
            row = rows[job.row]
            if not row.sample.memory or not row.sample.memory.records:
                continue
            # Differential sensitivity averages over actual query tokens only.
            length = len(row.ids) - row.read_at if cross.diff_lambda is not None else None
            groups.setdefault((job.prior is not None, length), []).append(j)

        for (has_prior, _), group in groups.items():
            queries, values, distractors, priors = [], [], [], []
            for j in group:
                b, selected, prior = jobs[j]
                row = rows[b]
                queries.append(x[b, row.read_at:len(row.ids)])
                parts = [spans[b, i] for i in selected]
                values.append(torch.cat(parts) if parts else self.reader.null_value)
                if has_prior:
                    priors.append(torch.cat([p.expand(len(v)) for p, v in zip(prior, parts)]))
                if cross.diff_lambda is not None:
                    targets = row.sample.memory.valid_terminal_ids
                    labels = []
                    for i, v in zip(selected, parts):
                        r = records[b, i]
                        labels.extend([r.role == "distractor" or (bool(targets) and r.record_id not in targets)]
                                      * len(v))
                    distractors.append(torch.tensor(labels or [False], dtype=torch.bool, device=x.device))

            def pad(parts):
                return nn.utils.rnn.pad_sequence(parts, batch_first=True) if parts else None

            padded = pad(values)
            lengths = torch.tensor([len(v) for v in values], device=x.device)
            eligible = torch.arange(padded.size(1), device=x.device) < lengths[:, None]
            delta, sens = cross(pad(queries), padded, eligible, pad(distractors), pad(priors),
                                reduce_sensitivity=False)
            for m, j in enumerate(group):
                row = rows[jobs[j].row]
                start, end = row.read_at, len(row.ids)
                change = delta[m, :end - start]
                if row.docs is not None:
                    docs = row.docs[start:end].to(x.device)
                    change = change * (docs == docs[0]).unsqueeze(-1)
                post[j] = torch.cat((post[j][:start], queries[m] + change, post[j][end:]))
                if sens is not None:
                    sensitivity[j] = sens[m]
        return post, sensitivity

    def _answer_logits(self, x, plan, layer, rows):
        row_ids = torch.tensor([b for b, row in enumerate(rows) for _ in row.positions], device=x.device)
        positions = torch.tensor([p for row in rows for p in row.positions], device=x.device)
        return self.backbone.finish_suffix_batch(x, plan, layer, row_ids, positions)

    def forward_train_batch(
        self, samples: list[BatchSample], *, teacher_route: bool = True, microbatch_size: int = 8,
        native_c1_f2: bool = False,
    ) -> list[dict]:
        """Return differentiable answer and routing tensors in synthetic input order."""
        results = []
        for start in range(0, len(samples), microbatch_size):
            rows = [self._build_row(s) for s in samples[start:start + microbatch_size]]
            x, plan, layer = self._batch_prefix(rows)
            outputs = [dict(route_loss=None, valid_logits=None, valid_targets=None,
                            selected_terminal_indices=(), selected_null=False, extras={}) for _ in rows]
            if self.reader is not None:
                anchors, projections = self._batch_queries(x, rows)
                jobs = []
                for b, row in enumerate(rows):
                    memory = row.sample.memory
                    if not memory or not memory.records:
                        jobs.append(_ReadJob(b, (), None))
                        continue
                    info = self.reader._resolve(
                        anchors[b], self.backbone.embedding, row.sample, None, self.cfg.terminal_payload_budget,
                        precomputed=projections[b], eval_only=False, supervise_fine_on_gold_bucket=True,
                    )
                    outputs[b] = info
                    use_teacher = teacher_route and not (
                        native_c1_f2 and self.arm in ("c1_sparse", "c1_diff")
                        and row.sample.kind == "f2_interference"
                    )
                    selected = self.reader._value_indices(memory, info, use_teacher)
                    prior = None if use_teacher else info["extras"].get("value_log_prior")
                    info["extras"]["train_payload_count"] = len(selected)
                    info["extras"]["train_used_log_prior"] = prior is not None
                    jobs.append(_ReadJob(b, selected, prior))
                post, _ = self._read_batch(x, rows, jobs)
                x = torch.stack(post)

            logits = self._answer_logits(x, plan, layer, rows)
            targets = torch.tensor([t for row in rows for t in row.targets], device=x.device)
            counts = [len(row.positions) for row in rows]
            for info, logit, target in zip(outputs, logits.split(counts), targets.split(counts)):
                info.update(answer_logits=logit, answer_targets=target)
                results.append(info)
        return results

    def forward_eval_batch(
        self,
        samples: list[BatchSample],
        variants: list[tuple[str | None, int | None] | tuple[str | None, int | None, str | None]
                       | tuple[str | None, int | None, str | None, bool]],
        *,
        batch_size: int = 64,
    ) -> dict[tuple[int, int], tuple[list[int], list[int], tuple[int, ...], float | None, float | None]]:
        """Evaluate shared prefixes once and deduplicate identical value reads within a row."""
        results = {}
        if not samples or not variants:
            return results
        order = sorted(range(len(samples)), key=lambda i: samples[i].input_ids.size(1))
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            rows = [self._build_row(samples[i]) for i in indices]
            x, plan, layer = self._batch_prefix(rows)
            if self.reader is None:
                pred = self._answer_logits(x, plan, layer, rows).argmax(-1).cpu().tolist()
                offset = 0
                for idx, row in zip(indices, rows):
                    end = offset + len(row.positions)
                    for v in range(len(variants)):
                        results[idx, v] = (pred[offset:end], row.targets, (), None, None)
                    offset = end
                continue

            anchors, projections = self._batch_queries(x, rows)
            jobs, aliases = [], []
            for b, row in enumerate(rows):
                memory = row.sample.memory
                seen = {}
                for v, variant in enumerate(variants):
                    ablation, payload_budget = variant[:2]
                    page_layout = variant[2] if len(variant) >= 3 else None
                    directory_bf16 = variant[3] if len(variant) == 4 else False
                    k = self.cfg.terminal_payload_budget if payload_budget is None else payload_budget
                    if not 1 <= k <= self.cfg.maximum_payload_budget:
                        raise ValueError(f"payload_budget must be between 1 and {self.cfg.maximum_payload_budget}")
                    if ablation == "force_k16":
                        k = 16
                    selected, prior = (), None
                    if memory and memory.records:
                        info = self.reader._resolve(
                            anchors[b], self.backbone.embedding, row.sample, ablation, k,
                            precomputed=projections[b], eval_only=True, page_layout=page_layout,
                            directory_bf16=directory_bf16,
                        )
                        selected = info["selected_terminal_indices"]
                        prior = info["extras"].get("value_log_prior")
                    key = selected, directory_bf16
                    if prior is None and key in seen:
                        job_id = seen[key]
                    else:
                        job_id = len(jobs)
                        jobs.append(_ReadJob(b, selected, prior))
                        if prior is None:
                            seen[key] = job_id
                    aliases.append((indices[b], v, job_id))

            post, sensitivity = self._read_batch(x, rows, jobs)
            predictions = []
            for j in range(0, len(jobs), batch_size):
                sub = jobs[j:j + batch_size]
                sub_rows = [rows[job.row] for job in sub]
                sub_plan = plan.select_rows(torch.tensor([job.row for job in sub], device=x.device))
                logits = self._answer_logits(torch.stack(post[j:j + batch_size]), sub_plan, layer, sub_rows)
                flat = logits.argmax(-1).cpu().tolist()
                offset = 0
                for row in sub_rows:
                    end = offset + len(row.positions)
                    predictions.append(flat[offset:end])
                    offset = end
            diff = self.reader.cross_attention.diff_lambda
            lam = float(diff.item()) if diff is not None else None
            for idx, v, j in aliases:
                row = rows[jobs[j].row]
                sens = sensitivity[j]
                results[idx, v] = (predictions[j], row.targets, jobs[j].selected,
                                   float(sens.item()) if sens is not None else None,
                                   lam if sens is not None else None)
        return results

    forward = forward_sample


def build_model(arm: str, cfg: ModelConfig) -> nn.Module:
    """Construct one of the nine locked Week-1 arms."""
    if arm not in ALL_ARMS:
        raise ValueError(f"Unknown Regime S arm: {arm!r}")
    return _RegimeS(arm, cfg)
