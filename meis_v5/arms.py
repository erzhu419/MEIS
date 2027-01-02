"""Regime S models sharing one causal decoder and one structured-memory interface."""

from __future__ import annotations

from dataclasses import replace
from math import sqrt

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
        log_prior: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        def heads(x: Tensor) -> Tensor:
            return x.unflatten(-1, (self.heads, -1)).transpose(-3, -2)

        q, k, v = heads(self.q(query)), heads(self.k(values)), heads(self.v(values))
        sensitivity = None
        if self.diff_lambda is None:
            mask = eligible if log_prior is None else log_prior.masked_fill(~eligible, -torch.inf)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[..., None, None, :])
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
                sensitivity = (alpha.abs() * distractors[..., None, None, :]).sum(-1).mean()
        return self.o(y.transpose(-3, -2).flatten(-2)), sensitivity


def _permissions(memory: MemoryContext, ablation: str | None) -> tuple[tuple[bool, ...], tuple[bool, ...]]:
    """Separate the verified supervision from the policy under intervention."""
    records, graph = memory.records, memory.graph
    verified = memory.eligible_mask or compute_record_eligibility(records, graph)
    if ablation in ("no_quarantine", "lww"):
        return verified, (True,) * len(records)
    if ablation == "shuffle_proofs":
        if graph and graph.proofs:
            # A deterministic permutation changes the incoming dependencies,
            # preserving the number and arity of the proof clauses.
            shift = dict(zip(graph.nodes, graph.nodes[1:] + graph.nodes[:1]))
            proofs = {
                node: tuple(tuple(shift[p] for p in clause) for clause in clauses)
                for node, clauses in graph.proofs.items()
            }
            return verified, compute_record_eligibility(records, replace(graph, proofs=proofs))
        return verified, verified[1:] + verified[:1]
    return verified, verified


def _pool_ids(rows: list[tuple[int, ...]], embedding: nn.Embedding) -> Tensor:
    """Pool ragged public token sequences with the tied embedding table."""
    device = embedding.weight.device
    lengths = torch.tensor([len(row) for row in rows], device=device)
    ids = torch.tensor([token for row in rows for token in row], dtype=torch.long, device=device)
    return F.embedding_bag(ids, embedding.weight, lengths.cumsum(0) - lengths, mode="mean")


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

    def encode_addresses(self, records: tuple[StructuredRecord, ...], embedding: nn.Embedding) -> Tensor:
        return self.addr(_pool_ids([r.header_token_ids for r in records], embedding))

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
    ) -> dict:
        """Open fine headers only after selecting a directory page."""
        memory = sample.memory
        records = memory.records
        verified, allowed = _permissions(memory, ablation)
        scale = sqrt(self.cfg.address_dim)
        two_pass = self.arm in ("c4_rtr", "c2_fixed")
        adaptive = self.arm == "c4_rtr"
        competing = sample.kind == "f2_interference" and self.arm in ("c1_sparse", "c1_diff")
        # F1 and F2 use the registered access limits even on a tiny decoder.
        limits = ModelConfig if sample.kind in ("f1_binding", "f2_interference") else self.cfg
        b_limit, t_limit = limits.binding_header_budget, limits.terminal_header_budget
        budget = b_limit + t_limit
        bindings = memory.pass1_candidate_indices
        if bindings is None:
            bindings = tuple(i for i, r in enumerate(records) if r.is_binding_header or r.role == "binding")
        terminals = tuple(i for i, r in enumerate(records)
                          if r.is_terminal_record or r.role in ("terminal", "neutral", "distractor"))
        oracle = ablation == "oracle_route" and not competing
        if oracle:
            # The diagnostic supplies a valid route directly, without a bucket search.
            live = {r.record_id for i, r in enumerate(records) if allowed[i]}
            oracle_b = set(memory.valid_binding_ids)
            oracle_t = set(memory.valid_terminal_ids)
            if two_pass and memory.valid_paths:
                pair = next(((b, t) for b, t in memory.valid_paths if b in live and t in live), None)
                oracle_b, oracle_t = ({pair[0]}, {pair[1]}) if pair else (set(), set())

        def directory(indices, limit):
            # Keep spare slots for validity supervision on small, partly revoked histories.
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
        extras = {"shortlist": initial, "inspected_headers_pass1": len(initial)}
        out = {"extras": extras}
        first = self._first_query(q)
        valid_query = self.valid(q)
        mask = torch.tensor(allowed, device=q.device)
        # A dual-role header may recur on the second pass. Reuse its fine key and score.
        keys, validity = {}, {}

        def inspect(indices):
            fresh = tuple(i for i in indices if i not in keys)
            if fresh:
                encoded = self.encode_addresses(tuple(records[i] for i in fresh), embedding)
                z = (encoded @ valid_query).float() / scale
                keys.update(zip(fresh, encoded.unbind()))
                validity.update(zip(fresh, z.unbind()))
            return len(fresh)

        def fine_scores(indices, address):
            if not indices:
                return address.new_empty((*address.shape[:-1], 0), dtype=torch.float32)
            headers = torch.stack([keys[i] for i in indices])
            z = torch.stack([validity[i] for i in indices])
            scores = (address @ headers.T).float() / scale + (z.sigmoid() + 1e-6).log()
            return _masked_log_probs(scores, mask[list(indices)])

        def distribution(indices, address, stage):
            lp = fine_scores(indices, address)
            extras[f"pass{stage}_indices"] = indices
            out[f"pass{stage}_probs"] = lp.exp()
            order = range(len(indices)) if ablation == "lww" else lp.argsort(descending=True).tolist()
            return lp, tuple(indices[j] for j in order if allowed[indices[j]])

        inspect(initial)
        binding_idx = None
        conditional = first
        if two_pass:
            bindings = tuple(i for i in initial if i in bindings)
            log_b, ranked_b = distribution(bindings, first, 1)
            binding_idx = next(iter(ranked_b), None)
            if oracle:
                binding_idx = next((i for i in ranked_b if records[i].record_id in oracle_b), None)
            out["selected_binding_idx"] = binding_idx
            base = self.q2(q)
            conditional = base
            vectors = self._binding_vectors(records, bindings, keys, allowed)
            if binding_idx is not None and ablation != "no_binding":
                conditional = base + self.binding(vectors[binding_idx])
            elif not adaptive and initial and not bindings and ablation != "no_binding":
                weights = fine_scores(initial, first).exp()
                headers = torch.stack([keys[i] for i in initial])
                conditional = base + self.binding(weights.to(headers.dtype) @ headers)

        bucket_keys = None
        bucket_of = {}
        all_terminals = terminals
        if adaptive:
            if ablation == "lww" or oracle:
                terminals = directory(terminals, t_limit)
            elif len(terminals) > t_limit:
                # The directory stores one centroid per page of public address tokens.
                # No full header, validity score or supervision label enters this lookup.
                live = sorted((i for i in terminals if allowed[i]),
                              key=lambda i: records[i].header_token_ids[-1])
                pages = [tuple(live[j:j + t_limit]) for j in range(0, len(live), t_limit)]
                terminals = pages[0] if pages else ()
                if len(pages) > 1:
                    summaries = [tuple(records[i].header_token_ids[-1] for i in page) for page in pages]
                    bucket_keys = self.q1(_pool_ids(summaries, embedding))
                    bucket_logits = (conditional @ bucket_keys.T).float() / scale
                    chosen = int(bucket_logits.argmax())
                    terminals = pages[chosen]
                    bucket_of = {records[i].record_id: j for j, page in enumerate(pages) for i in page}
                    extras.update(bucket_index=chosen, bucket_probs=bucket_logits.softmax(-1))
        else:
            terminals = tuple(i for i in initial if i in terminals)

        fresh = inspect(terminals)
        inspected = tuple(sorted(keys))
        extras.update(inspected_headers_pass2=len(terminals) if two_pass else 0,
                      inspected_headers_pass2_new=fresh, inspected_headers_total=len(inspected),
                      inspected_header_indices=inspected)
        out["valid_logits"] = torch.stack([validity[i] for i in inspected]) if inspected else q.new_empty(0)
        out["valid_targets"] = torch.tensor([verified[i] for i in inspected], device=q.device,
                                            dtype=torch.float32)
        log_t, ranked = distribution(terminals, conditional, 2 if two_pass else 1)
        if two_pass and bindings and binding_idx is None:
            ranked = ()
        if competing:
            k = 16
            # A permutation of all values alone would erase the key swap in M7.
            # Keep the learned header probability attached to each competing span.
            extras["value_log_prior"] = log_t[[terminals.index(i) for i in ranked]]
        elif ablation == "force_k16" and adaptive:
            # Expand the value read without fine-scoring any additional headers.
            ranked += tuple(i for i in all_terminals if allowed[i] and i not in ranked)
        elif oracle:
            ranked = tuple(i for i in ranked if records[i].record_id in oracle_t)
        extras["terminal_shortlist"] = ranked
        out["selected_terminal_indices"] = ranked[:k]

        # Supervise every valid binding, not just the argmax. A missed page
        # still teaches the conditional address where to look. On hits, add
        # the within-page log probability using only the already open keys.
        tpos = {records[i].record_id: j for j, i in enumerate(terminals) if allowed[i]}
        bpos = {records[i].record_id: j for j, i in enumerate(bindings) if allowed[i]}
        pairs = [(bpos[b], t) for b, t in dict.fromkeys(memory.valid_paths)
                 if b in bpos and (t in tpos or t in bucket_of)]
        if two_pass and pairs:
            bs, targets = zip(*pairs)
            addresses = base.expand(len(bs), -1)
            if ablation != "no_binding":
                addresses = addresses + self.binding(torch.stack([vectors[bindings[j]] for j in bs]))
            paths = log_b[list(bs)]
            if bucket_keys is not None:
                lp = F.log_softmax((addresses @ bucket_keys.T).float() / scale, -1)
                paths = paths + lp[range(len(bs)), [bucket_of[t] for t in targets]]
            lp = fine_scores(terminals, addresses)
            terms = [paths[j] + lp[j, tpos[t]] for j, t in enumerate(targets) if t in tpos]
            # Count a missed (binding, bucket) only once for aliases on that page.
            missed = {(b, bucket_of[t]): paths[j] for j, (b, t) in enumerate(pairs) if t not in tpos}
            out["route_loss"] = -torch.logsumexp(torch.stack([*terms, *missed.values()]), 0)
        elif not two_pass or not memory.valid_paths or adaptive:
            targets = set(memory.valid_terminal_ids)
            terms = [log_t[tpos[t]] for t in targets if t in tpos]
            if bucket_keys is not None:
                log_page = bucket_logits.log_softmax(-1)
                terms = [term + log_page[chosen] for term in terms]
                terms.extend(log_page[j] for j in {bucket_of[t] for t in targets
                                                  if t in bucket_of and t not in tpos})
            if terms:
                out["route_loss"] = -torch.logsumexp(torch.stack(terms), 0)
        return out

    def structured(
        self, x: Tensor, backbone: SharedBackbone, sample: BatchSample,
        ablation: str | None, k: int, replay: bool,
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
        out = self._resolve(x[0, anchor], backbone.embedding, sample, ablation, k)
        selected = [memory.records[i] for i in out["selected_terminal_indices"]]
        cross = self.cross_attention
        if cross.diff_lambda is not None:
            out["diff_lambda"] = cross.diff_lambda.detach().item()
            out["distractor_sensitivity"] = x.new_zeros(())
        if not selected:
            return x, out
        values, keep = self.encode_values(selected, backbone, replay)
        # Quarantined records have already been removed by the hard gather.
        # The two branches also share the exact same token mask inside MHA.
        eligible = torch.ones(values.size(0), device=x.device, dtype=torch.bool)
        distractors = None
        if cross.diff_lambda is not None:
            targets = memory.valid_terminal_ids
            labels = [r.role == "distractor" or (bool(targets) and r.record_id not in targets)
                      for r in selected]
            distractors = torch.tensor(labels, device=x.device)[:, None].expand_as(keep)[keep]
        prior = out["extras"].get("value_log_prior")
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
        force_expansion: bool = False, replay_raw_ids: bool = False,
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
            x, info = self.reader.structured(x, self.backbone, sample, ablation, k, replay_raw_ids)
            diagnostics.update(info)
            return x

        logits = self.backbone(
            sample.input_ids, sample.doc_ids, mode=self.mode, isolate_query_segment=isolate,
            query_start_idx=start, after_encoder=after_encoder if self.ordered or self.reader else None,
            after_cross_layer=after_cross_layer if self.reader else None,
            replay_raw_ids=replay_raw_ids and self.reader is None,
        )
        return ForwardOutput(logits=logits, **diagnostics)

    forward = forward_sample


def build_model(arm: str, cfg: ModelConfig) -> nn.Module:
    """Construct one of the nine locked Week-1 arms."""
    if arm not in ALL_ARMS:
        raise ValueError(f"Unknown Regime S arm: {arm!r}")
    return _RegimeS(arm, cfg)
