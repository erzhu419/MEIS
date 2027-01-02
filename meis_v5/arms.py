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
        log_prior: Tensor | None = None, reduce_sensitivity: bool = True,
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
                per_token = (alpha.abs() * distractors[..., None, None, :]).sum(-1)
                sensitivity = per_token.mean() if reduce_sensitivity else per_token.mean(dim=(-1, -2))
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
        *, precomputed: tuple | None = None, eval_only: bool = False,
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
        if precomputed is None:
            first = self._first_query(q)
            valid_query = self.valid(q)
            pre_q2 = pre_enc = pre_z = None
        else:
            first, valid_query, pre_q2, pre_enc, pre_z = precomputed
        mask = torch.tensor(allowed, device=q.device)
        # A dual-role header may recur on the second pass. Reuse its fine key and score.
        keys, validity = {}, {}

        def inspect(indices):
            fresh = tuple(i for i in indices if i not in keys)
            if fresh:
                if pre_enc is not None:
                    for i in fresh:
                        keys[i] = pre_enc[i]
                        validity[i] = pre_z[i]
                else:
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
            base = self.q2(q) if pre_q2 is None else pre_q2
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
        if not eval_only:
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

        if eval_only:
            return out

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

    def _build_eval_row(self, sample: BatchSample) -> tuple:
        ids_1d = sample.input_ids[0].detach().cpu()
        tgt_1d = sample.target_ids[0].detach().cpu()
        mask_1d = sample.answer_mask[0].detach().cpu() & tgt_1d.ne(-100)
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
        # Replicate _segments(ids, doc_ids, isolate, start) on CPU.
        doc_1d = sample.doc_ids[0].detach().cpu() if sample.doc_ids is not None else None
        starts = torch.zeros(length, dtype=torch.bool)
        if doc_1d is not None and length > 1:
            starts[1:] = doc_1d[1:] != doc_1d[:-1]
        if isolate and 0 < start < length:
            starts[start] = True
        segs_1d = starts.cumsum(dim=0)
        return sample, ids_1d, segs_1d, doc_1d, length, ans_pos, gold, start, read_at, anchor

    def _run_eval_suffix_slices(
        self,
        plan,
        start_layer: int,
        x_states: list[Tensor],
        src_rows: list[int],
        ans_positions: list[list[int]],
        *,
        batch_size: int,
        device: torch.device,
    ) -> list[list[int]]:
        """Run finish_suffix_batch in chunks <= batch_size and return per-job predicted tokens."""
        predictions: list[list[int]] = []
        for s in range(0, len(x_states), batch_size):
            e = min(s + batch_size, len(x_states))
            sub_x = torch.stack(x_states[s:e], dim=0)
            row_idx = torch.tensor(src_rows[s:e], dtype=torch.long, device=device)
            sub_plan = plan.select_rows(row_idx)
            g_rows = [i for i, pos in enumerate(ans_positions[s:e]) for _ in pos]
            g_pos = [p for pos in ans_positions[s:e] for p in pos]
            logits = self.backbone.finish_suffix_batch(
                sub_x, sub_plan, start_layer,
                torch.tensor(g_rows, dtype=torch.long, device=device),
                torch.tensor(g_pos, dtype=torch.long, device=device),
            )
            flat = logits.argmax(-1).cpu().tolist()
            offset = 0
            for pos in ans_positions[s:e]:
                predictions.append(flat[offset:offset + len(pos)])
                offset += len(pos)
        return predictions

    def forward_eval_batch(
        self,
        samples: list[BatchSample],
        variants: list[tuple[str | None, int | None]],
        *,
        batch_size: int = 64,
    ) -> dict[tuple[int, int], tuple[list[int], list[int], tuple[int, ...], float | None, float | None]]:
        """Exact batched evaluation across samples and (ablation, payload_budget) variants."""
        results: dict[tuple[int, int], tuple[list[int], list[int], tuple[int, ...], float | None, float | None]] = {}
        if not samples or not variants:
            return results
        device = next(self.parameters()).device
        order = sorted(range(len(samples)), key=lambda i: samples[i].input_ids.size(1))
        for c_start in range(0, len(order), batch_size):
            chunk_indices = order[c_start:c_start + batch_size]
            rows = [self._build_eval_row(samples[i]) for i in chunk_indices]
            B = len(rows)
            l_max = max(r[4] for r in rows)
            ids_cpu = torch.full((B, l_max), PAD_ID, dtype=torch.long)
            segs_cpu = torch.zeros((B, l_max), dtype=torch.long)
            for b, (_, ids_1d, segs_1d, _, length, *_) in enumerate(rows):
                ids_cpu[b, :length] = ids_1d
                segs_cpu[b, :length] = segs_1d
                if length < l_max:
                    next_seg = int(segs_1d[-1]) + 1
                    segs_cpu[b, length:] = next_seg
            ids_gpu = ids_cpu.to(device)
            segs_gpu = segs_cpu.to(device)

            # Case A: pure backbone arms (full_causal, swa_256, local4_swa12)
            if self.reader is None and self.ordered is None:
                x, plan, next_layer = self.backbone.encode_prefix_batch(
                    ids_gpu, segs_gpu, mode=self.mode, stop_after_layer=None,
                )
                g_rows = [b for b, r in enumerate(rows) for _ in r[5]]
                g_pos = [p for r in rows for p in r[5]]
                logits = self.backbone.finish_suffix_batch(
                    x, plan, next_layer,
                    torch.tensor(g_rows, dtype=torch.long, device=device),
                    torch.tensor(g_pos, dtype=torch.long, device=device),
                )
                flat = logits.argmax(-1).cpu().tolist()
                offset = 0
                for b, orig_idx in enumerate(chunk_indices):
                    n_ans = len(rows[b][5])
                    pred_b = flat[offset:offset + n_ans]
                    offset += n_ans
                    gold_b = rows[b][6]
                    entry = (pred_b, gold_b, (), None, None)
                    for v_idx in range(len(variants)):
                        results[(orig_idx, v_idx)] = entry
                continue

            # Case B: c3_loglinear
            if self.ordered is not None:
                x_enc, plan, next_layer = self.backbone.encode_prefix_batch(
                    ids_gpu, segs_gpu, mode=self.mode, stop_after_layer=self.cfg.encoder_layers,
                )
                streams: list[list[int]] = []
                stream_b: list[int] = []
                for b, r in enumerate(rows):
                    memory = r[0].memory
                    if memory is not None and memory.records:
                        stream = [
                            token
                            for record in sorted(memory.records, key=lambda rec: rec.physical_pos)
                            for token in (REC_HDR_ID, *record.header_token_ids, REC_VAL_ID, *record.payload_token_ids)
                        ]
                        streams.append(stream)
                        stream_b.append(b)
                if streams:
                    s_max = max(len(s) for s in streams)
                    streams_gpu = torch.tensor(
                        [s + [PAD_ID] * (s_max - len(s)) for s in streams],
                        dtype=torch.long, device=device,
                    )
                    sources = self.backbone.encode_chunks(streams_gpu)
                    size = self.cfg.chunk_size
                    x_out = x_enc.clone()
                    for s_i, b in enumerate(stream_b):
                        s_len = len(streams[s_i])
                        length = rows[b][4]
                        start_b = rows[b][7]
                        ends = torch.arange(0, s_len, size, device=device).add(size - 1).clamp_max(s_len - 1)
                        a, shift_b = self.ordered.update(sources[s_i:s_i + 1, ends]).float().chunk(2, -1)
                        a = a.sigmoid()
                        states = _dyadic_states(a, shift_b, self.cfg.c3_num_levels)
                        _, final = _compose_slots(states[:, -1:])
                        delta = self.ordered.read(final.to(x_enc.dtype))
                        seg_slice = segs_gpu[b:b + 1, start_b:length]
                        delta = delta * (seg_slice == seg_slice[:, :1]).unsqueeze(-1)
                        x_out[b:b + 1, start_b:length] = x_out[b:b + 1, start_b:length] + delta
                else:
                    x_out = x_enc
                g_rows = [b for b, r in enumerate(rows) for _ in r[5]]
                g_pos = [p for r in rows for p in r[5]]
                logits = self.backbone.finish_suffix_batch(
                    x_out, plan, next_layer,
                    torch.tensor(g_rows, dtype=torch.long, device=device),
                    torch.tensor(g_pos, dtype=torch.long, device=device),
                )
                flat = logits.argmax(-1).cpu().tolist()
                offset = 0
                for b, orig_idx in enumerate(chunk_indices):
                    n_ans = len(rows[b][5])
                    pred_b = flat[offset:offset + n_ans]
                    offset += n_ans
                    gold_b = rows[b][6]
                    entry = (pred_b, gold_b, (), None, None)
                    for v_idx in range(len(variants)):
                        results[(orig_idx, v_idx)] = entry
                continue

            # Case C: memory-reader arms (c1_sparse, c1_diff, c2_fixed, direct_ptr, c4_rtr)
            x_mid, plan, next_layer = self.backbone.encode_prefix_batch(
                ids_gpu, segs_gpu, mode=self.mode, stop_after_layer=self.cfg.cross_attention_after_layer,
            )
            anchor_tensor = torch.tensor([r[9] for r in rows], dtype=torch.long, device=device)
            q_anchors = x_mid[torch.arange(B, device=device), anchor_tensor]
            two_pass = self.arm in ("c4_rtr", "c2_fixed")
            first_all = self.reader._first_query(q_anchors)
            valid_q_all = self.reader.valid(q_anchors)
            q2_all = self.reader.q2(q_anchors) if two_pass else None

            # Batch-encode all record headers in the chunk in one call.
            flat_records: list[StructuredRecord] = []
            rec_counts: list[int] = []
            for r in rows:
                recs = r[0].memory.records if r[0].memory is not None else ()
                flat_records.extend(recs)
                rec_counts.append(len(recs))
            scale = sqrt(self.cfg.address_dim)
            precomputed_list: list[tuple | None] = [None] * B
            if flat_records:
                all_enc = self.reader.encode_addresses(tuple(flat_records), self.backbone.embedding)
                enc_offset = 0
                for b, cnt in enumerate(rec_counts):
                    if cnt:
                        enc_b = all_enc[enc_offset:enc_offset + cnt]
                        z_b = (enc_b @ valid_q_all[b]).float() / scale
                        precomputed_list[b] = (
                            first_all[b], valid_q_all[b],
                            q2_all[b] if two_pass else None,
                            enc_b, z_b,
                        )
                        enc_offset += cnt

            cross = self.reader.cross_attention
            diff_val = float(cross.diff_lambda.detach().item()) if cross.diff_lambda is not None else None
            # Unique jobs after intra-sample deduplication.
            unique_jobs: list[dict] = []
            alias_map: list[tuple[int, int, int]] = []  # (orig_idx, v_idx, job_id)
            for b, r in enumerate(rows):
                sample_b = r[0]
                orig_idx = chunk_indices[b]
                memory = sample_b.memory
                has_records = memory is not None and bool(memory.records)
                seen_keys: dict[tuple[int, ...], int] = {}
                for v_idx, (ablation, payload_budget) in enumerate(variants):
                    k = self.cfg.terminal_payload_budget if payload_budget is None else payload_budget
                    if not 1 <= k <= self.cfg.maximum_payload_budget:
                        raise ValueError(
                            f"payload_budget must be between 1 and {self.cfg.maximum_payload_budget}"
                        )
                    if ablation == "force_k16":
                        k = 16
                    if not has_records:
                        dedup_key: tuple | None = ("__no_records__",)
                        if dedup_key in seen_keys:
                            job_id = seen_keys[dedup_key]
                        else:
                            job_id = len(unique_jobs)
                            seen_keys[dedup_key] = job_id
                            unique_jobs.append({
                                "b": b, "selected": (), "prior": None, "no_records": True,
                            })
                        alias_map.append((orig_idx, v_idx, job_id))
                        continue
                    info = self.reader._resolve(
                        q_anchors[b], self.backbone.embedding, sample_b, ablation, k,
                        precomputed=precomputed_list[b], eval_only=True,
                    )
                    sel = info["selected_terminal_indices"]
                    prior = info["extras"].get("value_log_prior")
                    if prior is None and sel in seen_keys:
                        job_id = seen_keys[sel]
                    else:
                        job_id = len(unique_jobs)
                        if prior is None:
                            seen_keys[sel] = job_id
                        unique_jobs.append({
                            "b": b, "selected": sel, "prior": prior, "no_records": False,
                        })
                    alias_map.append((orig_idx, v_idx, job_id))

            # Batch-encode all unique (b, rec_idx) payload spans in ONE encode_chunks call.
            span_key_to_slot: dict[tuple[int, int], int] = {}
            span_payloads: list[tuple[int, ...]] = []
            span_roles: list[tuple[int, ...]] = []
            for job in unique_jobs:
                b = job["b"]
                records = rows[b][0].memory.records if job["selected"] else ()
                for rec_idx in job["selected"]:
                    key = (b, rec_idx)
                    if key not in span_key_to_slot:
                        rec = records[rec_idx]
                        p = rec.payload_token_ids[:self.cfg.max_payload_tokens_per_record]
                        if p:
                            span_key_to_slot[key] = len(span_payloads)
                            span_payloads.append(p)
                            span_roles.append(tuple(8 + c for c in rec.canonical_role.encode()))
                        else:
                            span_key_to_slot[key] = -1

            span_vecs: list[Tensor] = []
            if span_payloads:
                max_w = max(len(p) for p in span_payloads)
                packed_ids = torch.tensor(
                    [p + (PAD_ID,) * (max_w - len(p)) for p in span_payloads],
                    dtype=torch.long, device=device,
                )
                roles = _pool_ids(span_roles, self.backbone.embedding)
                encoded_spans = self.backbone.encode_chunks(packed_ids) + roles[:, None, :]
                span_vecs = [encoded_spans[s_i, :len(p)] for s_i, p in enumerate(span_payloads)]

            # Prepare x_post and sensitivity for each unique job.
            x_post_list: list[Tensor] = [x_mid[job["b"]] for job in unique_jobs]
            sens_list: list[float | None] = [
                (0.0 if cross.diff_lambda is not None else None) for _ in unique_jobs
            ]
            # Group non-empty jobs for batched cross-attention.
            # Separate by (has_prior, q_len if diff_lambda is not None else -1) for exact equivalence.
            attn_groups: dict[tuple[bool, int], list[int]] = {}
            for job_id, job in enumerate(unique_jobs):
                if not job["selected"]:
                    continue
                b = job["b"]
                length = rows[b][4]
                read_at_b = rows[b][8]
                q_len = length - read_at_b
                has_prior = job["prior"] is not None
                g_key = (has_prior, q_len if cross.diff_lambda is not None else -1)
                attn_groups.setdefault(g_key, []).append(job_id)

            for (has_prior, _), group_ids in attn_groups.items():
                M = len(group_ids)
                job_q_lens: list[int] = []
                job_v_chunks: list[Tensor] = []
                job_dist_chunks: list[Tensor] = []
                job_prior_chunks: list[Tensor] = []
                for job_id in group_ids:
                    job = unique_jobs[job_id]
                    b = job["b"]
                    memory = rows[b][0].memory
                    records = memory.records
                    targets = memory.valid_terminal_ids
                    read_at_b = rows[b][8]
                    length = rows[b][4]
                    job_q_lens.append(length - read_at_b)
                    v_parts: list[Tensor] = []
                    d_parts: list[Tensor] = []
                    p_parts: list[Tensor] = []
                    prior = job["prior"]
                    for j_pos, rec_idx in enumerate(job["selected"]):
                        slot = span_key_to_slot[(b, rec_idx)]
                        if slot < 0:
                            continue
                        sv = span_vecs[slot]
                        v_parts.append(sv)
                        if cross.diff_lambda is not None:
                            rec = records[rec_idx]
                            is_dist = rec.role == "distractor" or (bool(targets) and rec.record_id not in targets)
                            d_parts.append(torch.full((sv.size(0),), is_dist, dtype=torch.bool, device=device))
                        if has_prior:
                            p_parts.append(prior[j_pos].expand(sv.size(0)))
                    job_v_chunks.append(torch.cat(v_parts, dim=0) if v_parts else x_mid.new_empty((0, x_mid.size(-1))))
                    if cross.diff_lambda is not None:
                        job_dist_chunks.append(torch.cat(d_parts, dim=0) if d_parts else torch.empty(0, dtype=torch.bool, device=device))
                    if has_prior:
                        job_prior_chunks.append(torch.cat(p_parts, dim=0) if p_parts else torch.empty(0, dtype=torch.float32, device=device))

                max_nq = max(job_q_lens)
                max_nv = max(v.size(0) for v in job_v_chunks)
                if max_nv == 0:
                    continue
                q_batch = x_mid.new_zeros((M, max_nq, x_mid.size(-1)))
                v_batch = job_v_chunks[0].new_zeros((M, max_nv, x_mid.size(-1)))
                elig_batch = torch.zeros((M, max_nv), dtype=torch.bool, device=device)
                dist_batch = torch.zeros((M, max_nv), dtype=torch.bool, device=device) if cross.diff_lambda is not None else None
                prior_batch = torch.zeros((M, max_nv), dtype=torch.float32, device=device) if has_prior else None
                for m, job_id in enumerate(group_ids):
                    b = unique_jobs[job_id]["b"]
                    read_at_b = rows[b][8]
                    length = rows[b][4]
                    q_len = job_q_lens[m]
                    v_len = job_v_chunks[m].size(0)
                    q_batch[m, :q_len] = x_mid[b, read_at_b:length]
                    v_batch[m, :v_len] = job_v_chunks[m]
                    elig_batch[m, :v_len] = True
                    if dist_batch is not None:
                        dist_batch[m, :v_len] = job_dist_chunks[m]
                    if prior_batch is not None:
                        prior_batch[m, :v_len] = job_prior_chunks[m]

                delta_batch, sens_batch = cross(
                    q_batch, v_batch, elig_batch, dist_batch, prior_batch, reduce_sensitivity=False,
                )
                sens_vals = sens_batch.float().cpu().tolist() if sens_batch is not None else None
                for m, job_id in enumerate(group_ids):
                    b = unique_jobs[job_id]["b"]
                    read_at_b = rows[b][8]
                    length = rows[b][4]
                    q_len = job_q_lens[m]
                    delta_m = delta_batch[m, :q_len]
                    doc_1d = rows[b][3]
                    if doc_1d is not None:
                        docs = doc_1d[read_at_b:length].to(device)
                        delta_m = delta_m * (docs == docs[0]).unsqueeze(-1)
                    x_post = x_mid[b].clone()
                    x_post[read_at_b:length] = x_post[read_at_b:length] + delta_m
                    x_post_list[job_id] = x_post
                    if sens_vals is not None:
                        sens_list[job_id] = sens_vals[m]

            job_src_rows = [job["b"] for job in unique_jobs]
            job_ans_pos = [rows[job["b"]][5] for job in unique_jobs]
            job_preds = self._run_eval_suffix_slices(
                plan, next_layer, x_post_list, job_src_rows, job_ans_pos,
                batch_size=batch_size, device=device,
            )
            for orig_idx, v_idx, job_id in alias_map:
                job = unique_jobs[job_id]
                b = job["b"]
                gold_b = rows[b][6]
                sel = job["selected"]
                if job["no_records"]:
                    results[(orig_idx, v_idx)] = (job_preds[job_id], gold_b, (), None, None)
                else:
                    results[(orig_idx, v_idx)] = (
                        job_preds[job_id], gold_b, sel, sens_list[job_id], diff_val,
                    )
        return results

    forward = forward_sample


def build_model(arm: str, cfg: ModelConfig) -> nn.Module:
    """Construct one of the nine locked Week-1 arms."""
    if arm not in ALL_ARMS:
        raise ValueError(f"Unknown Regime S arm: {arm!r}")
    return _RegimeS(arm, cfg)
