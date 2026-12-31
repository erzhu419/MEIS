"""Independent page retrieval from public tokens and frozen shared embeddings."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .contracts import INVALID_PAGE_ID, K_MAX_DEFAULT, Route
from .vote import eligible_page_mask


_Ids = Sequence[int] | Tensor
SHORTLIST_SIZE = 64
SYNTHETIC_VOCAB_SIZE = 256


@dataclass(frozen=True)
class ScoutIndex:
    """Reusable BF16 directory and sparse binary unigram postings."""

    page_vectors: Tensor  # [P, 4, 64]
    posting_tokens: Tensor
    posting_pages: Tensor
    vocab_size: int
    n_spans: int  # exclude unoccupied spans on the last page

    @property
    def index_bytes(self) -> int:
        return self.page_vectors.nbytes

    @property
    def posting_bytes(self) -> int:
        return self.posting_tokens.nbytes + self.posting_pages.nbytes

    def lexical_scores(self, question_ids: _Ids) -> Tensor:
        """Fraction of distinct query unigrams present on each page."""
        device = self.page_vectors.device
        ids = torch.as_tensor(question_ids, device=device, dtype=torch.long).flatten()
        present = torch.zeros(self.vocab_size, device=device, dtype=torch.bool)
        present.scatter_(0, ids, True)
        counts = torch.zeros(len(self.page_vectors), device=device, dtype=torch.int32)
        counts.index_add_(0, self.posting_pages, present[self.posting_tokens].int())
        return counts.float() / present.sum().clamp_min(1)

    def idf_lexical_scores(self, question_ids: _Ids) -> Tensor:
        """Fraction of distinct query IDF weight present on each page."""
        device = self.page_vectors.device
        ids = torch.as_tensor(question_ids, device=device, dtype=torch.long).flatten()
        present = torch.zeros(self.vocab_size, device=device, dtype=torch.bool)
        present.scatter_(0, ids, True)

        # Each posting already represents a unique (token, page) pair.
        tokens = self.posting_tokens.long()
        df = torch.bincount(tokens, minlength=self.vocab_size)
        n_pages = max(len(self.page_vectors), 1)
        idf = torch.log((n_pages + 1.0) / (df.float() + 1.0)) + 1.0
        scores = idf.new_zeros(len(self.page_vectors))
        scores.index_add_(0, self.posting_pages, idf[tokens] * present[tokens])
        return (scores / idf[present].sum().clamp_min(1e-6)).clamp_max_(1.0)


def _shortlist(scores: Tensor, neighbor_radius: int) -> Tensor:
    """Rank eligible pages, inserting neighbors in distance order before capping."""
    if neighbor_radius < 0:
        raise ValueError("neighbor_radius must be nonnegative")
    n, device = scores.numel(), scores.device
    ranked = scores.argsort(descending=True, stable=True)[:SHORTLIST_SIZE]
    if not neighbor_radius or not n:
        return ranked.masked_fill(~scores[ranked].isfinite(), INVALID_PAGE_ID)

    dist = torch.arange(1, min(neighbor_radius + 1, n), device=device)
    offsets = F.pad(torch.stack((-dist, dist), dim=1).flatten(), (1, 0))
    proposals = ranked[:, None] + offsets
    safe = proposals.clamp(0, n - 1)
    valid = scores[ranked, None].isfinite() & (safe == proposals) & scores[safe].isfinite()
    # First occurrence wins, so overlapping neighborhoods never spend K twice.
    end = proposals.numel()
    positions = torch.arange(end, device=device).masked_fill(~valid.flatten(), end)
    first = torch.full((n,), end, device=device, dtype=torch.long)
    first.scatter_reduce_(0, safe.flatten(), positions, reduce="amin")
    order, pages = first.topk(len(ranked), largest=False)
    return pages.masked_fill(order == end, INVALID_PAGE_ID)


def _route(shortlist: Tensor, scores: Tensor, top_k: int, name: str,
           index_bytes: int, coverage: Tensor | None = None) -> Route:
    if not 0 <= top_k <= K_MAX_DEFAULT:
        raise ValueError(f"top_k must be in [0, {K_MAX_DEFAULT}]")
    ids = shortlist[:top_k]
    valid = ids >= 0
    selected = scores[ids.clamp_min(0)].masked_fill(~valid, 0)
    # Diagnostics describe the eligible proposals before neighbor expansion.
    best = F.pad(scores, (0, 2), value=-torch.inf).topk(2).values
    margin = torch.where(best[1].isfinite(), best[0] - best[1], 0.)
    probabilities = scores.softmax(0).nan_to_num()
    entropy = -torch.special.xlogy(probabilities, probabilities).sum()
    if coverage is None:
        coverage = scores.new_zeros(())
    # Only the compact immutable manifest crosses the device boundary.
    packed = torch.cat((ids.float(), selected, torch.stack((entropy, margin, coverage))))
    values = packed.cpu().tolist()
    size = len(ids)
    return Route.from_raw(
        values[:size], k=top_k, scores=values[size:2 * size], selector_name=name,
        entropy=values[-3], margin=values[-2], coverage=values[-1],
        charged_physical_reads=sum(p >= 0 for p in values[:size]), index_bytes=index_bytes,
    )


@dataclass(frozen=True)
class ScoutScan:
    """On-device inputs for either raw top-K or nested semantic coverage."""

    shortlist: Tensor  # up to 64 physical IDs, unused slots contain -1
    scores: Tensor  # [P], ineligible = -inf
    lexical_scores: Tensor
    subqueries: Tensor
    weights: Tensor
    matches: Tensor  # [J, P] best subspan per query
    index_bytes: int

    def route(self, top_k: int = 16) -> Route:
        ids = self.shortlist[:top_k]
        selected = self.matches[:, ids.clamp_min(0)].masked_fill(ids < 0, 0)
        best = F.pad(selected, (0, 1)).amax(dim=1)
        return _route(self.shortlist, self.scores, top_k, "semantic_scout",
                      self.index_bytes, self.weights @ best)


class SemanticPageScout(nn.Module):
    """Build the index once per prefix, rebuilding after any adapter update."""

    def __init__(self, embedding: nn.Embedding | Tensor, *, lexical_weight: float = 0.2):
        super().__init__()
        weight = embedding.weight if isinstance(embedding, nn.Embedding) else embedding
        # Keep shared storage without freezing or registering the reader's parameter.
        self.register_buffer("embedding", weight.detach(), persistent=False)
        self.adapter = nn.Linear(weight.size(1), 64, bias=False, device=weight.device)
        self.lexical_weight = lexical_weight

    def _pool(self, ids: Tensor, offsets: Tensor | None = None) -> Tensor:
        # A fused sum avoids materializing [archive_length, reader_hidden_dim].
        pooled = F.embedding_bag(ids, self.embedding, offsets, mode="sum")
        return F.normalize(pooled.float(), dim=-1)

    def _project(self, pooled: Tensor) -> Tensor:
        return F.normalize(self.adapter(pooled.to(self.adapter.weight.dtype)).float(), dim=-1)

    @torch.no_grad()
    def build_index(self, token_ids: _Ids, page_size: int = 64) -> ScoutIndex:
        if page_size <= 0 or page_size % 4:
            raise ValueError("page_size must be a positive multiple of four")
        device = self.embedding.device
        ids = torch.as_tensor(token_ids, dtype=torch.long, device=device).flatten()
        n_pages = (len(ids) + page_size - 1) // page_size
        offsets = torch.arange(0, len(ids), page_size // 4, device=device)
        vectors = self._project(self._pool(ids, offsets)).bfloat16()
        vectors = F.pad(vectors, (0, 0, 0, 4 * n_pages - len(offsets)))
        # One posting per (token, page) even for a repeated unigram.
        pages = torch.arange(len(ids), device=device) // page_size
        keys = torch.unique(ids * n_pages + pages)
        return ScoutIndex(vectors.view(n_pages, 4, 64), (keys // max(n_pages, 1)).int(),
                          (keys % max(n_pages, 1)).int(), len(self.embedding), len(offsets))

    def encode_question(self, question_ids: _Ids) -> tuple[Tensor, Tensor]:
        """Encode at most eight contiguous, evenly sized subqueries."""
        ids = torch.as_tensor(question_ids, device=self.embedding.device, dtype=torch.long).flatten()
        n = min(8, len(ids))
        if not n:
            raise ValueError("question_ids must be nonempty")
        offsets = torch.arange(n, device=ids.device) * len(ids) // n
        queries = self._project(self._pool(ids, offsets))
        return queries, queries.new_full((n,), 1 / n)

    @torch.no_grad()
    def scan(self, question_ids: _Ids, index: ScoutIndex, eligible_pages: _Ids,
             *, neighbor_radius: int = 0) -> ScoutScan:
        """Run both channels once. Use scan.shortlist for R2 or scan.route(k) directly."""
        ids = torch.as_tensor(question_ids, device=self.embedding.device, dtype=torch.long)
        queries, weights = self.encode_question(ids)
        vectors = index.page_vectors.flatten(0, 1)
        sims = queries @ vectors.float().T
        sims[:, index.n_spans:] = -torch.inf
        matches = sims.view(len(queries), len(index.page_vectors), 4).amax(dim=-1)
        lexical = index.lexical_scores(ids)
        scores = weights @ matches + self.lexical_weight * lexical
        eligible = eligible_page_mask(eligible_pages, len(scores), scores.device)
        scores.masked_fill_(~eligible, -torch.inf)
        return ScoutScan(_shortlist(scores, neighbor_radius), scores, lexical, queries,
                         weights, matches, index.index_bytes + index.posting_bytes)

    def route(self, question_ids: _Ids, index: ScoutIndex, eligible_pages: _Ids,
              *, top_k: int = 16, neighbor_radius: int = 0) -> Route:
        return self.scan(question_ids, index, eligible_pages,
                         neighbor_radius=neighbor_radius).route(top_k)


def route_lexical_only(question_ids: _Ids, index: ScoutIndex, eligible_pages: _Ids,
                       *, top_k: int = 16, neighbor_radius: int = 0) -> Route:
    """Frozen distinct-unigram overlap baseline, independent of the adapter."""
    scores = index.lexical_scores(question_ids)
    scores.masked_fill_(~eligible_page_mask(eligible_pages, len(scores), scores.device), -torch.inf)
    return _route(_shortlist(scores, neighbor_radius), scores, top_k, "unigram", index.posting_bytes)


def route_idf_lexical(question_ids: _Ids, index: ScoutIndex, eligible_pages: _Ids,
                      *, top_k: int = 16, neighbor_radius: int = 0) -> Route:
    """Rank by IDF-weighted unigram overlap using only the existing postings."""
    scores = index.idf_lexical_scores(question_ids)
    scores.masked_fill_(~eligible_page_mask(eligible_pages, len(scores), scores.device), -torch.inf)
    return _route(_shortlist(scores, neighbor_radius), scores, top_k, "idf_unigram",
                  index.posting_bytes)


def route_hybrid_idf(question_ids: _Ids, index: ScoutIndex, eligible_pages: _Ids,
                     model: SemanticPageScout, *, top_k: int = 16, neighbor_radius: int = 0,
                     semantic_weight: float = 0.2) -> Route:
    """Add the range-normalized semantic channel to IDF-weighted overlap."""
    scan = model.scan(question_ids, index, eligible_pages, neighbor_radius=0)
    idf_scores = index.idf_lexical_scores(question_ids)
    sem = scan.weights @ scan.matches
    eligible = eligible_page_mask(eligible_pages, len(sem), sem.device) & sem.isfinite()
    sem_norm = torch.zeros_like(sem)
    if eligible.any():
        lo, hi = torch.aminmax(sem[eligible])
        span = hi - lo
        if span > 1e-6:
            sem_norm = ((sem - lo) / span).clamp(0.0, 1.0)
    scores = idf_scores + semantic_weight * sem_norm
    scores.masked_fill_(~eligible, -torch.inf)
    return _route(_shortlist(scores, neighbor_radius), scores, top_k, "hybrid_idf",
                  index.index_bytes + index.posting_bytes)


def route_random_foil(index: ScoutIndex, eligible_pages: _Ids, *, top_k: int = 16,
                      seed: int = 401, neighbor_radius: int = 0) -> Route:
    device = index.page_vectors.device
    generator = torch.Generator(device=device).manual_seed(seed)
    scores = torch.rand(len(index.page_vectors), generator=generator, device=device)
    scores.masked_fill_(~eligible_page_mask(eligible_pages, len(scores), device), -torch.inf)
    return _route(_shortlist(scores, neighbor_radius), scores, top_k, "random", 0)


@dataclass(frozen=True)
class SyntheticScene:
    """Training/evaluation record. Only token_ids and question_ids enter the scout."""

    token_ids: Tensor
    question_ids: tuple[int, ...]
    target_page: int
    page_size: int
    kind: str
    entity_family: int
    template: int
    document_seed: int


def build_synthetic_scout_data(n_scenes: int, *, seed: int = 401, num_pages: int = 64,
                               page_size: int = 64) -> dict[str, list[SyntheticScene]]:
    """Make disjoint partitions in the dispatch's 2048:384:256 proportions.

    Token grammar uses 0..2 for query intents and 3..6 for record predicates.
    Each document contains a same-entity hard negative and a different entity
    with the right predicate. Document order distinguishes old and new records.
    """
    if n_scenes < 0 or num_pages < 3 or page_size < 16 or page_size % 4:
        raise ValueError("need nonnegative scene count, >=3 pages, and four spans of >=4 tokens")
    n_val = min(n_scenes // 3, max(4, round(n_scenes * 2 / 21)))
    n_dev = min((n_scenes - n_val) // 2, max(4, round(n_scenes / 7)))
    counts = (n_scenes - n_val - n_dev, n_dev, n_val)
    # Both current-value tasks use the same question. Only the public record
    # distinguishes a committed revision from an unaccepted proposal.
    # (kind, query intent, earlier predicate, later predicate, target record)
    grammar = (
        ("revision", 0, 3, 4, 1),
        ("historical", 1, 3, 4, 0),
        ("non_update", 0, 3, 5, 0),
        ("associative", 2, 6, 2, 0),  # associated object vs literal topic mention
    )
    splits = {}
    span = page_size // 4
    for split, name in enumerate(("train", "dev", "val")):
        scenes = []
        families = range(16 + 32 * split, 48 + 32 * split)
        for i in range(counts[split]):
            doc_seed = seed + 3 * i + split
            rng = random.Random(doc_seed)
            generator = torch.Generator().manual_seed(doc_seed)
            tokens = torch.randint(128, SYNTHETIC_VOCAB_SIZE, (num_pages, 4, span),
                                   dtype=torch.int32, generator=generator)
            subject, other = rng.sample(families, 2)
            template = 112 + 4 * split + rng.randrange(4)
            kind, intent, earlier, later, target = grammar[i % len(grammar)]
            first, second, decoy = rng.sample(range(num_pages), 3)
            if kind != "associative":
                first, second = sorted((first, second))
            a, b = rng.sample(range(4), 2)
            for page, slot, entity, predicate in (
                (first, rng.randrange(4), subject, earlier),
                (second, rng.randrange(4), subject, later),
                (decoy, a, other, earlier),
                (decoy, b, other, later),
            ):
                record = [entity, predicate, rng.randrange(128, 256), template]
                if split == 1:
                    record = [record[j] for j in (3, 1, 0, 2)]
                elif split == 2:
                    record = [record[j] for j in (1, 2, 3, 0)]
                tokens[page, slot] = torch.tensor((record * ((span + 3) // 4))[:span])
            question = ((subject, intent, template), (template, subject, intent),
                        (intent, template, subject))[split]
            scenes.append(SyntheticScene(tokens.flatten(), question, (first, second)[target], page_size,
                                         kind, subject, template, doc_seed))
        splits[name] = scenes
    return splits


def train_scout_adapter(scout: SemanticPageScout, train_scenes: Sequence[SyntheticScene],
                        *, steps: int = 200, lr: float = 3e-3,
                        device: str | torch.device = "cpu") -> list[float]:
    """Minibatch InfoNCE against all other pages. Return loss per update."""
    if not train_scenes or steps < 0:
        raise ValueError("need training scenes and nonnegative steps")
    scout.to(device)
    optimizer = torch.optim.AdamW(scout.adapter.parameters(), lr=lr)
    rng = random.Random(401)
    losses = []
    for _ in range(steps):
        batch = rng.sample(train_scenes, min(16, len(train_scenes)))
        pages = torch.stack([s.token_ids for s in batch]).to(device)
        questions = torch.tensor([s.question_ids for s in batch], device=device)
        targets = torch.tensor([s.target_page for s in batch], device=device)
        # Synthetic questions have three singleton subqueries. The same pool
        # and projection are used for both sides, in FP32 before index storage.
        pooled = scout._pool(pages.reshape(-1, batch[0].page_size // 4))
        vectors = scout._project(pooled).view(len(batch), -1, 64)
        queries = scout._project(scout._pool(questions.reshape(-1, 1))).view(len(batch), -1, 64)
        matches = (queries @ vectors.transpose(1, 2)).unflatten(-1, (-1, 4)).amax(dim=-1)
        loss = F.cross_entropy(matches.mean(dim=1) / 0.05, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    return torch.stack(losses).cpu().tolist() if losses else []
