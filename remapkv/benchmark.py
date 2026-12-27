"""Synthetic Phase I pairs. All time indices refer to the post-archive stream.

The leading world axis is always (control, revision). Alias numbers are local
indices into *fresh* episode-specific feature tables. They are never features of
the admission classifier. Object IDs index a separately rotated symbol table.
A page represents one record in a fixed-size token slot. Its only answer-bearing
field lives in Archive.payloads. No payload tensor is part of AddressInputs.
"""

from dataclasses import dataclass, fields
from enum import IntEnum
from functools import lru_cache

import torch
from torch import Tensor
from torch.nn import functional as F

CONDITIONS = (
    "no_revision", "single_alias_flip", "two_hop_chain", "intra_chunk_double_flip",
    "offset_and_lag_sweep", "correlated_keys", "quoted_hypothetical_rejected",
    "lexical_distractor", "unrelated_bindings", "global_rule_compatible",
    "global_rule_incompatible_perm", "global_rule_plus_local_churn", "ood_aliases_templates",
)
LAGS = (1, 2, 4, 8, 16, 32, 128, 512)
CHURN = 200
ROUTE_SCALE = 12.0
D_CTX = 16


class Context(IntEnum):
    BACKGROUND = 0
    ASSERTION = 1
    QUOTED = 2
    HYPOTHETICAL = 3
    REJECTED = 4
    MENTION = 5


def _surface_bank() -> tuple[Tensor, Tensor]:
    """Four familiar and four held-out phrasings per syntactic class.

    Assertions use equal signs on two latent axes, all other classes use
    opposite signs. Pair each template with its antipode *including* its
    nuisance vector, separately within each split. Both labels are then
    centrally symmetric even after adding noise and rotating. A halfspace
    containing the origin accepts at least half of each class, and one
    excluding it accepts at most half, bounding population balanced accuracy
    by 3/4 for every linear threshold.
    """
    rng = torch.Generator().manual_seed(7319)
    rotation = torch.linalg.qr(torch.randn(D_CTX, D_CTX, generator=rng)).Q
    axes = torch.ones(len(Context), 4, 2)
    axes[:, :, 1] = -1
    axes[Context.ASSERTION, :, 1] = 1
    nuisance = torch.randn(len(Context), 4, D_CTX - 2, generator=rng)
    templates = torch.cat((2.0 * axes, 0.15 * nuisance), dim=-1)
    bank = torch.stack((templates, -templates), dim=2).flatten(1, 2)
    return bank, rotation


_SURFACES, _Q_CTX = _surface_bank()


@dataclass(frozen=True)
class BenchmarkConfig:
    seq_len: int = 4096
    num_pages: int | None = None
    page_size: int = 16
    num_aliases: int = 8
    dim: int = 32
    chunk_size: int = 16
    local_window: int = 128

    def __post_init__(self) -> None:
        if min(self.page_size, self.chunk_size, self.local_window) < 1:
            raise ValueError("Page, chunk and window sizes must be positive")
        if self.num_pages is None:
            object.__setattr__(self, "num_pages", self.seq_len // (2 * self.page_size))
        if self.num_aliases < 3 or self.num_pages < self.num_aliases:
            raise ValueError("Need a target, control, probe and enough distinct pages")
        if self.dim < 2 * (self.num_aliases + 2):
            raise ValueError("Insufficient dimensions for orthogonal binding factors")
        if self.stream_len < self.num_aliases + 4:
            raise ValueError("Insufficient event stream after the archive")

    @property
    def stream_len(self) -> int:
        return self.seq_len - self.num_pages * self.page_size


@dataclass(frozen=True)
class Archive:
    record_ids: Tensor  # (B,P), record ID at each shuffled page
    addresses: Tensor   # (B,P,D), immutable unit semantic keys
    payloads: Tensor    # (B,P), uint32

    def copy(self, indices: Tensor) -> Tensor:
        """Read just the requested pages (B,Q), preserving all 32 bits."""
        # Unsigned gather is unavailable on some torch backends.
        bits = self.payloads.view(torch.int32).gather(1, indices)
        return bits.long() & 0xFFFFFFFF


@dataclass(frozen=True)
class AddressInputs:
    entity: Tensor       # (B,A+1,D), last slot is the rule or chain alias
    relation: Tensor     # (B,A+1,D)
    objects: Tensor      # (B,N,D), mixed object vectors and optional symbols
    key_id: Tensor       # (2,B,L), entity/relation symbol
    value_id: Tensor     # (2,B,L), object symbol
    template: Tensor     # (2,B,L)
    context: Tensor      # (2,B,L), bookkeeping for supervision and loss balancing
    utterance_features: Tensor  # (2,B,L,D_CTX), shared surface + local noise
    query_at: Tensor     # (B,), simultaneous target and probe queries
    probe_id: Tensor     # (B,Q)
    probe_mix: Tensor    # (B,Q,A+1), local components of dependent rule probes
    raw_q: Tensor        # (B,Q,D), untransported semantic query
    two_hop: Tensor      # (B,Q), query operation, independent of the answer

    def to(self, device: str | torch.device) -> "AddressInputs":
        return AddressInputs(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})


@dataclass(frozen=True)
class PairBatch:
    archive: Archive
    inputs: AddressInputs
    gold_pages: Tensor      # (2,B,Q), targets followed by probe queries
    initial_pages: Tensor   # (B,A), local bindings
    event_labels: Tensor    # (2,B,L), supervision only
    fork: Tensor            # (B,), first candidate revision
    num_targets: int
    condition: str


def _basis(batch: int, dim: int, generator: torch.Generator) -> Tensor:
    # QR sign correction gives a random orthonormal frame without a fixed
    # Householder orientation. Each row represents a different symbol.
    q, r = torch.linalg.qr(torch.randn(batch, dim, dim, generator=generator))
    return (q * r.diagonal(dim1=-2, dim2=-1).sign().unsqueeze(1)).transpose(1, 2)


@lru_cache(maxsize=None)
def mixing_matrices(dim: int) -> tuple[Tensor, Tensor, Tensor]:
    """Dataset-level orthogonal frames, independent of model and episode RNG."""
    rng = torch.Generator().manual_seed(28471)
    return _basis(3, dim, rng).unbind(0)


def _timing(
    cfg: BenchmarkConfig, condition: str, batch: int, n_init: int,
    offset: int | Tensor | None, lag: int | Tensor | None, rng: torch.Generator,
) -> tuple[Tensor, Tensor, Tensor]:
    """Sample ordered initial slots, fork and read, respecting chunk boundaries."""
    length, c = cfg.stream_len, cfg.chunk_size
    double = condition == "intra_chunk_double_flip"
    if double and c < 2:
        raise ValueError("A double flip needs at least two positions per chunk")
    min_lag = {
        "intra_chunk_double_flip": 2, "lexical_distractor": 2,
        "global_rule_plus_local_churn": CHURN + 1,
    }.get(condition, 1)
    if lag is None and condition == "offset_and_lag_sweep":
        choices = [x for x in LAGS if n_init + c + x <= length]
        if not choices:
            raise ValueError("No feasible sweep lags for this stream")
        lag = torch.tensor(choices)[torch.randint(len(choices), (batch,), generator=rng)]
    if lag is not None:
        lag = torch.as_tensor(lag, device="cpu", dtype=torch.long).expand(batch)
        if (lag < min_lag).any():
            raise ValueError("Query precedes the end of the requested events")
        latest = length - 1 - lag
    else:
        # Keep the primary revision outside the local window when possible.
        min_lag = max(min_lag, min(cfg.local_window + 1, length // 3))
        latest = torch.full((batch,), length - 1 - min_lag)
    if (latest < n_init).any():
        raise ValueError("Stream too short for requested lag or churn")
    if offset is not None:
        offset = torch.as_tensor(offset, device="cpu", dtype=torch.long).expand(batch)
        if ((offset < 0) | (offset >= c - int(double))).any():
            raise ValueError("Invalid chunk offset for this condition")
        # Chunk zero starts immediately after the frozen archive.
        first = n_init + (offset - n_init) % c
        count = (latest - first) // c + 1
        if (count < 1).any():
            raise ValueError("Cannot fit offset and lag in this stream")
        fork = first + (torch.rand(batch, generator=rng) * count).long() * c
    else:
        fork = n_init + (torch.rand(batch, generator=rng) * (latest - n_init + 1)).long()
        if double:
            # Avoid straddling a boundary. At the first possible slot, move
            # forward if moving back would overlap initialization.
            shift = torch.where(fork == n_init, 1, -1)
            fork = fork + shift * (fork % c == c - 1)
            if (fork > latest).any():
                raise ValueError("No room for an intra-chunk double flip")
    if lag is None:
        room = length - fork - min_lag
        query = fork + min_lag + (torch.rand(batch, generator=rng) * room).long()
    else:
        query = fork + lag
    # Uniform distinct positions before the fork, in random alias order.
    slots = torch.rand(batch, length, generator=rng)
    slots.masked_fill_(torch.arange(length) >= fork[:, None], -1.0)
    init = slots.topk(n_init).indices
    return init, fork, query


def generate_pair_batch(
    config: BenchmarkConfig,
    batch_size: int,
    condition: str = "single_alias_flip",
    *,
    seed: int = 0,
    device: str | torch.device = "cpu",
    offset: int | Tensor | None = None,
    lag: int | Tensor | None = None,
    double_flip: str | None = None,
) -> PairBatch:
    """Generate reproducible pairs with one shared archive and identical filler.

    CPU-local randomness keeps the episode stream independent of model RNG and
    device. Vector offsets/lags permit a whole balanced sweep in a single batch.
    Ordinary filler has valid candidate keys and values, so refusal has to be
    learned. The two worlds differ only in the subject of each forked statement.
    """
    if condition not in CONDITIONS or batch_size < 1:
        raise ValueError("Unknown condition or empty batch")
    if double_flip not in (None, "ABA", "ABC"):
        raise ValueError("double_flip must be ABA or ABC")
    rng = torch.Generator().manual_seed(seed)
    b, p, d = batch_size, config.num_pages, config.dim
    a, length = config.num_aliases, config.stream_len
    global_rule = condition.startswith("global_rule_")
    chain = condition == "two_hop_chain"
    ood = condition == "ood_aliases_templates"
    rows = torch.arange(b)

    def uniform(*shape: int) -> Tensor:
        return torch.rand(*shape, generator=rng)

    def randint(high: int, *shape: int) -> Tensor:
        return torch.randint(high, shape, generator=rng)

    def directions(*shape: int) -> Tensor:
        return F.normalize(torch.randn(*shape, d, generator=rng), dim=-1)

    frame = _basis(b, d, rng)
    # Train and OOD symbols occupy disjoint hemispheres. Sign flips preserve
    # orthogonality, so both halves have identical initial binding capacity.
    frame = frame * frame[..., :1].sign() * (-1 if ood else 1)
    entity, relation = frame[:, :a + 1], frame[:, a + 1:2 * a + 2]
    if condition == "correlated_keys":
        entity = (entity + frame[:, -2:-1]) / 2**0.5
        relation = (relation + frame[:, -1:]) / 2**0.5
    record_ids = uniform(b, p).argsort(1)
    addresses = directions(b, p)
    # Sampling ordered pairs without replacement makes the new page uniform
    # over *all* P-1 possibilities, including pages bound to other aliases.
    initial = uniform(b, p).argsort(1)[:, :a].clone()
    old = initial[:, 0]
    new = (old + 1 + randint(p - 1, b)) % p
    targets = 1
    # Primary pairs probe the intersection of unaffected aliases. The
    # preservation stress queries every alias, including the control subject.
    exhaustive = condition == "unrelated_bindings"
    probes = torch.arange(1 if exhaustive else 2, a).expand(b, -1)
    target_ids = torch.full((b, 1), a if chain else 0)
    old_target, new_target = old[:, None], new[:, None]
    objects = addresses
    if chain:
        # Any alias can be predicted at the first hop. No gold key is supplied.
        aliases = F.normalize(entity[:, :a] + relation[:, :a], dim=-1)
        objects = torch.cat((addresses, aliases), 1)

    if global_rule:
        # Each entity has two shuffled pages (locator_j + rule_i)/sqrt(2).
        # A single common shift changes the rule while preserving all locators.
        n = max(8, a)
        if p < 2 * n:
            raise ValueError("Global rule needs two pages per dependent entity")
        rule_frame = _basis(b, d, rng)
        locators = rule_frame[:, :n]
        rules = rule_frame[:, n:n + 2]
        pages = uniform(b, p).argsort(1)[:, :2 * n].reshape(b, 2, n)
        addresses[rows[:, None, None], pages] = (
            locators[:, None] + rules[:, :, None]
        ) / 2**0.5
        objects = torch.cat((addresses, rules), 1)
        targets = n
        old_target, new_target = pages.unbind(1)
        if condition == "global_rule_incompatible_perm":
            # The same two pages must swap in opposite directions. Both
            # probes have positive rule alignment but start on opposite pages.
            targets = 2
            old_target = pages[:, :, 0]
            new_target = old_target.flip(1)
            locators = torch.stack((locators[:, 0], locators[:, 0] + rules[:, 1] - rules[:, 0]), 1)
        target_ids = torch.full((b, targets), a)

    probe_id = torch.cat((target_ids, probes), 1)
    probe_mix = torch.zeros(b, probe_id.size(1), a + 1)
    raw_q = 0.08 * directions(b, probe_id.size(1))
    if global_rule:
        raw_q[:, :targets] = ROUTE_SCALE * locators
        # Vary local identity AND weight. For unit keys, rule alignment is
        # at least sqrt(1 - 0.2**2), even with a nonorthogonal learned frame.
        j = torch.arange(targets)
        probe_mix[:, j, j % a] = torch.linspace(0.07, 0.20, targets)
    raw_q *= d**0.5
    two_hop = torch.zeros_like(probe_id, dtype=torch.bool)
    two_hop[:, 0] = chain
    n_init = a + int(global_rule or chain)
    init, fork, query = _timing(config, condition, b, n_init, offset, lag, rng)
    key = randint(a, b, length)
    value = randint(p, b, length)
    template = randint(4, b, length) + 4 * int(ood)
    context = torch.full_like(key, Context.BACKGROUND)
    key[rows[:, None], init] = torch.arange(n_init)
    value[rows[:, None], init[:, :a]] = initial
    if global_rule or chain:
        value[rows, init[:, -1]] = p
    context[rows[:, None], init] = Context.ASSERTION

    double = condition == "intra_chunk_double_flip"
    if condition == "no_revision":
        new_target = old_target
    else:
        value[rows, fork] = p + 1 if global_rule else new
        context[rows, fork] = Context.ASSERTION
        if condition == "quoted_hypothetical_rejected":
            context[rows, fork] = int(Context.QUOTED) + randint(3, b)
            new_target = old_target
        if condition == "lexical_distractor":
            key[rows, fork + 1] = 0
            value[rows, fork + 1] = new
            context[rows, fork + 1] = Context.MENTION
        if double:
            restore = (randint(2, b).bool() if double_flip is None
                       else torch.full((b,), double_flip == "ABA"))
            # Draw C uniformly excluding both A and B.
            third = randint(p - 2, b)
            third += (third >= torch.minimum(old, new)).long()
            third += (third >= torch.maximum(old, new)).long()
            final = torch.where(restore, old, third)
            value[rows, fork + 1] = final
            context[rows, fork + 1] = Context.ASSERTION
            new_target = final[:, None]

    unrelated = initial[:, 2:].clone()
    if condition == "global_rule_plus_local_churn":
        times = fork[:, None] + 1 + torch.arange(CHURN)
        local_keys = randint(a, b, CHURN)
        local_values = randint(p, b, CHURN)
        key[rows[:, None], times] = local_keys
        value[rows[:, None], times] = local_values
        context[rows[:, None], times] = Context.ASSERTION
        last = torch.where(local_keys[:, :, None] == probes[:, None],
                           torch.arange(CHURN)[:, None], -1).amax(1)
        unrelated = torch.where(last < 0, unrelated, local_values.gather(1, last.clamp_min(0)))

    key_id = key.repeat(2, 1, 1)
    if condition != "no_revision":
        for pos in ([fork, fork + 1] if double else [fork]):
            key_id[0, rows, pos] = 1
            key_id[1, rows, pos] = a if global_rule else 0
    # More variation in the nuisance subspace keeps individual observed
    # coordinates noisy without moving examples across the latent quadrants.
    noise = torch.randn(b, length, D_CTX, generator=rng)
    noise[..., :2] *= 0.12
    noise[..., 2:] *= 0.65
    surface = (_SURFACES[context, template] + noise) @ _Q_CTX.T
    context = context.expand(2, -1, -1)
    U_ent, U_rel, U_obj = mixing_matrices(d)
    inputs = AddressInputs(
        entity @ U_ent.T, relation @ U_rel.T, objects @ U_obj.T, key_id, value.expand_as(context),
        template.expand_as(context), context, surface.expand(2, -1, -1, -1),
        query, probe_id, probe_mix, raw_q, two_hop,
    )
    if exhaustive:
        gold = initial.repeat(2, 1, 1)
        gold[0, :, 1] = gold[1, :, 0] = new
    else:
        gold = torch.stack([torch.cat((dest, unrelated), 1) for dest in (old_target, new_target)])
    payloads = randint(2**32, b, p).to(torch.uint32)
    archive = Archive(record_ids.to(device), addresses.to(device), payloads.to(device))
    return PairBatch(
        archive, inputs.to(device), gold.to(device), initial.to(device),
        (context == Context.ASSERTION).to(device), fork.to(device), targets, condition,
    )
