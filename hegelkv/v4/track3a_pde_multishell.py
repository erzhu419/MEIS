"""Track 3A radial delta memory and the raw-token R2_Gate3_Stress benchmark."""

from __future__ import annotations

import math
from dataclasses import dataclass
from random import Random
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from remapkv.core import diagonal_support, frobenius_project, guarded_directional_innovation


class _Arm(NamedTuple):
    shells: int
    use_aufhebung: bool = False
    no_salience: bool = False
    periodic: bool = False


_MODELS = {
    "a4_single_shell": _Arm(1),
    "cms_periodic_clock": _Arm(4, periodic=True),
    "pde_4shell_no_aufhebung": _Arm(4),
    "pde_4shell_aufhebung": _Arm(4, use_aufhebung=True),
    "pde_8shell_aufhebung": _Arm(8, use_aufhebung=True),
    "pde_4shell_nosalience": _Arm(4, use_aufhebung=True, no_salience=True),
}
ARMS = tuple(_MODELS)
SLICES = (
    "global_plus_churn",
    "local_churn",
    "regime_return_aufhebung",
    "stay_in_b",
    "no_salience_conflict",
    "collateral_unrelated",
)
# Public grammar: [RULE|SET, key, value], [SCOPE, cue], [ASK, key].
RULE, SET, SCOPE, ASK = range(1, 5)
FILL, KEY, VALUE, CUE, VOCAB_SIZE = 8, 24, 216, 232, 248
N_CLASSES = 16


class Gate3Batch(NamedTuple):
    tokens: Tensor
    targets: Tensor
    slice_ids: Tensor


def _episode(tokens: Tensor, rng: Random, name: str) -> list[int]:
    """Write a scene into boilerplate. Paired controls share all random draws."""
    length = len(tokens)
    ids = rng.sample(range(KEY, VALUE), VALUE - KEY)
    rules, unrelated = ids[:4], ids[4:8]
    count = max(4, round(length * 50 / 4096))
    pool_size = max(64 if length >= 4096 else 16, min(96, count))
    entities = ids[8:8 + pool_size]
    # Cover more than d_state=32 keys even at 4K, while reserving revisits.
    distinct = min(len(entities), 3 * count // 4)
    cue_a, cue_b = rng.sample(range(CUE, VOCAB_SIZE), 2)
    a = {k: rng.randrange(N_CLASSES) for k in rules + unrelated}
    b = {k: (a[k] + rng.randrange(1, N_CLASSES)) % N_CLASSES for k in rules}
    order = rng.sample(range(4), 4)
    probes, answers, final_cue = rules, a, cue_a
    collateral = name in ("collateral_unrelated", "collateral_control")
    switch = collateral or name in ("regime_return_aufhebung", "stay_in_b")
    end = length - 10
    repeats = 2 if length < 160 else 3
    positions: list[int] = []
    payload: list[int] = []

    def emit(t: int, *words: int) -> None:
        positions.extend(range(t, t + len(words)))
        payload.extend(words)

    def spread(lo: int, hi: int, events: list[tuple[int, int, int]]) -> None:
        # Sample non-overlapping triples with jitter in raw token time.
        times = sorted(rng.sample(range(lo, hi - 2 * len(events)), len(events)))
        for i, (t, event) in enumerate(zip(times, events)):
            emit(t + 2 * i, *event)

    def establish(t: int, keys: list[int], values: dict[int, int]) -> int:
        for _ in range(repeats):
            for k in rng.sample(keys, len(keys)):
                emit(t, RULE, k, VALUE + values[k])
                t += 3
        return t

    emit(0, SCOPE, cue_a)
    if name == "no_salience_conflict":
        # Concentrate revisits on decoys with rule-like frequencies. Some
        # have two consecutive confirmations, but no three-vote consensus.
        extra = count - distinct
        hot = min(distinct, max(1, round(extra / 3.5)))
        repeats_per_key, remainder = divmod(extra, hot)
        observations = {}
        for i, k in enumerate(entities[:distinct]):
            size = 1 + (i < hot) * repeats_per_key + (i < remainder)
            values = rng.sample(range(VALUE, CUE), min(size, N_CLASSES))
            if size > N_CLASSES:
                values = (values * math.ceil(size / N_CLASSES))[:size]
            if size > 1 and (i == 0 or rng.random() < 0.5):
                j = rng.randrange(1, size)
                values[j] = values[j - 1]
            observations[k] = values
        for k in rules:
            values = [VALUE + a[k]] * rng.randint(3, 4) + [VALUE + b[k]]
            rng.shuffle(values)
            observations[k] = values
        keys = [k for k, values in observations.items() for _ in values]
        rng.shuffle(keys)
        spread(2, end, [(SET, k, observations[k].pop()) for k in keys])
    else:
        local: dict[int, int] = {}
        noise = []
        distinct = max(4, distinct)  # Four different local probes even at length 128.
        keys = entities[:distinct] + rng.choices(entities, k=count - distinct)
        rng.shuffle(keys)
        for k in keys:
            if k not in local:
                v = rng.randrange(N_CLASSES)
            elif rng.random() < 0.25:
                v = local[k]
            else:
                v = (local[k] + rng.randrange(1, N_CLASSES)) % N_CLASSES
            local[k] = v
            noise.append((SET, k, VALUE + v))
        t = establish(2, rules + unrelated if collateral else rules, a)
        if switch:
            mid = (t + end - 3 * 4 * repeats - 2) // 2
            spread(t, mid, noise[:count // 2])
            emit(mid, SCOPE, cue_b)
            replacements = a if name == "collateral_control" else b
            t = establish(mid + 2, rules, replacements)
            spread(t, end, noise[count // 2:])
            if name != "regime_return_aufhebung":
                final_cue = cue_b
                probes, answers = (unrelated, a) if collateral else (rules, b)
        else:
            spread(t, end, noise)
            if name == "local_churn":
                probes, answers = list(dict.fromkeys(k for _, k, _ in reversed(noise)))[:4], local

    emit(end, SCOPE, final_cue)
    for i, j in enumerate(order):
        emit(end + 2 + 2 * i, ASK, probes[j])
    tokens[positions] = torch.tensor(payload)
    return [answers[probes[j]] for j in order]


def sample_gate3_batch(
    split: str, seq_len: int, batch_size: int, seed: int, slice_name: str = "mixed",
) -> Gate3Batch:
    """Generate R2_Gate3_Stress. Only tokens are public, chance is 1/16."""
    if split not in ("train", "dev", "test") or seq_len < 128 or batch_size < 1:
        raise ValueError("expected train/dev/test, seq_len >= 128 and positive batch_size")
    if slice_name not in (*SLICES, "mixed", "collateral_control"):
        raise ValueError(f"unknown slice {slice_name!r}")
    rng = Random(f"gate3/{split}/{seed}")
    generator = torch.Generator().manual_seed(rng.getrandbits(63))
    tokens = torch.randint(FILL, KEY, (batch_size, seq_len), generator=generator)
    names = [slice_name] * batch_size
    if slice_name == "mixed":
        offset = rng.randrange(len(SLICES))
        names = [SLICES[(i + offset) % len(SLICES)] for i in range(batch_size)]
        rng.shuffle(names)
    labels = [_episode(row, Random(rng.getrandbits(64)), name) for row, name in zip(tokens, names)]
    indices = [SLICES.index(name) if name in SLICES else -1 for name in names]
    return Gate3Batch(tokens, torch.tensor(labels), torch.tensor(indices))


def chunk_wy_multishell_scan(
    M_prev: Tensor, K: Tensor, V: Tensor, alpha: Tensor,
    lambda_s: Tensor | float = 0.0, b_max: float | None = None,
) -> Tensor:
    """One exact fixed-gate chunk. K,V are chronological [N,S,d,C] or shared [N,d,C]."""
    return _wy_chunk(M_prev, K, V, alpha, lambda_s, b_max)[0]


def _wy_chunk(
    M_prev: Tensor, K: Tensor, V: Tensor, alpha: Tensor,
    lambda_s: Tensor | float, b_max: float | None,
) -> tuple[Tensor, Tensor]:
    """Return the committed state and the chronological error columns for prefix snapshots."""
    dtype = torch.float64 if M_prev.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=M_prev.device.type, enabled=False):
        m, k, v, a = (x.to(dtype) for x in (M_prev, K, V, alpha))
        if k.ndim == 3:
            k = k[:, None]
        if v.ndim == 3:
            v = v[:, None]
        decay = lambda_s.to(m) if isinstance(lambda_s, Tensor) else lambda_s
        base = m * (1 - decay * a.mean(-1))[..., None, None]
        upper = (k.mT @ k).triu(1) * a.unsqueeze(-2)
        rhs = (v - base @ k) * a.unsqueeze(-2)
        # E (I + U A) = rhs. The implicit unit diagonal avoids an identity allocation.
        error = torch.linalg.solve_triangular(
            upper.flatten(0, 1), rhs.flatten(0, 1), upper=True, left=False, unitriangular=True,
        ).view_as(rhs)
        updated = base + error @ k.mT
        if b_max is not None:
            updated = frobenius_project(updated, b_max)
        active_mask = a.sum(-1) > 0
        state = torch.where(active_mask[..., None, None], updated.to(M_prev.dtype), M_prev)
        return state, error


def bounded_top_down(q_hat: Tensor, projected: Tensor, gamma: Tensor | float) -> tuple[Tensor, Tensor]:
    """Normalize the conditioned query with a normalization Jacobian bound of four."""
    z = q_hat + gamma * projected.tanh()
    denominator = z.norm(dim=-1, keepdim=True).clamp_min(0.25)
    return z / denominator, denominator


class Bindings(NamedTuple):
    time: Tensor
    verb: Tensor
    key: Tensor
    value: Tensor
    scope: Tensor


def _binding_kernel(key_kernel: Tensor, prior_v: Tensor, v: Tensor) -> Tensor:
    """Favor agreeing values while allowing a well-supported key to change direction."""
    agreement = (prior_v.mT @ v).relu().pow(4)
    return key_kernel * (0.2 + 0.8 * agreement)


def _pack_writes(tokens: Tensor, chunk_size: int) -> Bindings:
    """Compact binding triples, retaining commit times and starting a chunk at each cue."""
    prefix = tokens[:, :-10]
    writes = (prefix == RULE) | (prefix == SET)
    pos = torch.arange(prefix.size(1), device=tokens.device)
    marker = torch.where(prefix == SCOPE, pos, 0).cummax(1).values
    rank = writes.cumsum(1)
    offset = (rank - rank.gather(1, marker) - 1) % chunk_size
    chunk = (writes & (offset == 0)).cumsum(1) - 1
    # Index zero absorbs non-writes. Valid triples always follow a scope marker.
    index = torch.where(writes, chunk * chunk_size + offset + 1, 0)
    packed = tokens.new_zeros(tokens.size(0), int(index.max()) + 1)
    packed.scatter_(1, index, pos.expand_as(prefix))
    t = packed[:, 1:]
    return Bindings(
        torch.where(t > 0, t + 3, 0), prefix.gather(1, t), prefix.gather(1, t + 1),
        prefix.gather(1, t + 2), prefix.gather(1, marker.gather(1, t) + 1),
    )


class AufhebungRing(NamedTuple):
    """Functional per-episode archive. The active matrix stays outside the ring."""

    M_arch: Tensor
    k_scope: Tensor
    valid: Tensor
    count: Tensor

    @classmethod
    def empty(cls, core: Tensor, capacity: int = 4) -> AufhebungRing:
        n, d, _ = core.shape
        return cls(
            core.new_zeros(n, capacity, d, d), core.new_zeros(n, capacity, d),
            core.new_zeros(n, capacity, dtype=torch.bool), core.new_zeros(n, dtype=torch.long),
        )

    def archive(self, core: Tensor, scope: Tensor, flip: Tensor) -> AufhebungRing:
        """Save only departing rows. Refresh an existing guard on a new conflict."""
        slots = torch.arange(self.valid.size(1), device=core.device)
        match = self.valid & (self.k_scope == scope[:, None]).all(-1)
        free = (~self.valid).long().argmax(1)
        slot = torch.where(self.valid.all(1), self.count % len(slots), free)
        slot = torch.where(match.any(1), match.long().argmax(1), slot)
        write = (slots == slot[:, None]) & flip[:, None]
        return AufhebungRing(
            torch.where(write[..., None, None], core[:, None], self.M_arch),
            torch.where(write[..., None], scope[:, None], self.k_scope),
            self.valid | write, self.count + flip.long(),
        )

    def recall(
        self, core: Tensor, active: Tensor, query: Tensor, training: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Select a single scoped state, using a soft surrogate for the switch gradient."""
        guards = torch.cat((active[:, None], self.k_scope), 1)
        scores = F.cosine_similarity(guards, query[:, None], dim=-1)
        scores = scores.masked_fill(~F.pad(self.valid, (1, 0), value=True), -torch.inf)
        index = scores.argmax(1)
        slots = torch.arange(scores.size(1), device=core.device)
        weights = (index[:, None] == slots).to(core.dtype)
        if training:
            soft = (scores * 8).softmax(1)
            weights = weights + (soft - soft.detach())
        bank = torch.cat((core[:, None], self.M_arch), 1)
        return (weights[..., None, None] * bank).sum(1), index != 0


@dataclass(frozen=True)
class Track3AConfig:
    d_model: int = 64
    d_state: int = 32
    chunk_size: int = 32
    consolidate_min: int = 2
    b_max: float | None = 16.0
    theta_0: float = 0.15
    c_pen: float = 0.12
    eta_0: float = 0.95
    gamma_damp: float = 0.1
    tau_fam: float = 0.03
    tau_flip: float = 0.25


class ContinuousRadialPDEMemory(nn.Module):
    """Log-spaced shells with chunk-start epistemic signals and causal confirmations."""

    K_lim = 4

    def __init__(
        self, cfg: Track3AConfig, shells: int = 4, *, use_aufhebung: bool = True,
        no_salience: bool = False, periodic: bool = False,
    ) -> None:
        super().__init__()
        if shells not in (1, 2, 4, 8) or cfg.chunk_size < 1 or cfg.consolidate_min < 2:
            raise ValueError("expected 1/2/4/8 shells, positive chunks and at least two confirmations")
        if cfg.c_pen < 0 or cfg.gamma_damp < 0:
            raise ValueError("penetration and damping slopes must be nonnegative")
        self.cfg = cfg
        self.shells = shells
        self.use_aufhebung = use_aufhebung
        self.no_salience = no_salience
        self.periodic = periodic
        d = cfg.d_state
        # Tied value classifier and key/query projections are identical in every arm.
        self.embedding = nn.Embedding(VOCAB_SIZE, cfg.d_model)
        self.project = nn.Linear(cfg.d_model, d, bias=False)
        self.scope_query = nn.Linear(d, d, bias=False)
        self.log_scale = nn.Parameter(torch.tensor(math.log(12.0)))
        self.register_buffer("classes", torch.arange(VALUE, CUE))
        self.mix = nn.Linear(d, shells)
        nn.init.zeros_(self.mix.bias)
        self.spokes = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(shells - 1))
        if shells > 1:
            self.gain = nn.Parameter(torch.full((shells - 1,), -2.0))

        if periodic:
            self.register_buffer("periods", 2 ** torch.arange(shells))
            self.magnitude = nn.Parameter(torch.ones(shells))
        else:
            self.log_tau_min = nn.Parameter(torch.tensor(0.0))
            self.log_tau_max = nn.Parameter(torch.tensor(math.log(16.0)))
            self.register_buffer("radius", torch.linspace(0, 1, shells))
            self.signal_weight = nn.Parameter(torch.tensor([0.3, -0.3, 1.0, 0.9]).repeat(shells, 1))
            self.gate_bias = nn.Parameter(torch.full((shells,), 1.5))
            if shells > 1:
                # The first observation has zero prior mass. A typical open
                # outer gate contributes about 0.75 per supporting write.
                threshold = 0.75 * (cfg.consolidate_min - 1.5)
                self.log_support_threshold = nn.Parameter(torch.full((shells - 1,), math.log(threshold)))
            self.salience = None if no_salience else nn.Linear(cfg.d_model, shells, bias=False)
            if self.salience is not None:
                nn.init.normal_(self.salience.weight, std=0.01)

    def spectrum(self) -> tuple[Tensor, Tensor, Tensor]:
        """Return timescales, penetration thresholds and independent step sizes."""
        cfg = self.cfg
        span = (self.log_tau_max - self.log_tau_min).clamp_min(1e-4)
        log_ratio = span * self.radius
        tau = (self.log_tau_min + log_ratio).exp()
        theta = (cfg.theta_0 + cfg.c_pen * log_ratio).clamp(0, 0.95)
        eta = (cfg.eta_0 * (-cfg.gamma_damp * log_ratio).exp()).clamp(0.05, 1)
        return tau, theta, eta

    def event_gates(
        self, memory: Tensor, gram_diag: Tensor, k: Tensor, v: Tensor,
        valid: Tensor, surface: Tensor | None, theta: Tensor, eta: Tensor,
        prior_support: Tensor | None = None,
    ) -> Tensor:
        """Score continuous predictions, then route supported outer writes inward."""
        keys = k[:, None]
        familiarity = diagonal_support(gram_diag, keys)
        prediction = (memory @ keys).mT
        strength = prediction.norm(dim=-1)
        align = (prediction * v.mT[:, None]).sum(-1)
        delta = guarded_directional_innovation(prediction, v.mT[:, None])
        signals = torch.stack((familiarity, strength, delta, align), -1)
        logits = (signals * self.signal_weight[None, :, None]).sum(-1) + self.gate_bias[:, None]
        if self.salience is not None and surface is not None:
            # Bound template influence so it cannot drown out repeated evidence.
            logits = logits + self.salience(surface).mT.tanh()
        gate = F.relu((logits.sigmoid() - theta[:, None]) / (1 - theta[:, None]))
        gate = gate.masked_fill(~valid[:, None], 0)
        if self.shells == 1:
            return gate

        # Strictly earlier columns only, weighted by actual outer writes. An
        # invalid or closed gate supplies no evidence, even within a chunk.
        kernel = (k.mT @ k).triu(1).relu().pow(8)
        support = (eta[0] * gate[:, :1]) @ _binding_kernel(kernel, v, v)
        if prior_support is not None:
            support = support + prior_support
        margin = F.relu(support - self.log_support_threshold.exp()[:, None])
        # Continuous above the learned deadzone, exactly zero below it.
        penetration = -torch.expm1(-4 * margin)
        routed = torch.cat((gate[:, :1], gate[:, 1:] * penetration), 1)
        return routed.masked_fill(~(routed > 0).cumprod(1).bool(), 0)

    def _core_conflicts(
        self, core: Tensor, gram: Tensor, keys: Tensor, values: Tensor, alpha: Tensor, error: Tensor,
        prior_support: Tensor,
    ) -> Tensor:
        """Reconstruct each pre-write prediction and Gram diagonal from the WY prefix."""
        similarity = (keys.mT @ keys).triu(1)
        prediction = (core @ keys + error @ similarity).mT
        increments = keys.square() * alpha[:, None]
        prior = gram[:, :, None] + F.pad(increments.cumsum(-1)[..., :-1], (1, 0))
        # A dense diagonal alone can mark unrelated churn keys as familiar.
        # Weight it by the prior core mass in this particular key direction.
        mass = prior_support + alpha[:, None] @ similarity.relu().pow(8)
        support = diagonal_support(prior.mT, keys.mT.unsqueeze(-1)).squeeze(-1)
        f_sup_core = support * mass[:, 0].clamp_max(1)
        delta_core = guarded_directional_innovation(prediction, values.mT)
        return (alpha > 0) & (f_sup_core > self.cfg.tau_fam) & (delta_core > self.cfg.tau_flip)

    def _periodic_scan(self, times: Tensor, k: Tensor, v: Tensor, horizon: int) -> tuple[Tensor, Tensor]:
        """Apply scheduled writes and exp(-1/4096) decay at every tick, including filler."""
        n, d, _ = k.shape
        state = k.new_zeros(n, self.shells, d, d)
        previous = times.new_zeros(n, self.shells)
        step = self.cfg.chunk_size
        for start in range(0, times.size(1), step):
            part = slice(start, start + step)
            t = times[:, None, part]
            ticks = t // self.periods[:, None]
            end = torch.maximum(previous, ticks.amax(-1))
            scheduled = (t > 0) & (t % self.periods[:, None] == 0)
            alpha = scheduled * self.magnitude.sigmoid()[:, None]
            # Scalar decay commutes with each linear delta transition. Carry
            # the injected values through just the ticks that follow them.
            base = state * ((previous - end) / 4096).exp()[..., None, None]
            values = v[:, None, :, part] * ((ticks - end[..., None]) / 4096).exp().unsqueeze(-2)
            state = chunk_wy_multishell_scan(base, k[..., part], values, alpha, b_max=self.cfg.b_max)
            previous = end
        clock = (horizon // self.periods).expand_as(previous)
        state = state * ((previous - clock) / 4096).exp()[..., None, None]
        return state, clock.float()

    def _event_scan(
        self, events: Bindings, k: Tensor, v: Tensor, codes: Tensor, query_scope: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        n, d, _ = k.shape
        state = k.new_zeros(n, self.shells, d, d)
        gram = k.new_zeros(n, self.shells, d)
        clock = k.new_zeros(n, self.shells)
        active = torch.zeros_like(clock)
        scope = k.new_zeros(n, d)
        archive_count = events.time.new_zeros(n)
        recalled = archive_count.bool()
        ring = AufhebungRing.empty(state[:, -1], self.K_lim) if self.use_aufhebung else None
        outer_alpha = core_alpha = k.new_zeros(n, 1, 0)
        surface = None
        if self.salience is not None:
            surface = self.embedding(events.verb) + self.embedding(events.scope)
        _, theta, eta = self.spectrum()
        step = self.cfg.chunk_size
        for start in range(0, k.size(-1), step):
            part = slice(start, start + step)
            keys, values = k[..., part], v[..., part]
            prior_support = None
            core_support = k.new_zeros(n, 1, keys.size(-1))
            if start and (self.shells > 1 or ring is not None):
                kernel = (k[..., :start].mT @ keys).relu().pow(8)
                if self.shells > 1:
                    prior_support = outer_alpha @ _binding_kernel(kernel, v[..., :start], values)
                if ring is not None:
                    core_support = core_alpha @ kernel
            gate = self.event_gates(
                state, gram, keys, values, events.time[:, part] > 0,
                None if surface is None else surface[:, part], theta, eta, prior_support,
            )
            alpha = eta[:, None] * gate
            if self.shells > 1:
                outer_alpha = torch.cat((outer_alpha, alpha[:, :1]), -1)
            updated, error = _wy_chunk(state, keys, values, alpha, 0.0, self.cfg.b_max)
            if ring is not None:
                incoming = codes[events.scope[:, start]]
                core_write = alpha[:, -1] > 0
                overwrite = self._core_conflicts(
                    state[:, -1], gram[:, -1], keys, values, alpha[:, -1], error[:, -1], core_support,
                )
                core_alpha = torch.cat((core_alpha, alpha[:, -1:]), -1)
                initialized = scope.norm(dim=-1) > 0
                changed = F.cosine_similarity(scope, incoming) < 0.99
                flip = initialized & changed & overwrite.any(1)
                # Prefix columns of E already contain the exact chronological residuals.
                before = (overwrite.cumsum(1) == 0)[:, None]
                departing = state[:, -1] + (error[:, -1] * before) @ keys.mT
                if self.cfg.b_max is not None:
                    departing = frobenius_project(departing, self.cfg.b_max)
                ring = ring.archive(departing, scope, flip)
                adopt = flip | (~initialized & core_write.any(1))
                scope = torch.where(adopt[:, None], incoming, scope)
            state = updated
            written = (alpha > 0).any(-1)
            gram = torch.where(written[..., None], gram + alpha @ keys.mT.square(), gram)
            clock = torch.where(written, clock + gate.detach().sum(-1), clock)
            active = active + (gate > 0).sum(-1)

        if ring is not None:
            core, recalled = ring.recall(state[:, -1], scope, query_scope, self.training)
            state = torch.cat((state[:, :-1], core[:, None]), 1)
            archive_count = ring.count
        return state, clock, active, archive_count, recalled

    def read(self, state: Tensor, q_hat: Tensor) -> Tensor:
        """Condition from core to surface, then mix the reads for each probe."""
        weights = self.mix(q_hat).softmax(-1)
        z = q_hat
        result = torch.zeros_like(z)
        for s in reversed(range(self.shells)):
            read = z @ state[:, s].mT
            result = result + weights[..., s:s + 1] * read
            if s:
                z, _ = bounded_top_down(q_hat, self.spokes[s - 1](read), self.gain[s - 1].sigmoid())
        return result

    def forward(self, tokens: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """Read four held-out probes from a common prefix. No targets enter the encoder."""
        events = _pack_writes(tokens, self.cfg.chunk_size)
        # Encode each symbol once. Keep state, support and solves in full precision.
        projected = self.project(self.embedding.weight)
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            codes = F.normalize(projected.to(self.embedding.weight.dtype), dim=-1)
            k, v = codes[events.key].mT, codes[events.value].mT
            horizon = tokens.size(1) - 8
            query_scope = codes[tokens[:, -9]]
            q_hat = F.normalize(codes[tokens[:, -7::2]] + self.scope_query(query_scope)[:, None], dim=-1)
            if self.periodic:
                state, clock = self._periodic_scan(events.time, k, v, horizon)
                active = clock
                archived = tokens.new_zeros(tokens.size(0))
                recalled = archived.bool()
            else:
                state, clock, active, archived, recalled = self._event_scan(
                    events, k, v, codes, query_scope,
                )
            output = self.read(state, q_hat)
            logits = self.log_scale.exp().clamp_max(100) * (output @ codes[self.classes].mT)
        return logits, {
            "event_clock": clock,
            "gate_active_rate": active / horizon,
            "aufhebung_archive_count": archived,
            "aufhebung_recall": recalled,
        }


def build_track3a_model(arm: str, cfg: Track3AConfig) -> ContinuousRadialPDEMemory:
    """Construct a matched model with the requested clock, shell count and ablations."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    spec = _MODELS[arm]
    return ContinuousRadialPDEMemory(
        cfg, spec.shells, use_aufhebung=spec.use_aufhebung,
        no_salience=spec.no_salience, periodic=spec.periodic,
    )
