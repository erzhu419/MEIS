"""MEIS v3 frozen V3_ABI plugin contract and tensor interfaces.

Adapted from the Wave-0 co-design contract (hegelkv_contract.py) with explicit
init_state, event tuple (event_k, event_v, event_ctx), auxiliary loss returns,
and ablation kwargs forwarding so all 10 module plugins and 3 core modules can
be built in parallel isolated git worktrees with zero ABI drift.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from importlib import import_module
from typing import TYPE_CHECKING, Any, Literal, Mapping, Protocol

if TYPE_CHECKING:
    import torch
    from torch import Tensor
    from torch.nn import Module

SLUGS: tuple[str, ...] = tuple(f"m{k}_{s}" for k in range(1, 6) for s in ("vanilla", "hegel"))
ROLES: tuple[str, ...] = ("memory", "topology", "trigger", "geometry", "views")
ROLE_REQUIRED_METHODS: dict[str, tuple[str, ...]] = {
    "memory": ("init_state", "update", "remap"),
    "topology": ("index", "propose", "revise"),
    "trigger": ("init_state", "trigger"),
    "geometry": ("score",),
    "views": ("condition", "allocate", "adapt"),
}
Swap = Literal["state", "edge", "kv", "state+kv", "identity", "zero", "sham"]

REQUIRED_TOTAL_KEYS: frozenset[str] = frozenset((
    "queries", "token_reads", "node_scores", "edge_scores", "stops", "hops",
    "truncations", "writes", "eligible", "inspected", "verified", "edited",
    "revision_population", "read_bytes", "build_bytes", "edit_bytes",
    "padded_scores", "terminal_count", "terminal_depth_sum", "terminal_depth_sq_sum",
))
REQUIRED_PEAK_KEYS: frozenset[str] = frozenset((
    "joint_route", "joint_remote", "joint_local", "executed_tile",
    "persistent_bytes", "scratch_bytes", "steps",
))


@dataclass(frozen=True)
class Config:
    width: int = 128
    state_dim: int = 64
    roles: int = 4
    fanout: int = 4
    beam: int = 4
    degree: int = 2
    edge_proposals: int = 8
    max_hops: int = 3
    page: int = 16              # physical micro-page; 64 on unmodified production KVBind
    top_pages: int = 1          # terminal payload reads, distinct from beam
    max_deps: int = 16
    n_slots: int = 4            # answer slots (e.g. 4 independent byte logits; 1 for scalar tasks)
    n_classes: int = 256        # answer vocab classes (61 public R3, 64 public R1/R4, 256 bytes)
    local_window: int = 128     # hot local attention window
    shells: int = 2             # fast + slow memory shells
    n_goals: int = 3            # R5 multi-view goals (G0, G1, G2)
    vocab_size: int = 512       # raw input token vocabulary

    def __post_init__(self) -> None:
        if (
            min(
                self.width, self.state_dim, self.roles, self.beam, self.page,
                self.top_pages, self.max_deps, self.n_slots, self.n_classes,
                self.local_window, self.shells, self.n_goals, self.vocab_size,
            ) < 1
            or self.fanout < 2
        ):
            raise ValueError("invalid tensor dimensions in Config")
        if not 0 <= self.degree <= self.edge_proposals or self.max_hops < 0:
            raise ValueError("invalid edge caps in Config")


class Kind(IntEnum):
    PAD = 0
    CHILD = 1
    EDGE = 2
    STOP = 3
    LEAF = 4
    FALLBACK = 5


@dataclass(frozen=True)
class FrozenStreams:
    writer: Tensor            # [N, T, 2H] redacted, h12 || h0
    neutral_address: Tensor   # [N, A, 2H] directive-neutral host
    questions: Tensor         # [N, Q, J, 2H] independently encoded
    question_valid: Tensor    # [N, Q, J] bool
    excluded: Tensor          # [N, P] bool (includes sink for remote selection)


@dataclass(frozen=True)
class PublicBatch:
    tokens: Tensor | None     # [N, T] public sequence; executor redacts before features
    cut: Tensor               # [N, Q] exclusive absolute cutoff (int64)
    valid: Tensor             # [N, Q] bool
    goal_id: Tensor           # [N, Q] int64, public task ID, never a route label
    preference: Tensor        # [N, Q, 3] float, identical across rows in the same R5 group
    group_id: Tensor          # [N, Q] int64 local budget group ID
    budget: Tensor            # [N, G, J] float resource ceilings per group
    archive_end: Tensor       # [N] int64 exclusive archive end
    frozen: FrozenStreams | None = None

    def check_shapes(self) -> None:
        n, q = self.cut.shape
        if (self.tokens is None) == (self.frozen is None):
            raise ValueError("choose exactly one frontend (tokens or frozen)")
        if any(tuple(x.shape) != (n, q) for x in (self.valid, self.goal_id, self.group_id)):
            raise ValueError("query shape mismatch in PublicBatch")
        if tuple(self.preference.shape) != (n, q, 3) or tuple(self.archive_end.shape) != (n,):
            raise ValueError("preference or archive_end shape mismatch")
        if len(self.budget.shape) != 3 or self.budget.shape[0] != n:
            raise ValueError("budget shape mismatch")
        if self.tokens is not None and (len(self.tokens.shape) != 2 or self.tokens.shape[0] != n):
            raise ValueError("tokens shape mismatch")
        if self.frozen is not None:
            f = self.frozen
            if (
                f.writer.shape[0] != n
                or f.neutral_address.shape[0] != n
                or tuple(f.questions.shape[:2]) != (n, q)
                or f.excluded.shape[0] != n
                or tuple(f.question_valid.shape) != tuple(f.questions.shape[:-1])
                or len({f.writer.shape[-1], f.neutral_address.shape[-1], f.questions.shape[-1]}) != 1
            ):
                raise ValueError("frozen stream shape mismatch")


@dataclass(frozen=True)
class NodeBank:
    ids: Tensor               # [N, U] int64 stable span/level IDs
    span: Tensor              # [N, U, 2] int64 [start, end)
    children: Tensor          # [N, U, F] int64 local indices, -1 for absent
    key: Tensor               # [N, U, d] redacted node key summary
    summary: Tensor           # [N, U, d] public facts summary
    roles: Tensor             # [N, U, R, h] equivariant role slot representation
    radius: Tensor            # [N, U, 2] key and summary radii


@dataclass(frozen=True)
class EdgeBank:
    endpoints: Tensor         # [N, U, D, 2] int64 stable (donor, recipient) node indices
    live: Tensor              # [N, U, D] bool
    version: Tensor           # [N, U, D] int64
    params: Mapping[str, Tensor]  # bounded tensors [N, U, D, ...], no dense U x U


@dataclass(frozen=True)
class DependencyStamp:
    ids: Tensor               # [..., H] int64 namespaced premise/bucket/epoch IDs
    versions: Tensor          # [..., H] int64 monotonic version
    valid: Tensor             # [..., H] bool
    overflow: Tensor          # [...] bool


@dataclass(frozen=True)
class Snapshot:
    layout: str               # versioned schema/geometry/alignment signature
    cut: Tensor               # [N, Q] or per-state row cut
    stable_ids: Tensor        # alignment checked by executor
    memory: Mapping[str, Tensor]
    edges: EdgeBank | None
    versions: Tensor          # monotonic epoch tensor


@dataclass(frozen=True)
class Trace:
    ids: Tensor               # [N, Q, S, C] int64 stable candidate ID, -1 for padding
    kind: Tensor              # [N, Q, S, C] int64 Kind enum
    valid: Tensor             # [N, Q, S, C] bool
    scores: Tensor            # [N, Q, S, C] float raw differentiable scores
    chosen: Tensor            # [N, Q, S, C] bool
    cost: Tensor              # [N, Q, S, C, J] float charged resource vector

    def check_shapes(self, n: int, q: int) -> None:
        shape = tuple(self.scores.shape)
        if len(shape) != 4 or shape[:2] != (n, q):
            raise ValueError("route shape mismatch")
        if any(tuple(x.shape) != shape for x in (self.ids, self.kind, self.valid, self.chosen)):
            raise ValueError("route mask or ID shape mismatch")
        if len(self.cost.shape) != 5 or tuple(self.cost.shape[:-1]) != shape:
            raise ValueError("cost shape mismatch")


@dataclass(frozen=True)
class Telemetry:
    totals: Mapping[str, Tensor]
    peaks: Mapping[str, Tensor]
    extra: Mapping[str, Tensor]

    def check_keys(self) -> None:
        missing_sums = sorted(REQUIRED_TOTAL_KEYS - self.totals.keys())
        missing_peaks = sorted(REQUIRED_PEAK_KEYS - self.peaks.keys())
        if missing_sums or missing_peaks:
            raise ValueError((missing_sums, missing_peaks))


@dataclass(frozen=True)
class ForwardResult:
    logits: Tensor            # [N, Q, A, V]
    route: Trace | None
    event_logits: Tensor | None  # [N, T] or [N, E]
    event_pos: Tensor | None     # [N, E]
    aux_loss: Tensor          # scalar tensor ()
    telemetry: Telemetry
    state_snapshot: Snapshot | None = None

    @property
    def route_logits(self) -> Tensor | None:
        return None if self.route is None else self.route.scores

    def check_shapes(self, b: PublicBatch, cfg: Config) -> None:
        n, q = b.cut.shape
        if tuple(self.logits.shape) != (n, q, cfg.n_slots, cfg.n_classes):
            raise ValueError(f"answer shape {tuple(self.logits.shape)} != {(n, q, cfg.n_slots, cfg.n_classes)}")
        if tuple(self.aux_loss.shape) != ():
            raise ValueError("auxiliary loss must be scalar ()")
        if self.route is not None:
            self.route.check_shapes(n, q)
        if self.event_logits is None and self.event_pos is not None:
            raise ValueError("event_pos provided without event_logits")
        if self.event_logits is not None:
            if len(self.event_logits.shape) != 2 or self.event_logits.shape[0] != n:
                raise ValueError("event_logits shape mismatch")
            if self.event_pos is not None and self.event_logits.shape != self.event_pos.shape:
                raise ValueError("event_pos shape mismatch")
        self.telemetry.check_keys()


@dataclass(frozen=True)
class Slate:
    ids: Tensor               # [A, C] int64
    kinds: Tensor             # [A, C] int64 Kind enum
    valid: Tensor             # [A, C] bool
    features: Tensor          # [A, C, d] float
    resource_cost: Tensor     # [A, C, J] float
    edge_params: Mapping[str, Tensor]
    provenance: DependencyStamp  # ids/versions/valid [A, C, H], overflow [A, C]
    score_bias: Tensor        # [A, C] float proposer logits added once by executor

    def check_shapes(self) -> None:
        a, c = self.ids.shape
        if any(tuple(t.shape) != (a, c) for t in (self.kinds, self.valid, self.score_bias)):
            raise ValueError("Slate candidate shape mismatch")
        if any(len(t.shape) != 3 or tuple(t.shape[:2]) != (a, c) for t in (self.features, self.resource_cost)):
            raise ValueError("Slate feature or resource_cost shape mismatch")
        dep = self.provenance
        if (
            len(dep.ids.shape) != 3
            or tuple(dep.ids.shape[:2]) != (a, c)
            or dep.ids.shape != dep.versions.shape
            or dep.ids.shape != dep.valid.shape
            or tuple(dep.overflow.shape) != (a, c)
        ):
            raise ValueError("Slate provenance DependencyStamp shape mismatch")


class Hooks(Protocol):
    """Frozen V3_ABI role-specific component hooks.

    Dimensions:
      A = packed active rows
      d = cfg.state_dim
      shells = cfg.shells (default 2: fast=0, slow=1)
      N = batch rows, P = pages, U = tree nodes, D = cfg.degree, R = cfg.roles
      C = slate capacity, K = selected paths/items, H = dep slots, J = resource dims
    """

    # --- M1 (ROLE = "memory") ---
    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> dict[str, Tensor]: ...

    def update(
        self,
        state: Mapping[str, Tensor],
        event_k: Tensor,      # [A, d]
        event_v: Tensor,      # [A, d]
        event_ctx: Tensor,    # [A, d]
        gate: Tensor,         # [A, shells] in [0, 1]
    ) -> tuple[dict[str, Tensor], Tensor, dict[str, Tensor]]:
        """Return (new_state, aux_loss, diag). new_state MUST contain
        'memory.fast' [A, d, d] and 'memory.slow' [A, d, d]."""
        ...

    def remap(
        self,
        state: Mapping[str, Tensor],
        q: Tensor,            # [A, d]
        scope_ctx: Tensor | None = None,  # [A, d] optional scope hint
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Return (q_remapped [A, d], diag)."""
        ...

    # --- M2 (ROLE = "topology") ---
    def index(
        self,
        redacted_pages: Tensor,  # [N, P, d]
        complete: Tensor,        # [N, P] bool
    ) -> tuple[NodeBank, EdgeBank | None, Tensor]:
        """Return (bank, edges, aux_loss)."""
        ...

    def propose(
        self,
        bank: NodeBank,
        edges: EdgeBank | None,
        frontier: Tensor,        # [A, 2] int64 (batch_row, node_idx)
        q: Tensor,               # [A, d]
    ) -> Slate:
        """Return bounded candidate Slate for packed active frontier rows."""
        ...

    def revise(
        self,
        bank: NodeBank,
        edges: EdgeBank | None,
        event_k: Tensor,         # [N, d]
        event_v: Tensor,         # [N, d]
        event_ctx: Tensor,       # [N, d]
        state: Mapping[str, Tensor],
    ) -> tuple[EdgeBank | None, Tensor, dict[str, Tensor]]:
        """Return (new_edges, changed_version_ids [N, H] padded with -1, diag)."""
        ...

    # --- M3 (ROLE = "trigger") ---
    # Also implements init_state(batch_size, device, dtype) -> dict[str, Tensor]
    def trigger(
        self,
        event_k: Tensor,         # [A, d]
        event_v: Tensor,         # [A, d]
        event_ctx: Tensor,       # [A, d]
        state: Mapping[str, Tensor],
        probes: Tensor,          # [A, I, d]
    ) -> tuple[Tensor, Tensor, dict[str, Tensor], Tensor]:
        """Return (gate [A, shells], raw_elig_logits [A], new_trigger_state, aux_loss)."""
        ...

    # --- M4 (ROLE = "geometry") ---
    def score(
        self,
        q: Tensor,               # [A, d]
        slate: Slate,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return (geo_scores [A, C], transformed_q [A, C, d], guard_logits [A, C], aux_loss).
        Do NOT add slate.score_bias inside score(); executor adds it once."""
        ...

    # --- M5 (ROLE = "views") ---
    def condition(
        self,
        q: Tensor,               # [A, d]
        goals: Tensor,           # [A] int64
        preferences: Tensor,     # [A, 3] float
    ) -> Tensor:
        """Return conditioned query [A, d]."""
        ...

    def allocate(
        self,
        slate: Slate,
        scores: Tensor,          # [A, C]
        goals: Tensor,           # [A] int64
        preferences: Tensor,     # [A, 3] float
        groups: Tensor,          # [A] int64
        remaining: Tensor,       # [A, J] float remaining budget per row
    ) -> tuple[Tensor, Tensor, DependencyStamp, Tensor]:
        """Return (chosen_idx [A, K] int64, chosen_mask [A, K] bool, stamps [A, H], aux_loss)."""
        ...

    def adapt(
        self,
        features: Tensor,        # [A, d]
        goals: Tensor,           # [A] int64
        preferences: Tensor,     # [A, 3] float
    ) -> Tensor:
        """Return view-adapted feature [A, d]."""
        ...


class HegelKVModule(Protocol):
    def forward(
        self,
        batch: PublicBatch,
        *,
        state_override: Snapshot | None = None,
        return_snapshot: bool = False,
        return_trace: bool = False,
    ) -> ForwardResult: ...

    def compute_interchange(
        self,
        host: PublicBatch,
        donor: PublicBatch,
        *,
        mode: Swap = "state",
    ) -> Mapping[str, Tensor]: ...


def build_plugin(
    slug: str,
    cfg: Config,
    package: str = "hegelkv.modules",
    **kwargs: Any,
) -> Module:
    """Load and contract-check a module plugin exporting ROLE and build(cfg, **kwargs)."""
    if slug not in SLUGS:
        raise ValueError(f"unknown plugin slug {slug!r}; expected one of {SLUGS}")
    module = import_module(f"{package}.{slug}")
    expected_role = ROLES[int(slug[1]) - 1]
    actual_role = getattr(module, "ROLE", None)
    if actual_role != expected_role:
        raise ValueError(f"{slug} exported ROLE={actual_role!r}, expected {expected_role!r}")
    plugin = module.build(cfg, **kwargs) if kwargs else module.build(cfg)
    missing = [m for m in ROLE_REQUIRED_METHODS[expected_role] if not callable(getattr(plugin, m, None))]
    if missing:
        raise TypeError(f"{slug} ({expected_role}) missing required methods: {missing}")
    return plugin
