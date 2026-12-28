"""Dedicated layer-12 NoPE archive router. The frozen decoder owns all KV.

The writer consumes redacted hidden states. Archive addresses come from the
neutral decoder host, and questions are encoded in isolation. Only the writer
state is exchanged between worlds.
"""

import hashlib
import math
from collections.abc import Sequence
from copy import deepcopy

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from remapkv import core


ROUTER_ARMS = ("c0_static", "query_blind", "slot_memory", "a2_gdn", "a4_wy",
               "a4_innov", "a3_residual")
SHARED_PREFIXES = ("W_ent", "W_addr", "k_res", "v_res", "gate_net", "gate_bias",
                   "q_pool", "q_res", "log_scale", "static_q", "latch_net", "latch_bias")
_LATCH_CHUNK = 64


class _LatchScan(torch.autograd.Function):
    """FP64 affine scan with a reverse scan for numerically stable gradients."""

    @staticmethod
    def forward(ctx, writes, keep, initial):
        width = min(_LATCH_CHUNK, writes.size(1))
        prefix = keep.unflatten(1, (-1, width)).log().cumsum(-1)
        # Mask before exp to prevent overflow above the diagonal for open gates.
        future = torch.ones(width, width, device=writes.device, dtype=torch.bool).triu(1)
        log_decay = prefix.unsqueeze(-1) - prefix.unsqueeze(-2)
        decay = log_decay.masked_fill(future, -torch.inf).exp()
        local = decay @ writes.unflatten(1, (-1, width))
        carry = prefix.exp().unsqueeze(-1)
        prev = initial
        chunks = []
        for update, factor in zip(local.unbind(1), carry.unbind(1), strict=True):
            c = torch.addcmul(update, factor, prev.unsqueeze(1))
            chunks.append(c)
            prev = c[:, -1]
        traces = torch.cat(chunks, dim=1)
        ctx.save_for_backward(keep, traces, initial)
        return traces

    @staticmethod
    def backward(ctx, grad):
        keep, traces, initial = ctx.saved_tensors
        # Differentiating log differences directly amplifies cancellation by
        # 1/keep near an open latch. Instead a[t] = grad[t] + keep[t+1] * a[t+1].
        reverse_keep = F.pad(keep[:, 1:].flip(1), (1, 0), value=1.)
        adjoint = _LatchScan.apply(grad.flip(1), reverse_keep, torch.zeros_like(initial)).flip(1)
        previous = torch.cat((initial.unsqueeze(1), traces[:, :-1]), dim=1)
        return adjoint, (adjoint * previous).sum(-1), adjoint[:, 0] * keep[:, :1]


def causal_key_latch(
    e_raw: Tensor, lam: Tensor, c_init: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Return the causal entity traces (B,T,D) and final carry (B,D).

    Compute the independent within-chunk writes together. Only the incoming
    carry depends on earlier chunks, and stays in FP64 until the scan ends.
    """
    batch, length, dim = e_raw.shape
    prev = e_raw.new_zeros((batch, dim), dtype=torch.float64) if c_init is None else c_init.double()
    if not length:
        return e_raw, prev.to(e_raw.dtype)

    width = min(_LATCH_CHUNK, length)
    pad = -length % width
    if pad:
        # Zero-rate padding leaves the last partial chunk's carry unchanged.
        lam = F.pad(lam, (0, pad))
        e_raw = F.pad(e_raw, (0, 0, 0, pad))
    rates = lam.double()
    writes = rates.unsqueeze(-1) * e_raw.double()
    traces = _LatchScan.apply(writes, (1 - rates).clamp_min(1e-6), prev)
    traces = traces[:, :length].to(e_raw.dtype)
    return traces, traces[:, -1]


def exact_gdn_sequential_ref(
    M_prev: Tensor, G_prev: Tensor, K_c: Tensor, V_c: Tensor, alpha_c: Tensor,
    decay_c: Tensor, max_frob_norm: float | None = None,
) -> tuple[Tensor, Tensor]:
    """Independent chronological Gated DeltaNet recurrence with FP64 accumulation."""
    M, G = M_prev.double(), G_prev.double()
    K_c, V_c, alpha_c = K_c.double(), V_c.double(), alpha_c.double()
    decay_c = decay_c.double().clamp_min(1e-6)
    for t in range(K_c.size(-1)):
        k, v = K_c[..., t], V_c[..., t]
        decay = decay_c[..., t, None, None]
        alpha = alpha_c[..., t, None]
        M_dec = M * decay
        error = v - (M_dec @ k.unsqueeze(-1)).squeeze(-1)
        M = M_dec + (alpha * error).unsqueeze(-1) * k.unsqueeze(-2)
        G = G * decay + (alpha * k).unsqueeze(-1) * k.unsqueeze(-2)
    if max_frob_norm is not None:
        M = core.frobenius_project(M, max_frob_norm)
    return M.to(M_prev.dtype), G.to(M_prev.dtype)


def exact_gdn_chunk_wy(
    M_prev: Tensor, G_prev: Tensor, K_c: Tensor, V_c: Tensor, alpha_c: Tensor,
    decay_c: Tensor, max_frob_norm: float | None = None,
) -> tuple[Tensor, Tensor]:
    """Commute scalar decays past the delta factors in one exact WY solve.

    The incoming state sees every decay. Each new value and Gram increment
    sees only the *later* decays. Accumulate in FP64 to keep correlated
    writes and their decay gradients accurate, rounding only at chunk exit.
    """
    M, G = M_prev.double(), G_prev.double()
    if not K_c.size(-1):
        if max_frob_norm is not None:
            M = core.frobenius_project(M, max_frob_norm)
        return M.to(M_prev.dtype), G.to(M_prev.dtype)
    K_c, V_c, alpha_c = K_c.double(), V_c.double(), alpha_c.double()
    log_d = decay_c.double().clamp_min(1e-6).log()
    total = log_d.sum(-1).exp()[..., None, None]
    suffix = F.pad(log_d[..., 1:].flip(-1).cumsum(-1).flip(-1), (0, 1)).exp()
    # rho only scales the discarded WY Gram. Setting it to zero also avoids
    # core's rho=1 bitwise no-op branch, which would cut dM/dalpha for a
    # wholly zero-gate row even though the recurrence has a nonzero derivative.
    M, _ = core.mode_w_chunk_wy(
        M * total, G, K_c, V_c * suffix.unsqueeze(-2), alpha_c,
        rho=0.0, max_frob_norm=max_frob_norm,
    )
    G = G * total + (K_c * (alpha_c * suffix).unsqueeze(-2)) @ K_c.mT
    return M.to(M_prev.dtype), G.to(M_prev.dtype)


def _rmsnorm(x: Tensor) -> Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def _mlp(hidden: int, width: int, out: int, *, zero_last: bool = False) -> nn.Sequential:
    net = nn.Sequential(nn.Linear(hidden, width, bias=False), nn.SiLU(),
                        nn.Linear(width, out, bias=False))
    if zero_last:
        nn.init.zeros_(net[-1].weight)
    return net


class NoPEPageRouter(nn.Module):
    """Shared entity and address subspaces with one controlled change per arm.

    Inputs use (batch, tokens, hidden). The exchangeable state M is (B,D,D)
    except for slot memory, which packs keys then values into (B,2*n_slots,D).
    G is private to the scan. Neither G nor token gates enter the page scorer.
    """

    def __init__(
        self, hidden: int, d_state: int = 64, arm: str = "a4_wy", chunk_size: int = 64,
        init_bias: float = -3.0, gdn_decay_bias: float = 9.5, score_mode: str = "lse",
        tie_addr: bool = True, normalize_read: bool = False, n_slots: int = 8,
        key_latch: bool = True,
    ):
        super().__init__()
        if arm not in ROUTER_ARMS:
            raise ValueError(f"unknown router arm {arm!r}")
        if score_mode not in ("lse", "amax"):
            raise ValueError("score_mode must be lse or amax")
        if min(hidden, d_state, chunk_size, n_slots) < 1:
            raise ValueError("hidden, d_state, chunk_size and n_slots must be positive")
        self.arm, self.d_state, self.chunk_size = arm, d_state, chunk_size
        self.score_mode, self.normalize_read = score_mode, normalize_read
        self.tie_addr, self.n_slots = tie_addr, n_slots
        self.key_latch = key_latch

        self.W_ent = nn.Linear(hidden, d_state, bias=False)
        self.W_addr = nn.Linear(hidden, d_state, bias=False)
        nn.init.orthogonal_(self.W_ent.weight)
        nn.init.orthogonal_(self.W_addr.weight)
        # deepcopy keeps the RNG stream identical for the untied ablation.
        self.W_addr_write = self.W_addr if tie_addr else deepcopy(self.W_addr)
        self.k_res = _mlp(hidden, 64, d_state, zero_last=True)
        self.v_res = _mlp(hidden, 64, d_state, zero_last=True)
        self.gate_net = _mlp(hidden, 64, 1)
        self.gate_bias = nn.Parameter(torch.tensor(float(init_bias)))
        self.q_pool = nn.Linear(hidden, 1, bias=False)
        self.q_res = _mlp(hidden, 64, d_state, zero_last=True)
        self.log_scale = nn.Parameter(torch.tensor(math.log(16.0)))
        self.static_q = nn.Linear(d_state, d_state, bias=False)
        nn.init.zeros_(self.static_q.weight)
        # Preserve the old arm-specific draws in both modes. A separate seed
        # avoids duplicating the identically shaped GDN decay network.
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            latch_seed = torch.randint(2**63 - 1, ()).item()
            torch.random.default_generator.manual_seed(latch_seed)
            self.latch_net = _mlp(hidden, 32, 1).to(self.W_ent.weight.device)
        self.latch_bias = nn.Parameter(torch.tensor(-2.0))

        if arm == "query_blind":
            self.q_const = nn.Parameter(torch.eye(1, d_state).squeeze(0))
        elif arm == "slot_memory":
            # Extra trainable budget is exactly 2*n_slots*D. No slot-specific
            # writer or query projections are needed.
            self.K_slot = nn.Parameter(torch.empty(n_slots, d_state))
            nn.init.orthogonal_(self.K_slot)
            self.V_slot = nn.Parameter(torch.zeros(n_slots, d_state))
        elif arm == "a2_gdn":
            self.decay_net = _mlp(hidden, 32, 1)
            self.decay_bias = nn.Parameter(torch.tensor(float(gdn_decay_bias)))
        elif arm == "a4_innov":
            self.stats = nn.Linear(3, 1, bias=False)
            nn.init.zeros_(self.stats.weight)
        elif arm == "a3_residual":
            # A single D-wide bottleneck adds hidden*D weights, the same
            # budget as one address projection. Start at the static residual.
            self.res_up = nn.Linear(d_state, hidden, bias=False)
            nn.init.zeros_(self.res_up.weight)

    def _write_slots(self, K, V, keys, values, alpha):
        """Soft slot assignment against the previous chunk's keys.

        Within the chunk, compose all gated EMA overwrites chronologically.
        Normalize the resulting keys at the chunk boundary. This parallel
        form costs O(n_slots * chunk_size) weights and has no token loop.
        """
        affinity = (K @ keys.mT) / math.sqrt(self.d_state)
        w = affinity.softmax(-2) * alpha.unsqueeze(-2)
        keep = 1 - w
        total = keep.prod(-1, keepdim=True)
        suffix = F.pad(keep[..., 1:].flip(-1).cumprod(-1).flip(-1), (0, 1), value=1)
        writes = w * suffix
        return F.normalize(total * K + writes @ keys, dim=-1), total * V + writes @ values

    def _write_chunk(self, M, G, keys, values, logits, valid, decay):
        if self.arm == "a4_innov":
            # All three signals use the same state immediately before this chunk.
            signals = core.admission_signals(M, G, keys.mT, values.mT, support="diagonal")
            logits = logits + self.stats(torch.stack(signals, -1)).squeeze(-1)
        alpha = logits.sigmoid().masked_fill(~valid, 0.0)
        if self.arm == "slot_memory":
            M, G = self._write_slots(M, G, keys, values, alpha)
        elif self.arm == "a2_gdn":
            M, G = exact_gdn_chunk_wy(M, G, keys.mT, values.mT, alpha, decay, max_frob_norm=16.0)
        else:
            M, G = core.mode_w_chunk_wy(M, G, keys.mT, values.mT, alpha, max_frob_norm=16.0)
        return M, G, alpha

    def _readable_state(self, M, G):
        return torch.cat((M, G), dim=-2) if self.arm == "slot_memory" else M

    def _scan(self, writer_hidden, cut_positions):
        batch, length, _ = writer_hidden.shape
        boundaries = set(cut_positions.values())
        if any(not isinstance(t, int) or not 0 <= t <= length for t in boundaries):
            raise ValueError("cuts must be integer prefix lengths within the writer sequence")
        if self.arm == "c0_static":
            M = self.gate_bias.new_zeros((batch, self.d_state, self.d_state))
            return M, M.new_zeros((batch, length)), {name: M for name in cut_positions}, None

        h = _rmsnorm(writer_hidden.to(self.W_ent.weight.dtype))
        e_raw = self.W_ent(h) + self.k_res(h)
        lam = None
        if self.key_latch:
            # One causal trace serves every snapshot, independent of M/G boundaries.
            lam = (self.latch_net(h).squeeze(-1) + self.latch_bias).sigmoid()
            e_raw, _ = causal_key_latch(e_raw, lam)
        keys, valid_k = core.signed_norm(e_raw)
        values, valid_v = core.signed_norm(self.W_addr_write(h) + self.v_res(h))
        valid = valid_k & valid_v
        logits = self.gate_net(h).squeeze(-1) + self.gate_bias
        decay = None
        if self.arm == "a2_gdn":
            decay = (self.decay_net(h).squeeze(-1) + self.decay_bias).sigmoid()
        if self.arm == "slot_memory":
            M = F.normalize(self.K_slot, dim=-1).expand(batch, -1, -1)
            G = self.V_slot.expand(batch, -1, -1)
        else:
            M = h.new_zeros((batch, self.d_state, self.d_state))
            G = torch.zeros_like(M)

        def advance(m, g, start, end):
            args = (m, g, keys[:, start:end], values[:, start:end], logits[:, start:end],
                    valid[:, start:end], None if decay is None else decay[:, start:end])
            if self.training and torch.is_grad_enabled() and length > self.chunk_size:
                return checkpoint(self._write_chunk, *args, use_reentrant=False)
            return self._write_chunk(*args)

        snapshots = {0: self._readable_state(M, G)} if 0 in boundaries else {}
        gates = []
        for start in range(0, length, self.chunk_size):
            end = min(length, start + self.chunk_size)
            for t in boundaries:
                if start < t < end:
                    # Split off precisely [start,t) for the snapshot. Replay
                    # the original chunk for the continuing scan so a probe
                    # never adds a projection or changes pre-chunk statistics.
                    m, g, _ = advance(M, G, start, t)
                    snapshots[t] = self._readable_state(m, g)
            M, G, alpha = advance(M, G, start, end)
            gates.append(alpha)
            if end in boundaries:
                snapshots[end] = self._readable_state(M, G)
        alphas = torch.cat(gates, -1) if gates else logits
        return (self._readable_state(M, G), alphas,
                {name: snapshots[t] for name, t in cut_positions.items()}, lam)

    def build_state(self, writer_hidden: Tensor) -> tuple[Tensor, Tensor]:
        """Return the final exchangeable state and per-token write strengths (B,T)."""
        with torch.autocast(device_type=writer_hidden.device.type, enabled=False):
            state, alphas, _, _ = self._scan(writer_hidden, {})
            return state, alphas

    def build_state_with_cuts(
        self, writer_hidden: Tensor, cut_positions: dict[str, int], *, return_latch: bool = False,
    ) -> dict[str, Tensor] | tuple[dict[str, Tensor], Tensor | None]:
        """Return states after [0,t) and optionally the (B,T) rates, or None if inactive."""
        with torch.autocast(device_type=writer_hidden.device.type, enabled=False):
            _, _, cuts, lam = self._scan(writer_hidden, cut_positions)
            return (cuts, lam) if return_latch else cuts

    def encode_archive_addresses(self, archive_h12: Tensor) -> Tensor:
        """Unit NoPE token addresses (B,T,D) from the neutral archive."""
        with torch.autocast(device_type=archive_h12.device.type, enabled=False):
            h = _rmsnorm(archive_h12.to(self.W_addr.weight.dtype))
            return core.signed_norm(self.W_addr(h))[0]

    def _read(self, q_h12, M, zero_state):
        if self.arm == "query_blind":
            q_hat = core.signed_norm(self.q_const)[0]
        else:
            hq = _rmsnorm(q_h12.to(self.W_ent.weight.dtype))
            pooled = (self.q_pool(hq).softmax(-2) * hq).sum(-2)
            q_hat = core.signed_norm(self.W_ent(pooled) + self.q_res(pooled))[0]
        if self.arm == "c0_static":
            return self.static_q(q_hat)
        if zero_state:
            r = torch.zeros_like(M[..., 0, :])
        elif self.arm == "slot_memory":
            K, V = M.chunk(2, dim=-2)
            weights = (K @ q_hat.unsqueeze(-1) / math.sqrt(self.d_state)).softmax(-2)
            r = (weights.mT @ V).squeeze(-2)
        else:
            r = (M @ q_hat.unsqueeze(-1)).squeeze(-1)
        if self.arm == "a3_residual":
            return self.W_addr(_rmsnorm(pooled + self.res_up(r)))
        return r

    def score_pages(
        self, q_h12: Tensor, M: Tensor, arch_addr: Tensor, page_size: int,
        n_remote: int, excluded_pages: int | Sequence[int] = (), *,
        zero_state: bool = False, return_read_norm: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Return (B,n_remote) logits and optionally the pre-normalization read norm."""
        if min(page_size, n_remote) < 1 or n_remote * page_size > arch_addr.size(1):
            raise ValueError("expected complete remote pages in the archive address tensor")
        if isinstance(excluded_pages, int):
            excluded_pages = (excluded_pages,)
        if any(not 0 <= p < n_remote for p in excluded_pages):
            raise ValueError("excluded page outside the remote archive")
        with torch.autocast(device_type=M.device.type, enabled=False):
            batch = torch.broadcast_shapes(q_h12.shape[:1], M.shape[:1], arch_addr.shape[:1])
            r = self._read(q_h12, M, zero_state).expand(*batch, -1)
            norm = r.norm(dim=-1)
            if self.normalize_read:
                r = r / norm.unsqueeze(-1).clamp_min(1e-6)
                if self.arm == "c0_static":
                    # Exact zero already stays zero and needs a gradient at initialization.
                    tiny = (norm > 0) & (norm < 1e-6)
                    r = r.masked_fill(tiny.unsqueeze(-1), 0.0)
            token_sim = arch_addr[:, :n_remote * page_size] @ r.unsqueeze(-1)
            pages_tok = token_sim.reshape(*batch, n_remote, page_size)
            if self.score_mode == "lse":
                page_sim = 0.08 * torch.logsumexp(pages_tok / 0.08, dim=-1)
            else:
                page_sim = pages_tok.amax(dim=-1)
            logits = page_sim * self.log_scale.exp().clamp(1.0, 64.0)
            mask = torch.zeros(n_remote, dtype=torch.bool, device=logits.device)
            mask[0] = True
            for p in excluded_pages:
                mask[p] = True
            logits = logits.masked_fill(mask, -1e9)
            return (logits, norm) if return_read_norm else logits


def _shared(router: NoPEPageRouter) -> dict[str, nn.Parameter]:
    # Match the entire module name so an untied W_addr_write stays arm-specific.
    return {name: p for name, p in router.named_parameters()
            if name.split(".", 1)[0] in SHARED_PREFIXES}


@torch.no_grad()
def copy_shared_init(src_router: NoPEPageRouter, dst_router: NoPEPageRouter) -> None:
    """Copy the master initialization without aliasing any parameters across arms."""
    source, target = _shared(src_router), _shared(dst_router)
    if source.keys() != target.keys() or any(source[k].shape != p.shape for k, p in target.items()):
        raise ValueError("shared router parameter names and dimensions must match")
    for name, param in target.items():
        param.copy_(source[name])
    if not dst_router.tie_addr:
        dst_router.W_addr_write.weight.copy_(dst_router.W_addr.weight)


def shared_init_sha256(router: NoPEPageRouter) -> str:
    digest = hashlib.sha256()
    for name, param in sorted(_shared(router).items()):
        digest.update(f"{name}/{tuple(param.shape)}/{param.dtype}\n".encode())
        digest.update(param.detach().reshape(-1).contiguous().view(torch.uint8).cpu().numpy())
    return digest.hexdigest()


def param_count_breakdown(router: NoPEPageRouter) -> dict[str, int]:
    total = sum(p.numel() for p in router.parameters())
    shared = sum(p.numel() for p in _shared(router).values())
    return {"total": total, "shared": shared, "arm_extra": total - shared}
