"""Causal local binding and recurrent page routing over frozen [h12, h0] streams.

Only the writer consumes the redacted history. Archive features come from the
neutral host, and each question is encoded separately. No decoder KV is owned
by this module or transferred between worlds.
"""

from __future__ import annotations

import hashlib
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from remapkv import core
from remapkv.regime2.nope_router import _mlp, _rmsnorm, exact_gdn_chunk_wy


PRIMARY_ARMS = ("a4_wy", "a4_innov", "a2_gdn", "a3_residual", "slot_memory",
                "query_blind", "c0_static")
DIAGNOSTIC_ARMS = ("a4_additive",)
ALL_ARMS = PRIMARY_ARMS + DIAGNOSTIC_ARMS
PRIVATE_PREFIXES = frozenset({
    "stats", "decay_net", "decay_bias", "res_up", "res_log_beta", "K_slot", "V_slot",
    "slot_write_log_scale", "slot_read_log_scale", "q_const",
})


class KVBindRouter(nn.Module):
    """Two causal binding heads with an exchangeable state and a shared page scorer."""

    def __init__(
        self, hidden: int, d_state: int = 64, arm: str = "a4_wy", *,
        window: int = 16, d_bind: int = 32, chunk_size: int = 128,
        grad_checkpoint: bool = False, init_bias: float = -3.5,
        gdn_decay_bias: float = 9.5, n_slots: int = 8, slot_init_scale: float = 8.0,
        score_mode: str = "lse",
    ):
        super().__init__()
        if arm not in ALL_ARMS:
            raise ValueError(f"unknown KVBind arm {arm!r}")
        if min(hidden, d_state, window, d_bind, chunk_size, n_slots) < 1 or d_state > hidden:
            raise ValueError("require positive dimensions and d_state <= hidden")
        if score_mode not in ("lse", "amax"):
            raise ValueError("score_mode must be lse or amax")
        if not math.isfinite(slot_init_scale) or slot_init_scale <= 0:
            raise ValueError("slot_init_scale must be finite and positive")
        self.arm, self.d_state, self.n_slots = arm, d_state, n_slots
        self.window, self.d_bind = window, d_bind
        self.chunk_size, self.grad_checkpoint = chunk_size, grad_checkpoint
        self.score_mode, self.tau_tok = score_mode, 0.15
        self.gdn_decay_bias = float(gdn_decay_bias)
        self.last_mean_alpha = self.last_decay_tensor = self.last_a3_stats = None

        # Complete every shared draw before constructing any private parameter.
        self.W_ent = nn.Linear(hidden, d_state, bias=False)
        nn.init.orthogonal_(self.W_ent.weight)
        self.W_ent.requires_grad_(False)
        self.W_addr = nn.Linear(hidden, d_state, bias=False)
        nn.init.orthogonal_(self.W_addr.weight)
        self.W_addr.requires_grad_(False)
        self.gate_net = _mlp(hidden, 64, 1)
        nn.init.normal_(self.gate_net[-1].weight, std=0.02)
        self.gate_bias = nn.Parameter(torch.tensor(float(init_bias)))
        self.bind_qk = nn.Linear(hidden, 2 * d_bind, bias=False)
        self.bind_kk = nn.Linear(hidden, 2 * d_bind, bias=False)
        self.bind_log_scale = nn.Parameter(torch.tensor(math.log(4.0)))
        self.rel_pos_bias = nn.Parameter(torch.zeros(2, window))
        self.q_pool = _mlp(hidden, 64, 1)
        self.page_prior = _mlp(hidden, 32, 1)
        self.log_scale = nn.Parameter(torch.tensor(math.log(6.0)))
        self.static_q = nn.Linear(d_state, d_state, bias=False)
        nn.init.zeros_(self.static_q.weight)

        if arm == "a4_innov":
            self.stats = nn.Linear(3, 1, bias=False)
            nn.init.zeros_(self.stats.weight)
        elif arm == "a2_gdn":
            self.decay_net = _mlp(hidden, 32, 1)
            self.decay_bias = nn.Parameter(torch.tensor(self.gdn_decay_bias))
        elif arm == "a3_residual":
            self.res_up = nn.Linear(d_state, hidden, bias=False)
            with torch.no_grad():
                self.res_up.weight.copy_(self.W_addr.weight.T)
            self.res_log_beta = nn.Parameter(torch.zeros(()))
        elif arm == "slot_memory":
            self.K_slot = nn.Parameter(torch.empty(n_slots, d_state))
            if n_slots <= d_state:
                nn.init.orthogonal_(self.K_slot)
            else:
                with torch.no_grad():
                    self.K_slot.copy_(F.normalize(torch.randn_like(self.K_slot), dim=-1))
            self.V_slot = nn.Parameter(torch.zeros(n_slots, d_state))
            self.slot_write_log_scale = nn.Parameter(torch.tensor(math.log(slot_init_scale)))
            self.slot_read_log_scale = nn.Parameter(torch.tensor(math.log(slot_init_scale)))
        elif arm == "query_blind":
            self.q_const = nn.Parameter(torch.eye(1, d_state).squeeze(0))

    @property
    def last_decay(self) -> Tensor | None:
        return self.last_decay_tensor

    def _streams(self, packed):
        control, identity = packed.split(self.W_ent.in_features, dim=-1)
        dtype = self.W_ent.weight.dtype
        return _rmsnorm(control.to(dtype)), _rmsnorm(identity.to(dtype))

    def _bind(self, h, identity):
        """Independent key and value distributions over [t-W+1, t], oldest first."""
        w = self.window
        if not h.size(1):
            return self.W_ent(identity), self.W_addr(identity)

        def windows(x):
            # [B,T,head,D] -> [B,T,head,D,W]. Only the left boundary needs padding.
            return F.pad(x, (0, 0, 0, 0, w - 1, 0)).unfold(1, w, 1)

        q = F.normalize(self.bind_qk(h).unflatten(-1, (2, self.d_bind)), dim=-1)
        k = F.normalize(self.bind_kk(h).unflatten(-1, (2, self.d_bind)), dim=-1)
        scale = self.bind_log_scale.exp().clamp(1., 12.)
        scores = scale * (q.unsqueeze(-1) * windows(k)).sum(-2)
        src_pos = torch.arange(h.size(1), device=h.device)[:, None] + torch.arange(1 - w, 1, device=h.device)
        scores = (scores + self.rel_pos_bias).masked_fill((src_pos < 0)[:, None, :], -1e9)
        weights = scores.softmax(-1)
        values = torch.stack((self.W_ent(identity), self.W_addr(identity)), dim=2)
        return (windows(values) * weights.unsqueeze(-2)).sum(-1).unbind(2)

    def _write_slots(self, K, V, keys, values, alpha):
        """Assign against chunk-start keys, then compose EMA writes chronologically."""
        s_w = self.slot_write_log_scale.exp().clamp(1., 64.)
        affinity = s_w * (K @ keys.mT)
        w = affinity.softmax(-2) * alpha.unsqueeze(-2)
        keep = 1 - w
        total = keep.prod(-1, keepdim=True)
        suffix = F.pad(keep[..., 1:].flip(-1).cumprod(-1).flip(-1), (0, 1), value=1)
        writes = w * suffix
        return F.normalize(total * K + writes @ keys, dim=-1), total * V + writes @ values

    def _write_chunk(self, M, G, keys, values, logits, valid, decay):
        if self.arm == "a4_innov":
            signals = core.admission_signals(M, G, keys.mT, values.mT, support="diagonal")
            logits = logits + self.stats(torch.stack(signals, -1)).squeeze(-1)
        alpha = logits.sigmoid().masked_fill(~valid, 0.)
        if self.arm == "slot_memory":
            M, G = self._write_slots(M, G, keys, values, alpha)
        elif self.arm == "a2_gdn":
            M, G = exact_gdn_chunk_wy(M, G, keys.mT, values.mT, alpha, decay, max_frob_norm=16.)
        elif self.arm == "a4_additive":
            update = (values.double().mT * alpha.double().unsqueeze(-2)) @ keys.double()
            M = core.frobenius_project(M.double() + update, 16.).to(M.dtype)
        else:
            M, G = core.mode_w_chunk_wy(M, G, keys.mT, values.mT, alpha, max_frob_norm=16.)
        return M, G, alpha

    def _readable_state(self, M, G):
        return torch.cat((M, G), dim=-2) if self.arm == "slot_memory" else M

    def _scan(self, writer_hidden, cut_positions, decay_override: str | None = None):
        if decay_override is not None and (
            self.arm != "a2_gdn" or decay_override not in ("one", "init_bias")
        ):
            raise ValueError("decay_override requires a2_gdn and must be 'one' or 'init_bias'")
        batch, length, _ = writer_hidden.shape
        boundaries = set(cut_positions.values())
        if any(not isinstance(t, int) or not 0 <= t <= length for t in boundaries):
            raise ValueError("cuts must be integer prefix lengths within the writer sequence")
        self.last_decay_tensor = None
        if self.arm == "c0_static":
            M = self.gate_bias.new_zeros((batch, self.d_state, self.d_state))
            self.last_mean_alpha = M.new_zeros(())
            return M, M.new_zeros(batch, length), dict.fromkeys(cut_positions, M), None

        h, identity = self._streams(writer_hidden)
        bound_e, bound_v = self._bind(h, identity)
        keys, valid_k = core.signed_norm(bound_e)
        values, valid_v = core.signed_norm(bound_v)
        valid = valid_k & valid_v
        logits = self.gate_net(h).squeeze(-1) + self.gate_bias
        decay = None
        if self.arm == "a2_gdn":
            decay = (self.decay_net(h).squeeze(-1) + self.decay_bias).sigmoid()
            if decay_override == "one":
                decay = torch.ones_like(decay)
            elif decay_override == "init_bias":
                decay = h.new_tensor(self.gdn_decay_bias).sigmoid().expand_as(decay)
            self.last_decay_tensor = decay.detach().float()

        if self.arm == "slot_memory":
            M = F.normalize(self.K_slot, dim=-1).expand(batch, -1, -1)
            G = self.V_slot.expand(batch, -1, -1)
        else:
            M = h.new_zeros((batch, self.d_state, self.d_state))
            # WY and GDN also return a Gram matrix. Only innovation consults
            # it in the next chunk, so use a scalar zero view as initial input.
            G = M.new_zeros(()).expand_as(M)

        def advance(m, g, start, end):
            args = (m, g, keys[:, start:end], values[:, start:end], logits[:, start:end],
                    valid[:, start:end], None if decay is None else decay[:, start:end])
            if self.grad_checkpoint and self.training and torch.is_grad_enabled():
                return checkpoint(self._write_chunk, *args, use_reentrant=False)
            return self._write_chunk(*args)

        snapshots = {0: self._readable_state(M, G)} if 0 in boundaries else {}
        gates = []
        for start in range(0, length, self.chunk_size):
            end = min(length, start + self.chunk_size)
            for t in boundaries:
                if start < t < end:
                    # Probe a partial chunk without changing the continuing
                    # scan's projection, admission or assignment boundaries.
                    m, g, _ = advance(M, G, start, t)
                    snapshots[t] = self._readable_state(m, g)
            M, next_g, alpha = advance(M, G, start, end)
            if self.arm in ("a4_innov", "slot_memory"):
                G = next_g
            gates.append(alpha)
            if end in boundaries:
                snapshots[end] = self._readable_state(M, G)
        alphas = torch.cat(gates, -1) if gates else logits
        self.last_mean_alpha = alphas.detach().mean() if alphas.numel() else M.new_zeros(())
        cuts = {name: snapshots[t] for name, t in cut_positions.items()}
        return self._readable_state(M, G), alphas, cuts, self.last_decay_tensor

    def build_state(self, writer_hidden: Tensor, *, decay_override: str | None = None,
                    return_decay: bool = False):
        """Return the readable state, token write gates and optionally detached decay."""
        with torch.autocast(device_type=writer_hidden.device.type, enabled=False):
            state, alphas, _, decay = self._scan(writer_hidden, {}, decay_override)
        return (state, alphas, decay) if return_decay else (state, alphas)

    def build_state_with_cuts(self, writer_hidden: Tensor, cut_positions: dict[str, int], *,
                              return_latch: bool = False, decay_override: str | None = None,
                              return_decay: bool = False):
        """Return prefix states. The legacy latch slot is always None, before optional decay."""
        with torch.autocast(device_type=writer_hidden.device.type, enabled=False):
            _, _, cuts, decay = self._scan(writer_hidden, cut_positions, decay_override)
        if return_latch:
            return (cuts, None, decay) if return_decay else (cuts, None)
        return (cuts, decay) if return_decay else cuts

    def _query(self, question):
        if self.arm == "query_blind":
            return core.signed_norm(self.q_const)[0].expand(question.size(0), -1), None
        h, identity = self._streams(question)
        pooled = (self.q_pool(h).softmax(-2) * identity).sum(-2)
        return core.signed_norm(self.W_ent(pooled))[0], pooled

    def _read_query(self, q_hat, pooled, M, zero_state):
        if self.arm == "c0_static":
            return self.static_q(q_hat)
        if zero_state:
            r = torch.zeros_like(M[..., 0, :])
        elif self.arm == "slot_memory":
            s_r = self.slot_read_log_scale.exp().clamp(1., 64.)
            K, V = M.chunk(2, dim=-2)
            weights = (s_r * (K @ q_hat.unsqueeze(-1))).softmax(-2)
            r = (weights.mT @ V).squeeze(-2)
        else:
            r = (M @ q_hat.unsqueeze(-1)).squeeze(-1)
        if self.arm != "a3_residual":
            return r
        z = _rmsnorm(pooled)
        ur = self.res_up(r)
        beta = self.res_log_beta.exp().clamp(1e-3, 1e3)
        injection = beta * _rmsnorm(ur)
        r_a3 = core.signed_norm(self.W_addr(_rmsnorm(z + injection)))[0]
        if not zero_state:
            with torch.no_grad():
                self.last_a3_stats = dict(
                    beta=beta.detach(),
                    pre_norm_ratio=ur.norm(dim=-1) / pooled.norm(dim=-1).clamp_min(1e-12),
                    post_norm_ratio=injection.norm(dim=-1) / z.norm(dim=-1).clamp_min(1e-12),
                    cosine_to_r=F.cosine_similarity(r_a3, core.signed_norm(r)[0], dim=-1),
                )
        return r_a3

    def _read(self, q_h12, M, zero_state):
        return self._read_query(*self._query(q_h12), M, zero_state)

    def encode_archive_addresses(self, archive):
        h, identity = self._streams(archive)
        return core.signed_norm(self.W_addr(identity))[0], self.page_prior(h).squeeze(-1)

    def score_pages(self, q_h12, M, arch_addr, page_size, n_remote, excluded_pages=(), *,
                    zero_state=False, return_read_norm=False, return_query=False):
        addr, pt = arch_addr
        stop = n_remote * page_size
        if min(n_remote, page_size) < 1 or stop > addr.size(1):
            raise ValueError("expected complete remote pages")
        if isinstance(excluded_pages, int):
            excluded_pages = (excluded_pages,)
        if any(not 0 <= p < n_remote for p in excluded_pages):
            raise ValueError("invalid excluded page")
        q_hat, pooled = self._query(q_h12)
        r = self._read_query(q_hat, pooled, M, zero_state)
        batch = torch.broadcast_shapes(q_h12.shape[:1], M.shape[:1], addr.shape[:1])
        r = r.expand(*batch, -1)
        pages_tok = (addr[:, :stop] @ r.unsqueeze(-1)).reshape(*batch, n_remote, page_size)
        if self.score_mode == "amax":
            state_score = pages_tok.amax(-1)
        else:
            state_score = self.tau_tok * torch.logsumexp(pages_tok / self.tau_tok, dim=-1)
        prior = .25 * torch.logsumexp(pt[:, :stop].unflatten(1, (n_remote, page_size)) / .25, dim=-1)
        logits = state_score * self.log_scale.exp().clamp(1., 64.) + prior
        for page in (0, *excluded_pages):
            logits[:, page] = -1e9
        if return_read_norm:
            return logits, r.norm(dim=-1)
        return (logits, q_hat) if return_query else logits


def _shared(router: KVBindRouter) -> dict[str, Tensor]:
    return {name: value for name, value in router.state_dict().items()
            if name.split(".", 1)[0] not in PRIVATE_PREFIXES}


def shared_init_sha256(router: KVBindRouter) -> str:
    """Match the runner's full tensor digest for the WY initialization."""
    digest = hashlib.sha256()
    for name, value in sorted(_shared(router).items()):
        digest.update(name.encode())
        digest.update(value.contiguous().reshape(-1).view(torch.uint8).cpu().numpy())
    return digest.hexdigest()


@torch.no_grad()
def copy_shared_init(master: KVBindRouter, router: KVBindRouter) -> None:
    source, target = _shared(master), _shared(router)
    if source.keys() != target.keys() or any(source[k].shape != v.shape for k, v in target.items()):
        raise ValueError("shared parameter names and dimensions must match")
    for name, value in target.items():
        value.copy_(source[name])
    if router.arm == "a3_residual":
        router.res_up.weight.copy_(router.W_addr.weight.T)


def state_accounting(router: KVBindRouter) -> dict:
    """Count recurrent scalars per world, excluding temporary chunk workspaces."""
    readable, aux = router.d_state ** 2, 0
    description = "associative matrix"
    if router.arm == "c0_static":
        readable, description = 0, "static query, no recurrent state"
    elif router.arm == "slot_memory":
        readable = 2 * router.n_slots * router.d_state
        description = "chunk-assigned EMA slot keys and values"
    elif router.arm == "a4_innov":
        aux, description = readable, "associative matrix and private support Gram matrix"
    return dict(readable_scalars=readable, total_state_scalars=readable + aux,
                aux_support_scalars=aux, description=description)


def param_count_breakdown(router: KVBindRouter, shared_count: int) -> dict[str, int]:
    total = sum(p.numel() for p in router.parameters())
    return dict(total=total, shared=shared_count, arm_extra=total - shared_count)


@torch.no_grad()
def arm_diagnostics(router: KVBindRouter) -> dict[str, float]:
    result = dict(bind_scale=router.bind_log_scale.exp().clamp(1., 12.).item(),
                  log_scale_exp=router.log_scale.exp().clamp(1., 64.).item(),
                  gate_bias=router.gate_bias.item())
    if router.arm == "a3_residual":
        result.update(a3_beta=router.res_log_beta.exp().clamp(1e-3, 1e3).item())
    elif router.arm == "slot_memory":
        result.update(slot_write_scale=router.slot_write_log_scale.exp().clamp(1., 64.).item(),
                      slot_read_scale=router.slot_read_log_scale.exp().clamp(1., 64.).item())
    elif router.arm == "a2_gdn":
        result.update(gdn_decay_bias=router.decay_bias.item())
    return result
