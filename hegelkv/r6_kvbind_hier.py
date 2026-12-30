"""Token-level causal binding and neutral archive keys for frozen R6 streams."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .interface import PublicBatch


_LIVE, _CONTROL = 3, 7


def signed_norm(x: Tensor, eps: float = 1e-6) -> tuple[Tensor, Tensor]:
    """Normalize without changing signs or differentiating through a zero divisor."""
    x = x.float()
    norm = x.norm(dim=-1, keepdim=True)
    return x / norm.clamp_min(eps), norm.squeeze(-1) > eps


def mode_w_chunk_wy(
    M: Tensor, keys: Tensor, values: Tensor, alpha: Tensor, max_frob_norm: float = 16.0,
) -> Tensor:
    """Apply chronological delta writes, with keys and values stored as columns.

    For update vectors u_t, M_t = M_0 + sum_{j<=t} u_j k_j^T. Moving
    earlier updates to the left gives L U^T = diag(alpha) (V - M_0 K)^T.
    L has unit diagonal and L[t,j] = alpha[t] <k_t,k_j> for j < t.
    """
    with torch.autocast(device_type=M.device.type, enabled=False):
        M, K, V = M.float(), keys.float(), values.float()
        gates = alpha.float().unsqueeze(-1)
        lower = (K.mT @ K).tril(-1) * gates
        rhs = gates * (V - M @ K).mT
        # unitriangular=True supplies the implicit ones on the diagonal.
        updates = torch.linalg.solve_triangular(lower, rhs, upper=False, unitriangular=True)
        new = M + updates.mT @ K.mT
        norm = torch.linalg.matrix_norm(new, ord="fro", keepdim=True)
        return new * (max_frob_norm / norm.clamp_min(1e-6)).clamp_max(1.0)


def _mean_gate(alpha: Tensor, archive_end: Tensor | None) -> Tensor:
    if archive_end is None:
        return alpha.sum() / max(1, alpha.numel())
    keep = torch.arange(alpha.size(1), device=alpha.device) < archive_end[:, None]
    return alpha.masked_fill(~keep, 0).sum() / keep.sum().clamp_min(1)


def compute_aux_loss(
    r_query: Tensor, pages: Tensor, stats: dict[str, Tensor], public: PublicBatch,
    gold_pages: Tensor, *, page: int, lambda_final_ce: float = 1., lambda_pair: float = .5,
    lambda_qdiv: float = .2, lambda_sparse: float = .05, step: int = 1, warmup_steps: int = 50,
    target_alpha_min: float = .001, target_alpha_max: float = .08, sparse_ramp_steps: int = 150,
) -> tuple[Tensor, dict[str, float]]:
    """Apply supervision after routing, independently of the candidates the beam reached."""
    n, q, d = r_query.shape
    p = pages.size(1)
    zero = r_query.sum() * 0.
    ce = pair = qdiv = sparse = zero
    am = _mean_gate(stats["alpha_live"], public.archive_end)
    init = _mean_gate(stats["alpha_init"], public.archive_end)
    ramp = min(1., max(0., (step - warmup_steps) / max(1, sparse_ramp_steps)))
    if p:
        ends = (torch.arange(p, device=pages.device) + 1) * page
        limit = public.cut.minimum(public.archive_end[:, None])
        eligible = (ends <= limit[..., None]) & ~public.frozen.excluded[:, None, :p]
        scale = stats["log_scale"].float().exp().clamp(1., 64.)
        sim = (pages.float() @ r_query.float().mT).mT / d
        logits = scale * sim + stats["record_logit"].float()[:, None, :]
        logits = logits.masked_fill(~eligible, -torch.inf)
        gold = gold_pages.clamp(0, p - 1)
        valid = public.valid & (gold == gold_pages) & eligible.gather(2, gold[..., None]).squeeze(2)
        # Drop empty slates before softmax, including wholly padded minibatches.
        ce = F.cross_entropy(logits[valid], gold[valid], reduction="sum") / valid.sum().clamp_min(1)
        if n >= 2 and q > _LIVE:
            rows = torch.arange(n - n % 2, device=pages.device)
            other = rows ^ 1
            stale = gold[other, _LIVE]
            both = valid[rows, _LIVE] & valid[other, _LIVE] & eligible[rows, _LIVE, stale]
            rows = rows[both]
            margin = logits[rows, _LIVE, gold[rows, _LIVE]] - logits[rows, _LIVE, stale[both]]
            pair = F.softplus(1. - margin).sum() / max(1, rows.numel())
        if q > _CONTROL:
            keep = valid[:, _LIVE] & valid[:, _CONTROL]
            h = stats["q_hat"]
            cosine = F.cosine_similarity(h[:, _LIVE], h[:, _CONTROL], dim=-1)
            qdiv = (cosine.relu().square() * keep).sum() / keep.sum().clamp_min(1)
        if lambda_sparse:
            sparse = (F.relu(target_alpha_min - am) / target_alpha_min
                      + F.relu(am - target_alpha_max) / target_alpha_max)

    loss = (lambda_final_ce * ce + lambda_pair * pair + lambda_qdiv * qdiv
            + lambda_sparse * ramp * sparse)
    names = ("aux_ce", "aux_pair", "aux_qdiv", "aux_sparse", "mean_alpha_live", "mean_alpha_init")
    values = torch.stack((ce, pair, qdiv, sparse, am, init)).detach().tolist()
    return loss, dict(zip(names, values))


class KVBindHierEngine(nn.Module):
    """Bind lexical entities to addresses and read two independent prefix memories."""

    compute_aux_loss = staticmethod(compute_aux_loss)

    def __init__(
        self, input_dim: int, d_state: int = 64, page: int = 64, d_bind: int = 32,
        window: int = 16, chunk_size: int = 64, seed: int = 1, grad_checkpoint: bool = True,
    ):
        super().__init__()
        if min(input_dim, d_state, page, d_bind, window, chunk_size) < 1:
            raise ValueError("KVBind dimensions and chunk size must be positive")
        self.input_dim, self.d_state, self.page = input_dim, d_state, page
        self.d_bind, self.window = d_bind, window
        self.chunk_size, self.grad_checkpoint = chunk_size, grad_checkpoint
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            for name in ("W_ent", "W_addr"):
                self.register_buffer(name, nn.init.orthogonal_(torch.empty(d_state, input_dim)))
            self.bind_qk = nn.Linear(input_dim, 2 * d_bind, bias=False)
            self.bind_kk = nn.Linear(input_dim, 2 * d_bind, bias=False)
            self.bind_log_scale = nn.Parameter(torch.full((2, 1), math.log(4.)))
            self.rel_pos_bias = nn.Parameter(torch.zeros(2, window))
            self.gate_live = nn.Linear(input_dim, 1)
            self.gate_init = nn.Linear(input_dim, 1)
            self.q_pool = nn.Linear(input_dim, 1)
            self.shell_gate = nn.Linear(input_dim, 1)
            self.address_salience = nn.Linear(input_dim, 1)
            self.page_prior_net = nn.Linear(input_dim, 1)
            # Uniform attention and priors at step zero. The different shell
            # read weights give the two writers distinct gradients immediately.
            for layer in (self.gate_live, self.gate_init, self.q_pool, self.shell_gate,
                          self.address_salience, self.page_prior_net):
                nn.init.zeros_(layer.weight)
            nn.init.constant_(self.gate_live.bias, -3.)
            nn.init.constant_(self.gate_init.bias, -3.)
            nn.init.constant_(self.shell_gate.bias, -2.)
            nn.init.constant_(self.page_prior_net.bias, -1.)
            self.log_scale = nn.Parameter(torch.tensor(math.log(10.)))

    def _streams(self, packed: Tensor) -> tuple[Tensor, Tensor]:
        def rms(x):
            x = x.float()
            return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)

        h12, h0 = packed.split(self.input_dim, -1)
        return rms(h12), rms(h0)

    def _bind(self, h12: Tensor, h0: Tensor) -> tuple[Tensor, Tensor]:
        """Attend independently over [t-window+1, t] for the two lexical values."""
        w, length = self.window, h12.size(1)
        if not length:
            return F.linear(h0, self.W_ent), F.linear(h0, self.W_addr)

        # A block of W queries needs just 2W-1 source tokens. Batched
        # matrix products avoid materializing a [N,T,2,D,W] tensor.
        pad = -length % w

        def sources(x):
            x = F.pad(x.transpose(1, 2), (0, 0, w - 1, pad))
            return x.unfold(2, 2 * w - 1, w).transpose(-1, -2)

        q = F.normalize(self.bind_qk(h12).unflatten(-1, (2, self.d_bind)), dim=-1)
        k = F.normalize(self.bind_kk(h12).unflatten(-1, (2, self.d_bind)), dim=-1)
        q = F.pad(q.transpose(1, 2), (0, 0, 0, pad)).unflatten(2, (-1, w))
        scores = (q @ sources(k).mT) * self.bind_log_scale.exp().clamp(1., 12.)[:, None, None]
        col = torch.arange(2 * w - 1, device=h12.device)
        relative = col - torch.arange(w, device=h12.device)[:, None]
        bias = self.rel_pos_bias[:, relative.clamp(0, w - 1)]
        first = torch.arange(0, length, w, device=h12.device)
        valid = (relative >= 0) & (relative < w) & (first[:, None, None] + col >= w - 1)
        weights = (scores + bias[:, None]).masked_fill(~valid, -torch.inf).softmax(-1)
        values = torch.stack((F.linear(h0, self.W_ent), F.linear(h0, self.W_addr)), 2)
        bound = (weights @ sources(values)).flatten(2, 3)[:, :, :length]
        return bound.unbind(1)

    @staticmethod
    def _write_chunk(memory: Tensor, keys: Tensor, values: Tensor, gates: Tensor) -> Tensor:
        # Broadcast the shared keys and values over the two independently gated shells.
        return mode_w_chunk_wy(memory, keys[:, None].mT, values[:, None].mT, gates)

    def _scan(self, keys: Tensor, values: Tensor, gates: Tensor, cut: Tensor) -> Tensor:
        """Probe exact exclusive prefixes without changing the continuing chunk boundaries."""
        n, length, d = keys.shape
        positions = cut.tolist()
        cuts = sorted({t for row in positions for t in row})
        if cuts[0] < 0 or cuts[-1] > length:
            raise ValueError("R6 cuts must be exclusive prefixes of the writer")

        def advance(state, start, end):
            args = state, keys[:, start:end], values[:, start:end], gates[:, :, start:end]
            if self.grad_checkpoint and self.training and torch.is_grad_enabled():
                return checkpoint(self._write_chunk, *args, use_reentrant=False, preserve_rng_state=False)
            return self._write_chunk(*args)

        memory = keys.new_zeros(n, 2, d, d)
        snapshots = {0: memory}
        for start in range(0, cuts[-1], self.chunk_size):
            end = min(start + self.chunk_size, cuts[-1])
            for t in cuts:
                if start < t < end:
                    snapshots[t] = advance(memory, start, t)
            memory = advance(memory, start, end)
            if end in cuts:
                snapshots[end] = memory
        return torch.stack([torch.stack([snapshots[t][i] for t in row])
                            for i, row in enumerate(positions)])

    def _questions(self, packed: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
        h12, h0 = self._streams(packed.masked_fill(~valid[..., None], 0.))
        logits = self.q_pool(h12).squeeze(-1).masked_fill(~valid, -torch.inf)
        weights = logits.masked_fill(~valid.any(-1, keepdim=True), 0.).softmax(-1)
        pooled = (weights[..., None] * h0).sum(-2)
        q_hat, _ = signed_norm(F.linear(pooled, self.W_ent))
        mean = h12.sum(-2) / valid.sum(-1, keepdim=True).clamp_min(1)
        return q_hat, self.shell_gate(mean).sigmoid()

    def _pages(self, neutral: Tensor, archive_end: Tensor | None) -> tuple[Tensor, Tensor]:
        length = neutral.size(1)
        if archive_end is not None:
            length = min(length, int(archive_end.max()))
        p = length // self.page
        h12, h0 = self._streams(neutral[:, :p * self.page].unflatten(1, (p, self.page)))
        tok, _ = signed_norm(F.linear(h0, self.W_addr))
        salience = self.address_salience(h12).squeeze(-1).float().softmax(-1)
        direction = F.normalize((salience[..., None] * tok).sum(-2), dim=-1, eps=1e-4)
        prior = self.page_prior_net(h12).squeeze(-1).float()
        logit = .25 * torch.logsumexp(prior / .25, dim=-1)
        return logit.sigmoid()[..., None] * direction * math.sqrt(self.d_state), logit

    def forward(self, public: PublicBatch) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        streams = public.frozen
        if streams is None:
            raise ValueError("KVBindHierEngine requires frozen streams")
        with torch.autocast(device_type=streams.writer.device.type, enabled=False):
            h12, h0 = self._streams(streams.writer)
            k, v = self._bind(h12, h0)
            keys, valid_k = signed_norm(k)
            values, valid_v = signed_norm(v)
            valid = valid_k & valid_v
            live = self.gate_live(h12).squeeze(-1).sigmoid().masked_fill(~valid, 0.)
            init = self.gate_init(h12).squeeze(-1).sigmoid().masked_fill(~valid, 0.)
            cut = public.cut.masked_fill(~public.valid, 0)
            state = self._scan(keys, values, torch.stack((live, init), 1), cut)
            q_hat, shell_w = self._questions(streams.questions, streams.question_valid & public.valid[..., None])
            read_live, read_init = (state @ q_hat[..., None, :, None]).squeeze(-1).unbind(2)
            raw = (1. - shell_w) * read_live + shell_w * read_init
            capped = raw * (2. / raw.norm(dim=-1, keepdim=True).clamp_min(2.))
            pages, logit = self._pages(streams.neutral_address, public.archive_end)
            stats = dict(q_hat=q_hat, alpha_live=live, alpha_init=init,
                         record_logit=logit, log_scale=self.log_scale,
                         mean_alpha_live=_mean_gate(live.detach(), public.archive_end),
                         mean_alpha_init=_mean_gate(init.detach(), public.archive_end))
            return capped * math.sqrt(self.d_state), pages, stats
