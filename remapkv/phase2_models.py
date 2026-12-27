"""Phase II raw-token models. All recurrent matrices store value by key.

The optional positions argument only selects output rows. In particular the
entire stream is processed causally by block 1 even for a single output row.
For an interchange, adjacent rows are donors for each other. The host keeps
its own probes, archive, and all other paths to the selected output rows.
"""

import hashlib
import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import triton_scans
from .core import (
    deadzone_gate, frobenius_project, gdn_write_gate, gram_support_cholesky,
    guarded_directional_innovation, mode_w_chunk_wy, signed_norm,
)
from .phase2_benchmark import (
    ALIAS_START, BYTE_START, FILLER_START, ID_START, PAD, PAGE_SIZE, REC_OPEN, REC_SEP,
    REL_START, VOCAB_SIZE,
)


ARMS = {
    "A0": "nsa_only", "A1": "parallel_gdn_nsa", "A2": "lansa_gdn_nsa",
    "A3": "residual_remap", "A4": "remapkv", "A7": "slot_resolver",
}


def _donor(x: Tensor) -> Tensor:
    return x.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)


def gdn_chunk_wy(state, q, k, v, decay, beta, *, extra_probe=None):
    """Gated DeltaNet (arXiv 2412.06464, Eq. 10), row-major token blocks.

    S_i = a_i S_{i-1} + e_i k_i^T, e_i = beta_i (v_i - a_i S_{i-1} k_i).
    The chronological upper triangle has entries <k_j,k_i> prod_{j<u<=i} a_u
    for j<i, scaled by beta_i. Solve its transpose for row-major errors.
    """
    if k.size(-2) == 1:
        damped = state * decay.unsqueeze(-1)
        error = beta.unsqueeze(-1) * (v - k @ damped.mT)
        state = damped + error.mT @ k
        if extra_probe is not None:
            return state, q @ state.mT, extra_probe @ state.mT, state.unsqueeze(-3)
        return state, q @ state.mT
    log_prefix = decay.log().cumsum(-1)
    prefix = log_prefix.exp().unsqueeze(-1)
    ratios = (log_prefix.unsqueeze(-1) - log_prefix.unsqueeze(-2)).tril().exp().tril()
    upper = ((k @ k.mT) * ratios).tril(-1).mT * beta.unsqueeze(-2)
    rhs = (v - prefix * (k @ state.mT)) * beta.unsqueeze(-1)
    errors = torch.linalg.solve_triangular(upper.mT, rhs, upper=False, unitriangular=True)
    def read(probe):
        return prefix * (probe @ state.mT) + ((probe @ k.mT) * ratios) @ errors

    last = state * prefix[..., -1:, :] + errors.mT @ (k * ratios[..., -1, :, None])
    if extra_probe is not None:
        # Materialize just this chunk for interchange diagnostics. Each row
        # reads the state after its own write, unlike Mode W's incoming M.
        states = state.unsqueeze(-3) * prefix.unsqueeze(-1)
        states = states + errors.mT.unsqueeze(-3) @ (k.unsqueeze(-3) * ratios.unsqueeze(-1))
        return last, read(q), read(extra_probe), states
    return last, read(q)


class RecurrentCache(NamedTuple):
    state: tuple[Tensor, ...]
    conv_history: tuple[Tensor, Tensor]
    pending: tuple[Tensor, ...]  # K, V, alpha, Cholesky until the next W boundary


class RecurrentMixer(nn.Module):
    """All three memory types see the same causal seven-token receptive field."""

    def __init__(self, arm, width, heads, chunk_size, *, full_admission: bool = True,
                 use_read_norm: bool = True, gdn_deadzone: bool = False):
        super().__init__()
        if gdn_deadzone and arm != "A2":
            raise ValueError("GDN deadzone requires A2")
        self.gdn_deadzone = gdn_deadzone
        self.heads, self.dim, self.chunk = heads, width // heads, chunk_size
        self.full_admission, self.use_read_norm = full_admission, use_read_norm
        self.register_buffer("_eye", torch.eye(self.dim), persistent=False)
        self.register_buffer("_chunk_eye", torch.eye(self.chunk), persistent=False)
        self.editable = arm in ("A3", "A4")
        self.slots = arm == "A7"
        self.conv = nn.Conv1d(width, width, kernel_size=4, groups=width)
        # The lagged short-convolution feature sees both modality tokens when
        # the current feature sees alias, relation, and both record components.
        self.lag = nn.Parameter(torch.randn(width) / math.sqrt(2))
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.gamma = nn.Linear(width, 1)
        if use_read_norm:
            self.read_norm = nn.RMSNorm(self.dim)
        if self.editable:
            if full_admission:
                self.admission_ctx = nn.Linear(width, width)
                self.admission_stats = nn.Linear(3, self.dim, bias=False)
                self.admission_out = nn.Linear(self.dim, 1)
            else:
                self.admission = nn.Sequential(
                    nn.Linear(self.dim + 3, self.dim), nn.SiLU(), nn.Linear(self.dim, 1)
                )
        else:
            self.write = nn.Linear(width, heads)
            if self.slots:
                nn.init.constant_(self.write.bias, -4.5)
                self.slot_logits = nn.Linear(width, width)
            else:
                nn.init.constant_(self.write.bias, -2.0)
                self.decay = nn.Linear(width, heads)
                # Stratify across heads so every seed starts with both slow
                # and medium horizons. Initial a_t ranges from 0.99863 to 0.99995.
                self.log_rate = nn.Parameter(torch.linspace(-10.3, -7.0, heads))
                nn.init.zeros_(self.decay.weight)
                nn.init.constant_(self.decay.bias, math.log(math.expm1(1.5)))

    def project_read(self, r, gain=1.0):
        """Project [batch, time, head, dim] reads into the model width.

        The exact fixed-gain rank-one argument applies only with read
        normalization disabled. RMSNorm depends on the original read.
        """
        if self.use_read_norm:
            r = self.read_norm(r)
        return self.out(gain * r.flatten(-2))

    @staticmethod
    def _state_diff(states):
        """L2 distance over heads and both axes of each transplanted state."""
        states = states.detach()
        return torch.linalg.vector_norm(states - _donor(states), dim=(1, -2, -1))

    def _context(self, x, history):
        if history is None:
            past = lagged = x.new_zeros(x.size(0), 3, x.size(2))
        else:
            past, lagged = history
        padded = torch.cat((past, x), dim=1)
        y = F.silu(self.conv(padded.transpose(1, 2)).transpose(1, 2))
        saved = torch.cat((lagged, y), dim=1)
        return y + self.lag * saved[:, :-3], (padded[:, -3:].clone(), saved[:, -3:].clone())

    def _commit(self, M, G, k, v, alpha):
        """Mode W at zero decay and rho=1, with a reusable triangular identity."""
        upper = (k @ k.mT).triu(1)
        lower = self._chunk_eye.to(k) + alpha.unsqueeze(-1) * upper.mT
        rhs = (v.mT - M @ k.mT) * alpha.unsqueeze(-2)
        e = torch.linalg.solve_triangular(lower, rhs.mT, upper=False, unitriangular=True)
        noop = (alpha == 0).all(-1)[..., None, None]
        M = torch.where(noop, M, M + e.mT @ k)
        G = torch.where(noop, G, G + (k.mT * alpha.unsqueeze(-2)) @ k)
        return frobenius_project(M, 16.), G

    def _editable_chunk(self, state, q, k, v, x, swap, pending, *, eligibility=None):
        # Read-before-write with gates fixed by the incoming state. C=1 is
        # Mode S. Never use the mean of future gates in a current read.
        M, G = state
        if eligibility is None:
            k, good_k = signed_norm(k)
            v, good_v = signed_norm(v)
        else:
            good_k, good_v = eligibility
        read = q @ M.mT
        # G controls writes but the query consumes M alone.
        other = None
        if swap:
            other = q @ _donor(M).mT, self._state_diff(M)[:, None].expand(-1, q.size(-2))
        if pending:
            factor = pending[3]
        else:
            eye = self._eye
            if eye.dtype != G.dtype or eye.device != G.device:
                eye = eye.to(G)
            factor = torch.linalg.cholesky_ex((G + G.mT) * 0.5 + eye).L
        if k.is_cuda and torch.is_grad_enabled():
            # Match the core's asynchronous CUDA inference solve during
            # training as well. cholesky_solve synchronizes every chunk.
            y = torch.linalg.solve_triangular(factor, k.mT, upper=False)
            y = torch.linalg.solve_triangular(factor.mT, y, upper=True)
            norm_sq = k.square().sum(-1)
            support = (norm_sq - (k * y.mT).sum(-1)).clamp_min(0).minimum(norm_sq)
        else:
            support = gram_support_cholesky(G, k.mT, L_chol=factor)
        prediction = k @ M.mT
        innovation = guarded_directional_innovation(prediction, v)
        stats = torch.stack((support, prediction.norm(dim=-1), innovation), -1)
        if self.full_admission:
            logits = self.admission_out(F.silu(x + self.admission_stats(stats))).squeeze(-1)
        else:
            logits = self.admission(torch.cat((x, stats), -1)).squeeze(-1)
        alpha = deadzone_gate(logits, tau=0.4, valid_k=good_k, valid_v=good_v)
        if pending:
            k = torch.cat((pending[0], k), -2)
            v = torch.cat((pending[1], v), -2)
            alpha = torch.cat((pending[2], alpha), -1)
        if k.size(-2) == self.chunk:
            if q.size(-2) == 1:
                state = mode_w_chunk_wy(M, G, k.mT, v.mT, alpha, max_frob_norm=16.0)
            else:
                state = self._commit(M, G, k, v, alpha)
            pending = ()
        else:
            pending = (k, v, alpha, factor)
        return state, read, logits, other, pending

    def _slots_chunk(self, state, q, k, v, logits, slot_logits, swap):
        # The assignment is content-dependent and shared by keys and values.
        # S_i = (1-w_i) S_{i-1} + w_i [k_i,v_i]. Expand the diagonal affine
        # recurrence in log space, without dividing by small prefix products.
        w = logits.sigmoid().unsqueeze(-1) * slot_logits.softmax(-1)
        log_keep = torch.log1p(-w.clamp_max(1 - 1e-7)).transpose(-1, -2).cumsum(-1)
        retention = (log_keep.unsqueeze(-1) - log_keep.unsqueeze(-2)).tril().exp().tril()
        terms = retention * w.transpose(-1, -2).unsqueeze(-2)
        kv = torch.cat((k, v), -1)
        slots = (terms @ kv.unsqueeze(-3)).transpose(-3, -2)
        slots = slots + log_keep.exp().transpose(-1, -2).unsqueeze(-1) * state[0].unsqueeze(-3)

        def read(table):
            keys, values = table.chunk(2, -1)
            scores = (q.unsqueeze(-2) @ keys.mT) * math.sqrt(self.dim)
            return (scores.softmax(-1) @ values).squeeze(-2)

        other = (read(_donor(slots)), self._state_diff(slots)) if swap else None
        return (slots[..., -1, :, :].clone(),), read(slots), logits, other, ()

    def _scan(self, state, features, swap=False, pending=()):
        q, k, v, context, *gates = features
        reads, events, transplants, distances = [], [], [], []
        start = 0
        while start < q.size(-2):
            room = self.chunk - (pending[0].size(-2) if pending else 0)
            sl = slice(start, start + room)
            start += room
            qi, ki, vi = (t[..., sl, :] for t in (q, k, v))
            if self.editable:
                state, r, logit, donor, pending = self._editable_chunk(
                    state, qi, ki, vi, context[..., sl, :], swap, pending,
                    eligibility=tuple(t[..., sl] for t in gates) if gates else None,
                )
            elif self.slots:
                state, r, logit, donor, pending = self._slots_chunk(
                    state, qi, ki, vi, gates[0][..., sl], gates[1][..., sl, :], swap
                )
            else:
                logit, a = gates[0][..., sl], gates[1][..., sl]
                args = ki, vi, a, gdn_write_gate(logit, gdn_deadzone=self.gdn_deadzone)
                if swap:
                    # Query the donor trajectory with the *host* probes.
                    last, r, replay, states = gdn_chunk_wy(state[0], qi, *args, extra_probe=_donor(qi))
                    donor = _donor(replay), self._state_diff(states)
                else:
                    last, r = gdn_chunk_wy(state[0], qi, *args)
                state = (last,)
            reads.append(r)
            events.append(logit)
            if swap:
                transplants.append(donor[0])
                distances.append(donor[1])
        transfer = (torch.cat(transplants, -2), torch.cat(distances, -1)) if swap else None
        return (state, torch.cat(reads, -2), torch.cat(events, -1),
                transfer, pending)

    def _fused_scan(self, state, features, swap):
        """One full sequence per head. Return None to use the chunk reference."""
        b, h, length, d = features[0].shape
        q, k, v = (t.flatten(0, 1) for t in features[:3])
        initial = tuple(t.flatten(0, 1) for t in state)
        transfer = None
        if self.editable:
            if not self.full_admission:
                return None
            context, good_k, good_v = features[3:]
            valid = (good_k & good_v).flatten(0, 1)
            result = triton_scans.editable_chunk_scan(
                *initial, q, k, v, valid, context.flatten(0, 1), self.admission_stats.weight,
                self.admission_out.weight, self.admission_out.bias, C=self.chunk,
                return_M_history=swap)
            if result is None:
                return None
            m, g, read, logits, history = result
            updated = m, g
            if swap:
                boundaries = history.unflatten(0, (b, h))
                probes = q.view(b, h, -1, self.chunk, d)
                donor = (probes @ _donor(boundaries).mT).flatten(2, 3)
                distance = self._state_diff(boundaries).repeat_interleave(self.chunk, dim=1)
                # Preserve exact null interventions across different matmul reductions.
                same = distance[:, None, :, None] == 0
                transfer = torch.where(same, read.view_as(donor), donor), distance
        else:
            logits, control = (t.flatten(0, 1) for t in features[4:])
            heads = h if swap else 0
            if self.slots:
                weights = logits.sigmoid().unsqueeze(-1) * control.softmax(-1)
                result = triton_scans.slots_chunk_scan(
                    *initial[0].chunk(2, -1), q, k, v, weights, C=self.chunk, swap_heads=heads)
                if result is None:
                    return None
                sk, sv, read, donor, distance2 = result
                updated = (torch.cat((sk, sv), -1),)
            else:
                beta = gdn_write_gate(logits, gdn_deadzone=self.gdn_deadzone)
                result = triton_scans.gdn_chunk_scan(
                    initial[0], q, k, v, control, beta, C=self.chunk, swap_heads=heads)
                if result is None:
                    return None
                last, read, donor, distance2 = result
                updated = (last,)
            if swap:
                transfer = donor.view(b, h, length, d), distance2.view(b, h, length).sum(1).sqrt()
        return (tuple(t.unflatten(0, (b, h)) for t in updated),
                read.view(b, h, length, d), logits.view(b, h, length), transfer, ())

    def forward(self, x, swap=False, cache=None):
        b, length, width = x.shape
        context, history = self._context(x, None if cache is None else cache.conv_history)
        def heads(t):
            return t.reshape(b, length, self.heads, self.dim).transpose(1, 2)

        q, k, v = map(heads, self.qkv(context).chunk(3, -1))
        q = signed_norm(q.float())[0]
        # Project the full context once for all tokens, outside the chunk scan.
        admission = self.admission_ctx(context) if self.editable and self.full_admission else context
        features = [q, k.float(), v.float(), heads(admission.float())]
        if self.editable and length > 1:
            features[1], good_k = signed_norm(features[1])
            features[2], good_v = signed_norm(features[2])
            features.extend((good_k, good_v))
        elif not self.editable:
            features[1] = signed_norm(features[1])[0]
            features.append(self.write(context).float().transpose(1, 2))
            if self.slots:
                features.append(heads(self.slot_logits(context).float()))
            else:
                rate = self.log_rate.exp() * F.softplus(self.decay(context).float())
                features.append(torch.exp(-rate).clamp(1e-6, 1 - 1e-7).transpose(1, 2))

        if cache is None:
            blank = q.new_zeros((b, self.heads, self.dim, self.dim))
            if self.editable:
                state = (blank, blank)
            elif self.slots:
                state = (torch.cat((blank, blank), -1),)
            else:
                state = (blank,)
            pending = ()
        else:
            state, _, pending = cache
        with torch.autocast(device_type=x.device.type, enabled=False):
            result = None
            if (length > 1 and not pending and x.dtype == k.dtype == torch.float32
                    and not (swap and torch.is_grad_enabled())
                    and triton_scans.supported(
                        q, self.chunk,
                        allow_unit=self.editable and not swap and not torch.is_grad_enabled())):
                result = self._fused_scan(state, features, swap)
            if result is None:
                result = self._reference_scan(state, features, swap, pending)
            state, reads, events, other, pending = result
        gamma = self.gamma(context).sigmoid()

        def project(reads):
            return self.project_read(reads.transpose(1, 2), gamma)

        transfer = (project(other[0]), other[1]) if swap else None
        return (project(reads), events.transpose(1, 2),
                transfer, RecurrentCache(state, history, pending))

    def _reference_scan(self, state, features, swap, pending):
        b, _, length, _ = features[0].shape
        # Only the eager reference needs checkpointing at 16K.
        span = 16 * self.chunk
        pieces, events, transfers, distances = [], [], [], []
        for start in range(0, length, span):
            block = tuple(t[:, :, start:start+span] for t in features)
            if torch.is_grad_enabled() and (length > 4096 or b > 8) and not swap and not pending:
                result = checkpoint(self._scan, state, block, use_reentrant=False,
                                    preserve_rng_state=False)
            else:
                result = self._scan(state, block, swap, pending)
            state, r, logits, other, pending = result
            pieces.append(r)
            events.append(logits)
            if swap:
                transfers.append(other[0])
                distances.append(other[1])
        transfer = (torch.cat(transfers, -2), torch.cat(distances, -1)) if swap else None
        return state, torch.cat(pieces, -2), torch.cat(events, -1), transfer, pending


class FeedForward(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.RMSNorm(d), nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))

    def forward(self, x):
        return x + self.net(x)


class HistoricalKV(NamedTuple):
    """Interchange only visible history, with a separate end for each query."""
    host: tuple[Tensor, Tensor]
    cut: Tensor
    host_output: Tensor
    changed: Tensor


class LocalRoPE(nn.Module):
    """Windowed causal attention with bounded, overlapping KV tiles."""

    def __init__(self, width, heads, window):
        super().__init__()
        self.heads, self.dim, self.window = heads, width // heads, window
        self.query = nn.Linear(width, width, bias=False)
        self.kv = nn.Linear(width, 2 * width, bias=False)
        self.register_buffer("freq", 10000 ** (-torch.arange(0, self.dim, 2).float() / self.dim))

    def _rotate(self, x, positions):
        phase = (positions[:, None] * self.freq).to(x.dtype)
        c, s = phase.cos(), phase.sin()
        x1, x2 = x.chunk(2, -1)
        return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)

    def _split(self, x):
        return x.unflatten(-1, (self.heads, self.dim)).transpose(1, 2)

    def keys_values(self, x, positions):
        k, v = self.kv(x).chunk(2, -1)
        return self._rotate(self._split(k), positions), self._split(v)

    def _windows(self, q, positions, kv, cut=None, *, return_attention=False):
        index = positions[:, None] - torch.arange(self.window-1, -1, -1, device=q.device)
        safe = index.clamp_min(0)
        k, v = (bank[:, :, safe] for bank in kv)
        if cut is not None:
            # A token may be the host's own self-KV at one output and donor
            # history at a later output in the same forward pass.
            mask = (index >= cut[:, None, None]) & (index < positions[:, None])
            k, v = (torch.where(mask[:, None, :, :, None], _donor(t), t) for t in (k, v))
        score = (q.unsqueeze(-2) @ k.mT) / math.sqrt(self.dim)
        weight = score.squeeze(-2).masked_fill(index < 0, -torch.inf).softmax(-1)
        output = (weight.unsqueeze(-2) @ v).squeeze(-2)
        return (output, weight.transpose(1, 2)) if return_attention else output

    def forward(self, x, positions, kv, *, full=False, decode=False, return_attention=False):
        q = self._rotate(self._split(self.query(x)), positions)
        if return_attention:
            if full or decode or isinstance(kv, HistoricalKV):
                raise ValueError("Local attention weights require selected, unswapped query rows")
            y, weights = self._windows(q, positions, kv, return_attention=True)
            return y.transpose(1, 2).flatten(-2), weights
        if isinstance(kv, HistoricalKV):
            parts = [self._windows(z, p, kv.host, kv.cut)
                     for z, p in zip(q.split(128, 2), positions.split(128))]
            swapped = torch.cat(parts, 2).transpose(1, 2).flatten(-2)
            # Full-sequence SDPA and explicit windows can round differently.
            # Reuse unchanged host rows to keep null effects exactly zero.
            return torch.where(kv.changed[..., None], swapped, kv.host_output)
        k, v = kv
        if decode:
            y = F.scaled_dot_product_attention(q, k, v)
        elif full:
            # Overlap only along the time dimension. No L by L masks.
            b, h, t, d = q.shape
            c = min(128, t)
            extra = (-t) % c
            left = self.window - 1
            groups = (t + extra) // c

            def tile(z, pad):
                padded = F.pad(z, (0, 0, pad, extra))
                windows = padded.unfold(2, pad+c, c).movedim(-1, -2)
                return windows.transpose(1, 2).reshape(b*groups, h, pad+c, d)

            row = torch.arange(c, device=x.device)[:, None]
            col = torch.arange(c+left, device=x.device)
            valid = (col >= row) & (col <= row+left)
            mask = valid & (col >= left - c*torch.arange(groups, device=x.device)[:, None, None])
            mask = mask.repeat(b, 1, 1)[:, None]
            y = F.scaled_dot_product_attention(tile(q, 0), tile(k, left), tile(v, left), mask)
            y = y.view(b, groups, h, c, d).transpose(1, 2).flatten(2, 3)[:, :, :t]
        else:
            y = self._windows(q, positions, kv)
        return y.transpose(1, 2).flatten(-2)


class LocalBlock(nn.Module):
    def __init__(self, width, heads, window, hidden):
        super().__init__()
        self.norm = nn.RMSNorm(width)
        self.attn = LocalRoPE(width, heads, window)
        self.mix = nn.Linear(width, width, bias=False)
        self.ffn = FeedForward(width, hidden)

    def forward(self, x, positions, cache=None):
        z = self.norm(x)
        kv = self.attn.keys_values(z, positions)
        if cache is not None:
            kv = tuple(torch.cat((a, b), 2) for a, b in zip(cache, kv))
        y = self.attn(z, positions, kv, full=True, decode=cache is not None)
        return self.ffn(x + self.mix(y)), _tail(kv, self.attn.window)


def _tail(kv, window):
    return tuple(t[:, :, max(0, t.size(2) - window + 1):].clone() for t in kv)


class Archive(NamedTuple):
    addresses: Tensor
    keys: Tensor
    values: Tensor


class NoPESparseRemotePlusLocalAttention(nn.Module):
    """One semantic page lookup per token, shared by all heads."""

    def __init__(self, width, heads, window, page_size):
        super().__init__()
        self.width, self.heads, self.page_size = width, heads, page_size
        self.local = LocalRoPE(width, heads, window)
        self.remote_q = nn.Linear(width, width, bias=False)
        self.semantic_kv = nn.Linear(width, 2 * width, bias=False)
        # Learn within-record roles even when block 1 leaves token embeddings
        # pointwise. No role, ID or byte position is specified by an oracle.
        self.role = nn.Parameter(torch.randn(page_size, width))
        self.pool = nn.Parameter(torch.randn(page_size, width) / math.sqrt(page_size))
        self.address = nn.Linear(width, width, bias=False)
        d = width // heads
        self.fuse = nn.Parameter(torch.randn(heads, 2*d, d) / math.sqrt(2*d))
        self.mix = nn.Linear(width, width, bias=False)

    def archive(self, x, pages, masked_embeddings):
        """Only the fine reader sees contextual representations and byte tokens."""
        pages_x = x[:, :pages*self.page_size].unflatten(1, (pages, self.page_size))
        k, v = self.semantic_kv(pages_x).chunk(2, -1)
        local = masked_embeddings[:, :pages*self.page_size].unflatten(1, (pages, self.page_size))
        a = self.address((local * self.pool).sum(dim=2))
        # A view into the joint projection would also retain the unshifted K.
        return Archive(a, k + self.role, v.contiguous())

    def _remote(self, q, archive, pos, oracle_pages=None, soft_routing=False, *,
                return_attention=False):
        a, k, v = archive
        scores = (q @ a.mT) / math.sqrt(self.width)
        # A page first becomes available on its final token. Before the
        # first complete record the remote branch returns exactly zero.
        ends = (torch.arange(a.size(1), device=q.device) + 1) * self.page_size
        scores = scores.masked_fill(pos[:, None] + 1 < ends, torch.finfo(scores.dtype).min)
        choice = scores.argmax(-1) if oracle_pages is None else oracle_pages
        batch = torch.arange(q.size(0), device=q.device)[:, None]

        def split(bank):
            if soft_routing:
                return bank.unflatten(-1, (self.heads, -1)).transpose(2, 3)[:, None]
            return bank[batch, choice].unflatten(-1, (self.heads, -1)).transpose(2, 3)

        query = q.unflatten(-1, (self.heads, -1)).unsqueeze(-2)
        if soft_routing:
            query = query.unsqueeze(2)
        logits = (query @ split(k).mT) / math.sqrt(query.size(-1))
        remote = (logits.softmax(-1) @ split(v)).squeeze(-2).flatten(-2)
        if soft_routing:
            # Training relaxation only. Mix independently attended pages, so
            # its one-hot limit is exactly the deployed single-page reader.
            remote = (scores.softmax(-1).unsqueeze(-1) * remote).sum(2)
        return (scores, remote.masked_fill((pos + 1 < self.page_size)[:, None], 0),
                logits.squeeze(-2) if oracle_pages is not None or return_attention else None)

    def combine(self, local, remote):
        features = torch.cat([t.unflatten(-1, (self.heads, -1)) for t in (local, remote)], -1)
        mixed = torch.einsum("bthd,hdf->bthf", features, self.fuse)
        return self.mix(mixed.flatten(-2))

    def forward(self, x, positions, kv, archive, correction=None, *, full=False, decode=False,
                oracle_pages=None, soft_routing=False, return_local_attention=False,
                local_query=None):
        if soft_routing and (not self.training or oracle_pages is not None):
            raise ValueError("Soft routing requires training with no oracle")
        if oracle_pages is not None:
            if oracle_pages.shape != x.shape[:2] or (
                (oracle_pages < 0) | (oracle_pages >= archive.addresses.size(1))
                | ((oracle_pages + 1) * self.page_size > positions + 1)
            ).any():
                raise ValueError("Oracle pages must be complete and visible at each query")
        local = self.local(x if local_query is None else local_query, positions, kv,
                           full=full, decode=decode,
                           return_attention=return_local_attention)
        if return_local_attention:
            local, weights = local
        q = self.remote_q(x)
        if correction is not None:
            q = q + correction
        parts = []
        for i, (query, pos) in enumerate(zip(q.split(256, 1), positions.split(256))):
            pages = None if oracle_pages is None else oracle_pages[:, 256*i:256*(i+1)]
            if q.size(1) > 4096 and torch.is_grad_enabled():
                parts.append(checkpoint(self._remote, query, archive, pos, pages, soft_routing,
                                        use_reentrant=False, preserve_rng_state=False))
            else:
                parts.append(self._remote(query, archive, pos, pages, soft_routing))
        if len(parts) == 1:
            # Keep the actual logits used by the soft path available for
            # inspecting task-loss gradients on selected query rows.
            scores, remote, _ = parts[0]
        else:
            scores, remote = (torch.cat([part[i] for part in parts], 1) for i in (0, 1))
        result = self.combine(local, remote), scores, local
        if oracle_pages is not None:
            result = (*result, torch.cat([part[2] for part in parts], 1))
        return (*result, weights) if return_local_attention else result


class Phase2Output(NamedTuple):
    payload_logits: Tensor
    route_logits: Tensor
    local_logits: Tensor | None
    event_logits: Tensor | None
    addresses: Tensor
    correction: Tensor | None
    local_output: Tensor
    intervention_input_l2_diff: Tensor  # [batch, query], zero for the host
    oracle_attention_logits: Tensor | None = None
    query_context: Tensor | None = None  # Detached x + delta at query rows, or x for CVA-clean


@dataclass
class DecodeCache:
    length: int
    local: list[tuple[Tensor, Tensor]]
    recurrent: RecurrentCache | None
    reader_kv: tuple[Tensor, Tensor]
    archive: Archive


SHARED_READER_PREFIXES = ("embedding.", "second_norm.", "reader.", "second_ffn.", "final.", "payload.")
_LOCAL_HEAD_KEYS = {"local_head.weight", "local_head.bias"}


def shared_reader_state_dict(model):
    """Snapshot shared modules and buffers, including the optional Stage C1B head."""
    return {name: tensor.detach().to("cpu", copy=True) for name, tensor in model.state_dict().items()
            if name.startswith(SHARED_READER_PREFIXES) or name in _LOCAL_HEAD_KEYS}


def shared_reader_sha256(state):
    """Hash tensor names, dtypes, shapes and raw bytes in deterministic key order."""
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(f"{name} {tensor.dtype} {tuple(tensor.shape)}\n".encode())
        digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def load_shared_reader_state_dict(model, state):
    """Reject missing, extra or incompatible entries before changing any weights."""
    # A C1 checkpoint leaves an existing local head at its seeded initialization.
    local = not _LOCAL_HEAD_KEYS.isdisjoint(state)
    target = {name: t for name, t in model.state_dict().items()
              if name.startswith(SHARED_READER_PREFIXES) or (local and name in _LOCAL_HEAD_KEYS)}
    if state.keys() != target.keys():
        raise ValueError("Expected exactly the shared reader state keys")
    for name, t in target.items():
        if state[name].shape != t.shape or state[name].dtype != t.dtype:
            raise ValueError(f"Incompatible shared reader tensor {name}")
    expected = shared_reader_sha256(state)
    model.load_state_dict(state, strict=False)
    if shared_reader_sha256(target) != expected:
        raise RuntimeError("Shared reader state failed post-load verification")
    return expected


class _SharedReader(nn.Module):
    """Initialize the common modules in the same order for every paired seed."""

    def __init__(self, d_model, n_heads, ffn_hidden, local_window, page_size):
        super().__init__()
        self.heads, self.width = n_heads, d_model
        self.window, self.page_size = local_window, page_size
        self.embedding = nn.Embedding(512, d_model)
        self.second_norm = nn.RMSNorm(d_model)
        self.reader = NoPESparseRemotePlusLocalAttention(d_model, n_heads, local_window, page_size)
        self.second_ffn = FeedForward(d_model, ffn_hidden)
        self.final = nn.RMSNorm(d_model)
        self.payload = nn.Linear(d_model, 4*256)

    def _embed(self, tokens, pages):
        # Mask before any contextualization. Raw prefix bytes have just one
        # consumer, the semantic fine KV in _archive.
        end = pages * self.page_size
        prefix = tokens[:, :end]
        safe = prefix.masked_fill(prefix >= BYTE_START, PAD)
        x = self.embedding(torch.cat((safe, tokens[:, end:]), 1))
        return x, prefix, x[:, :end]

    def _archive(self, prefix, z, pages, masked_embeddings):
        fine = torch.where((prefix >= BYTE_START).unsqueeze(-1),
                           self.embedding(prefix), z[:, :prefix.size(1)])
        return self.reader.archive(fine, pages, masked_embeddings)


class StandaloneCopyReader(_SharedReader):
    """Stage C1 isolated copying and optional C1B suffix calibration without a mixer."""

    def __init__(self, d_model=128, n_heads=4, ffn_hidden=256, local_window=128, page_size=16,
                 *, local_probe: bool = False):
        super().__init__(d_model, n_heads, ffn_hidden, local_window, page_size)
        self.local_head = nn.Linear(d_model, 64) if local_probe else None

    @staticmethod
    def _perturbation(q, scale):
        direction = F.normalize(torch.randn_like(q), dim=-1)
        return direction * (scale * q.detach().norm(dim=-1, keepdim=True))

    @staticmethod
    def random_page(count, device, *, page_size=PAGE_SIZE, query_space=0):
        """Sample one benchmark-format record, optionally reserving space for a query."""
        tokens = torch.randint(FILLER_START, ALIAS_START, (count, page_size + query_space), device=device)
        tokens[:, 0], tokens[:, 3] = REC_OPEN, REC_SEP
        tokens[:, 1:3].random_(ID_START, REL_START)
        tokens[:, 4:8].random_(BYTE_START, VOCAB_SIZE)
        return tokens

    def forward(self, tokens, query_perturbation=None, *, perturbation_scale=0.,
                return_attention=False):
        if tokens.ndim != 2 or tokens.size(1) != self.page_size + 4:
            raise ValueError("Expected one complete page followed by a four-token query")
        x, prefix, masked = self._embed(tokens, 1)
        z = self.second_norm(x)
        archive = self._archive(prefix, z, 1, masked)
        q = self.reader.remote_q(z[:, -1:])
        if query_perturbation is not None:
            if query_perturbation.ndim == 2:
                query_perturbation = query_perturbation[:, None]
            q = q + query_perturbation
        if perturbation_scale:
            q = q + self._perturbation(q, perturbation_scale)
        pos = torch.full((1,), self.page_size + 3, device=tokens.device, dtype=torch.long)
        _, remote, attention = self.reader._remote(q, archive, pos, return_attention=return_attention)
        output = self.reader.combine(torch.zeros_like(remote), remote)
        hidden = self.final(self.second_ffn(x[:, -1:] + output))
        logits = self.payload(hidden[:, 0]).unflatten(-1, (4, 256))
        return (logits, attention[:, 0]) if return_attention else logits

    def forward_local(self, tokens, positions, *, archive=None, perturbation_scale=0.,
                      return_attention=False, return_payload=False):
        """Read raw suffix tokens at suffix-relative positions with one independent page."""
        if self.local_head is None:
            raise ValueError("Local calibration requires local_probe=True")
        if tokens.ndim != 2 or tokens.size(1) != self.window:
            raise ValueError("Expected one local window per example")
        if archive is None:
            archive = self.random_page(len(tokens), tokens.device, page_size=self.page_size)
        if archive.shape != (len(tokens), self.page_size):
            raise ValueError("Expected one archive page per example")
        page, prefix, masked = self._embed(archive, 1)
        bank = self._archive(prefix, self.second_norm(page), 1, masked)
        x = self.embedding(tokens)
        z = self.second_norm(x)
        kv = self.reader.local.keys_values(z, torch.arange(self.window, device=tokens.device))
        query = z.index_select(1, positions)
        shift = (self._perturbation(self.reader.remote_q(query), perturbation_scale)
                 if perturbation_scale else None)
        output, _, _, *extra = self.reader(query, positions, kv, bank, correction=shift,
                                           return_local_attention=return_attention)
        hidden = self.final(self.second_ffn(x.index_select(1, positions) + output))
        logits = self.local_head(hidden)
        if return_payload:
            extra.append(self.payload(hidden).unflatten(-1, (4, 256)))
        return (logits, *extra) if extra else logits


class Phase2Model(_SharedReader):
    """Two serial blocks, optionally preceded by identical local blocks."""

    def __init__(self, arm, *, d_model=128, n_heads=4, ffn_hidden=256,
                 local_window=128, page_size=16, chunk_size=16,
                 num_local_prefix_blocks=0, local_probe=False, full_admission: bool = True,
                 use_read_norm: bool = True, isolate_local_qkv: bool = False,
                 gdn_deadzone: bool = False, clean_context_va_loss: bool = False):
        if arm not in ARMS:
            raise ValueError(f"Unknown arm {arm!r}")
        if isolate_local_qkv and arm != "A3":
            raise ValueError("Local QKV isolation requires A3")
        if gdn_deadzone and arm != "A2":
            raise ValueError("GDN deadzone requires A2")
        if clean_context_va_loss and arm not in ("A2", "A3", "A7"):
            raise ValueError("Clean-context VA requires a residual arm")
        if min(d_model, n_heads, ffn_hidden, local_window, page_size, chunk_size) < 1:
            raise ValueError("All model dimensions must be positive")
        if d_model % (2*n_heads) or num_local_prefix_blocks < 0:
            raise ValueError("RoPE needs even head width and prefix depth must be nonnegative")
        super().__init__(d_model, n_heads, ffn_hidden, local_window, page_size)
        self.arm, self.chunk = arm, chunk_size
        self.isolate_local_qkv = isolate_local_qkv
        self.clean_context_va_loss = clean_context_va_loss
        self.full_admission, self.use_read_norm = full_admission, use_read_norm
        self.serial = arm not in ("A0", "A1")
        self.blocks = nn.ModuleList(
            LocalBlock(d_model, n_heads, local_window, ffn_hidden)
            for _ in range(num_local_prefix_blocks + int(not self.serial))
        )
        if self.serial:
            self.first_norm = nn.RMSNorm(d_model)
            self.first_ffn = FeedForward(d_model, ffn_hidden)
        self.memory = None if arm == "A0" else RecurrentMixer(
            arm, d_model, n_heads, chunk_size, full_admission=full_admission,
            use_read_norm=use_read_norm, gdn_deadzone=gdn_deadzone,
        )
        # The optional probe must never advance the RNG for an arm's shared layers.
        self.local_head = nn.Linear(d_model, 64) if local_probe else None

    def _run(self, tokens, positions=None, *, fork=None, cache=None, num_pages=None, prefill=False,
             oracle_pages=None, soft_routing=False, include_no_correction=False):
        b, length = tokens.shape
        offset = cache.length if cache else 0
        all_pos = torch.arange(offset, offset + length, device=tokens.device)
        full = positions is None
        positions = all_pos if full else positions.to(tokens.device)
        swap = fork is not None
        if swap and (b % 2 or fork.shape != (b,)):
            raise ValueError("Interventions require adjacent pairs and one fork per row")
        if cache:
            pages = cache.archive.addresses.size(1)
        elif num_pages is not None:
            pages = num_pages
        elif prefill or length % (2*self.page_size):
            raise ValueError("Provide num_pages explicitly for an incomplete episode")
        else:
            pages = length // (2*self.page_size)
        if not cache and not 1 <= pages <= length // self.page_size:
            raise ValueError("Input must contain at least one complete archive page")

        def select(t):
            return t if full or t is None else t.index_select(1, positions)

        if cache:
            x = self.embedding(tokens)
        else:
            x, prefix, masked_embeddings = self._embed(tokens, pages)
        local = []
        for i, block in enumerate(self.blocks):
            x, history = block(x, all_pos, cache.local[i] if cache else None)
            local.append(history)
        delta = event = other = recurrent = None
        if self.memory is not None:
            source = self.first_norm(x) if self.serial else self.second_norm(x)
            delta, event, other, recurrent = self.memory(source, swap, cache.recurrent if cache else None)
        query_context = None
        if self.serial:
            if self.clean_context_va_loss and not (prefill or cache):
                # Capture the actual clean stream, including any local prefix blocks.
                query_context = select(x.detach())
            first_input = x if self.arm == "A4" else x + delta
            first = self.first_ffn(first_input)
            if self.arm != "A4" and not self.clean_context_va_loss and not (prefill or cache):
                query_context = select(first_input.detach())
        else:
            first = x
        z = self.second_norm(first)
        # The diagnostic changes only local Q/K/V. Keep z for the original
        # archive and remote query, including under recurrent interventions.
        z_local = self.second_norm(self.first_ffn(x)) if self.isolate_local_qkv else z
        kv = self.reader.local.keys_values(z_local, all_pos)
        if cache:
            archive = cache.archive
            kv = tuple(torch.cat((a, b), 2) for a, b in zip(cache.reader_kv, kv))
        else:
            archive = self._archive(prefix, z, pages, masked_embeddings)

        next_cache = None
        if prefill or cache:
            next_cache = DecodeCache(offset + length, local, recurrent, _tail(kv, self.window), archive)
        if prefill:
            return {}, next_cache
        local_query = select(z_local) if self.isolate_local_qkv else None

        def finish(shift, contextual_kv, *, change_residual=False, input_diff=None):
            context = query_context
            if change_residual:
                changed = select(x) + shift
                residual = self.first_ffn(changed)
                if not self.clean_context_va_loss:
                    context = changed.detach()
                query = self.second_norm(residual)
            else:
                residual, query = select(first), select(z)
            output, scores, local_out, *oracle = self.reader(
                query, positions, contextual_kv, archive,
                shift if self.arm == "A4" else None, full=full, decode=cache is not None,
                oracle_pages=oracle_pages, soft_routing=soft_routing, local_query=local_query,
            )
            if self.arm == "A1":
                output = output + shift
            hidden = self.final(self.second_ffn(residual + output))
            return Phase2Output(
                self.payload(hidden).unflatten(-1, (4, 256)), scores,
                self.local_head(hidden) if self.local_head is not None else None,
                event, archive.addresses, shift, local_out,
                scores.new_zeros(scores.shape[:2]) if input_diff is None else input_diff,
                oracle[0] if oracle else None, context,
            )

        shift = select(delta)
        results = {"base": finish(shift, kv)}
        if swap:
            if include_no_correction:
                # A zero state reads as zero on all serial arms. Remove the
                # query shift at the same site as a transplant, retaining host KV.
                if not self.serial:
                    raise ValueError("Correction removal requires a serial arm")
                results["no_correction"] = finish(
                    torch.zeros_like(shift), kv, change_residual=self.arm != "A4")
            # Report exactly the visible history that changed. An edit
            # outside the window is a null intervention even when its KV
            # remains present in the uncached training sequence.
            cut = fork.to(tokens.device).clamp_min(pages*self.page_size)
            squared = sum((t.detach() - _donor(t.detach())).square().sum((1, 3)) for t in kv)
            squared = squared.masked_fill(all_pos < cut[:, None], 0)
            windows = F.pad(squared, (self.window-1, 0)).unfold(1, self.window, 1)
            distance = select(windows)[..., :-1].sum(-1).sqrt()
            history = HistoricalKV(kv, cut, results["base"].local_output, distance > 0)
            results["swap_post_fork_kv"] = finish(shift, history, input_diff=distance)
            if other is not None:
                donor_shift, state_distance = other
                results["swap_recurrent_state"] = finish(
                    select(donor_shift), kv, change_residual=self.serial and self.arm != "A4",
                    input_diff=select(state_distance),
                )
            if self.arm in ("A3", "A4"):
                donor_shift = _donor(shift)
                results["swap_address_correction"] = finish(
                    donor_shift, kv, change_residual=self.arm == "A3",
                    input_diff=(donor_shift.detach() - shift.detach()).norm(dim=-1),
                )
        return results, next_cache

    def forward(self, tokens, positions=None, *, num_pages=None, oracle_pages=None, soft_routing=False):
        return self._run(tokens, positions, num_pages=num_pages, oracle_pages=oracle_pages,
                         soft_routing=soft_routing)[0]["base"]

    def interventions(self, tokens, fork, positions=None, *, include_no_correction=False):
        """Do each intervention independently on a shared host computation."""
        return self._run(tokens, positions, fork=fork, include_no_correction=include_no_correction)[0]

    def forward_with_intervention(self, tokens, intervention, fork, positions=None):
        results = self.interventions(tokens, fork, positions)
        if intervention not in results:
            raise ValueError(f"{intervention} is not defined on {self.arm}")
        return results[intervention]

    @torch.no_grad()
    def prefill(self, tokens, num_pages=None):
        """Build exactly the history needed for the next token, with no answer labels."""
        return self._run(tokens, num_pages=num_pages, prefill=True)[1]

    @torch.no_grad()
    def decode_step(self, token, cache):
        """Append one raw token in place, including the periodic Mode W commit."""
        if token.ndim != 1:
            raise ValueError("decode_step expects a token vector [batch]")
        outputs, updated = self._run(token[:, None], cache=cache)
        cache.length, cache.local = updated.length, updated.local
        cache.reader_kv, cache.recurrent = updated.reader_kv, updated.recurrent
        return outputs["base"]

    def resource_profile(self, seq_len, num_pages):
        """Logical FP32 reads for one warm decode step, per sequence.

        Counts each consumed cache/model element once, including the current
        local KV and input embedding row. Excludes intermediate activations,
        cache writes, padding, allocator and hardware-specific rereads. The
        separate workspace figures are peak logical sizes. Pending WY inputs
        and factors vary with phase, so report the full-cycle mean and peak.
        """
        d, h, c, s = self.width, self.heads, self.chunk, self.page_size
        dh, window = d // h, min(self.window, seq_len + 1)
        linear = sum(p.numel() for p in self.parameters() if p.requires_grad)
        recurrent = int(self.memory is not None)
        editable = self.arm in ("A3", "A4")
        state = (1 + int(editable or self.arm == "A7")) * recurrent * dh**2
        metadata = d * 4
        remote = metadata * num_pages + 2 * s * d * 4
        local = 2 * window * d * (1 + len(self.blocks)) * 4
        conv = 6 * d * 4 * recurrent
        # Only previous pending columns are fetched from the cache on a
        # boundary. Nonboundary steps also read them to append with cat.
        columns = (c - 1) * h * (2*dh + 1) * 4 if editable else 0
        factor = h * dh**2 * 4 if editable else 0
        # G is needed at the factorization and update, M at every read.
        resident = state * h * 4
        matrices = resident - factor + factor * min(c, 2) / c
        mean_extra = columns / 2 + factor * (c-1)/c
        # Exclude archive projections, positional parameters and unused rows.
        archive_only = 3*d*d + 2*s*d
        weights = 4 * (linear - archive_only - 511*d)
        # MAC estimate for deployed single-token paths, excluding embedding
        # lookups, normalization, softmax and other elementwise operations.
        dense_macs = sum(m.weight.numel() for m in self.modules()
                         if isinstance(m, (nn.Linear, nn.Conv1d))
                         and m is not self.reader.semantic_kv and m is not self.reader.address)
        if editable:
            # The full context projection already covers every head once.
            shared = ((self.memory.admission_stats, self.memory.admission_out)
                      if self.full_admission else self.memory.admission)
            dense_macs += (h-1) * sum(m.weight.numel() for m in shared if isinstance(m, nn.Linear))
        macs = dense_macs + self.reader.fuse.numel() + d*(num_pages + 2*s)
        macs += 2*d*window*(1+len(self.blocks))
        if editable:
            # Two reads, two triangular support solves, and the amortized
            # factorization, Gram update, and chronological WY solve.
            macs += h * (6*dh**2 + 1.5*c*dh + dh**3/(6*c))
        elif recurrent:
            macs += h * dh**2 * (4 if self.arm == "A7" else 3)
        return {
            "trainable_params": linear,
            "persistent_state_floats_per_head": state,
            "persistent_state_bytes_fp32": resident,
            "archive_metadata_bytes_per_page": metadata,
            "archive_kv_bytes": 2*s*num_pages*d*4,
            "remote_bytes_per_decode_token": remote,
            "local_kv_bytes_read": local,
            "conv_cache_bytes": conv,
            "factor_workspace_bytes": factor,
            "pending_wy_bytes_peak": columns,
            "recurrent_cache_bytes_peak": resident + conv + columns + (factor if c > 1 else 0),
            "weights_bytes_read": weights,
            "bytes_read_per_decode_token": weights + remote + local + conv + matrices + mean_extra,
            "estimated_decode_flops": round(2*macs),
            "serial_recurrent_stages": recurrent,
            "serial_sparse_stages": 1,
            "offloaded_bytes": 0,
        }
