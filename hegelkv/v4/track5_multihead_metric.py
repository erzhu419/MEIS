"""Causal multi-head address transport on Phase I counterfactual pairs."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn

from remapkv.benchmark import AddressInputs, BenchmarkConfig, D_CTX, ROUTE_SCALE, mixing_matrices
from remapkv.core import (
    NoPESparseArchiveRouter, deadzone_gate, diagonal_support, frobenius_project,
    gram_support_cholesky, guarded_directional_innovation, signed_norm,
)


_HEADS = {
    "t5_rank1_single_head": 1,
    "t5_causal_reflector": 2,
    "t5_multihead_add_h4": 4,
    "t5_metric_tensor_h1": 1,
    "t5_metric_tensor_h4": 4,
    "t5_metric_tensor_h8": 8,
    "t5_metric_tensor_h4_diag": 4,
}
ARMS = tuple(_HEADS)


def effective_metric_rank(operator: Tensor) -> Tensor:
    """Entropy rank of the singular values, with rank zero for the zero map."""
    sigma = torch.linalg.svdvals(operator.double())
    mass = sigma.sum(-1, keepdim=True)
    tiny = torch.finfo(sigma.dtype).tiny
    p = sigma / mass.clamp_min(tiny)
    rank = (-(p * p.clamp_min(tiny).log()).sum(-1)).exp()
    return rank.masked_fill(mass.squeeze(-1) == 0, 0)


def metric_delta(delta_M: Tensor, P_Q: Tensor, W_Q: Tensor, gamma: Tensor) -> Tensor:
    """Sum the actual per-head operators before taking any singular values."""
    return ((P_Q @ delta_M @ W_Q) * gamma[:, None, None]).sum(-3)


def _latest_symbol_change(inputs: AddressInputs, objects: Tensor, admitted: Tensor) -> Tensor:
    """Recover the last admitted same-key symbol pair in each world's read prefix."""
    # Use exact decoded symbols. A soft matrix read can contain other keys or
    # leave a tiny nonzero difference when the same symbol is repeated.
    def last_per_key(times):
        last = times.new_full((*times.shape[:2], inputs.entity.size(1)), -1)
        return last.scatter_reduce_(2, inputs.key_id, times, "amax")

    time = torch.arange(admitted.size(-1), device=admitted.device)
    times = torch.where(admitted, time, -1)
    last = last_per_key(times)
    previous = last_per_key(times.masked_fill(times == last.gather(2, inputs.key_id), -1))
    end, key = last.masked_fill(previous < 0, -1).max(2, keepdim=True)
    start = previous.gather(2, key)
    ids = inputs.value_id.gather(2, torch.cat((start, end), 2).clamp_min(0))
    rows = torch.arange(objects.size(0), device=objects.device)[:, None]
    old, new = objects[rows, ids].unbind(2)
    return (new - old).masked_fill(end < 0, 0)


class AdmissionHead(nn.Module):
    """A shared quadratic surface classifier with causal head-local feedback.

    Phase I surfaces occur in antipodal pairs. The quadratic term is even,
    and a balanced event loss can learn it starting at the closed threshold.
    """

    def __init__(self):
        super().__init__()
        self.surface = nn.Linear(D_CTX, D_CTX, bias=False)
        self.feedback = nn.Linear(3, 1)
        for parameter in self.parameters():
            nn.init.zeros_(parameter)

    def forward(self, surface: Tensor, support: Tensor, response: Tensor, delta: Tensor) -> Tensor:
        signals = torch.stack((support, response, delta), -1)
        return surface.unsqueeze(-2) + self.feedback(signals).squeeze(-1)


@dataclass
class _Chunk:
    M: Tensor
    G: Tensor
    logits: Tensor
    alpha: Tensor
    errors: Tensor
    keys: Tensor
    before: Tensor


@dataclass
class Prediction:
    M: Tensor                 # (world, batch, head, d, d) just before query_at
    G: Tensor                 # diagonal mode omits the last axis
    scores: Tensor            # (world, batch, query, page)
    indices: Tensor
    logits: Tensor            # (world, batch, head, time)
    alpha: Tensor
    max_state_frob_norm: Tensor
    # Detached chronological rank-one factors in the revision world only.
    # The evaluator can select a write without passing a fork into forward.
    errors: Tensor | None
    keys: Tensor | None
    reflector: Tensor | None  # (world, batch, d), zero without a symbol change


class MultiHeadMetricReMapKV(nn.Module):
    """Full-width associative and semantic heads with a shared admission rule.

    H1 shares one state across all bindings. The reflector keeps separate page
    and symbol bindings. Each group of four adds two semantic heads for the
    preceding and incoming symbol on a rebind.
    """

    def __init__(
        self, config: BenchmarkConfig, arm: str = "t5_metric_tensor_h4",
        *, max_frob_norm: float = 8.0,
    ):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"Unknown Track 5 arm {arm!r}")
        if not math.isfinite(max_frob_norm) or max_frob_norm < 0:
            raise ValueError("Expected a finite nonnegative Frobenius radius")
        self.config, self.arm, self.max_frob_norm = config, arm, max_frob_norm
        self.num_heads = h = _HEADS[arm]
        self.reflector = arm == "t5_causal_reflector"
        self.binding_heads = b = h if h <= 2 else h // 2
        self.metric = arm.startswith("t5_metric_tensor_")
        self.diagonal = arm.endswith("_diag")
        self.admission = AdmissionHead()
        self.router = NoPESparseArchiveRouter()

        # Phase I analytic initialization. These fixed dataset rotations are
        # common to every episode and every arm, independent of the split.
        d = config.dim
        for name, rotation in zip(("U_ent", "U_rel", "U_obj"), mixing_matrices(d)):
            self.register_buffer(name, rotation.clone())
        # Independent orthogonal changes of coordinates preserve the initial
        # geometry while giving replicated heads independent parameterizations.
        basis = torch.linalg.qr(torch.randn(h, d, d)).Q
        self.W_K = nn.Parameter(basis.clone())
        self.W_V = nn.Parameter(basis.clone())
        self.P_Q = nn.Parameter(basis.mT.contiguous())
        copies = max(1, h // 4)
        beta = torch.zeros(h)
        beta[:b] = ROUTE_SCALE * math.sqrt(d) / copies
        self.beta = nn.Parameter(beta)
        if self.metric or h > b:
            self.W_Q = nn.Parameter(basis.clone())
            # H1 uses its only state for both paths. Larger arms initially
            # route the signed projection through their semantic heads only.
            gamma = torch.full((h,), -2.0 / copies)
            if h > b:
                gamma[:b] = 0
            self.gamma = nn.Parameter(gamma)

    def _chunk(
        self, M: Tensor, G: Tensor, k: Tensor, v: Tensor,
        surface: Tensor, valid: Tensor,
    ) -> _Chunk:
        """Mode W with fixed causal gates and chronological WY residuals.

        k and v are normalized rows (..., C, d). Expose the triangular
        factors used in core.mode_w_chunk_wy so a second bank can see the
        value *before* each write, even within the same chunk.
        """
        support = diagonal_support(G, k.mT) if self.diagonal else gram_support_cholesky(G, k.mT)
        prediction = k @ M.mT
        logits = self.admission(surface, support, prediction.norm(dim=-1),
                                guarded_directional_innovation(prediction, v))
        alpha = deadzone_gate(logits, valid_k=valid)
        lower = (k @ k.mT).tril(-1)
        rhs = alpha.unsqueeze(-1) * (v - prediction)
        errors = torch.linalg.solve_triangular(
            alpha.unsqueeze(-1) * lower, rhs, upper=False, unitriangular=True,
        )
        before = prediction + lower @ errors
        projected = frobenius_project(M + errors.mT @ k, self.max_frob_norm)
        weighted = alpha.unsqueeze(-1) * k
        increment = (weighted * k).sum(-2) if self.diagonal else weighted.mT @ k
        active = (alpha != 0).any(-1, keepdim=True)
        # Select after projection so even signed zeros in an idle head survive.
        M = torch.where(active.unsqueeze(-1), projected, M)
        G = torch.where(active if self.diagonal else active.unsqueeze(-1), G + increment, G)
        return _Chunk(M, G, logits, alpha, errors, k, before)

    def _scan(self, inputs: AddressInputs, keys: Tensor, valid_k: Tensor, objects: Tensor):
        worlds, batch, length = inputs.key_id.shape
        b, h, d = self.binding_heads, self.num_heads, self.config.dim
        rows = torch.arange(batch, device=keys.device)[:, None, None]
        heads = torch.arange(b, device=keys.device)[:, None]
        values, valid_v = signed_norm(objects[:, None] @ self.W_V[:b].mT)
        M = keys.new_zeros(worlds, batch, h, d, d)
        G = torch.zeros_like(M[..., 0] if self.diagonal else M)
        peak = M.new_zeros(())
        x = inputs.utterance_features.float()
        surface = (self.admission.surface(x) * x).sum(-1)
        prefix = torch.arange(length, device=keys.device) < inputs.query_at[:, None]
        logits, gates, errors, factors = [], [], [], []
        width = self.config.chunk_size
        for start in range(0, length, width):
            t = slice(start, start + width)
            subject = inputs.key_id[:, :, None, t]
            value = inputs.value_id[:, :, None, t]
            cue = surface[..., t]
            k = keys[rows, heads, subject]
            v = values[rows, heads, value]
            valid = valid_k[rows, heads, subject] & valid_v[rows, heads, value]
            valid = valid & prefix[:, None, t]
            if h > 1:
                # The public object table has page vectors followed by abstract
                # symbols. A control subject receiving its first symbol does
                # not yet have a symbol-to-symbol transition.
                symbol = value >= self.config.num_pages
                valid = valid & (symbol == (heads >= b // 2))
            binding = self._chunk(M[:, :, :b], G[:, :, :b], k, v, cue, valid)
            if h == b:
                M, G = binding.M, binding.G
                scores, alpha = binding.logits, binding.alpha
                if self.metric and not self.training:
                    errors.append(binding.errors[1].detach())
                    factors.append(binding.keys[1].detach())
            else:
                sym = slice(b // 2, b)
                # A unit binding gives response ~1. A weak cross-key response
                # must not be normalized into a spurious full-strength rebind.
                old, seen = signed_norm(binding.before[:, :, sym] @ self.P_Q[sym].mT, eps=0.5)
                new = objects[rows, value].expand_as(old)
                directions = torch.cat((old, new), dim=2)
                ck, ok_k = signed_norm(directions @ self.W_K[b:].mT)
                cv, ok_v = signed_norm(directions @ self.W_V[b:].mT)
                rebind = seen & (binding.alpha[:, :, sym] > 0)
                eligible = torch.cat((rebind, rebind), dim=2) & ok_k & ok_v
                change = self._chunk(M[:, :, b:], G[:, :, b:], ck, cv, cue, eligible)
                M = torch.cat((binding.M, change.M), dim=2)
                G = torch.cat((binding.G, change.G), dim=2)
                scores = torch.cat((binding.logits, change.logits), dim=2)
                alpha = torch.cat((binding.alpha, change.alpha), dim=2)
                if self.metric and not self.training:
                    errors.append(torch.cat((binding.errors[1], change.errors[1]), dim=1).detach())
                    factors.append(torch.cat((binding.keys[1], change.keys[1]), dim=1).detach())
            peak = torch.maximum(peak, torch.linalg.matrix_norm(M.detach()).amax())
            logits.append(scores)
            gates.append(alpha)
        return (M, G, torch.cat(logits, -1), torch.cat(gates, -1), peak,
                torch.cat(errors, -2) if errors else None,
                torch.cat(factors, -2) if factors else None)

    def _transport(
        self, M: Tensor, keys: Tensor, objects: Tensor, inputs: AddressInputs,
        direction: Tensor | None,
    ) -> Tensor:
        rows = torch.arange(keys.size(0), device=keys.device)[:, None, None]
        heads = torch.arange(self.num_heads, device=keys.device)[:, None]
        base = keys[rows, heads, inputs.probe_id[:, None]]
        q_hat, _ = signed_norm(base + inputs.probe_mix.float()[:, None] @ keys)
        if inputs.two_hop.any():
            # As in Phase I, use only the predicted intermediate alias.
            symbols = objects[:, self.config.num_pages:]
            first = ((q_hat @ M.mT @ self.P_Q.mT) * self.beta[:, None, None]).sum(2)
            predicted = (first @ symbols.mT).argmax(-1)
            second = keys[rows, heads, predicted.unsqueeze(2)]
            second = second.masked_fill(first.norm(dim=-1)[:, :, None, :, None] < 1e-6, 0)
            q_hat = torch.where(inputs.two_hop[:, None, :, None], second, q_hat)
        raw = inputs.raw_q.float()
        query = self.beta[:, None, None] * q_hat
        if self.metric or self.num_heads > self.binding_heads:
            source = raw[:, None] if self.metric else q_hat
            query = query + self.gamma[:, None, None] * (source @ self.W_Q.mT)
        correction = (query @ M.mT @ self.P_Q.mT).sum(2)
        if direction is not None:
            # Householder residual acts on the raw semantic query only.
            norm2 = direction.square().sum(-1, keepdim=True)
            dot = (raw * direction.unsqueeze(-2)).sum(-1)
            scale = -2 * dot / norm2.masked_fill(norm2 == 0, 1)
            correction = correction + scale.unsqueeze(-1) * direction.unsqueeze(-2)
        return raw + correction

    def forward(self, inputs: AddressInputs, addresses: Tensor) -> Prediction:
        with torch.autocast(device_type=addresses.device.type, enabled=False):
            aliases = inputs.entity.float() @ self.U_ent + inputs.relation.float() @ self.U_rel
            keys, valid = signed_norm(aliases[:, None] @ self.W_K.mT)
            objects = inputs.objects.float() @ self.U_obj
            M, G, logits, alpha, peak, errors, factors = self._scan(inputs, keys, valid, objects)
            direction = None
            if self.reflector:
                # Head 1 admits only symbols, and gates already exclude future writes.
                direction = _latest_symbol_change(inputs, objects, alpha[:, :, 1] > 0)
            routed = self.router(self._transport(M, keys, objects, inputs, direction), addresses.float())
            return Prediction(M, G, routed.scores, routed.indices.squeeze(-1), logits,
                              alpha, peak, errors, factors, direction)

    @torch.no_grad()
    def effective_metric_rank(self, out: Prediction, at: Tensor) -> Tensor:
        """Rank of the active reflector or the summed revision writes before clipping."""
        if out.reflector is not None:
            return out.reflector[1].ne(0).any(-1).to(out.M.dtype)
        if not self.metric:
            return out.M.new_zeros(at.size(0))
        if out.errors is None or out.keys is None:
            raise ValueError("Collect write factors in eval mode")
        # One index per pair or a (batch, writes) set of simultaneous effects.
        at = at.reshape(at.size(0), -1)
        rows = torch.arange(at.size(0), device=at.device)[:, None]
        e = out.errors[rows, :, at].double()
        k = out.keys[rows, :, at].double()
        delta = torch.einsum("bthd,bthe->bhde", e, k)
        operator = metric_delta(delta, self.P_Q.double(), self.W_Q.double(), self.gamma.double())
        return effective_metric_rank(operator)
