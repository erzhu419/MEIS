"""Single-state ReMapKV math. State matrices end in (d_v, d_k) and (d_k, d_k).

Mode S and the router use row vectors (..., T, d). Gram queries and Mode W
take chronological *columns* (..., d, C), so one factorization serves C keys.
"""

import math
from collections.abc import Callable
from functools import lru_cache
from typing import Literal, NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


Scalar = float | Tensor
Admission = Callable[[Tensor, Tensor, Tensor, Tensor], Tensor]
Support = Literal["full", "diagonal"]


def signed_norm(z: Tensor, eps: float = 1e-6) -> tuple[Tensor, Tensor]:
    """Preserve directions and return a separate eligibility mask for writes."""
    if not eps > 0:
        raise ValueError("eps must be positive")
    norm = z.norm(dim=-1, keepdim=True)
    return z / norm.clamp_min(eps), norm.squeeze(-1) >= eps


def _factor(G: Tensor, lambda_g: float) -> Tensor:
    eye = torch.eye(G.size(-1), device=G.device, dtype=G.dtype)
    # Weighted Gram products can differ by a rounding unit across the diagonal.
    regularized = (G + G.mT) * 0.5 + lambda_g * eye
    if G.is_cuda and not torch.is_grad_enabled():
        return torch.linalg.cholesky_ex(regularized).L
    return torch.linalg.cholesky(regularized)


def update_cholesky(
    G: Tensor, lambda_g: float, L_chol: Tensor | None, previous_alpha: Tensor | None,
) -> Tensor:
    """Refresh only the rows written at the previous step (rho=1)."""
    if not lambda_g > 0:
        raise ValueError("lambda_g must be positive")
    if G.dtype != torch.float64:
        G = G.float()
    if previous_alpha is None or L_chol is None:
        return _factor(G, lambda_g)
    active = (previous_alpha != 0).reshape(-1).nonzero().flatten()
    if not active.numel():
        return L_chol
    flat = G.reshape(-1, *G.shape[-2:])
    if active.numel() == flat.size(0):
        return _factor(G, lambda_g)
    fresh = _factor(flat.index_select(0, active), lambda_g)
    return L_chol.reshape_as(flat).index_copy(0, active, fresh).reshape_as(G)


@lru_cache(maxsize=None)
def _cuda_cholesky32(device: torch.device):
    # One warp per Gram. Branching on the previous gate here avoids a host
    # synchronization to get the number of active rows at every CUDA step.
    with torch.cuda.device(device):
        return torch.cuda._compile_kernel(r"""
extern "C" __global__ void solve32(const float* G, const float* k,
        const float* last_alpha, const float* cached, float* factor, float* y) {
    const int b = blockIdx.x, i = threadIdx.x;
    const int base = b * 1024, row = base + i * 32;
    __shared__ float L[32][33];
    if (last_alpha[b] != 0.f) {
        // Cholesky of sym(G) + I. Each lane owns one row.
        for (int j = 0; j < 32; ++j) {
            float a = 0.5f * (G[row+j] + G[base+j*32+i]) + (i == j);
            for (int m = 0; m < j; ++m)
                a -= L[i][m] * L[j][m];
            float diag = sqrtf(__shfl_sync(0xffffffff, a, j));
            L[i][j] = i == j ? diag : (i > j ? a / diag : 0.f);
            __syncwarp();
        }
    } else {
        for (int j = 0; j < 32; ++j) L[j][i] = cached[base+j*32+i];
        __syncwarp();
    }
    // Forward and backward substitution for the current column only.
    float x = k[b*32+i];
    for (int j = 0; j < 32; ++j) {
        factor[base+j*32+i] = L[j][i];
        float z = __shfl_sync(0xffffffff, x, j) / L[j][j];
        x = i == j ? z : (i > j ? x - L[i][j] * z : x);
    }
    for (int j = 31; j >= 0; --j) {
        float z = __shfl_sync(0xffffffff, x, j) / L[j][j];
        x = i == j ? z : (i < j ? x - L[j][i] * z : x);
    }
    y[b*32+i] = x;
}
""", "solve32")


def cached_solve32(G: Tensor, k: Tensor, last_alpha: Tensor, cached: Tensor) -> tuple[Tensor, Tensor]:
    """FP32 CUDA specialization of the full-support solve at lambda_g=1."""
    if (not G.is_cuda or G.shape != cached.shape or G.shape != (*last_alpha.shape, 32, 32)
            or k.shape != (*last_alpha.shape, 32)
            or any(x.dtype != torch.float32 or x.device != G.device or not x.is_contiguous()
                   for x in (G, k, last_alpha, cached))):
        raise ValueError("Expected contiguous CUDA FP32 matrices, keys and gates with matching batches")
    L, y = torch.empty_like(G), torch.empty_like(k)
    _cuda_cholesky32(G.device)(
        grid=(last_alpha.numel(), 1, 1), block=(32, 1, 1),
        args=[G, k, last_alpha, cached, L, y],
    )
    return L, y


class SolvedSupport(torch.autograd.Function):
    """Support from the cached solve with a direct adjoint through the Gram."""

    @staticmethod
    def forward(ctx, G, k, y):
        ctx.save_for_backward(k, y)
        return k.square().sum(-1) - (k * y).sum(-1)

    @staticmethod
    def backward(ctx, grad):
        # y = (G + I)^-1 k. Differentiate the quadratic form directly
        # through G, including for rows whose factor was reused.
        k, y = ctx.saved_tensors
        scale = grad.unsqueeze(-1)
        return (scale * y).unsqueeze(-1) * y.unsqueeze(-2), 2 * scale * (k - y), None


def gram_support_cholesky(
    G: Tensor, K: Tensor, lambda_g: float = 1.0, *, L_chol: Tensor | None = None,
) -> Tensor:
    """Return (..., C) support for PSD G and K of shape (..., d_k, C)."""
    if not lambda_g > 0:
        raise ValueError("lambda_g must be positive")
    dtype = torch.float64 if torch.float64 in (G.dtype, K.dtype) else torch.float32
    with torch.autocast(device_type=G.device.type, enabled=False):
        G, K = G.to(dtype), K.to(dtype)
        L = _factor(G, lambda_g) if L_chol is None else L_chol
        if G.is_cuda and not torch.is_grad_enabled():
            # The synchronous MAGMA solve cannot run in a CUDA graph.
            Y = torch.linalg.solve_triangular(L, K, upper=False)
            Y = torch.linalg.solve_triangular(L.mT, Y, upper=True)
        else:
            Y = torch.cholesky_solve(K, L)
        norm_sq = K.square().sum(-2)
        support = norm_sq - lambda_g * (K * Y).sum(-2)
        return support.clamp_min(0).minimum(norm_sq)


def diagonal_support(G_diag: Tensor, K: Tensor, lambda_g: float = 1.0) -> Tensor:
    """Explicit diagonal ablation. G_diag ends in (d_k,), K in (d_k, C)."""
    if not lambda_g > 0:
        raise ValueError("lambda_g must be positive")
    weights = G_diag / (G_diag + lambda_g)
    return (K.square() * weights.unsqueeze(-1)).sum(-2)


def guarded_directional_innovation(v_hat: Tensor, v: Tensor, eps: float = 1e-6) -> Tensor:
    """A missing prediction or invalid target supplies zero directional evidence."""
    if not eps > 0:
        raise ValueError("eps must be positive")
    # The product of two valid norms near eps can underflow in FP16.
    if v_hat.dtype == torch.float16:
        v_hat = v_hat.float()
    if v.dtype == torch.float16:
        v = v.float()
    predicted, target = v_hat.norm(dim=-1), v.norm(dim=-1)
    invalid = predicted.minimum(target) < eps
    denominator = (predicted * target).masked_fill(invalid, 1)
    cosine = (v_hat * v).sum(-1) / denominator
    return (0.5 * (1 - cosine)).clamp(0, 1).masked_fill(invalid, 0)


def deadzone_gate(
    admission_logits: Tensor,
    tau: float = 0.5,
    eta: Scalar = 1.0,
    valid_k: Tensor | None = None,
    valid_v: Tensor | None = None,
) -> Tensor:
    """Return alpha. Tensor eta and both eligibility masks broadcast to logits."""
    if not 0 <= tau < 1:
        raise ValueError("tau must lie in [0, 1)")
    valid_eta = ((eta >= 0) & (eta <= 1)).all() if isinstance(eta, Tensor) else 0 <= eta <= 1
    if not valid_eta:
        raise ValueError("eta must lie in [0, 1]")
    # Use the closed-gate subgradient (zero) exactly at the threshold.
    alpha = eta * F.relu((admission_logits.sigmoid() - tau) / (1 - tau)).clamp_max(1)
    if valid_k is not None:
        alpha = alpha.masked_fill(~valid_k, 0)
    if valid_v is not None:
        alpha = alpha.masked_fill(~valid_v, 0)
    return alpha


def gdn_write_gate(logits: Tensor, *, gdn_deadzone: bool = False) -> Tensor:
    """GDN write strength, leaving the raw logits for event supervision.

    A2-DZ matches ReMapKV's threshold and closed-gate subgradient. At beta=0,
    GDN still decays S_t = a_t S_{t-1}, unlike ReMapKV's bitwise no-op.
    """
    return deadzone_gate(logits, tau=0.4) if gdn_deadzone else logits.sigmoid()


def _prediction_signals(prediction: Tensor, v: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    return prediction.norm(dim=-1), guarded_directional_innovation(prediction, v, eps)


def admission_signals(
    M: Tensor, G: Tensor, K: Tensor, V: Tensor, *,
    lambda_g: float = 1.0, support: Support = "full", eps: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor]:
    """Score normalized columns against one preceding state, yielding (..., C) each."""
    if support == "full":
        f_sup = gram_support_cholesky(G, K, lambda_g)
    elif support == "diagonal":
        f_sup = diagonal_support(G.diagonal(dim1=-2, dim2=-1), K, lambda_g)
    else:
        raise ValueError(f"unknown support estimator {support!r}")
    return f_sup, *_prediction_signals((M @ K).mT, V.mT, eps)


def frobenius_project(M: Tensor, max_frob_norm: float, eps: float = 1e-6) -> Tensor:
    """Project each matrix independently onto a Frobenius ball."""
    if max_frob_norm < 0 or eps <= 0:
        raise ValueError("radius must be nonnegative and eps positive")
    norm = torch.linalg.matrix_norm(M, ord="fro", keepdim=True)
    return M * (max_frob_norm / norm.clamp_min(eps)).clamp_max(1)


def _matvec(A: Tensor, x: Tensor) -> Tensor:
    return (A @ x.unsqueeze(-1)).squeeze(-1)


def _scale(x: Tensor, factor: Scalar) -> Tensor:
    if isinstance(factor, Tensor) and factor.ndim < x.ndim:
        factor = factor.unsqueeze(-1)
    return x * factor


def _write(
    M: Tensor, G: Tensor, k: Tensor, v: Tensor, alpha: Tensor, prediction: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    if prediction is None:
        prediction = _matvec(M, k)
    error = alpha.unsqueeze(-1) * (v - prediction)
    key = alpha.unsqueeze(-1) * k
    return M + error.unsqueeze(-1) * k.unsqueeze(-2), G + key.unsqueeze(-1) * k.unsqueeze(-2)


def _finish_write(
    M_prev: Tensor, G_prev: Tensor, M: Tensor, G: Tensor, noop: Tensor,
    rho: float, max_frob_norm: float | None, eps: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    if rho == 1:
        # Even an addition of zero can erase the sign bit of an inactive state.
        M = torch.where(noop[..., None, None], M_prev, M)
        G = torch.where(noop[..., None, None], G_prev, G)
    if max_frob_norm is not None:
        M = frobenius_project(M, max_frob_norm, eps)
    return M, G


class ModeSResult(NamedTuple):
    """Final state followed by read-before-write outputs and admission diagnostics."""

    M: Tensor
    G: Tensor
    q_tilde: Tensor
    delta_q: Tensor
    r: Tensor
    alpha: Tensor
    logits: Tensor
    f_sup: Tensor
    s_resp: Tensor
    delta: Tensor


def mode_s_transition(
    M: Tensor, G: Tensor, k: Tensor, v: Tensor, x: Tensor, valid: Tensor, f_sup: Tensor,
    admission: Admission, tau: float = 0.5, eta: Scalar = 1.0, lambda_decay: float = 0.0,
    rho: float = 1.0, eps: float = 1e-6,
):
    """One normalized candidate. All Mode S paths use this same matvec and gate."""
    prediction = _matvec(M, k)
    s_resp, delta = _prediction_signals(prediction, v, eps)
    logits = admission(x, f_sup, s_resp, delta)
    if logits.shape == (*f_sup.shape, 1):
        logits = logits.squeeze(-1)
    alpha = deadzone_gate(logits, tau, eta, valid)
    damped = M * (1 - lambda_decay * alpha)[..., None, None] if lambda_decay else M
    M_next, G_next = _write(damped, rho * G, k, v, alpha, None if lambda_decay else prediction)
    M, G = _finish_write(M, G, M_next, G_next, alpha == 0, rho, None)
    return M, G, alpha, logits, s_resp, delta


def mode_s_step(
    M: Tensor, G: Tensor, q: Tensor, q_hat: Tensor, k: Tensor, v: Tensor, x: Tensor,
    P_Q: Tensor, admission: Admission, *,
    gamma: Scalar = 1.0, tau: float = 0.5, eta: Scalar = 1.0,
    lambda_g: float = 1.0, lambda_decay: float = 0.0, rho: float = 1.0,
    max_frob_norm: float | None = None, support: Support = "full", eps: float = 1e-6,
    L_chol: Tensor | None = None,
) -> ModeSResult:
    """One causal step. k and v are raw projections, q_hat is the normalized probe.

    The admission callable maps (x, f_sup, s_resp, delta) to one logit per item.
    Read and admission both use the state *before* damping and writing.
    """
    r = _matvec(M, q_hat)
    delta_q = _scale(_matvec(P_Q, r), gamma)
    q_tilde = q + delta_q
    k, valid_k = signed_norm(k, eps)
    v, valid_v = signed_norm(v, eps)
    if support == "full":
        f_sup = gram_support_cholesky(G, k.unsqueeze(-1), lambda_g, L_chol=L_chol)
    elif support == "diagonal":
        f_sup = diagonal_support(G.diagonal(dim1=-2, dim2=-1), k.unsqueeze(-1), lambda_g)
    else:
        raise ValueError(f"unknown support estimator {support!r}")
    f_sup = f_sup.squeeze(-1)
    M, G, alpha, logits, s_resp, delta = mode_s_transition(
        M, G, k, v, x, valid_k & valid_v, f_sup, admission, tau, eta, lambda_decay, rho, eps,
    )
    if max_frob_norm is not None:
        M = frobenius_project(M, max_frob_norm, eps)
    return ModeSResult(M, G, q_tilde, delta_q, r, alpha, logits, f_sup, s_resp, delta)


def mode_s_forward(
    M: Tensor, G: Tensor, q: Tensor, q_hat: Tensor, k: Tensor, v: Tensor, x: Tensor,
    P_Q: Tensor, admission: Admission, *,
    gamma: Scalar = 1.0, tau: float = 0.5, eta: Scalar = 1.0,
    lambda_g: float = 1.0, lambda_decay: float = 0.0, rho: float = 1.0,
    max_frob_norm: float | None = None, support: Support = "full", eps: float = 1e-6,
) -> ModeSResult:
    """Sequential reference on (..., T, d) vectors and scalar or (..., T) gamma, eta."""
    if q.size(-2) == 0:
        raise ValueError("Mode S requires at least one time step")
    outputs = []
    L_chol = previous_alpha = None
    for t in range(q.size(-2)):
        if support == "full" and rho == 1:
            L_chol = update_cholesky(G.to(torch.promote_types(G.dtype, k.dtype)),
                                     lambda_g, L_chol, previous_alpha)
        result = mode_s_step(
            M, G, q[..., t, :], q_hat[..., t, :], k[..., t, :], v[..., t, :], x[..., t, :],
            P_Q, admission, gamma=gamma[..., t] if isinstance(gamma, Tensor) and gamma.ndim else gamma,
            eta=eta[..., t] if isinstance(eta, Tensor) and eta.ndim else eta,
            tau=tau, lambda_g=lambda_g, lambda_decay=lambda_decay, rho=rho,
            max_frob_norm=max_frob_norm, support=support, eps=eps, L_chol=L_chol,
        )
        M, G = result.M, result.G
        previous_alpha = result.alpha
        outputs.append(result[2:])
    # Time precedes the feature dimension on the three vector outputs.
    series = [torch.stack(items, dim=-2 if i < 3 else -1) for i, items in enumerate(zip(*outputs))]
    return ModeSResult(M, G, *series)


def mode_w_chunk_wy(
    M_prev: Tensor, G_prev: Tensor, K_c: Tensor, V_c: Tensor, alpha_c: Tensor,
    lambda_decay: float = 0.0, rho: float = 1.0, max_frob_norm: float | None = None,
) -> tuple[Tensor, Tensor]:
    """Fixed chronological gates (..., C) in [0, 1], with one pre-chunk damping."""
    M0 = M_prev * (1 - lambda_decay * alpha_c.mean(-1))[..., None, None]
    U = torch.triu(K_c.mT @ K_c, diagonal=1)
    rhs = (V_c - M0 @ K_c) * alpha_c.unsqueeze(-2)
    # E (I + U diag(alpha)) = rhs. Transposing scales the *rows* of U^T.
    eye = torch.eye(K_c.size(-1), device=K_c.device, dtype=K_c.dtype)
    lower = eye + alpha_c.unsqueeze(-1) * U.mT
    E = torch.linalg.solve_triangular(lower, rhs.mT, upper=False, unitriangular=True).mT
    M = M0 + E @ K_c.mT
    G = rho * G_prev + (K_c * alpha_c.unsqueeze(-2)) @ K_c.mT
    return _finish_write(M_prev, G_prev, M, G, (alpha_c == 0).all(dim=-1), rho, max_frob_norm)


def mode_w_chunk_sequential_ref(
    M_prev: Tensor, G_prev: Tensor, K_c: Tensor, V_c: Tensor, alpha_c: Tensor,
    lambda_decay: float = 0.0, rho: float = 1.0, max_frob_norm: float | None = None,
) -> tuple[Tensor, Tensor]:
    """Independent loop with exactly the same chunk damping and fixed gates as WY."""
    M = M_prev * (1 - lambda_decay * alpha_c.mean(-1))[..., None, None]
    G = rho * G_prev
    for i in range(K_c.size(-1)):
        M, G = _write(M, G, K_c[..., i], V_c[..., i], alpha_c[..., i])
    return _finish_write(M_prev, G_prev, M, G, (alpha_c == 0).all(dim=-1), rho, max_frob_norm)


class ExactResidualSimulator(nn.Module):
    """Fixed linear control with W_Q B = P_Q, acting on row vectors (..., d)."""

    def __init__(self, W_Q: Tensor, P_Q: Tensor):
        super().__init__()
        if W_Q.ndim != 2 or P_Q.ndim != 2 or W_Q.size(0) != P_Q.size(0):
            raise ValueError("W_Q and P_Q must be matrices with the same row count")
        if torch.linalg.matrix_rank(W_Q) != W_Q.size(0):
            raise ValueError("W_Q must have full row rank")
        self.register_buffer("W_Q", W_Q.detach().clone())
        self.register_buffer("B", torch.linalg.pinv(self.W_Q) @ P_Q.detach())

    def forward(self, x: Tensor, r: Tensor, gamma: Scalar = 1.0) -> Tensor:
        return F.linear(x + F.linear(_scale(r, gamma), self.B), self.W_Q)


class ArchiveRead(NamedTuple):
    scores: Tensor
    indices: Tensor
    probs: Tensor
    output: Tensor | None


class NoPESparseArchiveRouter(nn.Module):
    """Route (B,T,D) queries over (B,P,D) page addresses once for all heads.

    Optional K_sem, V are (B,P,S,D) or (B,H,P,S,D) with S tokens per page
    and potentially different value width. Fine attention normalizes jointly
    over the selected pages' tokens. Temperature affects only the soft page
    distribution used for intervention diagnostics.
    """

    def __init__(self, top_k: int = 1, temperature: float = 1.0):
        super().__init__()
        if top_k < 1 or not temperature > 0:
            raise ValueError("top_k and temperature must be positive")
        self.top_k = top_k
        self.temperature = temperature

    def forward(
        self, q_tilde: Tensor, addresses: Tensor, K_sem: Tensor | None = None, V: Tensor | None = None,
    ) -> ArchiveRead:
        if self.top_k > addresses.size(-2):
            raise ValueError("top_k exceeds the page count")
        scale = math.sqrt(q_tilde.size(-1))
        scores = (q_tilde @ addresses.mT) / scale
        indices = scores.topk(self.top_k, dim=-1).indices
        probs = (scores / self.temperature).softmax(-1)
        if K_sem is None and V is None:
            return ArchiveRead(scores, indices, probs, None)
        if K_sem is None or V is None:
            raise ValueError("fine attention requires both K_sem and V")
        if K_sem.ndim not in (4, 5) or K_sem.shape[:-1] != V.shape[:-1]:
            raise ValueError("K_sem and V must share batch, optional heads, pages and tokens")

        batch = torch.arange(q_tilde.size(0), device=q_tilde.device)[:, None, None]

        def gather(bank: Tensor) -> Tensor:
            if bank.ndim == 4:
                bank = bank.unsqueeze(1)
            # Index only selected pages. (B,T,K,H,S,D) -> (B,H,T,K*S,D)
            selected = bank.transpose(1, 2)[batch, indices]
            return selected.movedim(3, 1).flatten(3, 4)

        keys, values = gather(K_sem), gather(V)
        logits = (keys @ q_tilde[:, None, :, :, None]).squeeze(-1) / scale
        output = (logits.softmax(-1).unsqueeze(-2) @ values).squeeze(-2)
        return ArchiveRead(scores, indices, probs, output.squeeze(1) if K_sem.ndim == 4 else output)


def contrastive_address_loss(
    prediction: Tensor, target: Tensor, candidates: Tensor, same_value_mask: Tensor,
    temperature: float = 0.1,
) -> Tensor:
    """Cosine InfoNCE on (..., T, D) predictions, with an explicit positive.

    The bank (..., N, D) can also be per-query (..., T, N, D). The caller
    marks *every* semantically identical candidate in (..., T, N), including
    restored historical values, leaving stale distinct bindings as negatives.
    """
    if not temperature > 0:
        raise ValueError("temperature must be positive")
    direction = F.normalize(prediction, dim=-1, eps=1e-6)
    positive = (direction * F.normalize(target, dim=-1, eps=1e-6)).sum(-1, keepdim=True)
    bank = F.normalize(candidates, dim=-1, eps=1e-6)
    if candidates.ndim == prediction.ndim + 1:
        negatives = _matvec(bank, direction)
    else:
        negatives = direction @ bank.mT
    negatives = negatives.masked_fill(same_value_mask, -torch.inf)
    logits = torch.cat((positive, negatives), -1) / temperature
    return -logits.log_softmax(-1)[..., 0].mean()


def compute_single_write_margin_delta(
    M: Tensor, k: Tensor, v: Tensor, q_hat: Tensor, a_plus: Tensor, a_minus: Tensor,
    P_Q: Tensor, alpha: Scalar, gamma: Scalar = 1.0,
) -> Tensor:
    """Signed margin shift from one undamped, unprojected write.

    Leading axes broadcast. For a grid of queries and pages, insert singleton
    axes in the probes and address pairs. The query factor times the page
    factor gives a score-shift matrix of rank at most one.
    """
    correction = _matvec(P_Q, v - _matvec(M, k))
    selectivity = (k * q_hat).sum(-1)
    alignment = ((a_plus - a_minus) * correction).sum(-1)
    return gamma * alpha * selectivity * alignment / math.sqrt(a_plus.size(-1))


def single_write_margin_bound(
    M: Tensor, k: Tensor, v: Tensor, q_hat: Tensor, a_plus: Tensor, a_minus: Tensor,
    P_Q: Tensor, alpha: Scalar, gamma: Scalar = 1.0,
) -> Tensor:
    """Collateral upper bound using the spectral norm of the transport map."""
    residual = (v - _matvec(M, k)).norm(dim=-1)
    alignment_bound = (a_plus - a_minus).norm(dim=-1) * torch.linalg.matrix_norm(P_Q, ord=2)
    selectivity = (k * q_hat).sum(-1).abs()
    return abs(gamma) * alpha * selectivity * alignment_bound * residual / math.sqrt(a_plus.size(-1))
