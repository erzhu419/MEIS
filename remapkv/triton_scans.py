"""Optional Phase II FP32 scans. One CTA owns one complete head trajectory.

The Python entry points return None when the caller should use its PyTorch
reference. All tensors here are head-major, with batch and head flattened.
We specialize on head width and chunk size, never on the *contents* of a
tensor. The Gram and write activity checks run entirely on the device.
"""

import os
import warnings
from collections import Counter

import torch

try:
    import triton
    import triton.language as tl
except (ImportError, OSError, RuntimeError):
    triton = None


_launches = dict(editable=0, slots=0, gdn=0)
_unavailable = set()
_fallbacks = Counter()


def launch_counts():
    """Successful dispatches, excluding graph replays (which bypass Python)."""
    return _launches.copy()


def backend_snapshot(family=None):
    """Python dispatch counters and failed JIT keys relevant to a restart."""
    failed = sorted(str(key) for key in _unavailable if family is None or key[0] == family)
    return launch_counts(), _fallbacks.copy(), failed


def supported(q, C, *, allow_unit=False):
    chunks = (1, 4, 8, 16, 32) if allow_unit else (4, 8, 16, 32)
    return (triton is not None and q.is_cuda and q.dtype == torch.float32
            and q.size(-1) in (16, 32, 64) and C in chunks
            and q.size(-2) > 0 and q.size(-2) % C == 0
            and (C > 1 or q.size(-2) >= 16)
            and os.environ.get("REMAPKV_DISABLE_TRITON") != "1")


def _dispatch(family, function, inputs, C, *options):
    states = 1 if family == "gdn" else 2
    q = inputs[states]
    grad_enabled = torch.is_grad_enabled()
    training = grad_enabled and any(t.requires_grad for t in inputs)
    allow_unit = family == "editable" and not grad_enabled and not options[0]
    if not supported(q, C, allow_unit=allow_unit):
        return None
    bh, length, d = q.shape
    scalar = (bh, length)
    shapes = [(bh, d, d)] * states + [q.shape] * 3
    if family == "editable":
        shapes.extend((scalar, q.shape, (d, 3), (1, d), (1,)))
    else:
        shapes.extend([scalar, scalar] if family == "gdn" else [q.shape])
        heads = options[0]
        if heads < 0 or (heads and bh % (2 * heads)):
            raise ValueError("Swap requires pairs of complete multi-head sequences")
    for i, (tensor, shape) in enumerate(zip(inputs, shapes)):
        if tensor.shape != shape:
            raise ValueError(f"Expected {family} input {i} of shape {shape}, got {tensor.shape}")
        dtypes = (torch.bool, torch.uint8) if family == "editable" and i == 5 else (torch.float32,)
        if tensor.device != q.device or tensor.dtype not in dtypes:
            return None
    key = (family, q.device, q.shape, C, training, *options)
    if key in _unavailable:
        _fallbacks[key] += 1
        return None
    args = [t.contiguous() for t in inputs]
    with torch.cuda.device(q.device):
        try:
            result = function.apply(*args, C, training, *options)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as error:
            # JIT, driver loading and ptxas failures vary by Triton version.
            # Backward compilation is probed in forward, before committing
            # to a custom autograd node. Don't retry a broken specialization
            # on every step, or silently benchmark it as a fused scan.
            _unavailable.add(key)
            _fallbacks[key] += 1
            warnings.warn(f"Falling back to PyTorch for {key}: {error}", RuntimeWarning)
            return None
    _launches[family] += 1
    return result


def _precompile(kernel, *args, grid, num_warps=4):
    # Single-stage loops also avoid software pipelining through the dynamic
    # Cholesky and WY branches. Never launch a dummy step during capture.
    compiled = kernel.warmup(*args, grid=grid, num_warps=num_warps, num_stages=1)
    # PyTorch 2.4 lacks this property. All supported targets have at least
    # 64 KiB of opt-in shared memory, including Turing.
    props = torch.cuda.get_device_properties(args[0].device)
    limit = getattr(props, "shared_memory_per_block_optin", 64 * 1024)
    if compiled.metadata.shared > limit:
        raise RuntimeError(f"Backward needs {compiled.metadata.shared} shared bytes, limit {limit}")


if triton is not None:
    @triton.jit
    def _wy_solve(lower, rhs, C: tl.constexpr, BLOCK_C: tl.constexpr, TRANSPOSE: tl.constexpr):
        """Solve (I + lower) x = rhs or its transpose. Input is strictly lower."""
        row = tl.arange(0, BLOCK_C)
        # One row is final at each step. Eliminate it from the remaining
        # equations in parallel, leaving all previously solved rows untouched.
        for step in range(0, C):
            if TRANSPOSE:
                take = row == (C - 1 - step)
                column = tl.sum(tl.where(take[:, None], lower, 0.0), axis=0)
            else:
                take = row == step
                column = tl.sum(tl.where(take[None, :], lower, 0.0), axis=1)
            solved = tl.sum(tl.where(take[:, None], rhs, 0.0), axis=0)
            rhs = rhs - column[:, None] * solved[None, :]
        return rhs

    @triton.jit
    def _gram_inverse(g, D: tl.constexpr):
        """Right-looking Cholesky, solving L T = I as each column arrives."""
        i = tl.arange(0, D)
        identity = (i[:, None] == i[None, :]).to(tl.float32)
        a = (g + tl.trans(g)) * 0.5 + identity
        t = identity
        for j in range(D):
            col = tl.sum(tl.where(i[None, :] == j, a, 0.), 1)
            diag = tl.sqrt(tl.sum(tl.where(i == j, col, 0.), 0))
            lower = tl.where(i > j, col / diag, 0.)
            a -= lower[:, None] * lower[None, :]
            row = tl.sum(tl.where(i[:, None] == j, t, 0.), 0) / diag
            t = tl.where(i[:, None] == j, row[None, :], t - lower[:, None] * row[None, :])
        return tl.dot(tl.trans(t), t, allow_tf32=False)

    @triton.jit
    def _signals(k, y, pred, v):
        norm_sq = tl.sum(k * k, 1)
        raw = norm_sq - tl.sum(k * y, 1)
        support = tl.minimum(tl.maximum(raw, 0.), norm_sq)
        pn = tl.sqrt(tl.sum(pred * pred, 1))
        vn = tl.sqrt(tl.sum(v * v, 1))
        ok = tl.minimum(pn, vn) >= 1.e-6
        denom = tl.where(ok, pn * vn, 1.)
        cos = tl.sum(pred * v, 1) / denom
        innovation = tl.where(ok, tl.minimum(1., tl.maximum(0., 0.5 * (1. - cos))), 0.)
        return support, pn, innovation, vn, cos, denom, ok, raw, norm_sq

    @triton.jit
    def _editable_fwd(M0, G0, Q, K, V, Valid, X, W, Out, Bias,
                      M, G, Read, Logits, Hist, Y, Alpha, E, Norm, Pre,
                      N, C: tl.constexpr, D: tl.constexpr, P: tl.constexpr,
                      TRAIN: tl.constexpr, HISTORY: tl.constexpr,
                      TAU: tl.constexpr, RADIUS: tl.constexpr):
        bh = tl.program_id(0)
        d = tl.arange(0, D)
        r = tl.arange(0, P)
        ij = d[:, None] * D + d[None, :]
        idx = bh * D * D + ij
        m = tl.load(M0 + idx)
        g = tl.load(G0 + idx)
        inv = (d[:, None] == d[None, :]).to(tl.float32)
        if tl.sum(tl.sum(tl.abs(g), 1), 0) != 0.:
            inv = _gram_inverse(g, D)
        w0 = tl.load(W + 3 * d)
        w1 = tl.load(W + 3 * d + 1)
        w2 = tl.load(W + 3 * d + 2)
        wo = tl.load(Out + d)
        bias = tl.load(Bias)
        for c in range(N):
            row = (bh * N + c) * C + r
            t = row[:, None] * D + d[None, :]
            mask = r[:, None] < C
            k = tl.load(K + t, mask, 0.)
            v = tl.load(V + t, mask, 0.)
            q = tl.load(Q + t, mask, 0.)
            x = tl.load(X + t, mask, 0.)
            valid = tl.load(Valid + row, r < C, 0) != 0
            if TRAIN or HISTORY:
                tl.store(Hist + (bh * (N + 1) + c) * D * D + ij, m)
            y = tl.dot(k, inv, allow_tf32=False)
            pred = tl.dot(k, tl.trans(m), allow_tf32=False)
            read = tl.dot(q, tl.trans(m), allow_tf32=False)
            tl.store(Read + t, read, mask)
            sup, pn, inn, vn, cos, denom, ok, raw, norm_sq = _signals(k, y, pred, v)
            pre = x + (sup[:, None] * w0[None, :] + pn[:, None] * w1[None, :]
                       + inn[:, None] * w2[None, :])
            logits = tl.sum(pre * tl.sigmoid(pre) * wo[None, :], 1) + bias
            tl.store(Logits + row, logits, r < C)
            gate = (tl.sigmoid(logits) - TAU) / (1. - TAU)
            alpha = tl.where(valid, tl.minimum(1., tl.maximum(0., gate)), 0.)
            if TRAIN:
                tl.store(Alpha + row, alpha, r < C)
                tl.store(Y + t, y, mask)
                tl.store(Pre + t, pre, mask)
            if tl.max(alpha, 0) > 0.:
                gram = tl.dot(k, tl.trans(k), allow_tf32=False)
                lower = tl.where(r[:, None] > r[None, :], gram * alpha[:, None], 0.)
                e = _wy_solve(lower, (v - pred) * alpha[:, None], C, P, False)
                m += tl.dot(tl.trans(e), k, allow_tf32=False)
                g += tl.dot(tl.trans(k * alpha[:, None]), k, allow_tf32=False)
                if TRAIN:
                    tl.store(E + t, e, mask)
                # Refresh here. Triton 3.1 can lose a loop-carried boolean
                # guarding the inverse at the start of the next eval chunk.
                if c + 1 < N:
                    inv = _gram_inverse(g, D)
            # Even a closed gate projects an out-of-ball incoming state.
            # Keep the norm since scale alone cannot distinguish equality.
            norm = tl.sqrt(tl.sum(tl.sum(m * m, 1), 0))
            if TRAIN:
                tl.store(Norm + bh * N + c, norm)
            project = norm > RADIUS
            if RADIUS < 1.e-6:
                # Below the reference denominator floor an active write
                # still scales, even if its residual was zero.
                project = project | (tl.max(alpha, 0) > 0.)
            if project:
                m *= RADIUS / tl.maximum(norm, 1.e-6)
        if TRAIN:
            tl.store(Hist + (bh * (N + 1) + N) * D * D + ij, m)
        tl.store(M + idx, m)
        tl.store(G + idx, g)

    @triton.jit
    def _editable_bwd(Q, K, V, W, Out, Hist, Y, Alpha, E, Norm, Pre, Logits,
                      DM, DG, DRead, DLogits, DM0, DG0, DQ, DK, DV, DX, DW, DOut, DBias,
                      N, C: tl.constexpr, D: tl.constexpr, P: tl.constexpr,
                      TAU: tl.constexpr, RADIUS: tl.constexpr):
        bh = tl.program_id(0)
        d = tl.arange(0, D)
        r = tl.arange(0, P)
        ij = d[:, None] * D + d[None, :]
        idx = bh * D * D + ij
        dm = tl.load(DM + idx)
        dg = tl.load(DG + idx)
        w0 = tl.load(W + 3 * d)
        w1 = tl.load(W + 3 * d + 1)
        w2 = tl.load(W + 3 * d + 2)
        wo = tl.load(Out + d)
        dw0 = tl.zeros((D,), tl.float32)
        dw1 = tl.zeros((D,), tl.float32)
        dw2 = tl.zeros((D,), tl.float32)
        dwo = tl.zeros((D,), tl.float32)
        db = 0.
        for step in range(N):
            c = N - 1 - step
            row = (bh * N + c) * C + r
            t = row[:, None] * D + d[None, :]
            mask = r[:, None] < C
            offset = (bh * (N + 1) + c) * D * D + ij
            m = tl.load(Hist + offset)
            k = tl.load(K + t, mask, 0.)
            v = tl.load(V + t, mask, 0.)
            pred = tl.dot(k, tl.trans(m), allow_tf32=False)
            alpha = tl.load(Alpha + row, r < C, 0.)
            dl = tl.load(DLogits + row, r < C, 0.)
            dk = tl.zeros((P, D), tl.float32)
            dv = tl.zeros((P, D), tl.float32)
            norm = tl.load(Norm + bh * N + c)
            # clamp_max(1) passes its gradient at equality, including no-op writes.
            if norm >= tl.maximum(RADIUS, 1.e-6):
                proj = tl.load(Hist + offset + D * D)
                radial = tl.sum(tl.sum(dm * proj, 1), 0) / (RADIUS * RADIUS)
                dm = (RADIUS / norm) * (dm - proj * radial)
            if RADIUS < 1.e-6:
                # A clamped denominator has no radial derivative.
                if (norm < 1.e-6) & ((norm > RADIUS) | (tl.max(alpha, 0) > 0.)):
                    dm *= RADIUS / 1.e-6
            if tl.max(alpha, 0) > 0.:
                e = tl.load(E + t, mask, 0.)
                gram = tl.dot(k, tl.trans(k), allow_tf32=False)
                below = r[:, None] > r[None, :]
                lower = tl.where(below, gram * alpha[:, None], 0.)
                de = tl.dot(k, tl.trans(dm), allow_tf32=False)
                drhs = _wy_solve(lower, de, C, P, True)
                dlower = tl.where(below, -tl.dot(drhs, tl.trans(e), allow_tf32=False), 0.)
                du = dlower * alpha[:, None]
                dk = tl.dot(e, dm, allow_tf32=False)
                dk += tl.dot(du + tl.trans(du), k, allow_tf32=False)
                dv = drhs * alpha[:, None]
                da = tl.sum(dlower * gram, 1) + tl.sum(drhs * (v - pred), 1)
                # Only the symmetric part of the incoming Gram adjoint contributes.
                kg = tl.dot(k, dg + tl.trans(dg), allow_tf32=False)
                da += 0.5 * tl.sum(kg * k, 1)
                dk += alpha[:, None] * kg
                p = tl.sigmoid(tl.load(Logits + row, r < C, 0.))
                dl += tl.where((alpha > 0.) & (alpha < 1.), da * p * (1. - p) / (1. - TAU), 0.)

            y = tl.load(Y + t, mask, 0.)
            sup, pn, inn, vn, cos, denom, ok, raw, norm_sq = _signals(k, y, pred, v)
            pre = tl.load(Pre + t, mask, 0.)
            sig = tl.sigmoid(pre)
            dwo += tl.sum(dl[:, None] * pre * sig, 0)
            db += tl.sum(dl, 0)
            dx = dl[:, None] * wo[None, :] * sig * (1. + pre * (1. - sig))
            tl.store(DX + t, dx, mask)
            dw0 += tl.sum(dx * sup[:, None], 0)
            dw1 += tl.sum(dx * pn[:, None], 0)
            dw2 += tl.sum(dx * inn[:, None], 0)
            # clamp_min passes equality. minimum splits ties between the
            # quadratic form and its key-norm upper bound.
            ds = tl.where(raw >= 0., tl.sum(dx * w0[None, :], 1), 0.)
            draw = tl.where(raw < norm_sq, ds, tl.where(raw == norm_sq, 0.5 * ds, 0.))
            dupper = ds - draw
            dpn = tl.sum(dx * w1[None, :], 1)
            raw_inn = 0.5 * (1. - cos)
            dcos = tl.where(ok & (raw_inn >= 0.) & (raw_inn <= 1.),
                            -0.5 * tl.sum(dx * w2[None, :], 1), 0.)
            dg += tl.dot(tl.trans(draw[:, None] * y), y, allow_tf32=False)
            dk += 2. * (draw[:, None] * (k - y) + dupper[:, None] * k)
            # The norm statistic remains live even if innovation was masked.
            dpn -= dcos * cos / tl.where(ok, pn, 1.)
            dp = (dpn / tl.where(pn > 0., pn, 1.))[:, None] * pred
            dp += (dcos / denom)[:, None] * v - dv
            dv += (dcos / denom)[:, None] * pred - (dcos * cos / tl.where(ok, vn * vn, 1.))[:, None] * v
            dk += tl.dot(dp, m, allow_tf32=False)
            dm += tl.dot(tl.trans(dp), k, allow_tf32=False)
            q = tl.load(Q + t, mask, 0.)
            dr = tl.load(DRead + t, mask, 0.)
            dm += tl.dot(tl.trans(dr), q, allow_tf32=False)
            tl.store(DQ + t, tl.dot(dr, m, allow_tf32=False), mask)
            tl.store(DK + t, dk, mask)
            tl.store(DV + t, dv, mask)
        tl.store(DM0 + idx, dm)
        tl.store(DG0 + idx, dg)
        tl.store(DW + (bh * D + d) * 3, dw0)
        tl.store(DW + (bh * D + d) * 3 + 1, dw1)
        tl.store(DW + (bh * D + d) * 3 + 2, dw2)
        tl.store(DOut + bh * D + d, dwo)
        tl.store(DBias + bh, db)


    @triton.jit
    def _slot_update(sk, sv, K, V, W, t):
        w = tl.load(W + t)
        # Match the log1p clamp in _slots_chunk even if sigmoid and
        # softmax both round to one. The incoming term is not clamped.
        keep = 1. - tl.minimum(w, 1. - 1.e-7)
        sk = keep[:, None] * sk + w[:, None] * tl.load(K + t)[None, :]
        sv = keep[:, None] * sv + w[:, None] * tl.load(V + t)[None, :]
        return sk, sv

    @triton.jit
    def _slot_attention(sk, q, D: tl.constexpr):
        scores = tl.sum(sk * q[None, :], 1) * (D ** 0.5)
        exp = tl.exp(scores - tl.max(scores, 0))
        return exp / tl.sum(exp, 0)

    @triton.jit
    def _slots_fwd(SK, SV, Q, K, V, W, LK, LV, Read, HK, HV, Donor, Dist2,
                   N, C: tl.constexpr, D: tl.constexpr, TRAIN: tl.constexpr, HEADS: tl.constexpr):
        bh = tl.program_id(0)
        d = tl.arange(0, D)
        ij = d[:, None] * D + d[None, :]
        sk = tl.load(SK + bh * D * D + ij)
        sv = tl.load(SV + bh * D * D + ij)
        if HEADS:
            peer = bh + (1 - 2 * ((bh // HEADS) % 2)) * HEADS
            pk = tl.load(SK + peer * D * D + ij)
            pv = tl.load(SV + peer * D * D + ij)
        for c in range(N):
            if TRAIN:
                offset = (bh * N + c) * D * D + ij
                tl.store(HK + offset, sk)
                tl.store(HV + offset, sv)
            for i in range(C):
                row = (bh * N + c) * C + i
                t = row * D + d
                q = tl.load(Q + t)
                sk, sv = _slot_update(sk, sv, K, V, W, t)
                attn = _slot_attention(sk, q, D)
                tl.store(Read + t, tl.sum(attn[:, None] * sv, 0))
                if HEADS:
                    u = ((peer * N + c) * C + i) * D + d
                    pk, pv = _slot_update(pk, pv, K, V, W, u)
                    replay = _slot_attention(pk, q, D)
                    tl.store(Donor + t, tl.sum(replay[:, None] * pv, 0))
                    diff = (sk - pk) * (sk - pk) + (sv - pv) * (sv - pv)
                    tl.store(Dist2 + row, tl.sum(tl.sum(diff, 1), 0))
        tl.store(LK + bh * D * D + ij, sk)
        tl.store(LV + bh * D * D + ij, sv)

    @triton.jit
    def _slot_adjoint(sk, sv, dsk, dsv, Q, K, V, W, DR, DQ, DK, DV, DW, t, D: tl.constexpr):
        """Reverse one post-write read and its two diagonal affine updates."""
        q = tl.load(Q + t)
        dr = tl.load(DR + t)
        k = tl.load(K + t)
        v = tl.load(V + t)
        w = tl.load(W + t)
        nk, nv = _slot_update(sk, sv, K, V, W, t)
        attn = _slot_attention(nk, q, D)
        da = tl.sum(nv * dr[None, :], 1)
        ds = attn * (da - tl.sum(da * attn, 0)) * (D ** 0.5)
        tl.store(DQ + t, tl.sum(ds[:, None] * nk, 0))
        dsk += ds[:, None] * q[None, :]
        dsv += attn[:, None] * dr[None, :]
        tl.store(DK + t, tl.sum(w[:, None] * dsk, 0))
        tl.store(DV + t, tl.sum(w[:, None] * dsv, 0))
        live = w <= 1. - 1.e-7
        dw = dsk * (k[None, :] - tl.where(live[:, None], sk, 0.))
        dw += dsv * (v[None, :] - tl.where(live[:, None], sv, 0.))
        tl.store(DW + t, tl.sum(dw, 1))
        keep = 1. - tl.minimum(w, 1. - 1.e-7)
        return dsk * keep[:, None], dsv * keep[:, None]

    @triton.jit
    def _slots_bwd(Q, K, V, W, HK, HV, DLK, DLV, DR, DSK, DSV, DQ, DK, DV, DW,
                   N, C: tl.constexpr, D: tl.constexpr):
        bh = tl.program_id(0)
        d = tl.arange(0, D)
        ij = d[:, None] * D + d[None, :]
        dsk = tl.load(DLK + bh * D * D + ij)
        dsv = tl.load(DLV + bh * D * D + ij)
        for rev in range(N):
            c = bh * N + N - 1 - rev
            hk = tl.load(HK + c * D * D + ij)
            hv = tl.load(HV + c * D * D + ij)
            # Rebuild four adjacent states at a time. Replaying from the
            # boundary avoids unstable division by (1-w) and bounds register
            # pressure independently of C. No token tables leave the CTA.
            for group in range(C // 4):
                start = C - 4 * (group + 1)
                sk = hk
                sv = hv
                for j in range(start):
                    sk, sv = _slot_update(sk, sv, K, V, W, (c * C + j) * D + d)
                t = (c * C + start) * D + d
                k1, v1 = _slot_update(sk, sv, K, V, W, t)
                k2, v2 = _slot_update(k1, v1, K, V, W, t + D)
                k3, v3 = _slot_update(k2, v2, K, V, W, t + 2 * D)
                dsk, dsv = _slot_adjoint(k3, v3, dsk, dsv, Q, K, V, W, DR, DQ, DK, DV, DW, t + 3 * D, D)
                dsk, dsv = _slot_adjoint(k2, v2, dsk, dsv, Q, K, V, W, DR, DQ, DK, DV, DW, t + 2 * D, D)
                dsk, dsv = _slot_adjoint(k1, v1, dsk, dsv, Q, K, V, W, DR, DQ, DK, DV, DW, t + D, D)
                dsk, dsv = _slot_adjoint(sk, sv, dsk, dsv, Q, K, V, W, DR, DQ, DK, DV, DW, t, D)
        tl.store(DSK + bh * D * D + ij, dsk)
        tl.store(DSV + bh * D * D + ij, dsv)


    @triton.jit
    def _gdn_coefficients(a, b, k, BLOCK_C: tl.constexpr):
        """Log-domain prefix and causal ratios, including a final-state row."""
        t = tl.arange(0, BLOCK_C)
        causal = t[:, None] >= t[None, :]
        log_a = tl.log(a)
        lp = tl.sum(tl.where(causal, log_a[None, :], 0.0), axis=1)
        end = tl.sum(log_a, axis=0)
        log_ratio = tl.where(causal, lp[:, None] - lp[None, :], 0.0)
        ratio = tl.where(causal, tl.exp(log_ratio), 0.0)
        gram = tl.dot(k, tl.trans(k), allow_tf32=False)
        coeff = tl.where(t[:, None] > t[None, :], gram * ratio, 0.0)
        return tl.exp(lp), ratio, tl.exp(end), tl.exp(end - lp), coeff, coeff * b[:, None]


    @triton.jit
    def _gdn_step(s, q, k, v, a, b, C: tl.constexpr, BLOCK_C: tl.constexpr):
        p, r, pe, re, _, lower = _gdn_coefficients(a, b, k, BLOCK_C)
        rhs = (v - p[:, None] * tl.dot(k, tl.trans(s), allow_tf32=False)) * b[:, None]
        e = _wy_solve(lower, rhs, C, BLOCK_C, False)
        z = tl.dot(q, tl.trans(k), allow_tf32=False) * r
        read = p[:, None] * tl.dot(q, tl.trans(s), allow_tf32=False)
        read += tl.dot(z, e, allow_tf32=False)
        last = pe * s + tl.dot(tl.trans(e), k * re[:, None], allow_tf32=False)
        return last, read, e


    @triton.jit
    def _gdn_fwd(S0, Q, K, V, A, B, Last, Read, History, Errors, Donor, Dist2,
                 L, D: tl.constexpr, C: tl.constexpr, BLOCK_C: tl.constexpr,
                 TRAIN: tl.constexpr, HEADS: tl.constexpr):
        bh = tl.program_id(0)
        t = tl.arange(0, BLOCK_C)
        d = tl.arange(0, D)
        matrix = d[:, None] * D + d[None, :]
        s = tl.load(S0 + bh * D * D + matrix)
        if HEADS:
            peer = bh + (1 - 2 * ((bh // HEADS) % 2)) * HEADS
            other = tl.load(S0 + peer * D * D + matrix)
        for c in range(0, L // C):
            row = bh * L + c * C + t
            tile = row[:, None] * D + d[None, :]
            q = tl.load(Q + tile, t[:, None] < C, 0.0)
            k = tl.load(K + tile, t[:, None] < C, 0.0)
            v = tl.load(V + tile, t[:, None] < C, 0.0)
            a = tl.load(A + row, t < C, 1.0)
            b = tl.load(B + row, t < C, 0.0)
            last, read, e = _gdn_step(s, q, k, v, a, b, C, BLOCK_C)
            tl.store(Read + tile, read, t[:, None] < C)
            if TRAIN:
                tl.store(History + (bh * (L // C) + c) * D * D + matrix, s)
                tl.store(Errors + tile, e, t[:, None] < C)
            if HEADS:
                # Keep the host probe and replay the peer's trajectory. Only
                # scalar distances leave the block, never L full D x D tables.
                peer_row = peer * L + c * C + t
                peer_tile = peer_row[:, None] * D + d[None, :]
                pk = tl.load(K + peer_tile, t[:, None] < C, 0.0)
                pv = tl.load(V + peer_tile, t[:, None] < C, 0.0)
                pa = tl.load(A + peer_row, t < C, 1.0)
                pb = tl.load(B + peer_row, t < C, 0.0)
                next_other, donor, oe = _gdn_step(other, q, pk, pv, pa, pb, C, BLOCK_C)
                tl.store(Donor + tile, donor, t[:, None] < C)
                host_state = s
                peer_state = other
                for i in range(0, C):
                    ei = tl.sum(tl.where(t[:, None] == i, e, 0.0), axis=0)
                    oi = tl.sum(tl.where(t[:, None] == i, oe, 0.0), axis=0)
                    hi = bh * L + c * C + i
                    pi = peer * L + c * C + i
                    hk = tl.load(K + hi * D + d)
                    ok = tl.load(K + pi * D + d)
                    host_state = host_state * tl.load(A + hi) + ei[:, None] * hk[None, :]
                    peer_state = peer_state * tl.load(A + pi) + oi[:, None] * ok[None, :]
                    delta = host_state - peer_state
                    tl.store(Dist2 + hi, tl.sum(tl.sum(delta * delta, axis=1), axis=0))
                other = next_other
            s = last
        tl.store(Last + bh * D * D + matrix, s)


    @triton.jit
    def _gdn_bwd(Q, K, V, A, B, History, Errors, DLast, DRead, DS0, DQ, DK, DV, DA, DB,
                 L, D: tl.constexpr, C: tl.constexpr, BLOCK_C: tl.constexpr):
        bh = tl.program_id(0)
        t = tl.arange(0, BLOCK_C)
        d = tl.arange(0, D)
        matrix = d[:, None] * D + d[None, :]
        ds = tl.load(DLast + bh * D * D + matrix)
        for rev in range(0, L // C):
            c = L // C - 1 - rev
            row = bh * L + c * C + t
            tile = row[:, None] * D + d[None, :]
            q = tl.load(Q + tile, t[:, None] < C, 0.0)
            k = tl.load(K + tile, t[:, None] < C, 0.0)
            v = tl.load(V + tile, t[:, None] < C, 0.0)
            a = tl.load(A + row, t < C, 1.0)
            b = tl.load(B + row, t < C, 0.0)
            e = tl.load(Errors + tile, t[:, None] < C, 0.0)
            dr = tl.load(DRead + tile, t[:, None] < C, 0.0)
            p, r, pe, re, coeff, lower = _gdn_coefficients(a, b, k, BLOCK_C)

            # Adjoint of the post-write reads and the outgoing boundary.
            z = tl.dot(q, tl.trans(k), allow_tf32=False) * r
            dz = tl.dot(dr, tl.trans(e), allow_tf32=False)
            de = tl.dot(k * re[:, None], tl.trans(ds), allow_tf32=False)
            de += tl.dot(tl.trans(z), dr, allow_tf32=False)
            dk_end = tl.dot(e, ds, allow_tf32=False) * re[:, None]
            # Load the history only after both ds products. This keeps their
            # two D x D dot operands from overlapping in shared memory on SM75.
            s = tl.load(History + (bh * (L // C) + c) * D * D + matrix)
            dq = tl.dot(dr * p[:, None], s, allow_tf32=False)
            dq += tl.dot(dz * r, k, allow_tf32=False)
            tl.store(DQ + tile, dq, t[:, None] < C)

            # (I + lower)^T d_rhs = dE. Only the strict lower triangle
            # contributes to beta, log-ratios and the symmetric Gram product.
            drhs = _wy_solve(lower, de, C, BLOCK_C, True)
            dl = -tl.dot(drhs, tl.trans(e), allow_tf32=False)
            dl = tl.where(t[:, None] > t[None, :], dl, 0.0)
            dgram = (dl * b[:, None]) * r
            dv = drhs * b[:, None]
            tl.store(DV + tile, dv, t[:, None] < C)
            pred = tl.dot(k, tl.trans(s), allow_tf32=False) * p[:, None]
            # DB is dL/dbeta even at beta=0. Autograd through gdn_write_gate
            # applies the A2-DZ mask and scale only to the write-logit path.
            db = tl.sum(drhs * (v - pred), axis=1) + tl.sum(dl * coeff, axis=1)
            tl.store(DB + row, db, t < C)
            dk = dk_end + tl.dot(tl.trans(dz * r), q, allow_tf32=False)
            dk += tl.dot(dgram + tl.trans(dgram), k, allow_tf32=False)
            dk -= tl.dot(dv * p[:, None], s, allow_tf32=False)
            tl.store(DK + tile, dk, t[:, None] < C)

            # R_ij = exp(lp_i - lp_j), so its adjoint adds row sums and
            # subtracts column sums. The last-state ratio is an extra row.
            dlog_ratio = dz * z + dl * lower
            dlog_end_ratio = tl.sum(dk_end * k, axis=1)
            dlog_end = pe * tl.sum(tl.sum(ds * s, axis=1), axis=0) + tl.sum(dlog_end_ratio, axis=0)
            base = tl.dot(q, tl.trans(s), allow_tf32=False) * p[:, None]
            dlp = tl.sum(base * dr - pred * dv, axis=1)
            dlp += tl.sum(dlog_ratio, axis=1) - tl.sum(dlog_ratio, axis=0) - dlog_end_ratio
            dlog_a = tl.sum(tl.where(t[:, None] <= t[None, :], dlp[None, :], 0.0), axis=1)
            tl.store(DA + row, (dlog_a + dlog_end) / a, t < C)
            ds = pe * ds + tl.dot(tl.trans(dr * p[:, None]), q, allow_tf32=False)
            ds -= tl.dot(tl.trans(dv * p[:, None]), k, allow_tf32=False)
        tl.store(DS0 + bh * D * D + matrix, ds)


class _GDN(torch.autograd.Function):
    """Gated DeltaNet WY scan. All inputs are contiguous and flattened over B,H."""

    @staticmethod
    def forward(ctx, state, q, k, v, decay, beta, C, training, swap_heads):
        bh, length, d = q.shape
        grid = (bh,)
        params = (length, d, C, max(C, 16))
        last, read = torch.empty_like(state), torch.empty_like(q)
        history = q.new_empty((bh, length // C, d, d) if training else (0,))
        errors = q.new_empty(q.shape if training else (0,))
        donor = q.new_empty(q.shape if swap_heads else (0,))
        dist2 = q.new_empty(decay.shape if swap_heads else (0,))
        ctx.mark_non_differentiable(donor, dist2)
        if training:
            saved = q, k, v, decay, beta, history, errors
            ctx.save_for_backward(*saved)
            ctx.params = params
            # Precompile without launching. Unsupported backward configurations
            # can still select the reference before the first fused forward.
            _precompile(_gdn_bwd, *saved, last, read, state, q, k, v, decay, beta, *params, grid=grid)
        _gdn_fwd[grid](state, q, k, v, decay, beta, last, read, history, errors, donor, dist2,
                       *params, training, swap_heads, num_stages=1)
        return last, read, donor, dist2

    @staticmethod
    def backward(ctx, dlast, dread, _donor, _dist2):
        q, k, v, decay, beta, history, errors = ctx.saved_tensors
        ds = torch.empty_like(dlast, memory_format=torch.contiguous_format)
        grads = tuple(torch.empty_like(t) for t in (q, k, v, decay, beta))
        _gdn_bwd[(q.size(0),)](q, k, v, decay, beta, history, errors,
                              dlast.contiguous(), dread.contiguous(), ds, *grads, *ctx.params, num_stages=1)
        return ds, *grads, None, None, None


def gdn_chunk_scan(state, q, k, v, decay, beta, *, C=16, swap_heads=0):
    """Return the outgoing state, post-write reads and optional donor diagnostics.

    Both host and donor use the caller's differentiable beta (sigmoid or
    A2-DZ). Keep the transform outside _GDN to share its exact FP32 forward
    and subgradient with eager decode. Even a fully closed chunk must decay.
    """
    return _dispatch("gdn", _GDN, (state, q, k, v, decay, beta), C, swap_heads)


class _Slots(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sk, sv, q, k, v, w, C, training, swap_heads):
        bh, length, d = q.shape
        n = length // C
        params = n, C, d
        warps = 8 if d == 64 else 4
        lk, lv, read = map(torch.empty_like, (sk, sv, q))
        empty = q.new_empty(0)
        donor = torch.empty_like(q) if swap_heads else empty
        dist2 = q.new_empty((bh, length)) if swap_heads else empty
        ctx.mark_non_differentiable(donor, dist2)
        if training:
            hk, hv = (q.new_empty((bh, n, d, d)) for _ in range(2))
            saved = q, k, v, w, hk, hv
            ctx.save_for_backward(*saved)
            ctx.params = params
            ctx.warps = warps
            _precompile(_slots_bwd, *saved, lk, lv, read, sk, sv, q, k, v, w,
                        *params, grid=(bh,), num_warps=warps)
        else:
            hk = hv = empty
        _slots_fwd[(bh,)](sk, sv, q, k, v, w, lk, lv, read, hk, hv, donor, dist2,
                          *params, training, swap_heads, num_warps=warps, num_stages=1)
        return lk, lv, read, donor, dist2

    @staticmethod
    def backward(ctx, dlk, dlv, dr, _donor, _dist2):
        q = ctx.saved_tensors[0]
        dsk, dsv = (q.new_empty((q.size(0), q.size(2), q.size(2))) for _ in range(2))
        dq, dk, dv, dw = (torch.empty_like(q) for _ in range(4))
        _slots_bwd[(q.size(0),)](*ctx.saved_tensors, dlk.contiguous(), dlv.contiguous(),
                                 dr.contiguous(), dsk, dsv, dq, dk, dv, dw, *ctx.params,
                                 num_warps=ctx.warps, num_stages=1)
        return dsk, dsv, dq, dk, dv, dw, None, None, None


def slots_chunk_scan(sk, sv, q, k, v, w, *, C=16, swap_heads=0):
    """Return both final tables, post-write reads and optional donor diagnostics."""
    return _dispatch("slots", _Slots, (sk, sv, q, k, v, w), C, swap_heads)


class _Editable(torch.autograd.Function):
    @staticmethod
    def forward(ctx, m0, g0, q, k, v, valid, x, w, out, bias, C, training, history, tau, radius):
        bh, length, d = q.shape
        n = length // C
        params = (n, C, d, max(16, C))
        warps = 4
        m, g, read = map(torch.empty_like, (m0, g0, q))
        logits = q.new_empty((bh, length))
        empty = q.new_empty(0)
        hist = q.new_empty((bh, n + 1, d, d)) if training or history else empty
        if training:
            y, e, pre = (torch.empty_like(q) for _ in range(3))
            alpha, norm = torch.empty_like(logits), q.new_empty((bh, n))
            saved = (q, k, v, w, out, hist, y, alpha, e, norm, pre, logits)
            ctx.params = (*params, tau, radius)
            ctx.warps = warps
            ctx.save_for_backward(*saved)
            _precompile(_editable_bwd, *saved, m, g, read, logits, m0, g0, q, k, v, x, w, out, bias,
                        *ctx.params, grid=(bh,), num_warps=warps)
        else:
            y = alpha = e = norm = pre = empty
        _editable_fwd[(bh,)](m0, g0, q, k, v, valid, x, w, out, bias,
                             m, g, read, logits, hist, y, alpha, e, norm, pre,
                             *params, training, history, tau, radius, num_warps=warps, num_stages=1)
        boundaries = hist[:, :n] if history else empty
        ctx.mark_non_differentiable(boundaries)
        return m, g, read, logits, boundaries

    @staticmethod
    def backward(ctx, dm, dg, dr, dl, _):
        q = ctx.saved_tensors[0]
        bh, _, d = q.shape
        dm0, dg0 = (q.new_empty((bh, d, d)) for _ in range(2))
        dq, dk, dv, dx = (torch.empty_like(q) for _ in range(4))
        dw = q.new_empty((bh, d, 3))
        do = q.new_empty((bh, 1, d))
        db = q.new_empty((bh, 1))
        _editable_bwd[(bh,)](*ctx.saved_tensors, dm.contiguous(), dg.contiguous(),
                             dr.contiguous(), dl.contiguous(), dm0, dg0, dq, dk, dv, dx,
                             dw, do, db, *ctx.params, num_warps=ctx.warps, num_stages=1)
        return (dm0, dg0, dq, dk, dv, None, dx, dw.sum(0), do.sum(0), db.sum(0),
                None, None, None, None, None)


def editable_chunk_scan(m0, g0, q, k, v, valid, x, w_stats, w_out, b_out, *,
                        C=16, tau=0.4, max_frob_norm=16., return_M_history=False):
    """Return M, G, reads, logits, and (optionally) the pre-write boundaries."""
    if not max_frob_norm > 0:
        raise ValueError("max_frob_norm must be positive")
    return _dispatch("editable", _Editable, (m0, g0, q, k, v, valid, x, w_stats, w_out, b_out),
                     C, return_M_history, tau, max_frob_norm)
