"""Track 6 M3 trigger, chronological Condition 7 streams and native R2 adapter."""
from __future__ import annotations

from typing import Mapping, NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hegelkv.executor import HegelKVExecutor, _DeltaMemory
from hegelkv.interface import Config
from hegelkv.modules.m3_hegel import FourStageCUSUMTrigger, _decision_relevance
from remapkv.benchmark import Context, D_CTX, _SURFACES, _basis
from remapkv.core import (
    deadzone_gate, diagonal_support, gram_support_cholesky, guarded_directional_innovation,
    signed_norm,
)


ARMS = (
    "t6_m3_legacy", "t6_m3_no_deadzone", "t6_m3_diag_gram",
    "t6_m3_no_cusum", "t6_m3_revived_full",
)
SLICES = (
    "cond7_quoted_hyp_rej", "noise_1000_to_1", "sustained_vs_spike",
    "correlated_keys_contradiction",
)


class NativeTrace(NamedTuple):
    """Per-event scores from the actual native write recurrence."""

    direct: Tensor
    commit: Tensor
    alpha: Tensor
    waiting: Tensor
    three: Tensor
    persistence: Tensor


class RevivedM3CUSUMTrigger(FourStageCUSUMTrigger):
    """Reuse M3's hook and resumable scan. Only the latter advances private memory."""

    def __init__(
        self, cfg: Config, *, use_diag_gram: bool = False, disable_deadzone: bool = False,
        disable_cusum: bool = False, disable_decision_rel: bool = False,
        lambda_g: float = 1.0, tau_dz: float = 0.5, eps: float = 1e-6,
        kappa: float = 0.25, h_thr: float = 1.75, temperature: float = 0.25,
    ) -> None:
        super().__init__(
            cfg, disable_cusum=disable_cusum, disable_decision_rel=disable_decision_rel,
            lambda_g=lambda_g, kappa=kappa, h_thr=h_thr, temperature=temperature,
        )
        if not 0 <= tau_dz < 1 or eps <= 0:
            raise ValueError("expected 0 <= tau_dz < 1 and positive eps")
        self.use_diag_gram, self.disable_deadzone = use_diag_gram, disable_deadzone
        self.tau_dz, self.eps = tau_dz, eps
        self.pending_threshold = tau_dz
        d = cfg.state_dim
        self.elig_net = nn.Sequential(nn.Linear(d + 3, 32), nn.GELU(), nn.Linear(32, 1))
        # Both polarities of a strong utterance are direct candidates. Weak
        # observations need persistence. The cue strength is learned jointly
        # with probe relevance and the signed context coordinates.
        self.direct_net = nn.Linear(d + 2, 1)
        self.native_steps: list[NativeTrace] | None = None
        self.zero_persistence = False
        with torch.no_grad():
            self.elig_net[-1].bias.fill_(1.0)
            self.direct_net.weight.zero_()
            self.direct_net.weight[0, -2:] = torch.tensor([3.0, 1.0])
            self.direct_net.bias.fill_(-5.0)
            self.c_w.fill_(0.25)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> dict[str, Tensor]:
        state = super().init_state(batch_size, device, dtype)
        diag = state.pop("trigger.key_gram_diag")
        d = self.cfg.state_dim
        state["trigger.gram_full"] = diag.new_zeros(batch_size, d, d)
        # Last two candidate observations (unit key, unit value, bounded z).
        # These are tentative evidence, separate from the committed Page statistic.
        state["trigger.pending"] = diag.new_zeros(batch_size, 2, 2 * d + 1)
        return state

    def support(self, gram: Tensor, k: Tensor) -> Tensor:
        columns = k.unsqueeze(-1)
        if self.use_diag_gram:
            return diagonal_support(gram.diagonal(dim1=-2, dim2=-1), columns, self.lambda_g).squeeze(-1)
        return gram_support_cholesky(gram, columns, self.lambda_g).squeeze(-1)

    def _page(
        self, state: Mapping[str, Tensor], k: Tensor, direction: Tensor, z: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if self.disable_cusum:
            empty = torch.zeros_like(z, dtype=torch.bool)
            return torch.zeros_like(z), torch.ones_like(z), empty, empty
        d = k.size(-1)
        keys, values, shocks = state["trigger.pending"].split((d, d, 1), dim=-1)
        # Require the same address AND direction. Replaying at most two
        # matching shocks avoids advancing cusum_s on uncommitted prefixes.
        matches = ((keys * k[:, None]).sum(-1) > 0.9) & ((values * direction[:, None]).sum(-1) > 0.9)
        last = matches[:, 1]
        three = last & matches[:, 0]
        cusum = state["trigger.cusum_s"]
        if not self.disable_deadzone:  # Soft writes already advanced the statistic.
            for i, include in enumerate((three, last)):
                cusum = torch.where(include, F.relu(cusum + shocks[:, i, 0] - self.kappa), cusum)
        s = F.relu(cusum + z - self.kappa)
        persistence = three * torch.sigmoid((s - self.h_thr) / self.temperature)
        return s, persistence, last, three

    def _step(
        self, event_k: Tensor, event_v: Tensor, event_ctx: Tensor, state: Mapping[str, Tensor],
        probes: Tensor, *, advance_slow: bool,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor], Tensor]:
        gram = state["trigger.gram_full"]
        noise, local = state["trigger.noise_ema"], state["trigger.local_pred"]
        prev = state.get("memory.slow")
        if prev is None:
            prev = torch.zeros_like(gram)
        with torch.autocast(device_type=gram.device.type, enabled=False):
            slow, ctx = prev.to(gram), event_ctx.to(gram)
            # An invalid vector cannot supply a direction, including to the
            # auxiliary eligibility loss or the pending observation window.
            key = event_k.masked_fill(~event_k.isfinite().all(-1, keepdim=True), 0)
            v = event_v.masked_fill(~event_v.isfinite().all(-1, keepdim=True), 0).to(gram)
            k, valid_k = signed_norm(key.to(gram), self.eps)
            direction, valid_v = signed_norm(v, self.eps)
            core = torch.bmm(slow, k.unsqueeze(-1)).squeeze(-1)
            f_sup = self.support(gram, k)
            s_resp = core.norm(dim=-1)
            delta = guarded_directional_innovation(core, v, self.eps)
            features = torch.cat((ctx, torch.stack((f_sup, s_resp, delta), -1)), -1)

            # 1. Discount shocks already explained by the committed local prediction.
            residual = v - core
            r_core = residual.norm(dim=-1)
            r_local = torch.where(state["trigger.has_pred"], (v - local).norm(dim=-1), r_core)
            weight = 0.5 + 0.5 * (r_local / (r_core + self.eps)).clamp_max(1)
            # 2. Use lagged noise only and bound each Page contribution.
            z = weight * (r_core / noise.clamp_min(self.eps)).clamp_max(3)
            s, persistence, last, three = self._page(state, k, direction, z)
            if self.zero_persistence:
                persistence = torch.zeros_like(persistence)
            # 3. Simulate the rank-one edit on prefix probes, including winner reversals.
            impact = torch.zeros_like(z)
            if not self.disable_decision_rel and probes.size(1):
                impact = _decision_relevance(k, residual, slow, probes.to(gram), self.alpha)

        # 4. Keep the direct path and the cost-sensitive persistence path.
        def score(head: nn.Module, inputs: Tensor) -> Tensor:
            return head(inputs.to(self.c_w.dtype)).squeeze(-1).to(gram)

        raw = score(self.elig_net, features)
        direct = score(self.direct_net, torch.cat((ctx, ctx.norm(dim=-1, keepdim=True), impact[:, None]), -1))
        stats = torch.stack((r_core, r_local, z, f_sup, impact, s), -1)
        gain = score(self.gain_net, torch.cat((stats, ctx), -1))
        value = torch.sigmoid((gain - self.c_w) / self.temperature)
        p_direct = direct.sigmoid()
        confidence = p_direct + (1 - p_direct) * persistence * value
        logits = torch.logit(raw.sigmoid() * confidence, eps=self.eps)
        if self.disable_deadzone:
            alpha = logits.sigmoid().masked_fill(~(valid_k & valid_v), 0)
        else:
            alpha = deadzone_gate(logits, tau=self.tau_dz, valid_k=valid_k, valid_v=valid_v)
        fast = score(self.fast_net, torch.cat((z[:, None], r_local[:, None], ctx), -1))
        gate = alpha[:, None]
        if self.cfg.shells > 1:
            gate = torch.cat(((alpha * fast.sigmoid())[:, None], gate.expand(-1, self.cfg.shells - 1)), -1)

        noop = alpha == 0
        candidate = torch.cat((k, direction, z[:, None]), -1)
        # A mismatch starts a fresh run of one. In particular B,A must
        # discard B immediately, even before the next observation arrives.
        previous = torch.where(last[:, None], state["trigger.pending"][:, 1], 0.0)
        pending = torch.stack((previous, candidate), dim=1)
        waiting = valid_k & valid_v & (raw.sigmoid() > self.pending_threshold) & (logits.sigmoid() <= self.tau_dz)
        if self.native_steps is not None:
            self.native_steps.append(NativeTrace(direct, logits, alpha, waiting, three, persistence))
        updated = {
            "trigger.pending": torch.where(waiting[:, None, None], pending, 0.0),
            "trigger.has_pred": state["trigger.has_pred"] | ~noop,
            "trigger.local_pred": torch.where(noop[:, None], local, event_v.to(local)),
            "trigger.noise_ema": torch.where(noop, noise, torch.lerp(noise, r_core, 0.1)),
            "trigger.cusum_s": torch.where(noop, state["trigger.cusum_s"], torch.where(alpha >= 0.5, 0.0, s)),
            "trigger.gram_full": torch.where(
                noop[:, None, None], gram, gram + alpha[:, None, None] * (k[:, :, None] * k[:, None]),
            ),
        }
        if advance_slow:
            next_slow = slow + (alpha[:, None] * residual)[:, :, None] * k[:, None]
            updated["memory.slow"] = torch.where(noop[:, None, None], prev, next_slow.to(prev))
        return gate, raw, updated, raw.new_zeros(())


def build_trigger(arm: str, cfg: Config) -> FourStageCUSUMTrigger:
    if arm not in ARMS:
        raise ValueError(f"unknown Track 6 arm {arm!r}")
    if arm == "t6_m3_legacy":
        return FourStageCUSUMTrigger(cfg).requires_grad_(False)
    return RevivedM3CUSUMTrigger(
        cfg, use_diag_gram=arm == "t6_m3_diag_gram", disable_cusum=arm == "t6_m3_no_cusum",
        disable_deadzone=arm == "t6_m3_no_deadzone",
    )


class _MaskedDeltaMemory(_DeltaMemory):
    """Keep native M1's rates, parameters and readout, preserving signed zeros."""

    def update(self, state, event_k, event_v, event_ctx, gate):
        out, aux, diag = super().update(state, event_k, event_v, event_ctx, gate)
        for name, index in (("memory.fast", 0), ("memory.slow", -1)):
            out[name] = torch.where(gate[:, index, None, None] == 0, state[name], out[name].to(state[name]))
        return out, aux, diag


class _NativeR2(HegelKVExecutor):
    def _event_stream(self, batch, h_ctrl, cut):
        # Preserve the native event schedule and value features. Give the
        # key and cue projections their own causal taps instead of projecting
        # the endpoint three times. All events use the same redacted vectors.
        (_, v, _), pos, counts, resets = super()._event_stream(batch, h_ctrl, cut)
        rows = torch.arange(len(pos), device=pos.device)[:, None]
        d = self.cfg.state_dim

        def lagged(lag: int, head: int) -> Tensor:
            x = h_ctrl[rows, (pos - lag).clamp_min(0)]
            block = slice(head * d, (head + 1) * d)
            return F.linear(x, self.events.weight[block], self.events.bias[block]).masked_fill(
                (pos < lag)[..., None], 0)

        # Compare innovations on the same unit scale as the synthetic
        # observations. A symbol's projected norm must not set its authority.
        return (lagged(1, 0), F.normalize(v, dim=-1, eps=1e-6), lagged(2, 2)), pos, counts, resets

    def scored_forward(self, public, *, return_trace=False, zero_persistence=False):
        """Scope optional scores and counterfactual to one public-only forward."""
        trigger = self.trigger
        if not isinstance(trigger, RevivedM3CUSUMTrigger):
            return self(public, return_trace=return_trace), None
        steps = []
        trigger.native_steps = None if zero_persistence else steps
        trigger.zero_persistence = zero_persistence
        try:
            result = self(public, return_trace=return_trace)
        finally:
            trigger.native_steps = None
            trigger.zero_persistence = False
        trace = NativeTrace(*(torch.stack(col, 1) for col in zip(*steps))) if steps else None
        return result, trace


def build_r2_model(arm: str, cfg: Config) -> HegelKVExecutor:
    # A different number of trigger parameters must not change the initial
    # weights of the shared frontend, directory or answer heads.
    with torch.random.fork_rng(devices=[]):
        trigger = build_trigger(arm, cfg)
        if isinstance(trigger, RevivedM3CUSUMTrigger):
            # Native projected feature norm carries no authority. Give
            # the causal context projection a gradient from the first step.
            with torch.no_grad():
                trigger.direct_net.weight[0, :-2].normal_(std=0.1)
                trigger.direct_net.weight[0, -2:].zero_()
                trigger.direct_net.bias.fill_(-2.0)
                trigger.elig_net[-1].bias.zero_()
            # Native churn raises the lagged noise scale to roughly one
            # residual. Require one net unit of Page evidence across the run.
            trigger.h_thr = 1.0
            # A below-majority candidate cannot support a durable write
            # even with perfect confidence. Exclude it from Page replay.
            trigger.pending_threshold = (1 + trigger.tau_dz) / 2
    return _NativeR2(cfg, trigger=trigger, memory=_MaskedDeltaMemory(cfg))


class StreamInputs(NamedTuple):
    """An established binding followed by chronological public candidates."""

    initial_k: Tensor
    initial_v: Tensor
    k: Tensor
    v: Tensor
    cues: Tensor


class StreamBatch(NamedTuple):
    public: StreamInputs
    labels: Tensor                      # slow commits [rows, time]
    context: Tensor                     # surface class for eligibility supervision


def sample_stream(
    slice_name: str, batch_size: int, *, seed: int, split: str = "test", dim: int = 32,
    device: torch.device | str = "cpu",
) -> StreamBatch:
    """Each scene includes all matched worlds and their exact surface antipodes.

    Layout before flattening is [scene, world, polarity, time, feature].
    The training and test halves of the ReMapKV bank share no nuisance template.
    """
    if slice_name not in SLICES or split not in ("train", "test", "ood"):
        raise ValueError("unknown stream or split")
    if batch_size < 1 or dim < 4:
        raise ValueError("need a positive scene count and dim >= 4")
    rng = torch.Generator().manual_seed(seed)
    b = batch_size

    def directions(*size: int) -> Tensor:
        return F.normalize(torch.randn(*size, dim, generator=rng), dim=-1)

    key, old = directions(b), directions(b)
    new = directions(b)
    new = F.normalize(new - (new * old).sum(-1, keepdim=True) * old, dim=-1)
    if slice_name == "cond7_quoted_hyp_rej":
        context = torch.arange(Context.ASSERTION, Context.MENTION + 1)[None, :, None].expand(b, -1, -1)
    elif slice_name == "noise_1000_to_1":
        context = torch.randint(Context.QUOTED, Context.MENTION + 1, (b, 1, 1001), generator=rng)
        context[:, :, ::2] = Context.BACKGROUND
        context[:, :, -1] = Context.ASSERTION
    elif slice_name == "sustained_vs_spike":
        context = torch.full((b, 2, 3), int(Context.ASSERTION))
    else:
        # Equal coordinate energy hides the key overlap from any diagonal
        # Gram. Flipping a random quarter of signs leaves a nonzero dot product.
        key = torch.randn(b, dim, generator=rng).sign() / dim**0.5
        context = torch.tensor([Context.ASSERTION, Context.QUOTED] * 2)[None, :, None].expand(b, -1, -1)

    shape = (*context.shape, dim)
    k, v = key[:, None, None].expand(shape).clone(), new[:, None, None].expand(shape).clone()
    labels = context == Context.ASSERTION
    if slice_name == "noise_1000_to_1":
        # Chatter has valid random symbols. Interleave hard same-key/value foils.
        k[:, 0, :1000:2], v[:, 0, :1000:2] = directions(b, 500), directions(b, 500)
    elif slice_name == "sustained_vs_spike":
        v[:, 0, 1] = old                 # B,A,B vs B,B,B, exactly as in native R2
        labels.zero_()
        labels[:, 1, 2] = True
    elif slice_name == "correlated_keys_contradiction":
        flips = torch.rand(b, dim, generator=rng).topk(dim // 4).indices
        novel = key.scatter(1, flips, -key.gather(1, flips))
        k[:, 2:] = novel[:, None, None]

    # Sample one representative, perturb its entire latent template, rotate
    # and negate the complete result. This pairs even finite draws exactly.
    template = torch.randint(4, context.shape, generator=rng) + 4 * (split != "train")
    noise = torch.randn(*context.shape, D_CTX, generator=rng)
    noise[..., :2] *= 0.12
    noise[..., 2:] *= 0.35
    # Each scene has its own orthogonal frame, shared across worlds and time.
    # Mix the two latent channels with a nuisance pair using the same 2D
    # rotation. This preserves the dot product of the two columns, while no
    # coordinate projects onto their sum or difference. Remix the rest freely.
    frame_rng = torch.Generator().manual_seed(3 * seed + ("train", "test", "ood").index(split))
    latent = _SURFACES[context, template] + noise
    pair = _basis(b, 2, frame_rng)[:, None, None] @ latent[..., :4].unflatten(-1, (2, 2))
    nuisance = latent[..., 4:] @ _basis(b, D_CTX - 4, frame_rng)[:, None]
    cues = torch.cat((pair.flatten(-2), nuisance), dim=-1)
    if slice_name == "sustained_vs_spike":
        # Weak observations carry no authority to revise on their own. The
        # two histories have identical cues at ALL positions.
        cues = 0.2 * cues[:, :1].expand_as(cues)
    elif slice_name == "correlated_keys_contradiction":
        cues[:, 2:] = cues[:, :2]

    def paired(t: Tensor) -> Tensor:
        return t.flatten(0, 1).repeat_interleave(2, dim=0).to(device)

    def prior(t: Tensor) -> Tensor:
        return t.repeat_interleave(2 * context.size(1), dim=0).to(device)

    surface = torch.stack((cues, -cues), dim=2).flatten(0, 2).to(device)
    public = StreamInputs(prior(key), prior(old), paired(k), paired(v), surface)
    return StreamBatch(public, paired(labels), paired(context))


class StreamResult(NamedTuple):
    alpha: Tensor
    logits: Tensor
    support: Tensor
    gram_drift: Tensor
    memory_drift: Tensor
    state: dict[str, Tensor]


class Condition7Noise1000(nn.Module):
    """One linear surface encoder shared in design by all five arms."""

    def __init__(self, arm: str, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = nn.Linear(D_CTX, cfg.state_dim, bias=False)
        nn.init.orthogonal_(self.encoder.weight)
        # Preserve utterance strength throughout training. Otherwise a learned
        # rescaling could turn every weak observation into a direct assertion.
        nn.utils.parametrizations.orthogonal(self.encoder, orthogonal_map="matrix_exp")
        self.trigger = build_trigger(arm, cfg)

    def forward(self, inputs: StreamInputs) -> StreamResult:
        k0, v0, k, v, cues = inputs
        ctx = self.encoder(cues).to(k)
        trigger = self.trigger
        state = trigger.init_state(k.size(0), k.device, k.dtype)
        # A public pre-existing fact supplies exactly one unit of support.
        memory = v0[:, :, None] * k0[:, None]
        state["memory.slow"] = memory
        state["trigger.local_pred"] = v0
        state["trigger.has_pred"] = torch.ones_like(state["trigger.has_pred"])
        if isinstance(trigger, RevivedM3CUSUMTrigger):
            gram_name = "trigger.gram_full"
            address = k0.to(state[gram_name])
            gram = address[:, :, None] * address[:, None]
            support = trigger.support(gram, k[:, 0])
        else:
            gram_name = "trigger.key_gram_diag"
            gram = k0.square()
            support = diagonal_support(gram, k[:, 0, :, None], trigger.lambda_g).squeeze(-1)
        state[gram_name] = gram
        # Split immediately before the last candidate. On the long stream this
        # is after exactly 1,000 distractors, excluding the operative flip.
        probes = k0[:, None]
        before, raw, state, _ = trigger.ordered_event_scan(
            k[:, :-1], v[:, :-1], ctx[:, :-1], state, probes,
        )
        gram_drift = (state[gram_name] - gram).flatten(1).abs().amax(-1)
        memory_drift = (state["memory.slow"] - memory).flatten(1).abs().amax(-1)
        last, final, state, _ = trigger.ordered_event_scan(
            k[:, -1:], v[:, -1:], ctx[:, -1:], state, probes,
        )
        return StreamResult(
            torch.cat((before, last), 1)[..., -1], torch.cat((raw, final), 1),
            support, gram_drift, memory_drift, state,
        )
