"""Bounded Track 5 geometry and Track 6 persistence controls for Wave 3."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hegelkv.interface import Config, PublicBatch
from hegelkv.v4.track5_multihead_metric import MultiHeadMetricReMapKV, Prediction
from hegelkv.v4.track6_m3_revival import (
    RevivedM3CUSUMTrigger, _MaskedDeltaMemory, _NativeR2, sample_stream,
)
from remapkv.benchmark import AddressInputs, BenchmarkConfig, _Q_CTX
from remapkv.core import signed_norm


H4_ARMS = ("h4_frozen_analytic", "h4_random_gains", "h4_indep_ortho_random_gains")


@dataclass
class _ReflectorPrediction(Prediction):
    rebind_count: Tensor


def _stored_changes(x: AddressInputs, objects: Tensor, admitted: Tensor) -> tuple[Tensor, Tensor]:
    """Last two admitted same-subject symbol changes, zero padded, [world,B,d,2]."""
    # Stable grouping preserves chronological order within a subject. Move
    # closed gates outside every group before looking up the preceding value.
    key = x.key_id.masked_fill(~admitted, -1)
    order = key.argsort(dim=-1, stable=True)
    key = key.gather(-1, order)
    value = x.value_id.gather(-1, order)
    changed = (key >= 0) & (key == key.roll(1, -1)) & (value != value.roll(1, -1))
    changed[..., 0] = False
    times, slots = order.masked_fill(~changed, -1).topk(2, dim=-1)
    rows = torch.arange(objects.size(0), device=objects.device)[:, None]
    new = objects[rows, value.gather(-1, slots)]
    old = objects[rows, value.gather(-1, (slots - 1).clamp_min(0))]
    directions = (new - old).masked_fill((times < 0).unsqueeze(-1), 0)
    return directions.mT, changed.sum()


class TwoStoredReflector(MultiHeadMetricReMapKV):
    """Analytical admission, native two-head causal binding, rank <= 2 correction."""

    def __init__(self, config: BenchmarkConfig):
        super().__init__(config, "t5_causal_reflector")
        self.requires_grad_(False)
        # Phase I encodes assertions by equal signs on the two latent axes.
        # Decode only the noisy observed surface, with no fitted parameters.
        self.admission.surface.weight.copy_(8 * torch.outer(_Q_CTX[:, 0], _Q_CTX[:, 1]))

    @staticmethod
    def correction(raw: Tensor, directions: Tensor) -> Tensor:
        """Row-vector Householder residual, including empty and dependent columns."""
        d = directions.double()
        inverse = torch.linalg.pinv(d.mT @ d, hermitian=True)
        return (-2 * ((raw.double() @ d) @ inverse) @ d.mT).to(raw)

    def forward(self, inputs: AddressInputs, addresses: Tensor) -> Prediction:
        # Redact before indexing the tables, even for malformed suffix symbols.
        future = torch.arange(inputs.key_id.size(-1), device=addresses.device) >= inputs.query_at[:, None]
        x = replace(inputs, key_id=inputs.key_id.masked_fill(future, 0),
                    value_id=inputs.value_id.masked_fill(future, 0),
                    utterance_features=inputs.utterance_features.masked_fill(future[..., None], 0))
        with torch.autocast(device_type=addresses.device.type, enabled=False):
            aliases = x.entity.float() @ self.U_ent + x.relation.float() @ self.U_rel
            keys, valid = signed_norm(aliases[:, None] @ self.W_K.mT)
            objects = x.objects.float() @ self.U_obj
            M, G, logits, alpha, peak, _, _ = self._scan(x, keys, valid, objects)
            directions, count = _stored_changes(x, objects, alpha[:, :, 1] > 0)
            bound = self._transport(M, keys, objects, x, None)
            query = bound + self.correction(x.raw_q.float(), directions)
            routed = self.router(query, addresses.float())
            return _ReflectorPrediction(M, G, routed.scores, routed.indices.squeeze(-1), logits,
                                        alpha, peak, None, None, directions, count)

    def effective_metric_rank(self, out: Prediction, at: Tensor) -> Tensor:
        # All nonzero singular values of the correction are two. Use the
        # same Gram matrix and numerical cutoff as the pseudoinverse.
        d = out.reflector[1].double()
        return torch.linalg.matrix_rank(d.mT @ d, hermitian=True).to(out.M)


@torch.no_grad()
def build_h4(config: BenchmarkConfig, arm: str, *, seed: int = 401) -> MultiHeadMetricReMapKV:
    """Share the gain draw across both random arms, varying only the maps."""
    if arm not in H4_ARMS:
        raise ValueError(f"Unknown H4 probe {arm!r}")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = MultiHeadMetricReMapKV(config, "t5_metric_tensor_h4")
    if arm == "h4_frozen_analytic":
        model.requires_grad_(False)
        model.admission.requires_grad_(True)
        return model

    # Allocate disjoint streams even for adjacent experiment seeds (401–403).
    projections = (model.W_K, model.W_V, model.W_Q, model.P_Q)
    first_seed = seed * (1 + len(projections) * model.num_heads)
    rng = torch.Generator().manual_seed(first_seed)
    for gain in (model.beta, model.gamma):
        sign = torch.randint(2, gain.shape, generator=rng) * 2 - 1
        gain.uniform_(0.5, 1.5, generator=rng).mul_(sign)
    if arm == "h4_indep_ortho_random_gains":
        # Untie key, value, read and output maps *within* each head too.
        # Changing only a common basis would cancel in the transport.
        for i, maps in enumerate(projections):
            for h, matrix in enumerate(maps):
                rng.manual_seed(first_seed + 1 + i * model.num_heads + h)
                nn.init.orthogonal_(matrix, generator=rng)
    return model


def rebind_activations(out: Prediction) -> Tensor:
    """Count an old/new head pair only once per event."""
    if isinstance(out, _ReflectorPrediction):
        return out.rebind_count
    return (out.alpha[:, :, 2:] > 0).any(2).sum()


def semantic_gradient_norms(model: MultiHeadMetricReMapKV) -> Tensor:
    """Per-head L2 norm over the semantic read map and gain, before clipping."""
    norms = torch.zeros_like(model.gamma)
    for param in (model.W_Q, model.gamma):
        if param.grad is not None:
            norms += param.grad.reshape(model.num_heads, -1).square().sum(-1)
    return norms.sqrt()


def _project(memory: Tensor, vector: Tensor) -> Tensor:
    key = F.normalize(vector, dim=-1, eps=1e-6)
    return (memory @ key.unsqueeze(-1)).squeeze(-1)


class SlowGainMemory(_MaskedDeltaMemory):
    """Use native delta writes and readout, recording the actual slow projections."""

    def __init__(self, cfg: Config, slow_gain: float = 0.15):
        super().__init__(cfg)
        self.slow_gain = slow_gain
        self.writes = []
        self.reads = []

    def rates(self, gate: Tensor) -> Tensor:
        return torch.stack((0.8 * gate[..., 0], self.slow_gain * gate[..., -1]), -1)

    def init_state(self, batch_size, device, dtype):
        self.writes.clear()
        self.reads.clear()
        return super().init_state(batch_size, device, dtype)

    def update(self, state, event_k, event_v, event_ctx, gate):
        out, aux, diag = super().update(state, event_k, event_v, event_ctx, gate)
        before = state["memory.slow"]
        if self.slow_gain == 0:
            out["memory.slow"] = before
        self.writes.append((_project(before, event_k), _project(out["memory.slow"], event_k)))
        return out, aux, diag

    def remap(self, state, q, scope_ctx=None):
        self.reads.append(_project(state["memory.slow"], q))
        return super().remap(state, q, scope_ctx)


class GateTape(NamedTuple):
    shells: Tensor             # includes the fast gate, preserving the exact rate
    raw: Tensor
    pending: Tensor            # complete two-candidate window, including shocks
    waiting: Tensor
    match: Tensor              # three matching observations

    @property
    def alpha(self) -> Tensor:
        return self.shells[..., -1]


class _ReplayTrigger(nn.Module):
    """Record or consume one frame per call from the native chronological scan."""

    def __init__(self, source: RevivedM3CUSUMTrigger):
        super().__init__()
        self.source = source
        self.frozen: list[GateTape] | None = None
        self.frames: list[GateTape] = []

    def init_state(self, batch_size, device, dtype):
        self.frames = []
        self.source.native_steps = []
        return self.source.init_state(batch_size, device, dtype)

    def trigger(self, event_k, event_v, event_ctx, state, probes):
        if self.frozen is None:
            gate, raw, updates, loss = self.source.trigger(event_k, event_v, event_ctx, state, probes)
            trace = self.source.native_steps.pop()
            frame = GateTape(gate, raw, updates["trigger.pending"], trace.waiting, trace.three)
        else:
            # Never run the classifier on the intervened slow state. The
            # executor only consumes the shell gates, raw score and next state.
            frame = self.frozen[len(self.frames)]
            updates = {"trigger.pending": frame.pending, "trigger.match": frame.match}
            loss = event_k.new_zeros(())
        self.frames.append(frame)
        return frame.shells, frame.raw, updates, loss


class NativePass(NamedTuple):
    logits: Tensor              # native scalar answer slot [rows, queries, classes]
    gates: GateTape
    observe_steps: Tensor       # [rows, 3] event indices
    write_before: Tensor        # slow @ normalized third OBSERVE key
    write_after: Tensor
    query: Tensor               # slow @ normalized conditioned query at each cut


class NativeSlowGainProbe:
    """A private, frozen copy of one trained native R2 checkpoint for all three passes."""

    def __init__(self, checkpoint: _NativeR2):
        self.model = deepcopy(checkpoint)
        memory = SlowGainMemory(checkpoint.cfg).to(checkpoint.memory.mix.weight)
        memory.load_state_dict(checkpoint.memory.state_dict())
        self.model.memory = memory
        self.model.trigger = _ReplayTrigger(self.model.trigger)
        self.model.eval().requires_grad_(False)

    def _pass(self, public: PublicBatch, gain: float, frozen: list[GateTape] | None) -> NativePass:
        memory, trigger = self.model.memory, self.model.trigger
        memory.slow_gain = gain
        trigger.frozen = frozen
        trigger.source.zero_persistence = gain == 0
        result = self.model(public)
        if not result.logits.isfinite().all():
            raise FloatingPointError("Non-finite native R2 logits")
        tape = GateTape(*(torch.stack(col, 1) for col in zip(*trigger.frames)))
        # R2 emits three public OBSERVE triples immediately after prompt 5.
        pos = result.event_pos
        endpoints = public.cut[:, 5:6] + pos.new_tensor([2, 5, 8])
        locations = pos[:, None, :] == endpoints[:, :, None]
        if not (locations.sum(-1) == 1).all():
            raise ValueError("Unexpected R2 observation schedule")
        steps = locations.long().argmax(-1)
        rows = torch.arange(len(pos), device=pos.device)
        before, after = (torch.stack(col, 1)[rows, steps[:, -1]] for col in zip(*memory.writes))
        query = torch.cat(memory.reads).unflatten(0, public.cut.shape)
        return NativePass(result.logits[:, :, 0], tape, steps, before, after, query)

    @torch.inference_mode()
    def __call__(self, public: PublicBatch) -> dict[str, NativePass]:
        baseline = self._pass(public, 0.15, None)
        full = self._pass(public, 1.0, self.model.trigger.frames)
        if not all(torch.equal(a, b) for a, b in zip(baseline.gates, full.gates)):
            raise RuntimeError("Gate replay diverged from the baseline")
        off = self._pass(public, 0.0, None)
        return {"0.15": baseline, "1.0": full, "persistence_off": off}


def native_measurements(out: NativePass, targets) -> dict[str, Tensor]:
    """Use supervision only after all public forwards. Keep one row per world."""
    bbb = targets.meta["sustained"]
    answers = targets.answers[:, :, 0]
    # The adjacent BAB world supplies the old shift value for its BBB partner.
    partner = torch.arange(len(bbb), device=bbb.device) ^ 1
    if not torch.equal(bbb[partner], ~bbb):
        raise ValueError("Expected adjacent matched BBB/BAB worlds")
    choices = torch.stack((answers[:, 6:8], answers[partner, 6:8]), -1)
    target, alternate = out.logits[:, 6:8].gather(-1, choices).unbind(-1)
    alpha = out.gates.alpha.gather(1, out.observe_steps)
    matched = out.gates.match.gather(1, out.observe_steps)
    early = (alpha[:, :2] >= 0.5).any(1)
    return dict(
        bbb=bbb, answers=answers, predictions=out.logits.argmax(-1),
        margin=target - alternate, match=matched[:, 2],
        commit=(alpha[:, 2] >= 0.5) & ~early, early_commit=early,
        write_before=out.write_before.norm(dim=-1), write_after=out.write_after.norm(dim=-1),
        write_delta=(out.write_after - out.write_before).norm(dim=-1),
        query_norm=out.query.norm(dim=-1),
    )


def native_diagnostics(batches: list[dict[str, dict[str, Tensor]]], seed: int) -> dict:
    """Paired changes against 0.15, resampling scenes with both prompts intact."""
    def merge(arm):
        return {k: torch.cat([batch[arm][k] for batch in batches]).cpu() for k in batches[0][arm]}

    baseline = merge("0.15")
    bbb = baseline["bbb"]
    episodes = int(bbb.sum())
    draws = torch.randint(episodes, (1000, episodes), generator=torch.Generator().manual_seed(seed))
    arms = {}
    for arm in batches[0]:
        x = baseline if arm == "0.15" else merge(arm)
        cell = arms[arm] = dict(slow_gain=0.0 if arm == "persistence_off" else float(arm),
                                frozen_gate_replay=arm == "1.0")
        for world, mask in (("bbb", bbb), ("bab", ~bbb)):
            pred, ref = x["predictions"][mask], baseline["predictions"][mask]
            correct, prior = pred == x["answers"][mask], ref == x["answers"][mask]
            change = correct.int() - prior.int()
            effect = change[:, 6:8].float().mean(1) * 100
            interval = torch.quantile(effect[draws].mean(1), torch.tensor([0.025, 0.975]))
            committed = mask & x["commit"]
            growth = x["write_after"][committed] - x["write_before"][committed]
            metrics = cell[world] = dict(
                match_count=int(x["match"][mask].sum()), commit_count=int(committed.sum()),
                early_commit_count=int(x["early_commit"][mask].sum()),
                write_key_norm_before=float(x["write_before"][mask].mean()),
                write_key_norm_after=float(x["write_after"][mask].mean()),
                write_key_delta_norm=float(x["write_delta"][mask].mean()),
                write_key_norm_growth_on_commits=float(growth.mean()) if growth.numel() else None,
                shift_accuracy=float(correct[:, 6:8].float().mean()),
                net_change_pp=float(effect.mean()), scene_bootstrap_95_pp=interval.tolist(),
                by_query={},
            )
            for i in (6, 7, 8, 9):
                item = metrics["by_query"][str(i)] = dict(
                    accuracy=float(correct[:, i].float().mean()),
                    answer_flips=int((pred[:, i] != ref[:, i]).sum()),
                    fixes=int((change[:, i] > 0).sum()), regressions=int((change[:, i] < 0).sum()),
                    query_norm=float(x["query_norm"][mask, i].mean()),
                )
                if world == "bbb" and i in (6, 7):
                    item["new_minus_old_margin"] = float(x["margin"][mask, i - 6].mean())
    full = arms["1.0"]
    screen = (episodes >= 128 and full["bbb"]["net_change_pp"] >= 5
              and full["bab"]["net_change_pp"] >= -1)
    return dict(episodes=episodes, reference="0.15", identical_frozen_gates=True,
                interventions=arms, extension_screen_passed=screen)


class ThreeMatchOnly(RevivedM3CUSUMTrigger):
    """Keep address/direction matching and resets, removing Page accumulation."""

    def _page(self, state, k, direction, z):
        _, _, last, three = super()._page(state, k, direction, z)
        return torch.zeros_like(z), three.to(z), last, three


@torch.inference_mode()
def three_match_vs_cusum(episodes: int, seed: int, device: str) -> dict:
    """Matched synthetic fixtures with equal eligibility, direct and value heads."""
    cfg = Config(width=64, state_dim=32)
    sample = sample_stream("sustained_vs_spike", episodes, dim=cfg.state_dim,
                           seed=seed, device=device).public
    # One orthogonal (old, new) pair per scene. The weak triple has innovation
    # 0.4 against the established value, below the Page threshold after drift.
    k, old, new = sample.initial_k[::4], sample.initial_v[::4], sample.v[::4, 0]
    weak = 0.92 * old + (1 - 0.92**2)**0.5 * new
    other = F.normalize(old - (old * k).sum(-1, keepdim=True) * k, dim=-1)
    same = k[:, None].expand(-1, 3, -1)
    fixtures = {
        "weak_triples": (same, weak[:, None].expand_as(same)),
        "interleaved": (torch.stack((k, other, k), 1), new[:, None].expand_as(same)),
        "spikes": (same, torch.stack((new, old, new), 1)),
        "strong_triples": (same, new[:, None].expand_as(same)),
    }
    full, match = RevivedM3CUSUMTrigger(cfg), ThreeMatchOnly(cfg)
    # Hold unrelated decisions fixed so that only the Page test can differ.
    for head, bias in ((full.elig_net[-1], 8), (full.direct_net, -10), (full.gain_net, 8)):
        head.weight.zero_()
        head.bias.fill_(bias)
    match.load_state_dict(full.state_dict())
    results = {}
    for arm, trigger in (("full_cusum", full), ("three_match_only", match)):
        trigger.to(device).eval()
        results[arm] = {}
        for name, (keys, values) in fixtures.items():
            state = trigger.init_state(episodes, k.device, k.dtype)
            state["memory.slow"] = old[:, :, None] * k[:, None]
            state["trigger.local_pred"] = old
            state["trigger.has_pred"].fill_(True)
            state["trigger.gram_full"] = k[:, :, None] * k[:, None]
            trigger.native_steps = []
            gates, _, _, _ = trigger.ordered_event_scan(
                keys, values, torch.zeros_like(keys), state, k[:, None],
            )
            commit = gates[..., -1] >= 0.5
            results[arm][name] = dict(
                match_count=int(trigger.native_steps[-1].three.sum()),
                early_commit_count=int(commit[:, :2].any(1).sum()),
                commit_rate=float(commit[:, 2].float().mean()),
                mean_alpha=float(gates[:, 2, -1].mean()),
            )
    return results


@torch.inference_mode()
def correlated_support_ranking(episodes: int, seed: int, device: str) -> dict:
    """Separate pre-write known-vs-correlated comparison, half credit for ties."""
    cfg = Config(width=64, state_dim=32)
    x = sample_stream("correlated_keys_contradiction", episodes, dim=cfg.state_dim,
                      seed=seed, device=device).public
    gram = x.initial_k[:, :, None] * x.initial_k[:, None]
    results = {}
    for name, diag in (("full_gram", False), ("diagonal", True)):
        trigger = RevivedM3CUSUMTrigger(cfg, use_diag_gram=diag)
        support = trigger.support(gram, x.k[:, 0])
        known, novel = support.reshape(-1, 2, 4).unbind(1)
        gap = known - novel
        results[name] = float(((gap > 1e-6).float() + 0.5 * (gap.abs() <= 1e-6)).mean())
    return results
