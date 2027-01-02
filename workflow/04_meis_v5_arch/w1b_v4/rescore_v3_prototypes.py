"""Pre-training read-only rescore of archived Week-1b-v3 c4_rtr across K=1,2,4,8.

Separates pooling gain from retraining gain on 128 dev families (seed=202702).
Runs cleanly on the archived v3 codebase without requiring v4 edits.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from itertools import combinations
from pathlib import Path

import torch
import torch.nn.functional as F

from meis_v5.arms import _balanced_sign_matrix, build_model
from meis_v5.benchmarks import family_indices
from meis_v5.benchmarks.f1_binding import make_f1_isolated_access_sample, make_f1_sample
from meis_v5.benchmarks.f2_interference import make_f2_sample
from meis_v5.config import ModelConfig
from meis_v5.eval_regime_s import to_device

DEV_SEED = 202702
N_FAMILIES = 128
CKPT_PATH = Path("/home/erzhu419/mine_code/MEIS_v5/ckpts_w1b_v3/c4_rtr_s501/c4_rtr_s501_final_model.pt")
OUT_PATH = Path("/home/erzhu419/mine_code/MEIS_v5/results_w1b_v4/00_v3_rescore_prototypes.json")


def _page_sort_key(family_id: str, record_id: str) -> tuple[bytes, str]:
    digest = hashlib.blake2b(f"meis_v5_page:{family_id}:{record_id}".encode("utf-8"), digest_size=8).digest()
    return (digest, record_id)


def _proto_sort_key(family_id: str, record_id: str) -> tuple[bytes, str]:
    digest = hashlib.blake2b(f"meis_v5_proto:{family_id}:{record_id}".encode("utf-8"), digest_size=8).digest()
    return (digest, record_id)


def _build_proto_indices(page_size: int, k: int, device: torch.device) -> torch.Tensor:
    assert page_size % k == 0
    g = page_size // k
    rows = []
    full = set(range(2 * page_size))
    for rest in combinations(range(1, 2 * page_size), page_size - 1):
        pos = (0, *rest)
        pos_set = set(pos)
        neg = tuple(j for j in range(2 * page_size) if j not in pos_set)
        assert len(neg) == page_size and not (pos_set & set(neg)) and (pos_set | set(neg)) == full
        rows.append((
            [pos[m * g:(m + 1) * g] for m in range(k)],
            [neg[m * g:(m + 1) * g] for m in range(k)],
        ))
    return torch.tensor(rows, dtype=torch.long, device=device)


def _layout_pages(live_phys: list[int], records, family_id: str, layout: str, t_limit: int = 8) -> list[tuple[int, ...]]:
    if layout == "sorted":
        ordered = sorted(live_phys, key=lambda i: (records[i].header_token_ids[-1], records[i].record_id))
        return [tuple(ordered[j:j + t_limit]) for j in range(0, len(ordered), t_limit)]
    if layout == "random_balanced":
        ordered = sorted(live_phys, key=lambda i: _page_sort_key(family_id, records[i].record_id))
        return [tuple(ordered[j:j + t_limit]) for j in range(0, len(ordered), t_limit)]
    if layout == "rank_stratified":
        ordered = sorted(live_phys, key=lambda i: (records[i].header_token_ids[-1], records[i].record_id))
        low, high = ordered[:t_limit], ordered[t_limit:]
        rng = random.Random(f"rank_strat:{family_id}")
        rng.shuffle(low)
        rng.shuffle(high)
        half = t_limit // 2
        return [tuple(low[:half] + high[:half]), tuple(low[half:] + high[half:])]
    raise ValueError(layout)


def _page_logit_from_z(z_page: torch.Tensor, tau: float, k: int, mode: str) -> float:
    n = z_page.numel()
    g = n // k
    groups = z_page.view(k, g)
    proto_scores = (tau / math.sqrt(g)) * groups.sum(dim=-1)
    if mode == "max":
        return float(proto_scores.amax().item())
    return float((torch.logsumexp(proto_scores, dim=-1) - math.log(k)).item())


def _quantiles(vals: list[float]) -> dict[str, float]:
    t = torch.tensor(vals, dtype=torch.float64)
    return {
        "mean": round(float(t.mean().item()), 6),
        "p05": round(float(torch.quantile(t, 0.05).item()), 6),
        "p50": round(float(torch.quantile(t, 0.50).item()), 6),
        "p95": round(float(torch.quantile(t, 0.95).item()), 6),
    }


def _stats_summary(accs: list[float], means: list[float], med_margins: list[float],
                   layout_hits: dict[str, int], sing_hits: int, n: int) -> dict:
    return {
        "n": n,
        "exhaustive_6435_acc": round(sum(accs) / n, 6),
        "exhaustive_signed_margin": _quantiles(means),
        "per_family_median_margin_mean": round(sum(med_margins) / n, 6),
        "singleton_top1_acc": round(sing_hits / n, 6),
        "layouts": {k: round(v / n, 6) for k, v in layout_hits.items()},
    }


@torch.inference_mode()
def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    cfg = ModelConfig(**st["cfg"])
    model = build_model("c4_rtr", cfg)
    model.load_state_dict(st.pop("model"))
    model.to(device).eval()

    fams = list(family_indices("dev", N_FAMILIES))
    cs = cfg.chunk_size
    panels = {
        "f1_std_d1": [make_f1_sample(DEV_SEED, split="dev", family_index=i, depth=1, chunk_size=cs) for i in fams],
        "f1_std_d2": [make_f1_sample(DEV_SEED, split="dev", family_index=i, depth=2, chunk_size=cs) for i in fams],
        "f1_isolated": [make_f1_isolated_access_sample(DEV_SEED, split="dev", family_index=i, chunk_size=cs) for i in fams],
        "f2_M4": [make_f2_sample(DEV_SEED, split="dev", condition="M4", family_index=i, chunk_size=cs) for i in fams],
    }

    S = _balanced_sign_matrix(8, device)
    idx_map = {k: _build_proto_indices(8, k, device) for k in (1, 2, 4, 8)}
    tau = float(model.reader._page_tau().item())
    configs = (
        ("K1_lme", 1, "lme"),
        ("K2_lme", 2, "lme"),
        ("K4_lme", 4, "lme"),
        ("K8_lme", 8, "lme"),
        ("K8_max", 8, "max"),
    )

    captured_q: list[torch.Tensor] = []
    hook = model.reader.q_bucket.register_forward_pre_hook(lambda _, args: captured_q.append(args[0].detach()))
    out_panels: dict[str, dict] = {}
    try:
        for pname, samples in panels.items():
            per_cfg = {
                name: {"accs": [], "means": [], "meds": [], "layouts": {"sorted": 0, "random_balanced": 0, "rank_stratified": 0}}
                for name, _, _ in configs
            }
            sing_hits = 0
            v3_k1_max_diff = 0.0
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                for s in samples:
                    captured_q.clear()
                    dev_s = to_device(s, device)
                    model.forward_sample(dev_s)
                    assert captured_q, f"q_bucket hook did not fire for {pname} {s.family_id}"
                    q_nat = captured_q[0].float()
                    records = dev_s.memory.records
                    valid_t = set(dev_s.memory.valid_terminal_ids)
                    live_phys = [i for i, r in enumerate(records)
                                 if r.is_terminal_record or r.role in ("terminal", "neutral", "distractor")]
                    assert len(live_phys) == 16
                    # Canonicalize by stable prototype priority.
                    live_canon = sorted(live_phys, key=lambda i: _proto_sort_key(s.family_id, records[i].record_id))
                    gold_pos_canon = [j for j, i in enumerate(live_canon) if records[i].record_id in valid_t]
                    assert len(gold_pos_canon) == 1
                    t_canon = gold_pos_canon[0]
                    canon_pos = {rec_idx: pos for pos, rec_idx in enumerate(live_canon)}

                    key_ids = torch.tensor([records[i].header_token_ids[-1] for i in live_canon], device=device)
                    with torch.autocast(device.type, enabled=False):
                        E = F.normalize(model.reader.page_key(model.backbone.embedding(key_ids)).float(), dim=-1)
                        u = F.normalize(model.reader.q_bucket(q_nat).float(), dim=-1)
                        z = E @ u
                        if int(z.argmax().item()) == t_canon:
                            sing_hits += 1

                        # Cross-check K=1 against v3's _exhaustive_margins (on live_canon order).
                        ref_m = model.reader._exhaustive_margins(
                            live_canon, t_canon, records, model.backbone.embedding, q_nat, 8,
                        )
                        for name, k, mode in configs:
                            I = idx_map[k]
                            g = 8 // k
                            pair_scores = (tau / math.sqrt(g)) * z[I].sum(dim=-1)
                            if mode == "max":
                                page_logits = pair_scores.amax(dim=-1)
                            else:
                                page_logits = torch.logsumexp(pair_scores, dim=-1) - math.log(k)
                            margins = S[:, t_canon] * (page_logits[:, 0] - page_logits[:, 1])
                            if name == "K1_lme":
                                diff = float((margins - ref_m).abs().max().item())
                                if diff > v3_k1_max_diff:
                                    v3_k1_max_diff = diff
                            per_cfg[name]["accs"].append(float((margins > 0).float().mean().item()))
                            per_cfg[name]["means"].append(float(margins.mean().item()))
                            per_cfg[name]["meds"].append(float(margins.median().item()))

                            for lname in ("sorted", "random_balanced", "rank_stratified"):
                                pages = _layout_pages(live_phys, records, s.family_id, lname, 8)
                                ordered_pages = [
                                    sorted(p, key=lambda i: _proto_sort_key(s.family_id, records[i].record_id))
                                    for p in pages
                                ]
                                logits_p = [
                                    _page_logit_from_z(z[[canon_pos[i] for i in op]], tau, k, mode)
                                    for op in ordered_pages
                                ]
                                chosen = 0 if logits_p[0] >= logits_p[1] else 1
                                if any(records[i].record_id in valid_t for i in ordered_pages[chosen]):
                                    per_cfg[name]["layouts"][lname] += 1

            out_panels[pname] = {
                "n": len(samples),
                "v3_k1_max_abs_diff": v3_k1_max_diff,
                "singleton_top1_acc": round(sing_hits / len(samples), 6),
                "configs": {
                    name: _stats_summary(d["accs"], d["means"], d["meds"], d["layouts"], sing_hits, len(samples))
                    for name, d in per_cfg.items()
                },
            }
            print(f"[{pname}] sing={sing_hits/len(samples):.4f} k1_diff={v3_k1_max_diff:.2e} | " + " | ".join(
                f"{name}: exh={out_panels[pname]['configs'][name]['exhaustive_6435_acc']:.4f} "
                f"s={out_panels[pname]['configs'][name]['layouts']['sorted']:.4f} "
                f"r={out_panels[pname]['configs'][name]['layouts']['random_balanced']:.4f}"
                for name, _, _ in configs
            ), flush=True)
    finally:
        hook.remove()

    wall = time.perf_counter() - t0
    payload = {
        "source_ckpt": str(CKPT_PATH),
        "source_step": st["step"],
        "source_tau": round(tau, 6),
        "dev_seed": DEV_SEED,
        "split": "dev",
        "n_families": N_FAMILIES,
        "wall_sec": round(wall, 3),
        "panels": out_panels,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"SAVED {OUT_PATH} (wall={wall:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
