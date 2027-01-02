"""Combined read-only Turn-6 forensic diagnostics probe for Week-1b-v5 (plus v3/v4 matched stats).

1. Full Week-1b-v5 c4_rtr_s501 diagnostics (128 dev families, split="dev", seed=202702):
   - 3-layout end-to-end (sorted, random_balanced, rank_stratified) + iso_no_binding
     (exact shared pages verified on ALL 3 layouts!) + std/reord membership parity.
   - Gold-page controls (sorted & random_balanced).
   - Physical-matched f2_M7 (random_balanced, matched pages & K=4 prototypes verified).
   - CONF_SCOPE (standard, dup_id_swap, fixed_record_switch), FP32 aliasing replay,
     sole_host_authorized_diagnostic, real-ckpt FP32 scoring equivalence (< 1e-5),
     and fixed-order 4-premise baseline (32f x 3p x 6r x 2o).
2. ALL 8 Turn-6 mandatory matched diagnostics across v3 (K=1), v4 (K=4), and v5 (K=4+L_sing)
   on f1_std_d1, f1_std_d2, f1_isolated, f2_M4 (128 dev families, each model's own q_nat):
   - Singleton identity margin: z_t - max_{i != t} z_i (mean & quantiles)
   - Average separation: z_t - mean(z_-)
   - Distractor dispersion: std(z_-)
   - K=4 target-prototype softmax mass (across all 6,435 partitions)
   - Fraction of failed layouts given correct singleton (residual compression loss)
   - BOTH pooled-partition (128 * 6,435) p05/p25 AND family-mean (128) p05/p25 margins
   - Mean exhaustive softplus loss F.softplus(-margins).mean()
   - Common-temperature tau=16.0 rescoring across K1_lme, K2_lme, K4_lme, K8_lme, K8_max
     (with analytical K8_max check = A_sing + (1 - A_sing) * 7/15)
   - 8 extra independently seeded priority permutations (CPU-side rescore of cached z vectors)
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from itertools import combinations
from pathlib import Path

import torch
import torch.nn.functional as F

from meis_v5.arms import _balanced_sign_matrix, _proto_sort_key, build_model
from meis_v5.benchmarks import family_indices
from meis_v5.benchmarks.f1_binding import (
    generate_f1_eval_set, make_f1_isolated_access_sample, make_f1_sample,
)
from meis_v5.benchmarks.f2_interference import make_f2_sample
from meis_v5.config import ModelConfig
from meis_v5.eval_regime_s import to_device

# Reuse clean tested probe helpers from w1b_v4.
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "w1b_v4"))
from forensic_w1b_v4_probe import (  # noqa: E402
    _build_proto_indices, _mean, _rate, probe_conflicting_scopes,
    probe_fixed_order_four_premise, probe_fp32_aliasing_and_sole_auth,
    probe_layout, probe_m7_random_balanced, verify_std_reord_membership_parity,
)

DEV_SEED = 202702
N_FAMILIES = 128
EXTRA_PRIORITY_SEEDS = tuple(range(101, 109))
CKPTS = {
    "v3": Path("/home/erzhu419/mine_code/MEIS_v5/ckpts_w1b_v3/c4_rtr_s501/c4_rtr_s501_final_model.pt"),
    "v4": Path("/home/erzhu419/mine_code/MEIS_v5/ckpts_w1b_v4/c4_rtr_s501/c4_rtr_s501_final_model.pt"),
    "v5": Path("/home/erzhu419/mine_code/MEIS_v5/ckpts_w1b_v5/c4_rtr_s501/c4_rtr_s501_final_model.pt"),
}
OUT_PATH = Path("/home/erzhu419/mine_code/MEIS_v5/results_w1b_v5/04_w1b_v5_forensics.json")


def _q(t: torch.Tensor) -> dict[str, float]:
    t = t.float()
    return {
        "mean": round(float(t.mean().item()), 6),
        "p05": round(float(torch.quantile(t, 0.05).item()), 6),
        "p25": round(float(torch.quantile(t, 0.25).item()), 6),
        "p50": round(float(torch.quantile(t, 0.50).item()), 6),
        "p75": round(float(torch.quantile(t, 0.75).item()), 6),
        "p95": round(float(torch.quantile(t, 0.95).item()), 6),
    }


def _compute_k4_target_proto_mass(pair_scores: torch.Tensor, t_canon: int, I_4: torch.Tensor) -> float:
    """Mean softmax weight of the prototype containing t_canon on the gold page across all 6,435 splits."""
    # Determine which side (0 or 1) and which prototype (0..3) contains t_canon per row.
    hit = (I_4 == t_canon).any(dim=-1)  # [P, 2, 4] bool
    gold_side = hit.any(dim=-1)  # [P, 2] bool
    gold_idx = gold_side.long().argmax(dim=-1)  # [P]
    rows = torch.arange(pair_scores.size(0), device=pair_scores.device)
    gold_pairs = pair_scores[rows, gold_idx]  # [P, 4]
    gold_hit = hit[rows, gold_idx]  # [P, 4] bool
    sm = F.softmax(gold_pairs, dim=-1)  # [P, 4]
    target_mass = (sm * gold_hit.float()).sum(dim=-1)  # [P]
    return float(target_mass.mean().item())


def _perm_key(seed: int, family_id: str, record_id: str) -> tuple[bytes, str]:
    d = hashlib.blake2b(f"meis_v5_alt:{seed}:{family_id}:{record_id}".encode("utf-8"), digest_size=8).digest()
    return (d, record_id)


@torch.inference_mode()
def analyze_checkpoint_diagnostics(label: str, ckpt_path: Path, panels: dict, device: torch.device,
                                   S: torch.Tensor, idx_map: dict[int, torch.Tensor]) -> dict:
    st = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ModelConfig(**st["cfg"])
    model = build_model("c4_rtr", cfg)
    model.load_state_dict(st.pop("model"))
    model.to(device).eval()

    tau_own = float(model.reader._page_tau().item())
    own_k = cfg.page_directory_num_prototypes
    captured_q: list[torch.Tensor] = []
    hook = model.reader.q_bucket.register_forward_pre_hook(lambda _, args: captured_q.append(args[0].detach()))

    out_panels = {}
    try:
        for pname, samples in panels.items():
            sing_hits = 0
            id_margins: list[float] = []
            avg_gaps: list[float] = []
            dis_stds: list[float] = []
            target_proto_masses: list[float] = []
            own_softplus: list[float] = []
            own_exh_accs: list[float] = []
            own_fam_means: list[float] = []
            own_pooled_chunks: list[torch.Tensor] = []
            fail_given_sing_num = 0
            fail_given_sing_den = 0

            tau16_accs = {k: [] for k in ("K1_lme", "K2_lme", "K4_lme", "K8_lme", "K8_max")}
            tau16_k4_pooled: list[torch.Tensor] = []
            tau16_k4_fam_means: list[float] = []
            tau16_k4_softplus: list[float] = []
            tau16_k4_pmass: list[float] = []
            cached_z_t: list[tuple[torch.Tensor, int, str, tuple[str, ...]]] = []

            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                for s in samples:
                    captured_q.clear()
                    dev_s = to_device(s, device)
                    model.forward_sample(dev_s)
                    q_nat = captured_q[0].float()
                    records = dev_s.memory.records
                    valid_t = set(dev_s.memory.valid_terminal_ids)
                    live_phys = [i for i, r in enumerate(records)
                                 if r.is_terminal_record or r.role in ("terminal", "neutral", "distractor")]
                    live_canon = sorted(live_phys, key=lambda i: _proto_sort_key(s.family_id, records[i]))
                    t_canon = next(j for j, i in enumerate(live_canon) if records[i].record_id in valid_t)
                    key_ids = torch.tensor([records[i].header_token_ids[-1] for i in live_canon], device=device)

                    with torch.autocast(device.type, enabled=False):
                        E = F.normalize(model.reader.page_key(model.backbone.embedding(key_ids)).float(), dim=-1)
                        u = F.normalize(model.reader.q_bucket(q_nat).float(), dim=-1)
                        z = E @ u
                        mask_neg = torch.ones(16, dtype=torch.bool, device=device)
                        mask_neg[t_canon] = False
                        z_t = z[t_canon]
                        z_neg = z[mask_neg]
                        id_m = float((z_t - z_neg.max()).item())
                        avg_g = float((z_t - z_neg.mean()).item())
                        d_sd = float(z_neg.std(unbiased=False).item())
                        sing_ok = int(z.argmax().item()) == t_canon
                        sing_hits += sing_ok
                        id_margins.append(id_m)
                        avg_gaps.append(avg_g)
                        dis_stds.append(d_sd)

                        # Own (tau_own, own_k) exhaustive margins
                        g_own = 8 // own_k
                        ps_own = (tau_own / math.sqrt(g_own)) * z[idx_map[own_k]].sum(dim=-1)
                        pl_own = torch.logsumexp(ps_own, dim=-1) - math.log(own_k)
                        m_own = S[:, t_canon] * (pl_own[:, 0] - pl_own[:, 1])
                        own_exh_accs.append(float((m_own > 0).float().mean().item()))
                        own_fam_means.append(float(m_own.mean().item()))
                        own_softplus.append(float(F.softplus(-m_own).mean().item()))
                        own_pooled_chunks.append(m_own.cpu())
                        if sing_ok:
                            fail_given_sing_den += int(m_own.numel())
                            fail_given_sing_num += int((m_own <= 0).sum().item())

                        # K=4 target-prototype softmax mass (at own tau)
                        ps_k4_own = (tau_own / math.sqrt(2.0)) * z[idx_map[4]].sum(dim=-1)
                        target_proto_masses.append(_compute_k4_target_proto_mass(ps_k4_own, t_canon, idx_map[4]))

                        # Common tau=16.0 rescoring across K=1,2,4,8_lme,8_max
                        for name, fk, fmode in (
                            ("K1_lme", 1, "lme"), ("K2_lme", 2, "lme"),
                            ("K4_lme", 4, "lme"), ("K8_lme", 8, "lme"), ("K8_max", 8, "max"),
                        ):
                            g = 8 // fk
                            ps = (16.0 / math.sqrt(g)) * z[idx_map[fk]].sum(dim=-1)
                            pl = ps.amax(dim=-1) if fmode == "max" else (torch.logsumexp(ps, dim=-1) - math.log(fk))
                            fm = S[:, t_canon] * (pl[:, 0] - pl[:, 1])
                            tau16_accs[name].append(float((fm > 0).float().mean().item()))
                            if name == "K4_lme":
                                tau16_k4_pooled.append(fm.cpu())
                                tau16_k4_fam_means.append(float(fm.mean().item()))
                                tau16_k4_softplus.append(float(F.softplus(-fm).mean().item()))
                                tau16_k4_pmass.append(_compute_k4_target_proto_mass(ps, t_canon, idx_map[4]))

                        cached_z_t.append((z.detach().cpu(), t_canon, s.family_id, tuple(records[i].record_id for i in live_canon)))

            # Pooled-partition vs family-mean quantiles (128 * 6,435 = 823,680 vs 128)
            own_pooled = torch.cat(own_pooled_chunks)
            t16_k4_pooled = torch.cat(tau16_k4_pooled)

            # 8 extra independently seeded priority permutations for K=4 (at own tau AND tau=16.0)
            I4_cpu = idx_map[4].cpu()
            S_cpu = S.cpu()
            perm_accs_own = []
            perm_accs_t16 = []
            for pseed in EXTRA_PRIORITY_SEEDS:
                hits_own = []
                hits_t16 = []
                for z_cpu, tc, fid, rids in cached_z_t:
                    order = sorted(range(16), key=lambda idx: _perm_key(pseed, fid, rids[idx]))
                    inv_tc = order.index(tc)
                    z_ord = z_cpu[order]
                    ps_o = (tau_own / math.sqrt(2.0)) * z_ord[I4_cpu].sum(dim=-1)
                    pl_o = torch.logsumexp(ps_o, dim=-1) - math.log(4.0)
                    mo = S_cpu[:, inv_tc] * (pl_o[:, 0] - pl_o[:, 1])
                    hits_own.append(float((mo > 0).float().mean().item()))

                    ps_16 = (16.0 / math.sqrt(2.0)) * z_ord[I4_cpu].sum(dim=-1)
                    pl_16 = torch.logsumexp(ps_16, dim=-1) - math.log(4.0)
                    m16 = S_cpu[:, inv_tc] * (pl_16[:, 0] - pl_16[:, 1])
                    hits_t16.append(float((m16 > 0).float().mean().item()))
                perm_accs_own.append(round(sum(hits_own) / len(hits_own), 6))
                perm_accs_t16.append(round(sum(hits_t16) / len(hits_t16), 6))

            sing_acc = sing_hits / len(samples)
            k8_max_pred = sing_acc + (1.0 - sing_acc) * (7.0 / 15.0)
            out_panels[pname] = {
                "n": len(samples),
                "own_k": own_k,
                "own_tau": round(tau_own, 6),
                "singleton_top1_acc": round(sing_acc, 6),
                "k8_max_analytical_from_sing": round(k8_max_pred, 6),
                "singleton_identity_margin": _q(torch.tensor(id_margins)),
                "avg_separation_gap": round(sum(avg_gaps) / len(avg_gaps), 6),
                "distractor_dispersion_std": round(sum(dis_stds) / len(dis_stds), 6),
                "k4_target_proto_softmax_mass_own_tau": round(sum(target_proto_masses) / len(target_proto_masses), 6),
                "k4_target_proto_softmax_mass_tau16": round(sum(tau16_k4_pmass) / len(tau16_k4_pmass), 6),
                "fail_frac_given_correct_sing_own": round(fail_given_sing_num / fail_given_sing_den, 6) if fail_given_sing_den else None,
                "own_exhaustive_6435_acc": round(sum(own_exh_accs) / len(own_exh_accs), 6),
                "own_exhaustive_softplus_mean": round(sum(own_softplus) / len(own_softplus), 6),
                "own_pooled_partition_margin": _q(own_pooled),
                "own_family_mean_margin": _q(torch.tensor(own_fam_means)),
                "common_tau16": {
                    "accs": {k: round(sum(v) / len(v), 6) for k, v in tau16_accs.items()},
                    "k4_softplus_mean": round(sum(tau16_k4_softplus) / len(tau16_k4_softplus), 6),
                    "k4_pooled_partition_margin": _q(t16_k4_pooled),
                    "k4_family_mean_margin": _q(torch.tensor(tau16_k4_fam_means)),
                },
                "extra_8_priority_seeds_k4": {
                    "own_tau_per_seed": perm_accs_own,
                    "own_tau_mean": round(sum(perm_accs_own) / len(perm_accs_own), 6),
                    "own_tau_min": min(perm_accs_own),
                    "own_tau_max": max(perm_accs_own),
                    "tau16_per_seed": perm_accs_t16,
                    "tau16_mean": round(sum(perm_accs_t16) / len(perm_accs_t16), 6),
                    "tau16_min": min(perm_accs_t16),
                    "tau16_max": max(perm_accs_t16),
                },
            }
            print(f"  [{label}] {pname:11s} | sing={sing_acc:.4f} gap={avg_gaps and sum(avg_gaps)/len(avg_gaps):.4f} "
                  f"sd={sum(dis_stds)/len(dis_stds):.4f} pmass={sum(tau16_k4_pmass)/len(tau16_k4_pmass):.4f} | "
                  f"t16 K1={out_panels[pname]['common_tau16']['accs']['K1_lme']:.4f} "
                  f"K4={out_panels[pname]['common_tau16']['accs']['K4_lme']:.4f} "
                  f"K8_lme={out_panels[pname]['common_tau16']['accs']['K8_lme']:.4f} | "
                  f"p05(pool/fam)={out_panels[pname]['common_tau16']['k4_pooled_partition_margin']['p05']:.3f}/"
                  f"{out_panels[pname]['common_tau16']['k4_family_mean_margin']['p05']:.3f} | "
                  f"8p={out_panels[pname]['extra_8_priority_seeds_k4']['tau16_mean']:.4f}", flush=True)
    finally:
        hook.remove()
        del model
        torch.cuda.empty_cache()

    return {"step": st["step"], "own_k": own_k, "own_tau": round(tau_own, 6), "panels": out_panels}


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fams = list(family_indices("dev", N_FAMILIES))
    cfg_v5 = ModelConfig(**torch.load(CKPTS["v5"], map_location="cpu", weights_only=True)["cfg"])
    assert cfg_v5.page_directory_num_prototypes == 4
    cs = cfg_v5.chunk_size

    f1_d1 = [make_f1_sample(DEV_SEED, split="dev", family_index=i, depth=1, chunk_size=cs) for i in fams]
    f1_d2 = [make_f1_sample(DEV_SEED, split="dev", family_index=i, depth=2, chunk_size=cs) for i in fams]
    f1_all = generate_f1_eval_set("dev", N_FAMILIES, cfg_v5, DEV_SEED)
    f1_std = [s for s in f1_all if s.meta["layout"] == "std"]
    f1_reord = [s for s in f1_all if s.meta["layout"] == "reord"]
    f1_iso = [make_f1_isolated_access_sample(DEV_SEED, split="dev", family_index=i, chunk_size=cs) for i in fams]
    f2_m4 = [make_f2_sample(DEV_SEED, split="dev", condition="M4", family_index=i, chunk_size=cs) for i in fams]
    diag_panels = {"f1_std_d1": f1_d1, "f1_std_d2": f1_d2, "f1_isolated": f1_iso, "f2_M4": f2_m4}

    S = _balanced_sign_matrix(8, device)
    idx_map = {k: _build_proto_indices(8, k, device) for k in (1, 2, 4, 8)}

    # 1. Full Week-1b-v5 end-to-end forensic suite
    st5 = torch.load(CKPTS["v5"], map_location="cpu", weights_only=True)
    m5 = build_model("c4_rtr", cfg_v5)
    m5.load_state_dict(st5.pop("model"))
    m5.to(device).eval()

    parity = verify_std_reord_membership_parity(m5, f1_std, f1_reord, cfg_v5.page_directory_num_prototypes)
    print(f"  STD/REORD MEMBERSHIP PARITY: {parity}", flush=True)
    layouts = {}
    for lname in ("sorted", "random_balanced", "rank_stratified"):
        lres = {}
        iso_pages = None
        for pname, samps, meas in (
            ("f1_std_d1", f1_d1, lname == "sorted"),
            ("f1_std_d2", f1_d2, lname == "sorted"),
            ("f1_std", f1_std, False),
            ("f1_reord", f1_reord, False),
            ("f1_isolated", f1_iso, lname == "sorted"),
            ("f2_M4", f2_m4, lname == "sorted"),
        ):
            row, pmap = probe_layout(
                m5, pname, samps, device, page_layout=lname,
                measure_exhaustive=meas, idx_map=idx_map, S=S,
            )
            lres[pname] = row
            if pname == "f1_isolated":
                iso_pages = pmap
            print(f"  v5 [{lname:15s}] {pname:11s} | em={row['em_acc']:.3f} bkt={row['bkt_acc']} t|bkt={row['t_given_bkt']} exh={row.get('exhaustive_6435_acc')} sing={row.get('singleton_top1_acc')}", flush=True)
        nb_row, _ = probe_layout(
            m5, "f1_isolated_no_binding", f1_iso, device, page_layout=lname,
            ablation="no_binding", expected_pages_map=iso_pages,
        )
        lres["f1_isolated_no_binding"] = nb_row
        layouts[lname] = lres

    gold_page_sorted = {
        k: probe_layout(m5, k, s, device, page_layout="sorted", ablation="force_gold_page_only")[0]
        for k, s in (("f1_std_d1", f1_d1), ("f1_std_d2", f1_d2), ("f1_isolated", f1_iso))
    }
    gold_page_random = {
        k: probe_layout(m5, k, s, device, page_layout="random_balanced", ablation="force_gold_page_only")[0]
        for k, s in (("f1_std_d1", f1_d1), ("f1_std_d2", f1_d2), ("f1_isolated", f1_iso))
    }
    m7_rand = probe_m7_random_balanced(m5, fams, cs, device)
    conf = probe_conflicting_scopes(m5, fams, cs, device)
    fp32_sole = probe_fp32_aliasing_and_sole_auth(m5, fams, cs, device)
    four_prem_fixed = probe_fixed_order_four_premise(m5, fams, cs, device)
    del m5
    torch.cuda.empty_cache()

    print(f"  M7_RAND_BAL: {m7_rand}", flush=True)
    print(f"  CONF_SCOPE: {conf}", flush=True)
    print(f"  FP32_ALIAS: {fp32_sole['fp32_aliasing_replay']} | SOLE_AUTH: {fp32_sole['sole_host_authorized_diagnostic']}", flush=True)

    # 2. All 8 Turn-6 matched diagnostics across v3, v4, and v5
    matched = {}
    for label in ("v3", "v4", "v5"):
        print(f"=== Matched Turn-6 diagnostics: {label} ===", flush=True)
        matched[label] = analyze_checkpoint_diagnostics(label, CKPTS[label], diag_panels, device, S, idx_map)

    wall = time.perf_counter() - t0
    payload = {
        "source_ckpt": str(CKPTS["v5"]),
        "step": st5["step"],
        "singleton_ce_weight": cfg_v5.page_directory_singleton_ce_weight,
        "singleton_ce_scale": cfg_v5.page_directory_singleton_ce_scale,
        "num_prototypes": cfg_v5.page_directory_num_prototypes,
        "dev_seed": DEV_SEED,
        "split": "dev",
        "n_families": N_FAMILIES,
        "probe_wall_sec": round(wall, 3),
        "std_reord_membership_parity": parity,
        "layouts": layouts,
        "gold_page_sorted": gold_page_sorted,
        "gold_page_random": gold_page_random,
        "m7_random_balanced": m7_rand,
        "conflicting_scopes": conf,
        **fp32_sole,
        "four_premise_fixed_order": four_prem_fixed,
        "matched_turn6_diagnostics": matched,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nSAVED {OUT_PATH} (wall={wall:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
