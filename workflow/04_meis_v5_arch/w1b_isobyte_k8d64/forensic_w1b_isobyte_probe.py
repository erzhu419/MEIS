"""Read-only Turn-7 forensic, worst-layout certificate, flat top-8 & BF16 storage probe.

Evaluates W1B_ISOBYTE_K8D64 (K=8, d_dir=64) on 128 dev families (seed=202702)
plus side-by-side BF16 stored-directory validation against v5 (K=4, d_dir=128):
  1. 3-layout end-to-end (sorted, random_balanced, rank_stratified) + iso_no_binding
     (exact shared pages verified across all 3 layouts!) + std/reord parity.
  2. Gold-page controls (sorted & random_balanced), physical-matched M7 (random_balanced),
     CONF_SCOPE (std/dup_id_swap/fixed_record_switch), FP32 aliasing replay, sole_auth,
     real-ckpt FP32 scoring equivalence (< 1e-5), fixed-order 4-premise baseline.
  3. Exact worst-layout certificate: C = p_t + sum_{j=1..7} p^-_(j) - 0.5
     (C > 0 <=> all 6,435 balanced partitions succeed), fraction C > 0, median, p05.
  4. Flat compressed-key control (ablation="flat_top8") using identical 16 singleton
     scores -> global top-8 -> identical fine reader & 1 authorized payload, vs page
     selection and singleton top-1.
  5. Actual BF16 stored-directory validation (FP32 accumulation) for BOTH K4_D128 (v5)
     and K8_D64: routing flip counts, V2-A/V3-A pass status, vector bytes/page,
     metadata bytes/page, construction ms, and lookup ms (CUDA-event timed, 200 reps).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from meis_v5.arms import (
    _balanced_sign_matrix, _page_sort_key, _proto_sort_key, build_model,
)
from meis_v5.benchmarks import family_indices
from meis_v5.benchmarks.f1_binding import (
    generate_f1_eval_set, make_f1_isolated_access_sample, make_f1_sample,
)
from meis_v5.benchmarks.f2_interference import make_f2_sample
from meis_v5.config import ModelConfig
from meis_v5.eval_regime_s import to_device

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "w1b_v4"))
from forensic_w1b_v4_probe import (  # noqa: E402
    _build_proto_indices, _mean, _rate, probe_conflicting_scopes,
    probe_fixed_order_four_premise, probe_fp32_aliasing_and_sole_auth,
    probe_layout, probe_m7_random_balanced, verify_std_reord_membership_parity,
)

DEV_SEED = 202702
N_FAMILIES = 128
CKPT_V5 = Path("/home/erzhu419/mine_code/MEIS_v5/ckpts_w1b_v5/c4_rtr_s501/c4_rtr_s501_final_model.pt")
CKPT_K8 = Path("/home/erzhu419/mine_code/MEIS_v5/ckpts_w1b_isobyte_k8d64/c4_rtr_s501/c4_rtr_s501_final_model.pt")
OUT_PATH = Path("/home/erzhu419/mine_code/MEIS_v5/results_w1b_isobyte_k8d64/04_w1b_isobyte_forensics.json")


def _q(vals: list[float]) -> dict[str, float]:
    t = torch.tensor(vals, dtype=torch.float64)
    return {
        "mean": round(float(t.mean().item()), 6),
        "p05": round(float(torch.quantile(t, 0.05).item()), 6),
        "p25": round(float(torch.quantile(t, 0.25).item()), 6),
        "p50": round(float(torch.quantile(t, 0.50).item()), 6),
        "p75": round(float(torch.quantile(t, 0.75).item()), 6),
        "p95": round(float(torch.quantile(t, 0.95).item()), 6),
    }


def _page_logits_from_summaries(summaries_bf16: torch.Tensor, u_fp32: torch.Tensor, tau: float) -> torch.Tensor:
    """Actual BF16 stored summaries [2, K, d_dir] scored with FP32 accumulation."""
    s_f32 = summaries_bf16.float()
    proto_scores = tau * (s_f32 @ u_fp32.float())
    return torch.logsumexp(proto_scores, dim=-1) - math.log(s_f32.size(1))


@torch.inference_mode()
def probe_certificate_and_bf16(label: str, ckpt_path: Path, panels: dict, device: torch.device,
                               S: torch.Tensor, I_k: torch.Tensor) -> dict:
    st = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ModelConfig(**st["cfg"])
    model = build_model("c4_rtr", cfg)
    model.load_state_dict(st.pop("model"))
    model.to(device).eval()

    k = cfg.page_directory_num_prototypes
    d_dir = model.reader.page_key.out_features
    tau = float(model.reader._page_tau().item())
    g = 8 // k

    captured_q: list[torch.Tensor] = []
    hook = model.reader.q_bucket.register_forward_pre_hook(lambda _, args: captured_q.append(args[0].detach()))

    out_panels = {}
    sample_E_for_bench = None
    sample_u_for_bench = None
    try:
        for pname, samples in panels.items():
            certs: list[float] = []
            cert_pos = 0
            sing_hits = 0
            flat_top8_hits = 0
            fp32_exh_accs: list[float] = []
            bf16_exh_accs: list[float] = []
            fp32_layout_hits = {"sorted": 0, "random_balanced": 0, "rank_stratified": 0}
            bf16_layout_hits = {"sorted": 0, "random_balanced": 0, "rank_stratified": 0}
            bf16_layout_flips = {"sorted": 0, "random_balanced": 0, "rank_stratified": 0}
            exh_partition_flips = 0
            exh_partition_total = 0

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
                    canon_pos = {rec_i: p for p, rec_i in enumerate(live_canon)}
                    key_ids = torch.tensor([records[i].header_token_ids[-1] for i in live_canon], device=device)

                    with torch.autocast(device.type, enabled=False):
                        E_f32 = F.normalize(model.reader.page_key(model.backbone.embedding(key_ids)).float(), dim=-1)
                        u_f32 = F.normalize(model.reader.q_bucket(q_nat).float(), dim=-1)
                        z_f32 = E_f32 @ u_f32
                        if sample_E_for_bench is None:
                            sample_E_for_bench, sample_u_for_bench = E_f32.detach(), u_f32.detach()

                        # Singleton & flat top-8 header coverage
                        sing_hits += (int(z_f32.argmax().item()) == t_canon)
                        flat_top8_hits += (t_canon in z_f32.topk(8).indices.tolist())

                        # Exact worst-layout certificate C = p_t + sum_{j=1..7} p^-_(j) - 0.5
                        probs = F.softmax(tau * z_f32, dim=-1)
                        p_t = probs[t_canon]
                        mask_neg = torch.ones(16, dtype=torch.bool, device=device)
                        mask_neg[t_canon] = False
                        p_neg_sorted = probs[mask_neg].sort().values
                        cert = float((p_t + p_neg_sorted[:7].sum() - 0.5).item())
                        certs.append(cert)
                        cert_pos += (cert > 0.0)

                        # Exhaustive FP32 vs actual BF16-stored prototype vectors
                        # Compute prototype vectors for all 6,435 x 2 x K groups cleanly via scatter/gather:
                        # Group vectors [P, 2, K, d_dir] for 6435 would be large; instead store unique groups or
                        # cast E_f32[I_k].sum(-2) / sqrt(g) to BF16 in chunks of 512 rows!
                        fp32_ok_list = []
                        bf16_ok_list = []
                        for start in range(0, S.size(0), 512):
                            I_blk = I_k[start:start + 512]
                            S_blk = S[start:start + 512]
                            # FP32 prototype summaries
                            proto_f32 = E_f32[I_blk].sum(dim=-2) / math.sqrt(g)  # [blk, 2, K, d_dir]
                            scores_f32 = tau * (proto_f32 @ u_f32)  # [blk, 2, K]
                            pl_f32 = torch.logsumexp(scores_f32, dim=-1) - math.log(k)
                            m_f32 = S_blk[:, t_canon] * (pl_f32[:, 0] - pl_f32[:, 1])

                            # Actual BF16 stored prototype summaries, FP32 accumulation
                            proto_bf16 = proto_f32.bfloat16()
                            scores_bf16 = tau * (proto_bf16.float() @ u_f32)
                            pl_bf16 = torch.logsumexp(scores_bf16, dim=-1) - math.log(k)
                            m_bf16 = S_blk[:, t_canon] * (pl_bf16[:, 0] - pl_bf16[:, 1])

                            ok_f = (m_f32 > 0)
                            ok_b = (m_bf16 > 0)
                            fp32_ok_list.append(ok_f)
                            bf16_ok_list.append(ok_b)
                            exh_partition_flips += int((ok_f != ok_b).sum().item())
                            exh_partition_total += int(ok_f.numel())

                        fp32_exh_accs.append(float(torch.cat(fp32_ok_list).float().mean().item()))
                        bf16_exh_accs.append(float(torch.cat(bf16_ok_list).float().mean().item()))

                        # Fixed-layout FP32 vs BF16 stored summaries
                        for lname in ("sorted", "random_balanced", "rank_stratified"):
                            pages = model.reader._partition_live_terminals(
                                live_phys, 8, s, None, False, True, records, page_layout=lname,
                            )
                            ordered_pages = [
                                sorted(p, key=lambda i: _proto_sort_key(s.family_id, records[i]))
                                for p in pages
                            ]
                            idxs = torch.tensor(
                                [[[canon_pos[i] for i in op[m * g:(m + 1) * g]] for m in range(k)] for op in ordered_pages],
                                dtype=torch.long, device=device,
                            )  # [2, K, g]
                            sum_f32 = E_f32[idxs].sum(dim=-2) / math.sqrt(g)  # [2, K, d_dir]
                            sum_bf16 = sum_f32.bfloat16()
                            lg_f32 = _page_logits_from_summaries(sum_f32, u_f32, tau)
                            lg_bf16 = _page_logits_from_summaries(sum_bf16, u_f32, tau)
                            ch_f = 0 if lg_f32[0] >= lg_f32[1] else 1
                            ch_b = 0 if lg_bf16[0] >= lg_bf16[1] else 1
                            gold_pg = 0 if any(records[i].record_id in valid_t for i in ordered_pages[0]) else 1
                            fp32_layout_hits[lname] += (ch_f == gold_pg)
                            bf16_layout_hits[lname] += (ch_b == gold_pg)
                            bf16_layout_flips[lname] += (ch_f != ch_b)

            n = len(samples)
            out_panels[pname] = {
                "n": n,
                "singleton_top1_acc": _rate(sing_hits, n),
                "flat_top8_hit_rate": _rate(flat_top8_hits, n),
                "worst_layout_cert": {
                    "frac_gt_0": _rate(cert_pos, n),
                    "quantiles": _q(certs),
                },
                "fp32_exh_6435_acc": _mean(fp32_exh_accs),
                "bf16_exh_6435_acc": _mean(bf16_exh_accs),
                "bf16_exh_partition_flips": exh_partition_flips,
                "bf16_exh_partition_total": exh_partition_total,
                "fp32_layouts": {ln: _rate(v, n) for ln, v in fp32_layout_hits.items()},
                "bf16_layouts": {ln: _rate(v, n) for ln, v in bf16_layout_hits.items()},
                "bf16_layout_flips": bf16_layout_flips,
                "bf16_v2a_pass": (bf16_layout_hits["sorted"] / n) >= 0.90,
                "bf16_v3a_exh_pass": (_mean(bf16_exh_accs) or 0.0) >= 0.90,
            }
            print(f"  [{label}] {pname:11s} | sing={sing_hits/n:.4f} flat8={flat_top8_hits/n:.4f} "
                  f"cert>0={cert_pos/n:.4f} (p05={out_panels[pname]['worst_layout_cert']['quantiles']['p05']:.4f}) | "
                  f"exh(fp32/bf16)={out_panels[pname]['fp32_exh_6435_acc']:.4f}/{out_panels[pname]['bf16_exh_6435_acc']:.4f} "
                  f"(flips={exh_partition_flips}/{exh_partition_total}) | "
                  f"sorted(fp32/bf16)={out_panels[pname]['fp32_layouts']['sorted']:.4f}/{out_panels[pname]['bf16_layouts']['sorted']:.4f} "
                  f"(flips={bf16_layout_flips['sorted']})", flush=True)
    finally:
        hook.remove()
        del model
        torch.cuda.empty_cache()

    # Microbenchmark BF16 construction + lookup latency (2 pages x K x d_dir, 200 reps)
    E_b = sample_E_for_bench
    u_b = sample_u_for_bench
    idx_2 = torch.arange(16, device=device).view(2, k, g)
    if device.type == "cuda":
        # Warmup
        for _ in range(20):
            sb = (E_b[idx_2].sum(dim=-2) / math.sqrt(g)).bfloat16()
            _ = torch.logsumexp(tau * (sb.float() @ u_b), dim=-1) - math.log(k)
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(200):
            sb = (E_b[idx_2].sum(dim=-2) / math.sqrt(g)).bfloat16()
        ev1.record()
        torch.cuda.synchronize()
        build_us = (ev0.elapsed_time(ev1) * 1000.0) / 200.0
        ev0.record()
        for _ in range(200):
            _ = torch.logsumexp(tau * (sb.float() @ u_b), dim=-1) - math.log(k)
        ev1.record()
        torch.cuda.synchronize()
        lookup_us = (ev0.elapsed_time(ev1) * 1000.0) / 200.0
    else:
        build_us = lookup_us = 0.0

    # Exact byte accounting per page of 8 keys
    vec_bytes_per_page = k * d_dir * 2  # BF16 vectors
    meta_bytes_per_page = 8 * 4 + k * 2  # 8 int32 record/token offsets + k uint16 occupancy/valid flags
    return {
        "k": k, "d_dir": d_dir, "tau": round(tau, 6),
        "bf16_vec_bytes_per_page": vec_bytes_per_page,
        "est_meta_bytes_per_page": meta_bytes_per_page,
        "dot_macs_per_page": k * d_dir,
        "build_microsec_per_2page": round(build_us, 3),
        "lookup_microsec_per_2page": round(lookup_us, 3),
        "panels": out_panels,
    }


@torch.inference_mode()
def probe_flat_top8_e2e(model, panels: dict, device: torch.device) -> dict:
    out = {}
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for pname, samples in panels.items():
            em_hits = t_hits = 0
            for s in samples:
                dev_s = to_device(s, device)
                fwd = model.forward_sample(dev_s, ablation="flat_top8")
                assert fwd.extras.get("flat_top8_active") is True
                mask = dev_s.answer_mask & dev_s.target_ids.ne(-100)
                em_hits += (fwd.logits[mask].argmax(-1).tolist() == dev_s.target_ids[mask].tolist())
                vt = set(dev_s.memory.valid_terminal_ids)
                t_hits += any(dev_s.memory.records[i].record_id in vt for i in fwd.selected_terminal_indices)
            out[pname] = {"n": len(samples), "em_acc": _rate(em_hits, len(samples)), "tHit": _rate(t_hits, len(samples))}
            print(f"  K8D64 [flat_top8] {pname:11s} | em={em_hits/len(samples):.4f} tHit={t_hits/len(samples):.4f}", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st_k8 = torch.load(CKPT_K8, map_location="cpu", weights_only=True)
    cfg_k8 = ModelConfig(**st_k8["cfg"])
    assert cfg_k8.page_directory_num_prototypes == 8 and cfg_k8.page_directory_dim == 64
    m8 = build_model("c4_rtr", cfg_k8)
    m8.load_state_dict(st_k8.pop("model"))
    m8.to(device).eval()

    fams = list(family_indices("dev", N_FAMILIES))
    cs = cfg_k8.chunk_size
    f1_d1 = [make_f1_sample(DEV_SEED, split="dev", family_index=i, depth=1, chunk_size=cs) for i in fams]
    f1_d2 = [make_f1_sample(DEV_SEED, split="dev", family_index=i, depth=2, chunk_size=cs) for i in fams]
    f1_all = generate_f1_eval_set("dev", N_FAMILIES, cfg_k8, DEV_SEED)
    f1_std = [s for s in f1_all if s.meta["layout"] == "std"]
    f1_reord = [s for s in f1_all if s.meta["layout"] == "reord"]
    f1_iso = [make_f1_isolated_access_sample(DEV_SEED, split="dev", family_index=i, chunk_size=cs) for i in fams]
    f2_m4 = [make_f2_sample(DEV_SEED, split="dev", condition="M4", family_index=i, chunk_size=cs) for i in fams]
    diag_panels = {"f1_std_d1": f1_d1, "f1_std_d2": f1_d2, "f1_isolated": f1_iso, "f2_M4": f2_m4}

    S = _balanced_sign_matrix(8, device)
    I_4 = _build_proto_indices(8, 4, device)
    I_8 = _build_proto_indices(8, 8, device)

    parity = verify_std_reord_membership_parity(m8, f1_std, f1_reord, 8)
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
                m8, pname, samps, device, page_layout=lname,
                measure_exhaustive=meas, idx_map=None, S=S,
            )
            lres[pname] = row
            if pname == "f1_isolated":
                iso_pages = pmap
            print(f"  K8D64 [{lname:15s}] {pname:11s} | em={row['em_acc']:.3f} bkt={row['bkt_acc']} t|bkt={row['t_given_bkt']} exh={row.get('exhaustive_6435_acc')} sing={row.get('singleton_top1_acc')}", flush=True)
        nb_row, _ = probe_layout(
            m8, "f1_isolated_no_binding", f1_iso, device, page_layout=lname,
            ablation="no_binding", expected_pages_map=iso_pages,
        )
        lres["f1_isolated_no_binding"] = nb_row
        layouts[lname] = lres

    flat_top8 = probe_flat_top8_e2e(m8, diag_panels, device)
    gold_page_sorted = {
        k: probe_layout(m8, k, s, device, page_layout="sorted", ablation="force_gold_page_only")[0]
        for k, s in (("f1_std_d1", f1_d1), ("f1_std_d2", f1_d2), ("f1_isolated", f1_iso))
    }
    gold_page_random = {
        k: probe_layout(m8, k, s, device, page_layout="random_balanced", ablation="force_gold_page_only")[0]
        for k, s in (("f1_std_d1", f1_d1), ("f1_std_d2", f1_d2), ("f1_isolated", f1_iso))
    }
    m7_rand = probe_m7_random_balanced(m8, fams, cs, device)
    conf = probe_conflicting_scopes(m8, fams, cs, device)
    fp32_sole = probe_fp32_aliasing_and_sole_auth(m8, fams, cs, device)
    four_prem_fixed = probe_fixed_order_four_premise(m8, fams, cs, device)
    del m8
    torch.cuda.empty_cache()

    print("=== Worst-layout certificate & actual BF16 stored-directory validation ===", flush=True)
    bf16_v5 = probe_certificate_and_bf16("v5_K4_D128", CKPT_V5, diag_panels, device, S, I_4)
    bf16_k8 = probe_certificate_and_bf16("K8_D64", CKPT_K8, diag_panels, device, S, I_8)

    wall = time.perf_counter() - t0
    payload = {
        "source_ckpt": str(CKPT_K8),
        "step": st_k8["step"],
        "num_prototypes": 8,
        "directory_dim": 64,
        "dev_seed": DEV_SEED,
        "split": "dev",
        "n_families": N_FAMILIES,
        "probe_wall_sec": round(wall, 3),
        "std_reord_membership_parity": parity,
        "layouts": layouts,
        "flat_top8_e2e": flat_top8,
        "gold_page_sorted": gold_page_sorted,
        "gold_page_random": gold_page_random,
        "m7_random_balanced": m7_rand,
        "conflicting_scopes": conf,
        **fp32_sole,
        "four_premise_fixed_order": four_prem_fixed,
        "bf16_and_certificate": {"v5_K4_D128": bf16_v5, "K8_D64": bf16_k8},
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nSAVED {OUT_PATH} (wall={wall:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
