"""Option 2a Litmus Probe 3 (Wall #1 Surgical Follow-Up — Rank-32 Readout + Saddle-Free Co-Adapted W_K).

Probe 1 (t242915) revealed ALL 4 conditions (P1a..P1d) failed EVEN on in_dist_train (rev=0-12.5%)
because:
  (1) _Read squeezed the 32-dim retrieved state vector r through READ_RANK=7!
  (2) Both out (ΔQ) and B_K (ΔK) were zero-initialized (0 x 0 bilinear saddle point on <ΔQ, ΔK>)!
  (3) Unnormalized h_12 vs layer-normed h_l had mismatched scales for shared W_addr.

Probe 3 fixes all three cleanly and logs gold_page_top4_hit_rate, ||ΔQ||, ||ΔK||, and in-dist vs OOD:
  - P3a_frozen_wk_r32_broad:       Frozen W_K + rank-32 _Read + broad 274 disjoint train vaults
  - P3b_wk_lora_r32_broad:         Co-adapted W_K LoRA (r=32, B_K init std=0.02) + rank-32 _Read + broad
  - P3c_wk_shared_nope_r32_broad:  Shared orthogonal W_addr (RMSNorm) + quasi-NoPE-biased B_K init (0.05)
                                   + rank-32 _Read + broad 274 vaults (all evaluated on EXACT 32 unseen dev pairs!)
"""
import argparse, json, math, random, time
from pathlib import Path
import torch
from torch import nn
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from remapkv import core
from remapkv.regime2 import stage0a_benchmark as bench
from remapkv.regime2 import stage0a_runner as runner
from remapkv.regime2.rope_adapter import Prefix, RopeAdapter, State, WIDTH, _Read

# Reuse clean broad-vocab builder from Probe 1.
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe2a_wall1_wk_ood as p1

MODEL = "/home/erzhu419/models/Qwen2.5-1.5B-Instruct"


def _rmsnorm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)


class KeyLoRAR32(nn.Module):
    """Pre-RoPE additive LoRA on k_proj with saddle-free initialization."""

    def __init__(self, config, layers, rank: int = 32, shared_basis: bool = False,
                 nope_init: bool = False, init_std: float = 0.02):
        super().__init__()
        self.layers = tuple(layers)
        self.shared_basis = shared_basis
        self.hidden = config.hidden_size
        self.kv_heads = config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", None) or self.hidden // config.num_attention_heads
        self.kv_out = self.kv_heads * self.head_dim
        if shared_basis:
            self.addr = nn.Linear(self.hidden, WIDTH, bias=False)
            nn.init.orthogonal_(self.addr.weight)
            self.B = nn.ModuleDict({str(i): nn.Linear(WIDTH, self.kv_out, bias=False) for i in self.layers})
            for b in self.B.values():
                nn.init.zeros_(b.weight)
                if nope_init:
                    # Seed small orthogonal mapping into the lowest-frequency (quasi-NoPE) tail of each KV head.
                    # In Qwen2 split-half RoPE, pairs (j, j + head_dim//2) share frequency omega_j;
                    # highest j = lowest frequency! Put 16 dims into [h/2-16:h/2] and 16 into [h-16:h] per head.
                    half = self.head_dim // 2
                    tail = min(16, half)
                    with torch.no_grad():
                        for h_idx in range(self.kv_heads):
                            base = h_idx * self.head_dim
                            idx_lo = list(range(base + half - tail, base + half))
                            idx_hi = list(range(base + self.head_dim - tail, base + self.head_dim))
                            idx = idx_lo + idx_hi
                            for k_i, row in enumerate(idx[:WIDTH]):
                                b.weight[row, k_i] = init_std
                else:
                    nn.init.normal_(b.weight, std=init_std)
        else:
            self.A = nn.ModuleDict({str(i): nn.Linear(self.hidden, rank, bias=False) for i in self.layers})
            self.B = nn.ModuleDict({str(i): nn.Linear(rank, self.kv_out, bias=False) for i in self.layers})
            for b in self.B.values():
                nn.init.normal_(b.weight, std=init_std)

    def adapt_prefix(self, base_prefix: Prefix, normed_inputs: list[torch.Tensor], cos, sin) -> tuple[Prefix, float]:
        new_kv = []
        dk_norms = []
        for i, (k_base, v_base) in enumerate(base_prefix.prefix_kv):
            if str(i) not in self.B:
                new_kv.append((k_base, v_base))
                continue
            h = normed_inputs[i]
            with torch.autocast(device_type=h.device.type, enabled=False):
                hf = h.float()
                if self.shared_basis:
                    u, _ = core.signed_norm(self.addr(hf))
                    dk = self.B[str(i)](u)
                else:
                    dk = self.B[str(i)](self.A[str(i)](hf))
                if not torch.is_grad_enabled():
                    dk_norms.append(dk.norm(dim=-1).mean().item())
            dk = dk.to(k_base.dtype).view(k_base.size(0), k_base.size(2), self.kv_heads, self.head_dim).transpose(1, 2)
            _, dk_rot = apply_rotary_pos_emb(dk, dk, cos, sin)
            new_kv.append((k_base + dk_rot, v_base))
        mean_dk = sum(dk_norms) / len(dk_norms) if dk_norms else 0.0
        return Prefix(tuple(new_kv), base_prefix.writer_hidden, base_prefix.next_position), mean_dk


class CleanSpanWriter(nn.Module):
    """Single-span writer with RMSNorm; optionally shares KeyLoRAR32.addr for v and uses a learnable key."""

    def __init__(self, hidden: int, bottleneck: int = 32, addr_layer: nn.Linear | None = None):
        super().__init__()
        self.addr = addr_layer
        self.features = nn.Linear(hidden, bottleneck, bias=False)
        self.project = nn.Linear(bottleneck, 2 * WIDTH + 1, bias=False)
        self.key_bias = nn.Parameter(torch.zeros(WIDTH))
        with torch.no_grad():
            self.key_bias[0] = 1.0
        self.val_res_scale = nn.Parameter(torch.tensor(0.1)) if addr_layer is not None else None

    def forward(self, span_hidden: torch.Tensor) -> State:
        with torch.autocast(device_type=span_hidden.device.type, enabled=False):
            # Normalize per-token before pooling so writer scale matches layer.input_layernorm scale.
            hn = _rmsnorm(span_hidden.float())
            pooled = hn.mean(dim=-2)  # (B, H)
            proj = self.project(self.features(pooled))
            k_raw, v_raw, logit = proj.split((WIDTH, WIDTH, 1), dim=-1)
            k, vk = core.signed_norm(k_raw + self.key_bias)
            if self.addr is not None:
                v, vv = core.signed_norm(self.addr(pooled) + self.val_res_scale * v_raw)
            else:
                v, vv = core.signed_norm(v_raw)
            alpha = (logit.squeeze(-1) + 1.0).sigmoid().masked_fill(~(vk & vv), 0.0)
            M = (alpha[:, None] * v).unsqueeze(-1) * k[:, None]
            G = (alpha[:, None] * k).unsqueeze(-1) * k[:, None]
            return State(M, G)


def upgrade_reads_to_r32(reader: RopeAdapter, model_config, rank: int = 32):
    """Replace rank-7 _Read with rank-32 _Read (hybrid=False pure state, or hybrid=True) preserving Step-0=0."""
    hidden = model_config.hidden_size
    head_dim = getattr(model_config, "head_dim", None) or hidden // model_config.num_attention_heads
    output = model_config.num_attention_heads * head_dim
    device = next(reader.adapters.parameters()).device
    hybrid = reader.arm in ("remapkv_hybrid", "remapkv_hybrid_attn")
    for k in list(reader.adapters.reads.keys()):
        r = _Read(hidden, output, rank=rank, recurrent=True, hybrid=hybrid).to(device=device, dtype=torch.float32)
        # Align initial q_bias with writer key_bias (e_0) so Step-1 read sees M immediately without random cancellation.
        r.q_bias = nn.Parameter(torch.zeros(WIDTH, device=device, dtype=torch.float32))
        with torch.no_grad():
            r.q_bias[0] = 1.0
        orig_fwd = r.forward
        def _fwd_with_bias(x, state, mod=r):
            with torch.autocast(device_type=x.device.type, enabled=False):
                x = x.float()
                q = mod.probe(x)
                probe, _ = core.signed_norm(mod.to_state(q) + mod.q_bias)
                response = mod.from_state(probe @ state.M.mT)
                gate = mod.gamma(x).sigmoid()
                if mod.dyn_scale is not None:
                    return mod.out(q + mod.dyn_scale * gate * response)
                return gate * mod.out(response)
        r.forward = _fwd_with_bias
        reader.adapters.reads[k] = r


def run_condition(model, tok, opts, name, seq_len, *, use_wk: bool, shared_basis: bool, nope_init: bool,
                  broad_words, broad_containers, steps=300, eval_pairs=32, lr=1.5e-3):
    device = model.device
    torch.manual_seed(79)
    # Use remapkv_hybrid so static q handles unrelated preservation cleanly while M handles evicted routing!
    reader = RopeAdapter(model, "remapkv_hybrid", **opts, gradient_checkpointing=True, writer_gate="smooth")
    upgrade_reads_to_r32(reader, model.config, rank=32)
    key_lora = KeyLoRAR32(
        model.config, reader.adapted_layers, rank=32,
        shared_basis=shared_basis, nope_init=nope_init,
        init_std=0.5 if nope_init else 0.05,
    ).to(device=device, dtype=torch.float32) if use_wk else None
    reader.adapters.writer = CleanSpanWriter(
        model.config.hidden_size, bottleneck=32,
        addr_layer=key_lora.addr if (key_lora is not None and shared_basis) else None,
    ).to(device=device, dtype=torch.float32)

    params = list(reader.adapters.parameters())
    if key_lora is not None:
        seen = {id(p) for p in params}
        params.extend(p for p in key_lora.parameters() if id(p) not in seen)
    opt = torch.optim.AdamW(params, lr=lr)

    def make_state(world, host):
        s, e = world.confirmed_span
        return reader.adapters.writer(host.writer_hidden[:, s:e])

    reader.train()
    losses = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for p_idx in range(2):
            pair = p1.make_train_pair(tok, seq_len, 79, step * 2 + p_idx, opts, broad_words, broad_containers)
            hosts, normed, cos, sin = p1.capture_evicted_with_normed(reader, pair, tok, need_normed=use_wk)
            for w, h in zip(runner._worlds(pair), hosts):
                excl = (w.directive_page,)
                remote = max(0, len(w.prefix_ids) - reader.local_window)
                n_remote = (remote + reader.page_size - 1) // reader.page_size
                elig = [pg for pg in range(1, n_remote) if pg != w.directive_page]
                for q_ids, a_ids, gp, wt in (
                    (w.question_ids, w.answer_ids, w.gold_page, 0.75),
                    (w.unrelated_question_ids, w.unrelated_answer_ids, w.unrelated_gold_page, 0.25),
                ):
                    st = make_state(w, h)
                    eff_h = key_lora.adapt_prefix(h, normed, cos, sin)[0] if key_lora is not None else h
                    prompt = runner._ids(q_ids + a_ids[:-1], device)
                    gold = torch.tensor([gp], device=device)
                    out = reader(eff_h, prompt, state=st, logits_to_keep=len(a_ids), excluded_pages=excl)
                    loss = wt * runner.training_loss(
                        out, runner._ids(a_ids, device), gold,
                        lambda_kl=0.0, lambda_route=0.5, route_margin=0.25,
                        eligible_remote_pages=elig, top_k=reader.top_k,
                    )
                    (loss / 4.0).backward()
                    step_loss += loss.item() / 4.0
            del hosts, normed, cos, sin
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step in (0, 49, 99, 199, steps - 1):
            losses.append((step + 1, round(step_loss, 4)))

    reader.eval()
    if key_lora is not None:
        key_lora.eval()

    def eval_split(split_name, n_eval):
        paired_h, ctrl_h, rev_h, zero_h, swap_h, unrel_h, rebind_h, dMs = ([] for _ in range(8))
        route_ctrl_hits, route_rev_hits, dk_vals = [], [], []
        with torch.no_grad():
            for i in range(n_eval):
                if split_name == "dev":
                    pair = bench.make_pair(tok, seq_len, "dev", 79, page_size=opts["page_size"],
                                           local_window=opts["local_window"], index=i)
                else:
                    pair = p1.make_train_pair(tok, seq_len, 79, 50000 + i, opts, broad_words, broad_containers)
                hosts, normed, cos, sin = p1.capture_evicted_with_normed(reader, pair, tok, need_normed=use_wk)
                if key_lora is not None:
                    eff_hosts = []
                    for h in hosts:
                        eh, dk_n = key_lora.adapt_prefix(h, normed, cos, sin)
                        eff_hosts.append(eh)
                    dk_vals.append(dk_n)
                else:
                    eff_hosts = hosts
                worlds = runner._worlds(pair)
                states = [make_state(w, h) for w, h in zip(worlds, hosts)]
                dMs.append((states[0].M - states[1].M).norm().item())
                hits, zh, sh, uh = [], [], [], []
                for side, (w, eh, st) in enumerate(zip(worlds, eff_hosts, states)):
                    excl = (w.directive_page,)
                    # Check top-4 gold page hit rate on last 8 layers for the first answer token!
                    q_out = reader(eh, runner._ids(w.question_ids, device), state=st, logits_to_keep=1, excluded_pages=excl)
                    late_layers = sorted(q_out.selected_pages.keys())[-8:]
                    hit_frac = sum(
                        int((q_out.selected_pages[l][0, :, -1, :] == w.gold_page).any().item())
                        for l in late_layers
                    ) / len(late_layers)
                    (route_ctrl_hits if side == 0 else route_rev_hits).append(hit_frac)

                    hits.append(runner._greedy(reader, eh, w, st, excluded_pages=excl, exact_only=True) == w.answer_ids)
                    zh.append(runner._greedy(reader, eh, w, st, override="zero", excluded_pages=excl, exact_only=True) == w.answer_ids)
                    sh.append(runner._greedy(reader, eh, w, st, override=states[1 - side], excluded_pages=excl, exact_only=True) == w.answer_ids)
                    uh.append(runner._greedy(reader, eh, w, st, unrelated=True, excluded_pages=excl, exact_only=True) == w.unrelated_answer_ids)
                ctrl_h.append(hits[0]); rev_h.append(hits[1]); paired_h.append(all(hits))
                zero_h.append(all(zh)); swap_h.append(all(sh)); unrel_h.extend(uh)
                if split_name == "dev":
                    fresh = bench.rebind_archive_payloads(pair, tok, rng_seed=5000 + i)
                    f_hosts, f_norm, f_cos, f_sin = p1.capture_evicted_with_normed(reader, fresh, tok, need_normed=use_wk)
                    f_eff = [key_lora.adapt_prefix(fh, f_norm, f_cos, f_sin)[0] if key_lora is not None else fh for fh in f_hosts]
                    fh_ok = [runner._greedy(reader, eh, w, st, excluded_pages=(w.directive_page,), exact_only=True) == w.answer_ids
                             for eh, w, st in zip(f_eff, runner._worlds(fresh), states)]
                    rebind_h.append(all(fh_ok))
                    del f_hosts, f_norm, f_cos, f_sin, f_eff
                del hosts, normed, cos, sin, eff_hosts
        return dict(
            n=n_eval,
            paired_exact=sum(paired_h) / n_eval,
            control_exact=sum(ctrl_h) / n_eval,
            revision_exact=sum(rev_h) / n_eval,
            zero_paired_exact=sum(zero_h) / n_eval,
            swapped_paired_exact=sum(swap_h) / n_eval,
            unrelated_exact=sum(unrel_h) / (2 * n_eval),
            fresh_rebind_exact=(sum(rebind_h) / n_eval) if rebind_h else None,
            late8_gold_top4_ctrl=sum(route_ctrl_hits) / n_eval,
            late8_gold_top4_rev=sum(route_rev_hits) / n_eval,
            mean_within_pair_dM=sum(dMs) / n_eval,
            mean_dk_norm=(sum(dk_vals) / len(dk_vals)) if dk_vals else 0.0,
        )

    id_n = min(8, eval_pairs)
    res = dict(
        condition=name, use_wk=use_wk, shared_basis=shared_basis, nope_init=nope_init,
        steps=steps, losses=losses,
        in_dist_train=eval_split("train", id_n),
        ood_dev=eval_split("dev", eval_pairs),
    )
    del reader, key_lora, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=MODEL)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--eval-pairs", type=int, default=32)
    ap.add_argument("--only", default="", help="Comma-separated condition names to run (default: all)")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()
    dtype = torch.float32 if args.model_path == "tiny" else torch.bfloat16
    dev = "cpu" if args.model_path == "tiny" else "cuda"
    model, tok, opts = runner._load(args.model_path, dev, dtype)
    if args.model_path != "tiny":
        opts = dict(opts, local_window=512)
        broad_words, broad_containers = p1.build_broad_vocab(tok)
    else:
        broad_words, broad_containers = bench._VAULTS["train"], ["Cabinet"]
    res = {"n_broad_vaults": len(broad_words)}
    specs = (
        ("P3a_frozen_wk_r32_broad", False, False, False),
        ("P3b_wk_lora_r32_broad", True, False, False),
        ("P3c_wk_shared_nope_r32_broad", True, True, True),
    )
    want = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None
    for name, use_wk, shared, nope_init in specs:
        if want is not None and name not in want:
            continue
        t1 = time.time()
        r = run_condition(model, tok, opts, name, args.seq_len,
                          use_wk=use_wk, shared_basis=shared, nope_init=nope_init,
                          broad_words=broad_words, broad_containers=broad_containers,
                          steps=args.steps, eval_pairs=args.eval_pairs)
        r["sec"] = round(time.time() - t1, 1)
        res[name] = r
        print(f"[{name}] {r['sec']}s  ID={r['in_dist_train']['paired_exact']:.3f}  "
              f"OOD={r['ood_dev']['paired_exact']:.3f} (rev={r['ood_dev']['revision_exact']:.3f}, "
              f"route_rev={r['ood_dev']['late8_gold_top4_rev']:.3f})  "
              f"zero={r['ood_dev']['zero_paired_exact']:.3f}  swap={r['ood_dev']['swapped_paired_exact']:.3f}  "
              f"rebind={r['ood_dev']['fresh_rebind_exact']:.3f}  unrel={r['ood_dev']['unrelated_exact']:.3f}",
              flush=True)
    res["wall_sec"] = round(time.time() - t0, 1)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("DONE wall_sec=", res["wall_sec"], flush=True)


if __name__ == "__main__":
    main()
