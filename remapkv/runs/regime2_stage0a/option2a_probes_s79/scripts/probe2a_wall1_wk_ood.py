"""Option 2a Litmus Probe 1 (Wall #1 — Co-Adapted W_K & Broad Vocabulary on B2_unseen).

Evaluates 4 cleanly isolated conditions on the EXACT SAME 32 unseen dev pairs
(seed=79, 4K, evicted, 1-block confirmed_span) where frozen B2_unseen scored 0/32 (0.0%):
  - P1a_wk_lora_36v:      Co-adapted W_K LoRA (r=16, all layers, pre-RoPE) + original 36 train vaults
  - P1b_frozen_wk_broad:  Frozen W_K + broad (~300) disjoint single-token train vaults & containers
  - P1c_wk_lora_broad:    Co-adapted W_K LoRA (r=16, all layers, pre-RoPE) + broad train vocab
  - P1d_wk_shared_broad:  Co-adapted W_K with shared 32-dim address basis W_addr + broad train vocab

All 4 arms use pure-state C1 (`remapkv`, zero static Q-LoRA bypass) so M must carry 100% of routing.
"""
import argparse, json, math, random, time
from contextlib import ExitStack
from pathlib import Path
import torch
from torch import nn
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from remapkv import core
from remapkv.regime2 import stage0a_benchmark as bench
from remapkv.regime2 import stage0a_runner as runner
from remapkv.regime2.rope_adapter import Prefix, RopeAdapter, State, WIDTH

MODEL = "/home/erzhu419/models/Qwen2.5-1.5B-Instruct"

BROAD_CANDIDATE_WORDS = (
    # Diverse single-token capitalized English nouns/adjectives strictly outside dev/test vaults & projects
    "Anchor Arch Arrow Atlas Axle Beacon Beam Bell Belt Bench Blade Block Bolt Bond Bone Book Bowl Box Brace "
    "Branch Brand Brick Bridge Brook Brush Bucket Buckle Bulb Bundle Cabin Cable Cage Canal Candle Cane Cannon "
    "Canyon Cape Cargo Carpet Cart Case Castle Cave Cedar Cell Chain Chair Chalk Chamber Channel Chapel Chart "
    "Chase Chest Chisel Choir Chord Cider Cinder Circle Circuit Cistern Citadel Clamp Clan Clasp Clay Cliff "
    "Cloak Cloth Cloud Club Coach Coast Coat Coil Coin Collar Column Comet Compass Cone Copper Coral Cord Core "
    "Corner Cortex Couch Council Court Cove Cover Cradle Craft Crane Crank Crater Crest Crew Crib Crown Cruise "
    "Crust Crypt Cube Cuff Cupola Curb Cure Current Curtain Curve Cushion Cycle Cylinder Dagger Daisy Dam "
    "Dancer Dart Dawn Deck Deed Delta Depot Desk Dial Diary Dice Digit Dike Diode Disc Dish Disk Dock Dome Door "
    "Draft Drain Drake Drama Draw Drawer Dream Drift Drill Drink Drive Drone Drop Drum Duct Duel Dune Dusk Dust "
    "Duty Dwarf Earth Echo Edge Elder Ember Engine Envoy Epoch Equal Error Essay Estate Ether Event Exile Fable "
    "Facet Factor Factory Fairy Faith Falcon Fang Farm Fate Fault Favor Feast Feather Fence Fern Ferry Fiber "
    "Field Fife Figure File Film Filter Finch Finger Fire Firm Fjord Flag Flake Flame Flange Plank Flask Fleet "
    "Flesh Flight Flint Float Flock Flood Floor Flora Flour Flow Flute Foam Focus Fog Foil Fold Folk Font Forge "
    "Fork Form Fort Forum Fossil Foundry Fowl Foyer Frame Frost Fruit Fuel Funnel Furnace Furrow Fuse Gable "
    "Gale Gallery Galley Game Gang Garden Garland Garlic Garnet Gate Gauge Gavel Gaze Gear Gel Gem Gene Genius "
    "Genre Ghost Giant Gift Gill Ginger Girder Glade Gland Glare Glass Glaze Gleam Glen Glide Globe Gloom Glory "
    "Glove Glow Glue Glyph Goal Goat Goblet Gondola Gong Goose Gorge Gospel Gown Grace Grade Grain Grand Grant "
    "Grape Graph Grasp Grass Grate Gravel Gravy Graze Grease Grid Grief Grill Grip Grit Groin Groom Groove "
    "Ground Group Grove Growl Growth Grub Guard Guest Guide Guild Guilt Guitar Gulf Gull Gully Gum Gun Gust "
    "Gutter Habit Hail Hair Hall Halo Halt Hammer Hamper Hand Handle Hangar Harbor Harp Harrow Harvest Hatch "
    "Haven Hawk Hay Hazard Hazel Head Heal Heap Heart Heath Heat Hedge Heel Heir Helm Helmet Hemp Herald Herb "
    "Herd Hero Heron Hex Hide Hill Hilt Hinge Hint Hip Hive Hoard Hobby Hoe Hog Hold Hole Hollow Holly Home "
    "Honey Hood Hoof Hook Hoop Hoot Hope Horn Horse Hose Host Hotel Hound Hour House Hover Hub Hue Hull Hum "
    "Humor Hump Hunt Hurdle Husk Hut Hymn Icon Idea Idol Igloo Image Index Indigo Ingot Ink Inlet Inn Input "
    "Insect Inset Irony Isle Ivory Ivy Jack Jacket Jade Jail Jam Jar Jaw Jazz Jean Jeep Jelly Jest Jet Jewel "
    "Jig Job Jockey Joint Joist Joke Jolly Jolt Journal Journey Joy Judge Jug Juice Jumbo Jump Junction June "
    "Jungle Junior Junk Jury Just Keel Keep Keg Kelp Kernel Kettle Key Kick Kid Kidney Kiln Kilo Kilt Kin "
    "Kind King Kiosk Kiss Kit Kite Kitten Knee Knife Knight Knit Knob Knock Knot Lace Lad Ladder Ladle Lady "
    "Lagoon Lair Lake Lamb Lamp Lance Land Lane Lantern Lap Lapel Larch Lard Lark Laser Lash Lass Latch Lathe "
    "Lattice Launch Laurel Lava Lawn Layer Lead Leaf League Leak Lean Leap Lease Leather Ledge Ledger Leech "
    "Leek Left Leg Legacy Legend Lemon Lens Lentil Leopard Lever Levy Lexicon Liar Liberty Lid Life Lift Light "
    "Lilac Limb Lime Limit Linen Liner Link Lint Lion Lip Liquid List Litre Litter Livery Lizard Load Loaf "
    "Loam Loan Lobby Lobe Local Lock Locket Lodge Loft Log Logic Logo Loin Loom Loop Loot Lord Lore Lorry "
    "Lotus Lounge Louse Love Lower Loyal Luck Luggage Lumber Lump Lunar Lunch Lung Lure Lute Luxury Lynx "
    "Lyre Mace Machine Macro Madam Magic Magma Magnet Magpie Maid Mail Main Maize Major Maker Mall Mallet "
    "Malt Mammal Mane Mango Mania Manor Mantle Manual Maple Marble March Mare Margin Marine Mark Market Marl "
    "Marrow Marsh Mart Martyr Marvel Mash Mask Mason Mass Mast Master Mat Match Mate Matrix Matter Maul Mauve "
    "Maven Maxim May Mayor Maze Meadow Meal Mean Measure Meat Medal Media Medic Medium Medley Meek Meet Melon "
    "Memo Memory Menace Mend Mentor Menu Mercy Merge Merit Mesh Mess Metal Meter Method Metric Metro Mica "
    "Micro Midst Might Mild Mile Milk Mill Mime Mimic Mind Mine Miner Mini Mint Minus Minute Miracle Mirror "
    "Mirth Miser Mist Mite Mitten Mix Mixer Moat Mob Mobile Mocha Mock Mode Model Modem Mogul Moist Molar "
    "Mold Mole Molten Moment Monarch Money Monk Monkey Month Mood Moon Moor Moose Mop Moral Morale Morel "
    "Morn Mortar Mosaic Mosque Moss Most Motel Moth Mother Motif Motion Motive Motor Motto Mound Mount Mourn "
    "Mouse Mouth Move Mover Movie Mower Much Muck Mucus Mud Muffin Mug Mulch Mule Mull Multi Mummy Munch "
    "Mural Murk Murmur Muscle Muse Museum Mush Music Musk Musket Muslin Mussel Must Mustard Mute Mutt Mutton "
    "Muzzle Myrrh Myth Nacho Nadir Nail Naive Name Nap Nape Napkin Narrow Nasal Nation Native Nature Naval "
    "Nave Navel Navy Near Neat Nebula Neck Nectar Need Needle Negro Neigh Neon Nephew Nerve Nest Net Nettle "
    "Network Neural Neutral Never Newt Next Nib Niche Nick Nickel Niece Night Nimble Nine Ninja Ninth Nip "
    "Nitre Nitro Noble Nod Node Noise Nomad None Nook Noon Noose Norm Normal North Nose Notch Note Noun Nova "
    "Novel Novice Nozzle Nuance Nub Nuclear Nudge Nugget Null Numb Number Nurse Nut Nutmeg Nylon Nymph"
).split()

BROAD_CONTAINERS = ("Cabinet", "Box", "Case", "Chest", "Drawer", "Bin", "Shelf", "Crate", "Tray", "Rack")


def build_broad_vocab(tok):
    forbidden = set()
    for split in ("train", "dev", "test"):
        forbidden.update(bench._SPLITS[split][0].split())
        forbidden.add(bench._SPLITS[split][1])
        forbidden.update(bench._VAULTS[split])
    for w in ("Locker", "Vault", "Code", "Project", "Update"):
        forbidden.add(w)
    for attr in ("_FILLERS", "_FILLER", "_PROSE", "_SENTENCES"):
        val = getattr(bench, attr, None)
        if val:
            text = " ".join(val) if isinstance(val, (list, tuple)) else str(val)
            forbidden.update(t.strip(".,!?;:\n").capitalize() for t in text.split())
            forbidden.update(t.strip(".,!?;:\n") for t in text.split())
    # Keep words that encode to exactly 1 token after space and are purely alphabetic.
    seen, good = set(), []
    for w in BROAD_CANDIDATE_WORDS:
        if w in forbidden or w in seen or not w.isalpha():
            continue
        seen.add(w)
        ids_sp = tok.encode(f" {w}", add_special_tokens=False)
        ids_nl = tok.encode(f"{w}", add_special_tokens=False)
        if len(ids_sp) == 1 and len(ids_nl) == 1 and len(tok.encode(f" {w} ->", add_special_tokens=False)) == 2:
            good.append(w)
    good_containers = [c for c in BROAD_CONTAINERS if c not in ("Locker", "Vault")
                       and len(tok.encode(f" {c}", add_special_tokens=False)) == 1]
    return good, good_containers or ["Cabinet"]


class KeyLoRA(nn.Module):
    """Pre-RoPE additive LoRA on k_proj for all adapted layers, zero-initialized at step 0."""

    def __init__(self, config, layers, rank: int = 16, shared_basis: bool = False):
        super().__init__()
        self.layers = tuple(layers)
        self.shared_basis = shared_basis
        self.hidden = config.hidden_size
        self.kv_heads = config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", None) or self.hidden // config.num_attention_heads
        self.kv_out = self.kv_heads * self.head_dim
        if shared_basis:
            # Shared orthogonal address encoder R^hidden -> R^WIDTH
            self.addr = nn.Linear(self.hidden, WIDTH, bias=False)
            nn.init.orthogonal_(self.addr.weight)
            self.B = nn.ModuleDict({str(i): nn.Linear(WIDTH, self.kv_out, bias=False) for i in self.layers})
            for b in self.B.values():
                nn.init.zeros_(b.weight)
        else:
            self.A = nn.ModuleDict({str(i): nn.Linear(self.hidden, rank, bias=False) for i in self.layers})
            self.B = nn.ModuleDict({str(i): nn.Linear(rank, self.kv_out, bias=False) for i in self.layers})
            for b in self.B.values():
                nn.init.zeros_(b.weight)

    def adapt_prefix(self, base_prefix: Prefix, normed_inputs: list[torch.Tensor], cos, sin) -> Prefix:
        new_kv = []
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
            dk = dk.to(k_base.dtype).view(k_base.size(0), k_base.size(2), self.kv_heads, self.head_dim).transpose(1, 2)
            # Linear RoPE: apply_rotary_pos_emb on (dummy, dk) rotates dk identically to k_proj.
            _, dk_rot = apply_rotary_pos_emb(dk, dk, cos, sin)
            new_kv.append((k_base + dk_rot, v_base))
        return Prefix(tuple(new_kv), base_prefix.writer_hidden, base_prefix.next_position)


class SharedBasisWriter(nn.Module):
    """Single-block writer whose value projection shares KeyLoRA.addr (+ learned residual)."""

    def __init__(self, hidden: int, bottleneck: int, addr_layer: nn.Linear):
        super().__init__()
        self.addr = addr_layer
        self.features = nn.Linear(hidden, bottleneck, bias=False)
        self.project = nn.Linear(bottleneck, 2 * WIDTH + 1, bias=False)
        self.val_res_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, span_hidden: torch.Tensor) -> State:
        with torch.autocast(device_type=span_hidden.device.type, enabled=False):
            pooled = span_hidden.mean(dim=-2, dtype=torch.float32)  # (B, H)
            proj = self.project(self.features(pooled))
            k_raw, v_res, logit = proj.split((WIDTH, WIDTH, 1), dim=-1)
            k, vk = core.signed_norm(k_raw)
            v_base = self.addr(pooled)
            v, vv = core.signed_norm(v_base + self.val_res_scale * v_res)
            alpha = (logit.squeeze(-1) - math.log(5.0)).sigmoid().masked_fill(~(vk & vv), 0.0)
            M = (alpha[:, None] * v).unsqueeze(-1) * k[:, None]
            G = (alpha[:, None] * k).unsqueeze(-1) * k[:, None]
            return State(M, G)


@torch.no_grad()
def capture_evicted_with_normed(reader: RopeAdapter, pair, tok, need_normed: bool):
    """Build evicted hosts AND optionally capture input_layernorm(h_in) for safe_ids at every layer."""
    hosts = runner._hosts(reader, pair, tok, evicted=True)
    if not need_normed:
        return hosts, None, None, None
    safe = bench.make_neutral_directive_pair(pair, tok)
    safe_ids = torch.tensor([safe.control_doc.prefix_ids], dtype=torch.long, device=reader.backbone.model.embed_tokens.weight.device)
    pos = torch.arange(safe_ids.size(1), device=safe_ids.device)[None]
    model = reader.backbone.model
    normed_list = [None] * len(model.layers)
    hooks = []
    for idx, layer in enumerate(model.layers):
        def _hook(m, inp, out, i=idx):
            normed_list[i] = out.detach()
        hooks.append(layer.input_layernorm.register_forward_hook(_hook))
    try:
        model(input_ids=safe_ids, position_ids=pos, use_cache=False, output_hidden_states=False, return_dict=True)
    finally:
        for hk in hooks:
            hk.remove()
    cos, sin = model.rotary_emb(normed_list[0], pos)
    return hosts, normed_list, cos.detach(), sin.detach()


def make_train_pair(tok, seq_len, seed, idx, opts, broad_words=None, broad_containers=None):
    if broad_words is None:
        return bench.make_pair(tok, seq_len, "train", seed, page_size=opts["page_size"],
                               local_window=opts["local_window"], index=idx)
    # Temporarily swap train vaults & container in-memory ONLY for train sample generation.
    orig_v = bench._VAULTS["train"]
    orig_s = bench._SPLITS["train"]
    orig_n = bench._NOTICES["train"]
    rng = random.Random(seed * 100003 + idx)
    cont = rng.choice(broad_containers)
    bench._VAULTS["train"] = broad_words
    bench._SPLITS["train"] = (orig_s[0], cont, orig_s[2])
    bench._NOTICES["train"] = tuple(bench._templates(cont, *verbs) for verbs in bench._VERBS["train"])
    try:
        return bench.make_pair(tok, seq_len, "train", seed, page_size=opts["page_size"],
                               local_window=opts["local_window"], index=idx)
    finally:
        bench._VAULTS["train"] = orig_v
        bench._SPLITS["train"] = orig_s
        bench._NOTICES["train"] = orig_n


def run_condition(model, tok, opts, name, seq_len, *, use_wk: bool, shared_basis: bool,
                  broad_words, broad_containers, steps=250, eval_pairs=32, lr=1e-3):
    device = model.device
    torch.manual_seed(79)
    reader = RopeAdapter(model, "remapkv", **opts, gradient_checkpointing=True, writer_gate="smooth")
    key_lora = KeyLoRA(model.config, reader.adapted_layers, rank=16, shared_basis=shared_basis).to(
        device=device, dtype=torch.float32
    ) if use_wk else None
    if shared_basis:
        assert key_lora is not None
        bn = reader.adapters.writer.features.out_features
        reader.adapters.writer = SharedBasisWriter(model.config.hidden_size, bn, key_lora.addr).to(
            device=device, dtype=torch.float32
        )

    params = list(reader.adapters.parameters())
    if key_lora is not None:
        # Avoid double-adding shared addr params.
        seen_ids = {id(p) for p in params}
        params.extend(p for p in key_lora.parameters() if id(p) not in seen_ids)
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
            pair = make_train_pair(tok, seq_len, 79, step * 2 + p_idx, opts, broad_words, broad_containers)
            hosts, normed, cos, sin = capture_evicted_with_normed(reader, pair, tok, need_normed=use_wk)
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
                    eff_h = key_lora.adapt_prefix(h, normed, cos, sin) if key_lora is not None else h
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
        if step in (0, 49, 99, 174, steps - 1):
            losses.append((step + 1, round(step_loss, 4)))

    reader.eval()
    if key_lora is not None:
        key_lora.eval()

    def eval_split(split_name, n_eval, use_broad=False):
        paired_h, ctrl_h, rev_h, zero_h, swap_h, unrel_h, rebind_h, dMs = ([] for _ in range(8))
        with torch.no_grad():
            for i in range(n_eval):
                if split_name == "dev":
                    pair = bench.make_pair(tok, seq_len, "dev", 79, page_size=opts["page_size"],
                                           local_window=opts["local_window"], index=i)
                else:
                    pair = make_train_pair(tok, seq_len, 79, 50000 + i, opts,
                                           broad_words if use_broad else None,
                                           broad_containers if use_broad else None)
                hosts, normed, cos, sin = capture_evicted_with_normed(reader, pair, tok, need_normed=use_wk)
                eff_hosts = [key_lora.adapt_prefix(h, normed, cos, sin) if key_lora is not None else h for h in hosts]
                worlds = runner._worlds(pair)
                states = [make_state(w, h) for w, h in zip(worlds, hosts)]
                dMs.append((states[0].M - states[1].M).norm().item())
                hits, zh, sh, uh = [], [], [], []
                for side, (w, eh, st) in enumerate(zip(worlds, eff_hosts, states)):
                    excl = (w.directive_page,)
                    hits.append(runner._greedy(reader, eh, w, st, excluded_pages=excl, exact_only=True) == w.answer_ids)
                    zh.append(runner._greedy(reader, eh, w, st, override="zero", excluded_pages=excl, exact_only=True) == w.answer_ids)
                    sh.append(runner._greedy(reader, eh, w, st, override=states[1 - side], excluded_pages=excl, exact_only=True) == w.answer_ids)
                    uh.append(runner._greedy(reader, eh, w, st, unrelated=True, excluded_pages=excl, exact_only=True) == w.unrelated_answer_ids)
                ctrl_h.append(hits[0]); rev_h.append(hits[1]); paired_h.append(all(hits))
                zero_h.append(all(zh)); swap_h.append(all(sh)); unrel_h.extend(uh)
                if split_name == "dev":
                    fresh = bench.rebind_archive_payloads(pair, tok, rng_seed=5000 + i)
                    f_hosts, f_norm, f_cos, f_sin = capture_evicted_with_normed(reader, fresh, tok, need_normed=use_wk)
                    f_eff = [key_lora.adapt_prefix(fh, f_norm, f_cos, f_sin) if key_lora is not None else fh for fh in f_hosts]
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
            mean_within_pair_dM=sum(dMs) / n_eval,
        )

    id_n = min(8, eval_pairs)
    res = dict(
        condition=name, use_wk=use_wk, shared_basis=shared_basis,
        n_train_vaults=len(broad_words) if broad_words is not None else len(bench._VAULTS["train"]),
        steps=steps, losses=losses,
        in_dist_train=eval_split("train", id_n, use_broad=(broad_words is not None)),
        ood_dev=eval_split("dev", eval_pairs, use_broad=False),
    )
    del reader, key_lora, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=MODEL)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--eval-pairs", type=int, default=32)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()
    dtype = torch.float32 if args.model_path == "tiny" else torch.bfloat16
    dev = "cpu" if args.model_path == "tiny" else "cuda"
    model, tok, opts = runner._load(args.model_path, dev, dtype)
    if args.model_path != "tiny":
        opts = dict(opts, local_window=512)
        broad_words, broad_containers = build_broad_vocab(tok)
    else:
        broad_words, broad_containers = bench._VAULTS["train"], ["Cabinet"]
    print(f"Broad single-token disjoint train vaults: {len(broad_words)}, containers: {broad_containers}", flush=True)
    res = {"n_broad_vaults": len(broad_words), "broad_containers": broad_containers}
    specs = (
        ("P1a_wk_lora_36v", True, False, None, None),
        ("P1b_frozen_wk_broad", False, False, broad_words, broad_containers),
        ("P1c_wk_lora_broad", True, False, broad_words, broad_containers),
        ("P1d_wk_shared_broad", True, True, broad_words, broad_containers),
    )
    for name, use_wk, shared, bw, bc in specs:
        t1 = time.time()
        r = run_condition(model, tok, opts, name, args.seq_len,
                          use_wk=use_wk, shared_basis=shared,
                          broad_words=bw, broad_containers=bc,
                          steps=args.steps, eval_pairs=args.eval_pairs)
        r["sec"] = round(time.time() - t1, 1)
        res[name] = r
        print(f"[{name}] {r['sec']}s  ID={r['in_dist_train']['paired_exact']:.3f}  "
              f"OOD_dev={r['ood_dev']['paired_exact']:.3f}  rebind={r['ood_dev']['fresh_rebind_exact']:.3f}  "
              f"dM={r['ood_dev']['mean_within_pair_dM']:.3f}", flush=True)
    res["wall_sec"] = round(time.time() - t0, 1)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("DONE wall_sec=", res["wall_sec"], flush=True)


if __name__ == "__main__":
    main()
