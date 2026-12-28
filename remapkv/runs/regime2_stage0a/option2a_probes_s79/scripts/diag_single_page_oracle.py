import torch
from remapkv.regime2 import stage0a_benchmark as bench
from remapkv.regime2 import stage0a_runner as runner
from remapkv.regime2.rope_adapter import RopeAdapter

MODEL = "/home/erzhu419/models/Qwen2.5-1.5B-Instruct"
model, tok, opts = runner._load(MODEL, "cuda", torch.bfloat16)
opts = dict(opts, local_window=512)
reader = RopeAdapter(model, "oracle_evidence", **opts).eval()
device = model.device

ctrl_ok = rev_ok = pair_ok = unrel_ok = 0
samples = []
with torch.no_grad():
    for i in range(32):
        pair = bench.make_pair(tok, 4096, "dev", 79, page_size=64, local_window=512, index=i)
        hosts = runner._hosts(reader, pair, tok, evicted=True)
        worlds = runner._worlds(pair)
        hits = []
        for side, (w, h) in enumerate(zip(worlds, hosts)):
            gp = torch.tensor([[w.gold_page]], dtype=torch.long, device=device)
            ugp = torch.tensor([[w.unrelated_gold_page]], dtype=torch.long, device=device)
            def _dec(q_ids, a_ids, forced):
                ids = runner._ids(q_ids, device)
                kv, gen = None, []
                for _ in a_ids:
                    out = reader(h, ids, online_kv=kv, logits_to_keep=1,
                                 oracle_pages=forced, excluded_pages=(w.directive_page,))
                    tid = int(out.logits[0, -1].argmax().item())
                    gen.append(tid)
                    kv = out.online_kv
                    ids = torch.tensor([[tid]], dtype=torch.long, device=device)
                return tuple(gen) == tuple(a_ids), tok.decode(gen)
            ok, txt = _dec(w.question_ids, w.answer_ids, gp)
            uok, utxt = _dec(w.unrelated_question_ids, w.unrelated_answer_ids, ugp)
            hits.append(ok)
            unrel_ok += int(uok)
            if i < 6:
                samples.append((i, side, w.gold_page, tok.decode(w.answer_ids), txt, ok))
        ctrl_ok += int(hits[0]); rev_ok += int(hits[1]); pair_ok += int(all(hits))
        del hosts

print(f"32-pair single_page_oracle (tuple fixed): paired={pair_ok}/32 ({pair_ok/32:.3f}) "
      f"ctrl={ctrl_ok}/32 ({ctrl_ok/32:.3f}) rev={rev_ok}/32 ({rev_ok/32:.3f}) "
      f"unrel={unrel_ok}/64 ({unrel_ok/64:.3f})")
for s in samples:
    print(" ", s)
