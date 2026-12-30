"""External, process-local launcher for the MEIS T7 controls. See README.md."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


def require(value, message):
    if not value:
        raise RuntimeError(message)


def fingerprint(state):
    return {name: hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for name, x in state.items()}


def setup_init(te, torch, record):
    original = te.build_arm

    def aligned(arm, cfg, *args, **kwargs):
        require(arm == 'm4_vanilla', 'Expected the vanilla constructor')
        model = original(arm, cfg, *args, **kwargs)
        before = fingerprint(model.state_dict())
        rng = torch.get_rng_state()
        with torch.no_grad():
            model.address.weight.copy_(model.context.weight)
            torch.nn.init.eye_(model.topology.key.weight)
        after = fingerprint(model.state_dict())
        delta = sorted(k for k in before if before[k] != after[k])
        require(delta == ['address.weight', 'topology.key.weight'], str(delta))
        require(torch.equal(torch.get_rng_state(), rng), 'Unexpected CPU RNG consumption')
        record.update(changed=delta, vanilla_initial=before, aligned_initial=after)
        return model
    te.build_arm = aligned


def setup_replay(te, torch, seed, record, logs):
    from hegelkv.executor import HegelKVExecutor as Executor
    load = te.load_checkpoint
    update = te._Evaluation.update
    interchange = te._Evaluation.interchange
    drop = Executor.compute_physical_edge_drop
    read = Executor._read
    raw = {}
    calls = Counter()

    def checked_load(*args, **kwargs):
        step, seconds = load(*args, **kwargs)
        require(step == 1600, f'Need completed pilot checkpoint, got step {step}')
        record['source_step'] = step
        return step, seconds

    def capture_read(self, *args, **kwargs):
        result = read(self, *args, **kwargs)
        extra = result.telemetry.extra
        if 'first_edge' in extra:
            raw['frames'].append((extra['first_edge'].tolist(), extra['paid_pages'].tolist()))
        return result

    def capture_drop(self, host):
        raw['frames'] = []
        Executor._read = capture_read
        try:
            result = drop(self, host)
        finally:
            Executor._read = read
        require(result is not None and len(raw['frames']) == 2, 'Unexpected physical replay path')
        raw['result'] = {k: v.tolist() for k, v in result.items()}
        return result

    def collect(cell, model, public, pred, labels, pairs, seed_donor=-1, **kwargs):
        start = kwargs.get('first_row', 0)
        targets = kwargs['targets']
        length = public.tokens.size(1)
        raw.clear()
        result = interchange(cell, model, public, pred, labels, pairs, seed_donor, **kwargs)
        data = raw['result']
        (first, paid), (_, paid_after) = raw['frames']
        branch = targets.slice_id[start:start + 2*pairs].tolist()
        crossed = targets.meta['crossed_sl'][start:start + 2*pairs].tolist()
        flags = targets.meta['live_vs_copy'][start:start + 2*pairs].tolist()
        truth = labels[:2*pairs, :, 0].tolist()
        valid = public.valid[:2*pairs].tolist()
        for r in range(2*pairs):
            for j, ok in enumerate(valid[r]):
                if not ok or truth[r][j] == -100:
                    continue
                key = (length, calls[length] + r//2, r%2, j)
                row = logs[key]
                require(row['truth'] == truth[r][j], 'Scene join mismatch')
                row.update(branch='BEDF'[branch[r][j]], crossed_sl=crossed[r][j],
                           live_vs_copy=flags[r][j], first_edge=first[r][j],
                           paid_before=paid[r][j], paid_after=paid_after[r][j],
                           **{k: v[r][j] for k, v in data.items()})
        calls[length] += pairs
        return result

    def per_query(cell, public, targets, result, first_row=0):
        offset = cell.pairs
        pred, labels = update(cell, public, targets, result, first_row)
        length = public.tokens.size(1)
        valid = public.valid.tolist()
        y = labels[:, :, 0].tolist()
        guess = pred[:, :, 0].tolist()
        for r, rr in enumerate(valid):
            for j, ok in enumerate(rr):
                if not ok or y[r][j] == -100:
                    continue
                key = (length, offset + r//2, r%2, j)
                if key not in logs:
                    logs[key] = dict(seed=seed, length=length, scene=key[1], world=key[2],
                                     probe=j, truth=y[r][j], normal=guess[r][j])
                else:
                    row = logs[key]
                    require(row['truth']==y[r][j] and 'q_off' not in row, 'Unexpected replay order')
                    row['q_off'] = guess[r][j]
        return pred, labels

    te.load_checkpoint = checked_load
    te._Evaluation.update = per_query
    te._Evaluation.interchange = collect
    Executor.compute_physical_edge_drop = capture_drop


def summarize(logs):
    require(len(logs)==6144, f'Expected 6144 queries over both lengths, got {len(logs)}')
    report = {}
    for length in [4096, 16384]:
        rows = [row for row in logs.values() if row['length']==length]
        require(len(rows)==3072, 'Unexpected number of valid queries')
        require(all('q_off' in r and 'before' in r for r in rows), 'Incomplete crossover')
        for start, stop in [(0,32),(32,128),(0,128)]:
            block = [r for r in rows if start<=r['scene']<stop]
            for branch in ['BEDF','BE','DF','B','E','D','F']:
                sub = [r for r in block if r['branch'] in branch]
                require(sub, 'Empty branch')
                stats = dict(n=len(sub), baseline_mismatch=sum(r['before']!=r['normal'] for r in sub),
                             hop_queries=sum(r['has_hop'] for r in sub),
                             no_hop_flips=sum(not r['has_hop'] and r['before']!=r['after'] for r in sub))
                for field in ['normal','before','after','all_off','q_off']:
                    stats[field+'_correct'] = sum(r[field]==r['truth'] for r in sub)
                for field in ['after','all_off','q_off']:
                    base = 'normal' if field=='q_off' else 'before'
                    changed = [r for r in sub if r[base]!=r[field]]
                    stats[field+'_flips'] = len(changed)
                    stats[field+'_helped_by_enabled'] = sum(r[base]==r['truth'] for r in changed)
                    stats[field+'_hurt_by_enabled'] = sum(r[field]==r['truth'] for r in changed)
                    stats[field+'_wrong_to_wrong'] = sum(r[base]!=r['truth']!=r[field] for r in changed)
                report[f'{length}/{start}-{stop}/{branch}'] = stats
    return report


def main():
    import torch
    from hegelkv import train_eval as te
    mode = sys.argv.pop(1)
    value = lambda key: sys.argv[sys.argv.index(key)+1]
    out = Path(value('--output-json'))
    out.parent.mkdir(exist_ok=True, parents=True)
    result = out.with_name('audit.json')
    trace = out.with_name('queries.jsonl')
    require(not any(x.exists() for x in [out, result, trace]), 'Use a fresh output directory')
    seed = int(value('--seed'))
    record = dict(mode=mode, seed=seed, launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    logs = {}
    if mode=='V_AK':
        require('--resume-from' not in sys.argv, 'Init control requires a new fit')
        setup_init(te, torch, record)
    elif mode=='replay':
        require('--resume-from' in sys.argv and value('--interchange-pairs')=='128', 'Need full replay')
        require(value('--phases')=='300:512:direct,500:1024:one_hop,800:4096:crossed', 'Unexpected steps')
        record['source_checkpoint'] = value('--resume-from')
        setup_replay(te, torch, seed, record, logs)
    else:
        raise ValueError(mode)
    write_json = te._write_json
    def annotate(path, report):
        report = dict(report, t7_mode=mode, t7_launcher_sha256=record['launcher_sha256'])
        if mode == "V_AK":
            report["base_arm"] = report["arm"]
            report["arm"] = "m4_vanilla_aligned_AK"
        write_json(path, report)
    te._write_json = annotate
    te.main()
    if mode=='replay':
        record['blocks'] = summarize(logs)
        with trace.open('x') as stream:
            for key in sorted(logs):
                print(json.dumps(logs[key], allow_nan=False), file=stream)
    with result.open('x') as stream:
        json.dump(record, stream, indent=2, allow_nan=False)


if __name__=='__main__':
    main()
