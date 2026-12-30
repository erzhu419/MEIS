"""Emit external ScheduleURM rows from the exact pinned pilot templates. Never submits."""
from pathlib import Path
import argparse, copy, json, shlex, hashlib

def jobs(workflow, wrapper):
    source = {}
    for filename in ('diag_4.jsonl', 'portal_verify_22.jsonl'):
        for line in (workflow / filename).read_text().splitlines():
            rec = json.loads(line)
            source[rec['signature'].split('/')[-1]] = rec
    plans = {'A_replay_5':[], 'B_controls_4':[], 'C_init_5':[]}
    for lane, runs in [
        ('A_replay_5', [('replay', s) for s in (303,301,302,304,305)]),
        ('B_controls_4', [(tag, s) for tag in ('OFF','sham') for s in (304,305)]),
        ('C_init_5', [('V_AK', s) for s in range(301,306)])]:
        for tag, seed in runs:
            base = 'R3_m4_quotient_portal'
            key = f'{base}_{tag}_s303' if tag in ('OFF','sham') else f'{base}_s{seed}'
            x = copy.deepcopy(source[key])
            argv = shlex.split(x['cmd'])
            old = Path(x['result_dir'])
            name = f'R3_{tag}_s{seed}'
            new = Path(x['cwd'])/'hegelkv/runs/quotient_T7'/name
            def setarg(flag,value):
                argv[argv.index(flag)+1] = str(value)
            setarg('--seed', seed)
            setarg('--output-json',new/'result.json')
            setarg('--ckpt-dir',new/'ckpt')
            if tag == 'replay':
                setarg('--interchange-pairs',128)
                argv.extend(['--resume-from',str(old/'ckpt/ckpt_latest.pt')])
            if tag == 'V_AK':
                setarg('--arm','m4_vanilla')
                setarg('--ablation-flags','{}')
            if tag in ('V_AK','replay'):
                i=argv.index('-m')
                assert argv[i+1]=='hegelkv.train_eval'
                argv[i:i+2] = [str(wrapper),tag]
            assert shlex.split(shlex.join(argv))==argv
            assert old!=new and all(str(old) not in a for a in argv if not a.endswith('ckpt_latest.pt'))
            x.update(cmd=shlex.join(argv), result_dir=str(new), local_result_dir=str(new),
                     signature='MEIS-v3/quotient_T7/'+name, description='MEIS-v3 T7 '+name)
            if tag=='replay':
                x.update(vram=4800, est_vram_mb=4800, ram_mb=8192)
            plans[lane].append(x)
    return plans

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('workflow', type=Path, help='Path to workflow/02_quotient_wormhole')
    p.add_argument('--wrapper', default='/home/erzhu419/mine_code/MEIS_T7_closure/T7_entry.py')
    p.add_argument('--output', type=Path, default=Path('.'))
    a=p.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    for lane,rows in jobs(a.workflow,a.wrapper).items():
        dest = a.output/(lane+'.jsonl')
        with dest.open('x') as f:
            for r in rows:
                print(json.dumps(r),file=f)
        print(lane,len(rows),hashlib.sha256(dest.read_bytes()).hexdigest())
