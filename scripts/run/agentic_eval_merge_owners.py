"""Runs of work/agentic/eval2 scored on the relabelled test cases (agentic_cases.py relabel: a merge is also a target of
the events on the swallowed cell's track; work/agentic/eval2/cases_merge_owners.json), from the stored trajectories:
a target the episode was run with by its stored `left`, a merge target added since by agentic_cases._merge_gone
(2026-11-26). Only cases every listed run finished are compared.

  python scripts/run/agentic_eval_merge_owners.py base_nodisk sft3_27b rl3b_27b sol62_agent
"""
import sys, json, glob
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.run import agentic_cases as AC
runs = sys.argv[1:]
cases = {c['id']: c for c in json.load(open('work/agentic/eval2/cases_merge_owners.json'))}
found = {}
def F(w):
    if w not in found: found[w] = {x[0]: x for x in AC.base_of(w)[0]}
    return found[w]
T = {}
for r in runs:
    T[r] = {}
    for p in glob.glob(f'work/agentic/eval2/{r}/*/trajectory.json'):
        t = json.load(open(p))
        if t['status'] != 'api_error' and t.get('score'): T[r][p.split('/')[-2]] = t
common = [c for c in cases if all(c in T[r] for r in runs)]
KINDS = ['break', 'wrong link', 'miss', 'artifact', 'merge', 'split', 'mixed', 'control']
print(len(common), 'cases;', dict(Counter(cases[c]['kind'] for c in common)))
print(f"{'run':14s} {'targets':>9s} {'clean':>6s} " + ' '.join(f'{k[:8]:>9s}' for k in KINDS) + '   | merge targets gone: role mask, swallowed')
for r in runs:
    by = defaultdict(lambda: [0, 0]); done_n = clean_n = n = 0; role = defaultdict(lambda: [0, 0]); unk = 0
    for cid in common:
        c, t = cases[cid], T[r][cid]; sc = t['score']
        old = {json.dumps(tg.get('key', tg.get('ref'))) + str(tg['first']): x['left'] for tg, x in zip(t['case']['targets'], sc['targets'])}
        ok = True
        for tg in c['targets']:
            k = json.dumps(tg.get('key', tg.get('ref'))) + str(tg['first'])
            if k in old: g = old[k] == 0
            elif tg['kind'] == 'merge': g = AC._merge_gone(tg, sc['fixed'], F(c['well']))
            else: g = False; unk += 1
            ok &= g
            if tg['kind'] == 'merge': role[tg.get('role', 'mask')][0] += g; role[tg.get('role', 'mask')][1] += 1
        if not c['targets']: ok = not sc['introduced']
        b = by[c['kind']]; b[1] += 1; b[0] += ok
        if c['targets']: n += 1; done_n += ok; clean_n += ok and not sc['introduced']
    print(f"{r:14s} {done_n:4d}/{n:<4d} {clean_n:6d} " + ' '.join(f"{by[k][0]:4d}/{by[k][1]:<4d}" for k in KINDS) + f"   | {dict((k, tuple(v)) for k, v in role.items())}" + (f' unknown new targets {unk}' if unk else ''))
