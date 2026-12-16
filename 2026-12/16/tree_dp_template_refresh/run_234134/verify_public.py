"""Verify the public summaries, paired differences and structure counts without model assets."""
import csv
import json
import gzip
from pathlib import Path

base = Path(__file__).resolve().parent

def records(name):
    with (base / name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

def key(row):
    return row['arm'], int(row['id']), int(row['seed'])

rows = records('PER_TRAJECTORY_RESULTS.csv')
by_key = {key(t): t for t in rows}
assert len(rows) == len(by_key) == 4044
panels = {}
for s in records('SUMMARY.csv'):
    arm = s['arm']
    if s['scope'] != ('N7+' if arm.endswith('_N01') else 'all'):
        continue
    runs = [t for t in rows if t['arm'] == arm]
    panel = {(int(t['parent']), int(t['seed'])): t for t in runs}
    assert len(panel) == len(runs) == int(s['n'])
    assert all((parent, seed) in panel for parent, _ in panel for seed in [14317, 28109, 46703])
    for k in ['complete', 'connected', 'physical', 'success', 'ok_direction', 'collision_ok']:
        assert sum(int(r[k] or 0) for r in runs) == int(s[k])
    with (base / 'structures' / (arm + '.sdf')).open() as f:
        assert sum(line.strip() == '$$$$' for line in f) == int(s['complete'])
    panels[arm] = panel
    print(arm, s['success'], '/', s['n'])
assert len(panels) == 12
panels['REF_EDM25'] = {k: r for k, r in panels['REF25_REFRESH_T'].items() if int(r['N']) >= 7}
for p in records('PAIRED.csv'):
    if p['metric'] not in ('success', 'physical') or 'terminal' in p['comparison']:
        continue
    if p['scope'] != ('N7+' if '_N01' in p['comparison'] else 'all'):
        continue
    x, y = [panels[a] for a in p['comparison'].split(' - ')]
    assert x.keys() == y.keys()
    m = p['metric']
    d = [int(x[k][m]) - int(y[k][m]) for k in x]
    assert (d.count(1), d.count(-1)) == (int(p['gain']), int(p['loss']))
    assert abs(100 * sum(d) / len(d) - float(p['pp'])) < 1e-9
smiles = records('structures/SMILES.csv')
assert len(smiles) == len(rows) and {key(t) for t in smiles} == by_key.keys()
assert sum(bool(t['smiles']) for t in smiles) == 3895
with gzip.open(base / 'structures/GRAPHS.jsonl.gz', 'rt') as f:
    seen = set()
    for line in f:
        g = json.loads(line)
        k = key(g)
        assert k not in seen
        seen.add(k)
        assert bool(g.get('world_A')) == bool(int(by_key[k]['complete']))
        assert int(g['success']) == int(by_key[k]['success'])
    assert seen == by_key.keys()
print('OK: 4044 rows, 3895 structures')
