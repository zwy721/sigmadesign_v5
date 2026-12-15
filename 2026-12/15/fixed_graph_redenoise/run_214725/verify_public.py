"""Check the published outcomes with the Python standard library."""
import csv
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def records(path):
    with (ROOT / path).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

def key(row):
    return row['arm'], str(row['id']), str(row['seed'])

rows = records('PER_TRAJECTORY_RESULTS.csv')
lookup = {key(r): r for r in rows}
assert len(rows) == len(lookup) == 1920
assert len(set(r['parent'] for r in rows)) == 128
panels = {}
for s in records('SUMMARY.csv'):
    if s['scope'] != 'all':
        continue
    arm = s['arm']
    panel = {(x['parent'], x['seed']): x for x in rows if x['arm'] == arm}
    assert len(panel) == 384 == int(s['n'])
    panels[arm] = panel
    for measure in ('complete', 'connected', 'valid', 'physical', 'success'):
        assert sum(int(r[measure] or 0) for r in panel.values()) == int(s[measure])
    with (ROOT / 'structures' / (arm + '.sdf')).open() as f:
        assert sum(line.strip() == '$$$$' for line in f) == int(s['complete'])
    print(arm, s['success'], '/', s['n'], 'structures', s['complete'])
for p in records('PAIRED.csv'):
    if p['scope'] != 'all' or p['metric'] != 'success':
        continue
    x, y = [panels[a] for a in p['comparison'].split('-')]
    assert x.keys() == y.keys()
    d = [int(x[k]['success']) - int(y[k]['success']) for k in x]
    assert (d.count(1), d.count(-1)) == (int(p['gain']), int(p['loss']))
    assert abs(100 * sum(d) / len(d) - float(p['pp'])) < 1e-9
smiles = records('structures/SMILES.csv')
assert len(smiles) == len(rows) and {key(r) for r in smiles} == lookup.keys()
assert sum(bool(r['smiles']) for r in smiles) == 1732
with gzip.open(ROOT / 'structures/GRAPHS.jsonl.gz', 'rt') as f:
    seen = set()
    for line in f:
        obj = json.loads(line)
        k = key(obj)
        assert k not in seen
        seen.add(k)
        assert obj['output'] == json.loads(lookup[k]['output'])
        assert obj['success'] == int(lookup[k]['success'])
    assert seen == lookup.keys()
print('PASS')
