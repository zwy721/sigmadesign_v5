"""Offline verification of the published, post-training analysis. Python 3 + NumPy."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import io
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARMS = ('C0', 'A', 'B', 'B_FIXED')
SEEDS = (14317, 28109, 46703)
CONTRASTS = [('B','A'), ('B','C0'), ('A','C0'), ('B','B_FIXED')]
FIELDS = ('success', 'physical', 'absolute', 'collision_ok', 'region_ok',
          'connected', 'reference_success', 'novel_success', 'last_success',
          'template_rejection', 'build_error')


def read(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def num(row, key):
    # A trajectory with no terminal output contributes zero to pass counts.
    if key == 'template_rejection':
        return num(row, 'physical') - num(row, 'success')
    if key == 'build_error':
        return int(row['status'] != 'ok')
    return int(row[key] or 0)


def export(filename, rows, create):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    dest = ROOT / 'analysis' / filename
    if create:
        dest.write_text(output.getvalue(), encoding="utf-8")
    else:
        assert output.getvalue() == dest.read_text(encoding='utf-8'), filename


def inputs():
    data = {a: {} for a in ARMS}
    test = {int(r['parent']): r for r in read('test_manifest.csv')}
    assert len(test) == 256
    split = read('SPLITS.csv')
    assert len(split) == len({r['parent'] for r in split}) == 1384
    assert len({r['scaffold'] for r in split}) == len({(r['split'],r['scaffold']) for r in split})
    assert set(test) == {int(r['parent']) for r in split if r['split'] == 'test'}
    for r in read('PER_TRAJECTORY_RESULTS.csv'):
        if not r['group'].startswith('test_'):
            continue
        parent, seed = int(r['parent']), int(r['seed'])
        name = r['group'][5:]
        assert r['id'] == test[parent]['id'] and r['N'] == test[parent]['N']
        assert seed in SEEDS and (parent,seed) not in data[name]
        assert r['status'] in ('ok','condition_error')
        assert int(r['N']) >= 2
        for metric, components in [
                ('physical', ['absolute','all_atoms','valid','connected','collision_ok','region_ok']),
                ('success', ['geometry','all_atoms','valid','connected','collision_ok','region_ok'])]:
            passed = r['status']=='ok' and num(r,'pred')>0 and all(num(r,k) for k in components)
            assert num(r,metric) == int(passed)
        assert num(r,'success') <= num(r,'physical')
        assert num(r,'reference_success') + num(r,'novel_success') == num(r,'success')
        if r['status'] == 'ok':
            assert int(r['steps']) == 17
            assert num(r,'absolute') == (int(r['pred'])>0 and not num(r,'short') and not num(r,'long'))
        data[name][parent,seed] = r
    for name in ARMS:
        assert len(data[name]) == 768
    for key in data['B']:
        assert len({data[a][key]['init'] for a in ARMS}) == 1
        assert data['B'][key]['first'] == data['B_FIXED'][key]['first']
    later = [k for k,x in data['B'].items() if x['status']!='ok' and int(x['steps'])>0]
    assert len(later)==26 and sum(num(data['B_FIXED'][k],'success') for k in later)==2
    return data, test


def summarize(data, parents, tag, original):
    parents = sorted(parents)
    keys = [(p,s) for p in parents for s in SEEDS]
    ix = np.random.default_rng(81271).integers(len(parents),size=(10000,len(parents)))
    results, diffs, counts = [], [], {}
    for a in ARMS:
        g = [data[a][k] for k in keys]
        v = {f:sum(num(r,f) for r in g) for f in FIELDS}
        counts[a] = v
        if tag=='all':
            assert v['build_error'] == original['arms'][a]['failed']
            for f in FIELDS[:-2]:
                assert v[f] == original['arms'][a][f]
        results.append(dict(stratum=tag, arm=a, parents=len(parents), n=len(keys),
                            **v, success_pct=f"{v['success']*100/len(keys):.4f}"))
    for a,b in CONTRASTS:
        for f in FIELDS:
            paired = [(data[a][k], data[b][k]) for k in keys]
            delta = np.array([num(x,f)-num(y,f) for x,y in paired])
            grouped = delta.reshape(len(parents), len(SEEDS)).sum(axis=1)
            draws = 100*grouped[ix].sum(axis=1)/len(keys)
            low, high = np.percentile(draws,[2.5,97.5])
            pp = 100*int(delta.sum())/len(keys)
            if tag=='all' and f in original['contrasts'][a+'-'+b]:
                old = original['contrasts'][a+'-'+b][f]
                np.testing.assert_allclose([pp,low,high],[old['pp'],*old['ci']],atol=1e-10)
                assert old['win']==int((delta==1).sum()) and old['loss']==int((delta==-1).sum())
            diffs.append(dict(stratum=tag, contrast=a+'-'+b, metric=f,
                              parents=len(parents), n=len(keys), left=counts[a][f], right=counts[b][f],
                              left_only=int((delta==1).sum()),right_only=int((delta==-1).sum()),
                              net=int(delta.sum()), pp=f'{pp:.4f}',low=f'{low:.4f}',high=f'{high:.4f}'))
    return results, diffs


def offline():
    # Verify the weighted micro totals from each published set of developer frames.
    for k in range(3):
        stem = f'r{k}_pair_03000'
        original = json.loads((ROOT / 'evaluation' / f'{stem}_128.json').read_text())['offline']
        p = ROOT / 'offline' / stem / 'frames_128.csv'
        compressed = not p.exists()
        data = defaultdict(Counter)
        keysets = defaultdict(dict)
        with (gzip.open(str(p)+'.gz','rt',encoding='utf-8') if compressed else p.open()) as f:
            for x in csv.DictReader(f):
                key = (x['id'],x['seed'],x['k'],x['domain'])
                a = x['branch']
                assert a not in keysets[key]
                keysets[key][a] = (x['sig'],x['positive'])
                v = data[x['domain'],a]
                v['n'] += 1
                for field in ('tp','fp','truth','pred','exact','recover_vs_C0',
                              'delete_vs_C0','remove_vs_C0','extra_fp_vs_C0'):
                    v[field] += int(x[field])
        assert all(len(s)==3 and len(set(s.values()))==1 for s in keysets.values())
        assert len(data)==6
        for (d,a),v in data.items():
            assert all(n==original[d][a][key] for key,n in v.items())
            assert abs(2*v['tp']/(v['truth']+v['pred'])-original[d][a]['f1'])<1e-12


def motion():
    guards=json.loads((ROOT/'GEOMETRY_GUARDS.json').read_text())['stages']
    plans={r['group']:r for r in read('PROGRESS_COUNTS.csv')}
    sizes=Counter()
    warnings=Counter()
    steps=Counter()
    with gzip.open(ROOT/'analysis'/'MOTION_STEPS.csv.gz','rt',encoding='utf-8') as src:
        for row in csv.DictReader(src):
            name = row['group']
            key = (name,row['id'],row['seed'])
            k = int(row['k'])
            assert steps[key] == k
            stage=guards[0 if k<=3 else (1 if k<=10 else 2)]
            assert all(float(row[key])<=v for key,v in stage['severe'].items())
            warn={key for key,v in stage['warning'].items() if float(row[key])>v}
            assert warn==set(filter(None,row['warnings'].split('|')))
            warnings[name]+=bool(warn)
            sizes[name]+=1
            steps[key]+=1
    assert sum(sizes.values())==127565 and sum(warnings.values())==71
    for name,x in plans.items():
        assert sizes[name]==int(x['NFE']) and warnings[name]==int(x['warnings'])
    for f in ('PER_TRAJECTORY_RESULTS.csv','samples/train_C0/results.csv'):
        for row in read(f):
            assert steps[row.get('group','train_C0'),row['id'],row['seed']]==int(row['steps'])


def main(create=False):
    if not __debug__:
        raise ValueError('Use normal Python without -O')
    checksum = ROOT / 'ARTIFACTS.sha256'
    if not create and checksum.exists():
        for line in checksum.read_text().splitlines():
            expected, file = line.split('  ',1)
            assert hashlib.sha256((ROOT / file).read_bytes()).hexdigest()==expected, file
    data,test = inputs()
    source = json.loads((ROOT/'TEST_RESULTS.json').read_text())
    arms, contrasts = [], []
    for tag, lo, hi in [('all',2,9999), ('2-3',2,3), ('4-5',4,5), ('6+',6,9999)]:
        parents = [p for p,r in test.items() if lo<=int(r['N'])<=hi]
        summary,diff = summarize(data,parents,tag,source)
        arms.extend(summary)
        contrasts.extend(diff)
    export('BY_FRAGMENT_COUNT.csv',arms,create)
    export('PAIRED_BY_FRAGMENT_COUNT.csv',contrasts,create)
    offline()
    motion()
    print('OK: 3072 paired holdout rows, 256 parents, 3 recipes on identical C0 development frames per recipe.')
    for r in contrasts:
        if r['metric']=='success' and r['contrast'] in ('B-A','B-B_FIXED'):
            print(r['stratum'],r['contrast'],r['net'],r['pp'],r['low'],r['high'])


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true',help='Regenerate the two derived CSV files')
    main(parser.parse_args().write)
