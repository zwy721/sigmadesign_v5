"""Standalone read-only verification. Only Python 3 and NumPy are required.
Pass --export to publish compact derived tables in analysis/.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'analysis'


def op(path):
    p = ROOT/path
    if not p.is_file():
        p = p.with_name(p.name+'.gz')
    return gzip.open(p, 'rt', encoding='utf-8', newline='') if p.suffix == '.gz' else p.open(encoding='utf-8', newline='')


def read(path):
    with op(path) as stream:
        return json.load(stream)


def rows(path):
    with op(path) as stream:
        yield from csv.DictReader(stream)


def tbl(path, data, export):
    if export:
        with (OUT/path).open('w', newline='', encoding='utf-8') as out:
            writer = csv.DictWriter(out, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    else:
        archived = list(rows('analysis/'+path))
        assert len(archived) == len(data)
        for a, b in zip(archived, data):
            assert a.keys() == b.keys()
            for k, v in b.items():
                if isinstance(v, float):
                    assert math.isclose(float(a[k]), v, abs_tol=1e-10)
                else:
                    assert a[k] == str(v), (path, k)


def check_split():
    splits = list(rows('SPLITS.csv'))
    seen = {}
    for r in splits:
        assert seen.setdefault(r['scaffold'],r['split']) == r['split']
    assert len(splits) == len({r['parent'] for r in splits}) == len({r['id'] for r in splits}) == 1384
    dest = [x for x in splits if x['split']=='test']
    assert [int(x['id']) for x in dest] == read('TEST_LOCK.json')['ids']
    old = list(rows('analysis/PRIOR_SPLIT_KEYS.csv'))
    for k in ('parent','scaffold'):
        assert not {r[k] for r in dest}.intersection(r[k] for r in old)
    for group in ('train','dev'):
        keys = lambda data: [(r['id'],r['parent'],r['scaffold']) for r in data if r['split']==group]
        assert keys(old) == keys(splits)
    obj = read('PROTOCOL.json')
    assert obj['time'][17] > 0 and len(obj['time']) == 18
    assert obj['eval_seeds'] == [14317,28109,46703]
    assert read('PROGRESS.json')['final_test'] == 'COMPLETE'
    return {x['id']:x for x in splits}


def check_training(meta):
    all_logs = defaultdict(dict)
    for x in rows('TRAINING_CURVES.csv'):
        k = int(x['step'])
        assert k not in all_logs[x['arm']]
        assert int(x['n'])==4 and int(x['pairs'])<=16*int(x['eligible'])
        assert all(math.isfinite(float(x[col])) for col in ('total','preclip','rank','bond','template'))
        assert float(x['preclip'])>=0 and int(x['clipped'])==int(float(x['preclip'])>1)
        all_logs[x['arm']][k] = (x['sigs'],x['plan'])
    assert set(all_logs)=={'CTRL','FULL','RANK','RANK_r1','RANK_r2'}
    assert all(len(v)==3000 for v in all_logs.values())
    for block in [1,2,3]:
        path=f'plans/b{block:02}_initial.json'
        with op(path) as f:
            raw=f.read()
        plan=json.loads(raw)
        sha=hashlib.sha256(raw.encode()).hexdigest()
        q=Counter()
        freq=Counter()
        for t,entry in enumerate(plan['stream'],(block-1)*1000+1):
            assert [v[0] for v in entry['ctrl']] == [v[0] for v in entry['full']]
            for a in all_logs:
                assert all_logs[a][t][1] == sha
                if a.startswith('RANK'):
                    assert all_logs[a][t] == all_logs['FULL'][t]
            for source,items in entry.items():
                for i,sd,k,idx,place in items:
                    assert meta[str(i)]['split']=='train'
                    assert (idx>0)==(place=='noise')
                    assert place in ('noise','train_C0')
                    assert k in (0,2,4,6,8,10,12,14,16,17)
                    q[source,k if k in (0,17) else 'mid',place]+=1
                    freq[source,i]+=1
        assert len(freq)==2000 and set(freq.values())=={4}
        assert q == Counter({('ctrl','mid','noise'):3000,('ctrl','mid','train_C0'):1000,('full',0,'train_C0'):400,
            ('full','mid','noise'):2400,('full','mid','train_C0'):800,('full',17,'noise'):300,('full',17,'train_C0'):100})
    idx = read('CHECKPOINT_INDEX.json')['checkpoints']
    assert len(idx)==15 and all(z['fixed_state_evaluated'] for z in idx)
    assert read('TEST_LOCK.json')['selection']['arm']=='RANK'
    for z in idx:
        if z['selected']:
            assert read('TEST_LOCK.json')['files'][z['arm']]['sha']==z['sha']
    return sum(map(len,all_logs.values()))


def check_diagnosis():
    def per(src):
        return {(r['domain'],r['id'],r['seed'],r['k']):r for r in rows('offline/03000/'+src+'_states.csv')}
    baseline = per('C0')
    assert len(baseline)==608
    diagnostic = []
    for model in ('C0','CTRL','FULL','RANK','RANK_r1','RANK_r2'):
        data=per(model)
        assert baseline.keys()==data.keys()
        d=Counter()
        for key,r in data.items():
            z=baseline[key]
            assert (z['sig'],z['positive'],z['pool_pairs'],z['candidates'])==(r['sig'],r['positive'],r['pool_pairs'],r['candidates'])
            if key[0]!='real' or int(key[-1])==0:
                continue
            a,b=[set(map(int,json.loads(u['pred_graph']))) for u in [z,r]]
            y=set(json.loads(r['positive']))
            d.update(n=1,tp=len(y&b),pred=len(b),truth=int(r['truth']),recover_vs_C0=len((b-a)&y),delete_vs_C0=len((a-b)&y),
                     extra_fp_vs_C0=len(b-a-y),remove_vs_C0=len(a-b-y),right_common=int(r['right_common']),n_rank=len(json.loads(r['pool_pairs'])))
        reported=next(r for r in rows('OFFLINE.csv') if r['step']=='3000' and r['arm']==model and r['source']=='real' and r['bucket']=='decision')
        assert all(int(reported[k])==d[k] for k in d)
        assert math.isclose(2*d['tp']/(d['truth']+d['pred']),float(reported['f1']))
        diagnostic.append(dict(arm=model,**d))
    return diagnostic


def check_physics(x):
    assert x['status']=='ok' and int(x['steps'])==17 and x['arm']=='DYNAMIC'
    assert x['a_physical']==x['b_physical'] and x['a_bond_lengths_A']==x['b_bond_lengths_A']
    assert json.loads(x['last']).keys()==json.loads(x['rematched']).keys()
    for phase in 'abc':
        def col(key):return int(x[phase+'_'+key])
        lengths=json.loads(x[phase+'_bond_lengths_A'])
        assert len(lengths)==len(json.loads(x[{'a':'last','b':'rematched','c':'output'}[phase]]))
        assert col('absolute')==int(bool(lengths) and not col('short') and not col('long'))
        # Lengths in the export are rounded to four decimals. Use exact flags at boundaries.
        if not any(abs(d-1.1)<0.0001 or abs(d-2)<0.0001 for d in lengths):
            assert col('absolute')==int(bool(lengths) and min(lengths)>=1.1 and max(lengths)<=2)
        assert col('collision_ok')==int(not (col('nonbond_clashes') or col('pocket_clashes') or int(x['hard_overlaps'])))
        assert col('geometry')==int(not (col('bad_length') or col('bad_direction')) and int(x['rigid']))
        ok=all(col(k) for k in ('all_atoms','valid','connected','absolute','collision_ok','region_ok'))
        assert col('physical')==int(ok)
        assert col('success')==int(ok and col('geometry'))
    assert int(x['region_ok'])==int(int(x['escaped'])==0)
    assert int(x['tp'])+int(x['fn'])==int(x['truth'])
    assert int(x['tp'])+int(x['fp'])==int(x['pred'])


def paired(left,right,field):
    assert left.keys()==right.keys()
    parents=sorted({p for p,s in left})
    seeds=sorted({s for p,s in left})
    assert len(left)==len(parents)*len(seeds)
    diff=np.array([[int(left[p,s][field])-int(right[p,s][field]) for s in seeds] for p in parents])
    counts=diff.sum(1)
    ix=np.random.default_rng(81271).integers(len(parents),size=(10000,len(parents)))
    lo,hi=np.percentile(100*counts[ix].sum(1)/diff.size,[2.5,97.5])
    return dict(win=int((diff>0).sum()),loss=int((diff<0).sum()),pp=100*int(diff.sum())/diff.size,lo=lo,hi=hi)


def outcomes(panel,arm,g):
    xs=list(g.values())
    def total(f):return sum(int(x[f]) for x in xs)
    def count(f):return sum(int(x[f])>0 for x in xs)
    ab_loss=[x for x in xs if int(x['physical']) and not int(x['success'])]
    types=Counter((bool(int(x['bad_direction'])),bool(int(x['bad_length']))) for x in ab_loss)
    assert not types[False,False]
    return dict(panel=panel,arm=arm,n=len(xs),parents=len({x['parent'] for x in xs}),physical=total('physical'),success=total('success'),
        motion_success=total('a_success'),template_net=total('b_success')-total('a_success'),free_net=total('c_success')-total('b_success'),
        physical_but_not_success=len(ab_loss),direction_only=types[True,False],target_only=types[False,True],both=types[True,True],
        disconnected=len(xs)-total('connected'),short_trajectory=count('short'),long_trajectory=count('long'),
        nonbond_trajectory=count('nonbond_clashes'),pocket_trajectory=count('pocket_clashes'),escape_trajectory=count('escaped'),
        changed_endpoints=count('readout_endpoint_change'),changed_templates_a_b=count('template_change'),
        raw_reference_success=total('reference_success'),novel_success=total('novel_success'))


def main(export):
    meta=check_split()
    steps=check_training(meta)
    offline_edits=check_diagnosis()
    data=defaultdict(dict)
    for x in rows('PER_TRAJECTORY_RESULTS.csv'):
        info=meta[x['id']]
        assert info['parent']==x['parent'] and info['split']==x['split']
        key=(int(x['parent']),int(x['seed']))
        assert key not in data[x['source']]
        check_physics(x)
        data[x['source']][key]=x
    assert sum(map(len,data.values()))==6800
    counts={x['source']:x for x in rows('CACHE_COVERAGE.csv')}
    assert counts.keys()==data.keys()
    assert all(int(counts[k]['planned'])==len(g)==int(counts[k]['complete']) for k,g in data.items())
    flat={}
    for x in rows('SUMMARY.csv'):
        ev=read('evaluation/'+x['trial']+'.json')
        g={key:row for src in ev['groups'][x['arm']] for key,row in data[src].items()}
        assert len(g)==int(x['planned'])==int(x['complete'])
        for name in ['physical','success','valid','all_atoms','connected','collision_ok','region_ok','absolute','geometry']:
            assert sum(int(r[x['readout']+'_'+name]) for r in g.values())==int(x[name])
        if x['readout']=='c' and int(x['parents'])>=128:
            flat[x['panel'],x['arm']]=g
    results=[];contrasts=[];nrows=[];readout=[]
    for (panel,arm),g in flat.items():
        results.append(outcomes(panel,arm,g))
        for changed in [0,1]:
            subset=[x for x in g.values() if int(x['readout_endpoint_change'])==changed]
            for metric in ['physical','success']:
                edits=[int(x['c_'+metric])-int(x['b_'+metric]) for x in subset]
                readout.append(dict(panel=panel,arm=arm,endpoint_changed=changed,metric=metric,n=len(edits),win=edits.count(1),loss=edits.count(-1),net=sum(edits)))
        for name,low,high in [('2-3',2,3),('4-6',4,6),('7+',7,1000000)]:
            piece={k:x for k,x in g.items() if low<=int(x['N'])<=high}
            if piece:nrows.append(dict(N_group=name,**outcomes(panel,arm,piece)))
        for ctrl in ('C0','CTRL','FULL'):
            if ctrl==arm or arm=='C0' or (ctrl=='FULL' and arm!='RANK') or (panel,ctrl) not in flat:continue
            h=flat[panel,ctrl]
            assert all(g[k]['init']==h[k]['init'] and g[k]['id']==h[k]['id'] for k in g)
            for field in ('physical','success'):
                v=paired(g,h,field)
                ref=next(x for x in rows('PAIRED.csv') if x['contrast']==arm+'-'+ctrl and x['metric']==field and x['panel']==panel and int(x['parents'])>=128)
                assert (v['win'],v['loss'])==(int(ref['win']),int(ref['loss']))
                assert np.allclose([v['pp'],v['lo'],v['hi']],[float(ref['pp']),*json.loads(ref['ci'])],atol=1e-10,rtol=0)
                contrasts.append(dict(panel=panel,contrast=arm+'-'+ctrl,metric=field,**v))
    tbl('READOUT_CHANGES.csv',readout,export)
    tbl('FINAL_BREAKDOWN.csv',results,export)
    tbl('BY_N.csv',nrows,export)
    tbl('PAIRED_RECHECK.csv',contrasts,export)
    tbl('OFFLINE_EDITS.csv',offline_edits,export)
    nfe=sum(int(x['steps']) for h in data.values() for x in h.values())
    assert nfe==115600
    per=Counter()
    warn=Counter()
    guards=read('GEOMETRY_GUARDS.json')['stages']
    for x in rows('analysis/MOTION_STEPS.csv.gz'):
        group=x['source']
        key=(group,x['id'],x['seed'])
        k=int(x['k'])
        assert per[key]==k
        per[key]+=1
        stage=guards[0 if k<4 else 1 if k<=10 else 2]
        assert all(float(x[q])<=v for q,v in stage['severe'].items())
        assert set(filter(None,x['warnings'].split('|')))=={q for q,v in stage['warning'].items() if float(x[q])>v}
        warn[key]+=int(bool(x['warnings']))
    assert len(per)==6800 and sum(per.values())==nfe
    for name,items in data.items():
        for x in items.values():
            key=(name,x['id'],x['seed'])
            assert per[key]==17 and warn[key]==int(x['warnings'])
    report=dict(trajectories=6800,steps=nfe,updates=steps,parents=len(meta),closed_comparisons=len(contrasts),offline_arms=len(offline_edits),final_test_parents=256,
        final_test_seeds=3,method='parent resampling 10000, seed 81271',passed=True)
    if export:(OUT/'VERIFICATION.json').write_text(json.dumps(report,indent=2)+'\n')
    else:assert read('analysis/VERIFICATION.json')==report
    print(report)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--export',action='store_true')
    main(parser.parse_args().export)
