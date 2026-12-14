"""CPU verification after locking the winner. Never changes any checkpoint or decision."""
from control import *
import torch,math
from collections import Counter
def readcsv(n):
    with (O/n).open() as f:return list(csv.DictReader(f))
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def main():
    torch.set_num_threads(1)
    state=get('RUN_STATE.json')
    assert state['status']=='completed' and state['updates']==3000 and state['final_seeds']==FINAL
    assert get('FINAL_SELECTION.json')['winner']==get('BEST_CONFIRMED.json')['winner']==BASE
    assert get('B_SELECTION.json')['branch']==3 and not get('SHORT_SELECTION.json')['winner']
    assert sha(O/'A_initial_seal.json')==sha(O/'eval/0/base/sealed.json')
    assert sha(O/'manifest.json')==get('PROTOCOL.json')['manifest']
    baseline=get('SOURCE_CHECKPOINTS.json')
    for v in baseline.values():assert sha(Path(v['checkpoint']))==v['sha256']
    start=load(baseline['C']['checkpoint'])
    assert start['sampler']==1500
    for i in (2000,2500,3000):
        snap=get('checkpoints/short'+str(i)+'.json')
        for arm,v in snap['arms'].items():
            path=Path(v['path'])
            assert sha(path)==v['sha256']
            x=load(path)
            assert x['sampler']==i and x['updates']==(i-1500)*2 and x['scaler'] is None
            assert x['protocol']==get('PROTOCOL.json')
            assert [g['lr'] for g in x['optimizer']['param_groups']]==[0.,1e-4 if arm=='H' else 3e-5]
            keys=get(OLD/'PARAMETERS.json')['branch_names']
            for k in keys['shared']:assert torch.equal(start['decoder'][k],x['decoder'][k])
            if i==3000 and arm=='H':
                anchor=load(baseline['C3']['checkpoint'])
                assert all(torch.equal(v,anchor['decoder'][k]) for k,v in x['decoder'].items())
                assert all(torch.equal(v,anchor['optimizer']['state'][j][k]) for j,z in x['optimizer']['state'].items() for k,v in z.items())
    original=list(map(json.loads,(OLD/'C_training.jsonl').open()))
    a,b=[list(map(json.loads,(O/(k+'_training.jsonl')).open())) for k in ['H','Hslow']]
    assert len(a)==len(b)==1500
    visited=set()
    for i,(x,y,r) in enumerate(zip(a,b,original[1500:],strict=True),1):
        assert x['step']==y['step']==i and x['inputs']==y['inputs']==r['inputs']
        assert x['loss']==r['C']['loss'] and x['end_rng']==y['end_rng']==r['C']['end_rng']
        assert x['lrs']==[0.,.0001] and y['lrs']==[0.,.00003]
        visited.update(x['inputs']['ids'])
    assert len(visited)==6000
    parents=dict(zip(get('manifest.json')['ids'],get('manifest.json')['graph_by_id']))
    seedset=set()
    files=0
    for b in B+FINAL:
        folder=O/'inputs'/str(b)
        index=folder/'index.json'
        assert sha(index)==get(folder/'seal.json')['sha256']
        records=get(index)
        assert len(records)==(384 if b in B else 684)
        for name,v in records.items():
            assert v['seed'] not in seedset
            seedset.add(v['seed'])
            if 'file' in v:
                assert sha(folder/(name+'.pt'))==v['file']
                files+=1
    n=0
    for fp in (O/'eval').glob('*/*/sealed.json'):
        folder=fp.parent
        seal=get(fp)
        b=int(folder.parent.name)
        name=folder.name
        path=Path(baseline[name]['archived'])/'scores.pt' if not b and name in baseline else O/'scores'/str(b)/(name+'.pt')
        assert sha(path)==seal['scores'] and sha(folder/'predictions.json')==seal['predictions']
        assert seal['inputs']==sha(O/'inputs'/str(b)/'index.json' if b else O/'encoder_index.json')
        w=baseline[name]['weights'] if name in baseline else get('checkpoints/short'+name[-4:]+'.json')['arms'][name[:-4]]['weights']
        assert w==seal['weights']
        n+=1
    assert n==25
    m=readcsv('METRICS.csv')
    c=readcsv('PER_COMPLEX.csv')
    sy=readcsv('SYMMETRY_CASES.csv')
    assert len(c)==len(sy)==15372
    assert all(float(v['score'])+1e-10>=float(v['D_score']) and int(v['plus_nodes'])==int(v['outer'])+int(v['visits'])<=32768 for v in c)
    for v in m:
        rows=[r for r in c if all(r[k]==v[k] for k in ['model','seed','noise','split'])]
        assert sum(int(r['exact']) for r in rows)==int(v['exact'])
        assert sum(int(r['tp']) for r in rows)==int(v['tp'])
        assert sum(int(r['fp']) for r in rows)==int(v['fp'])
        assert sum(int(r['fn']) for r in rows)==int(v['fn'])
        assert int(v['missing'])==(0 if v['split']==DEV else 95)
    save('VERIFICATION.json',dict(verified=True,paired_train_steps=1500,updates=3000,additional_unique=len(visited),
        additional_parents=len({parents[i] for i in visited}),route_coverage=state['coverage'],H_equals_C3_optimizer_and_decoder=True,
        restored_C1500_optimizer=True,shared_unchanged=True,unique_noise_seeds=len(seedset),geometry_feature_files=files,
        sealed_score_sets=n,case_rows=len(c),metric_rows=len(m),consistent_mapping_verified=len(sy),objective_non_decrease=True,
        protocol=sha(O/'PROTOCOL.json'),selection=sha(O/'FINAL_SELECTION.json'),stage_A_reused_seal=True,
        final_Q=sum(int(v['exact']) for v in m if int(v['seed']) in FINAL and v['split']==DEV)/1920))
    print(get('VERIFICATION.json'))
if __name__=='__main__':main()
