"""Independently read the public exports and cross-check all three paths per job."""
from results import *
import torch

def validate():
    for f,v in read(O/'FROZEN.json').items():assert sha(O/f)==v,f
    for f,v in read(O/'RUNTIME_LOCK.json').items():assert sha(O/f if f=='run.sh' else O/'scripts'/f)==v,f
    for f,v in read(O/'BASELINE.json')['files'].items():assert sha(BASE/f)==v,f
    assert sha(O/'INPUT_MANIFEST.csv')==sha(BASE/'INPUT_MANIFEST.csv')
    assert read(O/'INTERFACE_CHECK.json')['passed']
    panel={int(x['id']):x for x in db(O/'INPUT_MANIFEST.csv')}
    tasks=db(O/'TASKS.csv')
    t=db(O/'PER_TRAJECTORY_RESULTS.csv')
    assert len(t)==len(tasks)==666 and sorted(map(ident,t))==sorted(map(ident,tasks))
    assert len(set(map(ident,t)))==len(t)
    tab={ident(x):x for x in t}
    events=defaultdict(list)
    with open(O/'CONDITION_TRACE.jsonl') as f:
        for line in f:
            e=json.loads(line);events[ident(e)].append(e)
    assert events.keys()==tab.keys()
    counts=Counter()
    for i,seed in sorted({j[:2] for j in tab}):
        job=jobid(i,seed)
        raw=torch.load(O/'shards'/(job+'.pt'),weights_only=True,map_location='cpu')
        assert len(raw)==3
        assert [v['arm'] for v in raw]==cfg['arms']
        counts['triples']+=1
        arm_rows=[tab[i,seed,a] for a in cfg['arms']]
        for k in ('initial_sha','first_sha','E0_hash','K0_hash','E0','K0','E0_status'):
            assert len({r[k] for r in arm_rows})==1,k
        ref=max((v['noise'] for v in raw),key=len)
        if len(ref)==0:
            assert all(r['status']=='condition_error' and r['NFE']=='0' for r in arm_rows)
            counts['shared_failure_k0']+=1
        else:
            for k in (0,1):
                for col in ('state','next_state','condition_hash'):
                    assert len({events[ident(r)][k][col] for r in arm_rows})==1
            counts['shared_two_steps']+=1
        for v,r in zip(raw,arm_rows):
            steps=int(r['NFE']);arm=r['arm']
            ev=events[ident(r)]
            assert [e['k'] for e in ev]==list(range(steps+1))
            assert len(v['noise'])==steps and v['noise']==ref[:steps]
            assert r['noise_sha']==hashlib.sha256(str(v['noise']).encode()).hexdigest()
            counts['logical_dock']+=steps;counts['logical_connector']+=int(r['head_calls'])
            counts['events']+=len(ev)
            endpoint=json.loads(r['E0']);assign=json.loads(r['K0'])
            assert hashlib.sha256(json.dumps(endpoint,separators=(',',':')).encode()).hexdigest()==r['E0_hash']
            assert all(b==1 for e,u,w,b in endpoint)
            assert [e for e,u,w,b in endpoint]==sorted(map(int,assign))
            for k,e in enumerate(ev[:steps]):
                assert e['k']==k and e['refreshed']==(k==0 or arm!=FIX and k in cfg['refresh_steps'])
                if 'state' in ev[k+1]:assert e['next_state']==ev[k+1]['state']
                if arm!=DYN:
                    assert e['endpoint_hash']==r['E0_hash'] and e['selected'].keys()==assign.keys()
                    assert (e['tp'],e['fp'],e['fn'])==tuple(int(r['E0_'+z]) for z in ('tp','fp','fn'))
                    if arm==FIX:assert e['selected']==assign
                    counts['invariant_steps']+=1
                if k==0:assert e['selected']==assign
                if not e['refreshed']:continue
                assert e['reset_A']==0.
                counts['zero_displacement_builds']+=1
                if k==0:continue
                assert e['old']==ev[k-1]['selected']
                assert e['Q_old']==ev[k-1]['Q_after']
                assert e['input_changed']==(e['old_condition_input']!=e['new_condition_input'])
                if arm!=TPL:continue
                assert e['edge_atoms']==endpoint and e['added']==e['removed']==0
                assert e['Q_new']['short']==e['Q_old']['short'] and e['Q_new']['long']==e['Q_old']['long']
                m=e['rematch']
                assert m['nodes']==sum(z['nodes'] for z in m['components'])<=32768
                assert all(z['nodes']<=4096 for z in m['components'])
                assert m['new_score']==e['score_new']>=m['old_score']==e['score_old']
                if m['reason']=='improved':
                    assert e['selected']!=e['old'] and m['gain']>0 and not m['limited']
                else:
                    assert e['old']==e['selected'] and not m['gain'] and not e['input_changed']
                counts['verified_rematches']+=1;counts[m['reason']]+=1
            if r['status']!='ok':
                assert ev[-1]['aborted'] and r['success']=='0'
                counts[r['status']]+=1
                continue
            assert steps==17 and int(r['head_calls'])==((2 if arm==FIX else 10) if int(panel[i]['pairs']) else 0)
            assert ev[-1]['last']==ev[-2]['selected'] and ev[-1]['selected']==json.loads(r['output'])
            assert ev[-1]['state']==r['terminal_sha']
            counts['complete']+=1
            for mode in (modes if arm!=DYN else ['free','last']):
                p=modes[mode]
                expected=all(int(r[p+k]) for k in ('connected','valid','geometry','all_atoms','collision_ok','region_ok'))
                assert expected==bool(int(r[p+'success']))
                if int(r['N'])>1 and expected:assert int(r[p+'output_n'])>0
            if arm!=DYN:
                assert ev[-1]['restricted_selection'].keys()==assign.keys()
                for k in ('absolute_pass','bond_lengths_A','nonbond_clashes','pocket_clashes','min_pocket_A','min_nonbond_A','region_ok','raw_bonds_ok'):
                    assert r['restricted_'+k]==r['last_'+k]==r['K0_'+k]
                counts['restricted_checked']+=1
    assert counts['triples']==222 and counts['complete']+counts['condition_error']==666
    # A second calculation using parent multiplicities and integer trial totals,
    # independent of the numerator/denominator array indexing in results.ci.
    sm=db(O/'SUMMARY.csv')
    main=[r for r in t if r['split']=='MAIN' and int(r['N'])>1]
    parents=sorted({r['parent'] for r in main})
    assert len(parents)==58
    generator=np.random.default_rng(81271)
    weights=np.stack([np.bincount(generator.integers(len(parents),size=len(parents)),minlength=len(parents)) for _ in range(10000)])
    frequencies=np.array([sum(r['parent']==p and r['arm']==FIX for r in main) for p in parents])
    assert sum(frequencies)==180
    trials=weights@frequencies
    for x in sm:
        if x['split']!='MAIN' or x['stratum']!='multi' or x['row']!='paired':continue
        field=modes[x['endpoint']]+'success'
        left,right=x['arm'].split(' - ')
        by_parent=np.array([sum((int(r['arm']==left)-int(r['arm']==right))*int(r[field] or 0)
                               for r in main if r['parent']==p and r['arm'] in (left,right)) for p in parents])
        lo,hi=np.quantile(100*(weights@by_parent)/trials,[.025,.975])
        assert abs(float(x['lo95_pp'])-lo)<1.e-10 and abs(float(x['hi95_pp'])-hi)<1.e-10
        counts['paired_intervals_confirmed']+=1
    assert counts['paired_intervals_confirmed']==8
    for x in sm:
        if x['split']!='MAIN' or x['stratum']!='multi':continue
        assert int(x['planned'])==180
        p=modes[x['endpoint']]
        arms=x['arm'].split(' - ')
        vals=[[int(r[p+'success']) for r in t if r['arm']==a and r['split']=='MAIN' and int(r['N'])>=2] for a in arms]
        if len(arms)==1:assert sum(vals[0])==int(x['successes'])
        else:
            d=np.subtract(*vals)
            assert sum(d==1)==int(x['win']) and sum(d==-1)==int(x['loss'])
            assert abs(100*d.mean()-float(x['delta_pp']))<1e-8
    from rdkit import Chem
    for label,name in read(O/'examples/index.json').items():
        success={'template_win':('1','0'),'template_loss':('0','1'),'both_failed':('0','0')}[label]
        eligible=sorted((i,s) for i,s,a in map(ident,main) if a==TPL and
             all(tab[i,s,arm]['status']=='ok' for arm in cfg['arms']) and
             (tab[i,s,TPL]['success'],tab[i,s,FIX]['success'])==success)
        assert name==(label+'_'+jobid(*eligible[0]) if eligible else None)
        if not name:continue
        path=O/'examples'/name;data=read(path/'trajectory.json')
        mols=list(Chem.SDMolSupplier(str(path/'terminal.sdf'),removeHs=False,sanitize=False))
        assert len(mols)==8
        for mol in mols:
            arm=data['arms'][mol.GetProp('arm')];tag=mol.GetProp('graph')
            frame=arm['restricted'] if tag=='restricted' else arm['frames'][-1 if tag=='free' else -2]
            assert json.loads(mol.GetProp('edge_option_ids'))==frame['graph']
            assert np.max(np.abs(mol.GetConformer().GetPositions()-np.asarray(frame['real_A'])))<=.000051
        counts['paired_examples']+=1;counts['raw_sdf']+=len(mols)
    return dict(passed=True,**dict(counts),offline_code={p.name:sha(p) for p in (O/'scripts').glob('*.py') if p.name in ('results.py','examples.py','verify_results.py')})
