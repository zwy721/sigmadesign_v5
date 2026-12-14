"""Offline paired analysis of the trial plan, including condition build errors."""
import os,sys,hashlib,json,csv,time
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np

O=Path(os.environ['OUT'])
BASE=Path(os.environ['BASE'])
def read(p):return json.loads(p.read_text())
def save(p,v):p.write_text(json.dumps(v,allow_nan=False,indent=2,ensure_ascii=False)+'\n')
def db(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for v in rows for k in v)))
        w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ratio(n,d):return n/d if d else None
def total(g,k):return sum((r.get(k) or 0) for r in g)
def mean(vals):
    v=[x for x in vals if x is not None]
    return float(np.mean(v)) if v else None
def ident(r):return int(r['id']),int(r['seed']),r['arm']
def jobid(i,s):return f'{i:03d}_{s}'
cfg=read(O/'CONFIG_FROZEN.yaml')
FIX,TPL,DYN=cfg['arms']
modes={'free':'','last':'last_','restricted':'restricted_','K0':'K0_'}
pairs=[(TPL,FIX),(DYN,TPL),(DYN,FIX)]
def ci(group,vals):
    # Resample parent clusters with all their seeds and complexes, retaining trial weighting.
    count=defaultdict(list)
    for r,x in zip(group,vals):count[r['parent']].append(x)
    a=[count[k] for k in sorted(count)];n=len(a)
    if n<2:return None,None
    ix=np.random.default_rng(81271).integers(n,size=(10000,n))
    dist=np.array([sum(v) for v in a])[ix].sum(1)/np.array([len(v) for v in a])[ix].sum(1)
    return list(map(float,np.percentile(dist,[2.5,97.5])))
def context(g,mode,axis,val):
    return dict(split=g[0]['split'],stratum=axis,value=val,endpoint=mode,planned=len(g),
                ids=len({r['id'] for r in g}),parents=len({r['parent'] for r in g}))
def summarize(g,mode,axis,val):
    p=modes[mode];good=[r for r in g if r['status']=='ok']
    summary=context(g,mode,axis,val)
    ok=total(good,p+'success')
    summary.update(row='arm',arm=g[0]['arm'],completed=len(good),failed=len(g)-len(good),successes=ok,rate_pct=100*ok/len(g))
    for status in ['condition_error','inference_error','missing_input','unfinished','decode_error','geometry_error']:
        summary[status]=sum(v['status']==status for v in g)
    for k in ['valid','all_atoms','connected','geometry','rigid','collision_ok','region_ok','absolute_pass','raw_bonds_ok']:
        summary[k]=total(good,p+k)
    summary['nonempty']=sum(v[p+'output_n']>0 for v in good)
    summary['connected_geometry']=sum(v[p+'geometry'] and v[p+'connected'] for v in good)
    summary['connected_geometry_collision']=sum(v[p+'geometry'] and v[p+'connected'] and v[p+'collision_ok'] for v in good)
    for k in ['short','long','nonbond_clashes','pocket_clashes','hard_overlaps','bad_length','bad_direction','escaped']:
        summary['any_'+k]=sum(v[p+k]>0 for v in good)
        summary['n_'+k]=total(good,p+k)
    summary['mean_length_target_mae_A']=mean(v[p+'pred_MAE'] for v in good)
    summary['mean_nearest_pocket_A']=mean(v[p+'min_pocket_A'] for v in good)
    summary['mean_nearest_nonbond_A']=mean(v[p+'min_nonbond_A'] for v in good)
    summary['output_n']=total(good,p+'output_n')
    if mode in ('free','last'):
        for k in ['tp','pred','fp','correct_type','exact_index','exact_sym','novel_success','novel_valid_connected','reference_success']:
            summary[k]=total(good,p+k)
        truth=total(g,'truth');tp=summary['tp'];n=summary['pred']
        summary.update(truth=truth,supported=total(g,'supported'),fn=truth-tp,
           precision=ratio(tp,n),recall=ratio(tp,truth),F1=ratio(2*tp,n+truth),type_acc=ratio(summary['correct_type'],tp))
    if mode=='free':
        for k in ['NFE','head_calls','connector_backbone','search_s','build_s','pose_s','predict_s','decode_s','restricted_search_s',
                  'search_nodes','rematch_nodes','rematch_gain','refreshes','template_refreshes','ever_updated','endpoint_refreshes',
                  'changed_inputs','changed_assignments','swaps','added','removed','replaced','reversals','returns','improved',
                  'no_improvement','budget_keep','budget_seen_better','endpoint_tp_gain','endpoint_tp_loss','empty','readout_gain','readout_loss']:
            summary[k]=total(g,k)
        for k in ['endpoints','template_only','unchanged']:
            summary['readout_'+k]=sum(v['readout_change']==k for v in good)
            for outcome in ['gain','loss']:
                summary['readout_'+k+'_'+outcome]=sum(v['readout_change']==k and v['readout_'+outcome] for v in good)
        summary['motion_E0_F1']=ratio(2*total(g,'E0_tp'),total(g,'E0_n')+truth)
        summary['any_repeat']=sum((v.get('reversals') or 0)>0 for v in g)
        summary['any_input_change']=sum((v.get('changed_inputs') or 0)>0 for v in g)
        summary['any_endpoint_change']=sum((v.get('endpoint_refreshes') or 0)>0 for v in g)
        summary['any_multiple']=sum((v.get('E0_multiple') or 0)>0 for v in g)
    if mode=='restricted':
        summary['limited']=sum(v['restricted_reason']=='budget_keep' for v in good)
    return summary

def paired(a,b,mode,axis,val):
    assert [ident(r)[:2] for r in a]==[ident(r)[:2] for r in b]
    summary=context(a,mode,axis,val)
    p=modes[mode]
    pairs_ok=[(l,r) for l,r in zip(a,b) if l['status']==r['status']=='ok']
    diff=[int(l.get(p+'success') or 0)-int(r.get(p+'success') or 0) for l,r in zip(a,b)]
    summary.update(row='paired',arm=a[0]['arm']+' - '+b[0]['arm'],left=total(a,p+'success'),right=total(b,p+'success'),
        win=diff.count(1),loss=diff.count(-1),tie=diff.count(0),delta_pp=100*sum(diff)/len(diff),
        both_completed=len(pairs_ok),left_complete_success=sum(l[p+'success'] for l,r in pairs_ok),
        right_complete_success=sum(r[p+'success'] for l,r in pairs_ok))
    summary['lo95_pp'],summary['hi95_pp']=ci(a,[100*x for x in diff])
    for k in ['connected','valid','all_atoms','geometry','collision_ok','region_ok','absolute_pass','raw_bonds_ok']:
        summary['delta_'+k+'_pp']=100*(total(a,p+k)-total(b,p+k))/len(a)
    if mode=='restricted' and axis=='multi':
        for k in ['absolute_pass','raw_bonds_ok','collision_ok','region_ok']:
            delta=[100*(int(l.get(p+k) or 0)-int(r.get(p+k) or 0)) for l,r in zip(a,b)]
            summary[k+'_lo95_pp'],summary[k+'_hi95_pp']=ci(a,delta)
            summary[k+'_win']=delta.count(100);summary[k+'_loss']=delta.count(-100)
    return summary

def aggregate(data):
    groups=defaultdict(list)
    for r in data:
        g=r['split']
        if r['N']==1:
            groups[g,'single','N=1'].append(r)
            continue
        groups[g,'multi','N>=2'].append(r)
        for k in ('seed','N','Nbin','mono','low_rank','seen','full_joint_reference','E0_status'):
            groups[g,k,str(r[k])].append(r)
    for (split,axis,val),rs in sorted(groups.items()):
        by={arm:sorted((v for v in rs if v['arm']==arm),key=ident) for arm in cfg['arms']}
        for mode in modes:
            active=cfg['arms'] if mode in ('free','last') else (FIX,TPL)
            for arm in active:
                yield summarize(by[arm],mode,axis,val)
            for a,b in pairs:
                if a in active and b in active:yield paired(by[a],by[b],mode,axis,val)

def compare_previous(row,old,trace,hist):
    assert row['initial_sha']==old['initial_sha']
    if old['NFE']==row['NFE']:assert old['noise_sha']==row['noise_sha']
    def first(field):
        return next((j for j,(a,b) in enumerate(zip(trace,hist)) if field in a and field in b and a[field]!=b[field]),None)
    diff=first('state')
    previous=first('condition_hash')
    both=old['status']==row['status']=='ok'
    same_motion=old.get('terminal_sha')==row.get('terminal_sha') if both else None
    if both and not same_motion and diff is None:diff=17
    changed=bool(row['success']!=old['success'])
    status_diff=row['status']!=old['status'] or old.get('NFE')!=row.get('NFE')
    if previous==0:why='initial condition differs'
    elif diff is not None and (previous is None or diff<=previous):why='state bytes diverge before any change of condition; changed co-batch, FP32 path plausible'
    elif previous is not None:why='condition diverges on same recorded state; connector co-batch differs'
    elif status_diff:why='different abort point'
    elif both and json.loads(old['output'])!=json.loads(row['output']):why='readout differs at identical terminal pose'
    elif both:why='matched pose and output'
    else:why='same abort point'
    def delta(a,b):
        if not both:return None
        return 'same' if a==b else 'option' if a.keys()==b.keys() else 'endpoints'
    return dict(split=row['split'],arm=row['arm'],id=row['id'],seed=row['seed'],N=row['N'],
                old_status=old['status'],new_status=row['status'],old_nfe=old.get('NFE'),new_nfe=row['NFE'],
                old_pass=old['success'],new_pass=row['success'],pass_changed=int(changed),status_changed=int(status_diff),
                old_failure=old.get('final_bad') or old['status'],new_failure=row.get('reasons') or row['status'],
                first_state_byte_diff_k=diff,first_motion_assignment_diff_k=previous,same_terminal=same_motion,
                same_initial=True,first_same=row['first_sha']==old['first_sha'] if old['first_sha'] else None,
                same_noise=True if old['NFE']==row['NFE'] else None,
                output_diff=delta(json.loads(old['output']),json.loads(row['output'])) if both else None,observation=why)

def intervention(records):
    # Only compute differences in a direction/length check when its domain exists.
    groups=defaultdict(list)
    for ev in records:
        if ev.get('aborted') or ev['split']!='MAIN' or ev['arm']==FIX or not ev.get('refreshed') or not ev['k'] or len(ev['mass'])<2:continue
        typ='endpoint' if ev['added'] or ev['removed'] else 'template_only' if ev['swaps'] else 'unchanged'
        for scope in ['all',typ]:
            groups[ev['arm'],scope].append(ev)
    out=[]
    for (arm,name),events in groups.items():
        for label in ('bond_mae_A','dummy_mae_A','tri_mae_A','direction_fail','short','long'):
            m=[(ev['Q_old'][label],ev['Q_new'][label],ev['Q_after'][label]) for ev in events
                if ev['old'] and ev['selected'] and all(ev[q][label] is not None for q in ('Q_old','Q_new','Q_after'))]
            if not m:continue
            a,b,c=np.array(m).T
            out.append(dict(arm=arm,scope=name,measure=label,events=len(events),defined=len(m),
                     input_changed=sum(ev['input_changed'] for ev in events),
                     old=float(a.mean()),new=float(b.mean()),post=float(c.mean()),
                     instantaneous=float((b-a).mean()),motion=float((c-b).mean()),
                     n_instant_better=int((b<a).sum()),n_motion_better=int((c<b).sum()),
                     n_motion_worse=int((c>b).sum())))
    return out

def paired_xyz(job,rows):
    import torch
    raw=torch.load(O/'shards'/(job+'.pt'),weights_only=True,map_location='cpu')
    assert len(raw)==len(rows)==3
    for a,v in zip(raw,rows):
        assert a['arm']==v['arm']
        if v['status']=='ok':
            assert v['terminal_sha']==hashlib.sha256(a['T'].numpy().tobytes()+a['R'].numpy().tobytes()).hexdigest()
    if not rows[0]['status']==rows[1]['status']=='ok':return raw
    a,b=raw[:2];xa,xb=[np.array(r['frames'][-1]['real_A']) for r in (a,b)]
    assert a['e0']==b['e0'] and a['k0']==b['k0']
    assert a['frames'][1]['real_A']==b['frames'][1]['real_A']
    delta=np.linalg.norm(xb-xa,axis=1)
    obs=rows[1];obs['vs_fixed_rms_A']=float(np.sqrt(np.mean(delta**2)))
    obs['vs_fixed_max_A']=float(np.max(delta))
    obs['first_motion_divergence_k']=next((j for j,(i,k) in enumerate(zip(a['trace'],b['trace'])) if i['next_state']!=k['next_state']),None)
    obs['first_input_divergence_k']=next((r['k'] for r in b['trace'] if r.get('input_changed')),None)
    for pos,r in zip((xa,xb),rows[:2]):
        ends=a['e0']
        vals=[float(np.linalg.norm(pos[u]-pos[v])) for _,u,v,_ in ends]
        assert np.allclose(vals,json.loads(r['K0_bond_lengths_A']),atol=.0001)
        r['E0_lengths_A']=json.dumps(vals)
        r['E0_mean_A']=mean(vals)
        r['E0_abs_violations']=r['K0_short']+r['K0_long']
        for y in ('K0_','restricted_','last_'):
            assert all(r[y+k]==r['K0_'+k] for k in ('absolute_pass','hard_overlaps','nonbond_clashes','pocket_clashes','region_ok'))
    obs['vs_fixed_length_motion_A']=mean(abs(x-y) for x,y in zip(json.loads(rows[0]['E0_lengths_A']),json.loads(rows[1]['E0_lengths_A'])))

    return raw

def history_geometry(job,raw):
    """Compare raw world coordinates only. This never selects a final score."""
    import torch
    previous=torch.load(BASE/'shards'/(job+'.pt'),weights_only=True,map_location='cpu')
    def indexed(v):
        return {f['k']:np.asarray(f['real_A']) for f in v['frames']}
    result={}
    for arm in (FIX,DYN):
        curr=next(x for x in raw if x['arm']==arm)
        prev=next(x for x in previous if x['arm']==arm)
        assert curr['noise']==prev['noise']
        a,b=indexed(curr),indexed(prev)
        entry={}
        for step in sorted(a.keys() & b.keys()):
            delta=np.linalg.norm(a[step]-b[step],axis=1)
            entry[f'k{step}_real_rms_A']=float(np.sqrt(np.mean(delta**2)))
            entry[f'k{step}_real_max_A']=float(delta.max())
            if step==0:assert not delta.any()
        result[arm]=entry
    return result

def mechanism(data,records):
    g={a:[r for r in data if r['split']=='MAIN' and r['N']>1 and r['arm']==a] for a in cfg['arms']}
    f,t,d=[g[a] for a in cfg['arms']]
    ev=defaultdict(list)
    for x in records:ev[ident(x)].append(x)
    out={}
    def stats(v):
        v=[x for x in v if x is not None]
        if not v:return dict(n=0)
        return dict(n=len(v),mean=mean(v),median=float(np.median(v)),p90=float(np.percentile(v,90)),max=float(max(v)))
    paired=[(a,b) for a,b in zip(f,t) if a['status']==b['status']=='ok']
    with_switch=[(a,b) for a,b in paired if b['first_input_divergence_k'] is not None]
    initial=[]
    for a,b in with_switch:
        k=b['first_input_divergence_k']
        u=ev[ident(a)][k];v=ev[ident(b)][k]
        initial.append(dict(id=a['id'],seed=a['seed'],k=k,same_state=u['state']==v['state'],
                            motion_diff=u['next_state']!=v['next_state'],
                            d_translation_A=v['translation_A']-u['translation_A'],
                            d_rotation_rad=v['rotation_rad']-u['rotation_rad'],
                            before=v['Q_new']['short']+v['Q_new']['long'],
                            fixed=u['Q_after']['short']+u['Q_after']['long'],
                            tpl=v['Q_after']['short']+v['Q_after']['long']))
    out['switch']=dict(pairs=len(paired),n=len(with_switch),same_start=total(initial,'same_state'),
       changed_motion=total(initial,'motion_diff'),before_bad_bonds=total(initial,'before'),
       fixed_next_bad=total(initial,'fixed'),template_next_bad=total(initial,'tpl'),
       time_histogram=Counter(v['k'] for v in initial),
       rms_all=stats(b['vs_fixed_rms_A'] for a,b in paired),
       rms_switch=stats(b['vs_fixed_rms_A'] for a,b in with_switch),
       diff_no_input_change=sum(a['terminal_sha']!=b['terminal_sha'] for a,b in paired if b['first_input_divergence_k'] is None))
    lengths=[[x for pair in paired for x in json.loads(pair[i]['E0_lengths_A'])] for i in [0,1]]
    out['E0_distance']={k:stats(v) for k,v in zip(['fixed','tpl','absolute_change'],lengths+[np.abs(np.subtract(*lengths))])}
    out['E0_distance']['violation_pairs']={a:{k:total(g[a],'restricted_'+k) for k in ['short','long','hard_overlaps','pocket_clashes','nonbond_clashes']} for a in (FIX,TPL)}
    out['last_to_restricted']={}
    for i,arm in enumerate([FIX,TPL]):
        out['last_to_restricted'][arm]=dict(
            changed=sum(group[i]['last_assignment']!=group[i]['restricted_assignment'] for group in paired),
            gain=sum(group[i]['restricted_success']>group[i]['last_success'] for group in paired),
            loss=sum(group[i]['restricted_success']<group[i]['last_success'] for group in paired))
    out['failure_breakdown']={}
    for a,b in pairs:
        for x,y in ((a,b),(b,a)):
            lost=[l for l,r in zip(g[x],g[y]) if r['success'] and not l['success']]
            finished=[z for z in lost if z['status']=='ok']
            out['failure_breakdown'][x+'_loses_to_'+y]=dict(n=len(lost),abort=len(lost)-len(finished),
                **{k:sum(not z[k] for z in finished) for k in ('connected','geometry','collision_ok','region_ok')},
                **{k:sum(z[k]>0 for z in finished) for k in ('bad_length','bad_direction','pocket_clashes','nonbond_clashes')})
    out['dynamic_switch']={}
    for name in ('endpoint_changed','same_endpoints','aborted'):
        pairs1=[(a,b) for a,b in zip(t,d) if ('aborted' if b['status']!='ok' else 'endpoint_changed' if b['endpoint_refreshes'] else 'same_endpoints')==name]
        out['dynamic_switch'][name]=dict(n=len(pairs1),tpl=sum(a['success'] for a,b in pairs1),dynamic=sum(b['success'] for a,b in pairs1),
            win=sum(b['success']>a['success'] for a,b in pairs1),loss=sum(b['success']<a['success'] for a,b in pairs1))
    out['dynamic_endpoint_counts']={}
    for k in [0,2,4,6,8,10,12,14,16,17]:
        x=[ev[ident(r)][k] for r in d if r['status']=='ok']
        tp,fp,fn=(total(x,j) for j in ('tp','fp','fn'))
        out['dynamic_endpoint_counts'][k]=dict(n=len(x),tp=tp,fp=fp,fn=fn,F1=ratio(2*tp,2*tp+fp+fn),
             empty=sum(not r['selected'] for r in x))
    return out

def collect():
    data=[];records=[];history=[]
    for row in db(O/'INPUT_MANIFEST.csv'):
        i=int(row['id'])
        for seed in cfg['seeds']:
            name=jobid(i,seed)
            path=O/'shards'/(name+'.json')
            obj=read(path)
            group=obj['results']
            assert [r['arm'] for r in group]==cfg['arms']
            assert len({r['initial_sha'] for r in group})==len({r['K0_hash'] for r in group})==1
            geom=history_geometry(name,paired_xyz(name,group))
            hist=read(BASE/'shards'/(name+'.json'))
            for v in group:
                arm=v['arm']
                ev=[x for x in obj['trace'] if x['arm']==arm]
                if v['E0_status']=='build_failed':
                    # E0 was selected even if the first construction failed.
                    v['E0_status']='single' if v['N']==1 else 'no_condition' if not v['E0_n'] else 'connected' if ev[0]['components']==1 else 'partial'
                v['abort_search_nodes']=ev[-1].get('search_nodes',0) if ev[-1].get('aborted') else 0
                v['search_nodes']+=v['abort_search_nodes']
                updates=[e for e in ev if e.get('k') and e.get('refreshed')]
                v['endpoint_tp_gain']=sum(max(0,e['tp']-ev[e['k']-1]['tp']) for e in updates)
                v['endpoint_tp_loss']=sum(max(0,ev[e['k']-1]['tp']-e['tp']) for e in updates)
                v['budget_seen_better']=sum(e['rematch']['limited'] and e['rematch']['best_seen']>e['rematch']['old_score'] for e in updates if 'rematch' in e)
                if v['status']!='ok':
                    v.update(pred=0,tp=0,fp=0,fn=v['truth'],correct_type=0,edge_F1=0 if v['truth'] else None)
                if arm in (FIX,DYN):
                    old=next(x for x in hist['results'] if x['arm']==arm)
                    history.append(compare_previous(v,old,ev,[x for x in hist['trace'] if x['arm']==arm]) | geom[arm])
            records+=obj['trace'];data+=group
    assert len(data)==666 and Counter(map(ident,data))==Counter(map(ident,db(O/'TASKS.csv')))
    write(O/'PER_TRAJECTORY_RESULTS.csv',data)
    write(O/'SUMMARY.csv',list(aggregate(data)))
    save(O/'MECHANISM.json',mechanism(data,records))
    write(O/'HISTORY_COMPARISON.csv',history)
    write(O/'REFRESH_EFFECTS.csv',intervention(records))
    with (O/'CONDITION_TRACE.jsonl').open('w') as f:
        for ev in records:f.write(json.dumps(ev,separators=(',',':'),allow_nan=False)+'\n')
    return data

def verify():
    from verify_results import validate
    verdict=validate()
    save(O/'checks/FINAL_VERIFY.json',verdict)
    print(json.dumps(verdict,ensure_ascii=False))

if __name__=='__main__':
    if sys.argv[1]=='report':
        tic=time.monotonic()
        rows=collect()
        from examples import examples
        print('Paired examples',examples(rows))
        print('Offline seconds before verification',time.monotonic()-tic)
    elif sys.argv[1]!='verify':
        raise ValueError('report or verify')
    verify()
