"""Evaluation-side processing and dedicated truth endpoint provider for ORACLE_NATIVE."""
from trajectory import *
import assess
def oracle(i):
    s=sample(i);keys,truth=assess.reference(i)
    assert tuple(keys)==s.keys
    return select(s,oracle_pairs=truth)
def clean(obj):
    if isinstance(obj,dict):return {str(k):clean(v) for k,v in obj.items()}
    if isinstance(obj,list):return [clean(x) for x in obj]
    if torch.is_tensor(obj):return obj.tolist()
    if isinstance(obj,np.generic):return obj.item()
    return obj
def store_json(path,obj):
    tmp=path.with_suffix('.json.tmp');save(tmp,clean(obj));tmp.replace(path)
def init_post():setup(net=False)
def header(i,seed,arm):
    r=rows[i];return dict(split=r['split'],id=i,seed=seed,arm=arm,N=int(r['N']),Nbin=r['Nbin'],parent=r['parent'],seen=int(r['seen']),mono=int(r['mono']),low_rank=int(r['low_rank']),
       status='unfinished',success=0,error='',readout='condition_only' if arm=='ORACLE_NATIVE' else 'terminal_D')
def avg(a,k):
    vals=[v[k] for v in a if v.get(k) is not None]
    return float(np.mean(vals)) if vals else None
def change(old,new):
    x=set(new)-set(old);y=set(old)-set(new);z=set(old)&set(new)
    return dict(added=len(x),removed=len(y),replaced=min(len(x),len(y)),
                swaps=sum(old[e]!=new[e] for e in z),jaccard=len(z)/len(set(new)|set(old)) if new or old else 1.)
def evaluate_one(r):
    tic=time.perf_counter();i=r['i'];v=header(i,r['seed'],r['arm'])
    v.update(initial_sha=r['init'],first_sha=r['first'],NFE=r['nfe'],head_calls=r['heads'],connector_backbone=r['connector_nfe'],
             noise_sha=hashlib.sha256(str(r['noise']).encode()).hexdigest(),sampling_s=r['clock'])
    trace=[]
    try:
        if r['error']:
            v.update(status=r['status'],error=r['error']);return v,trace
        v['status']='evaluation_error'
        s=sample(i);truth=assess.reference(i)[1]
        pred=r['arm']!='ORACLE_NATIVE';last=r['last']
        pos={e for e,p in enumerate(s.atoms.tolist()) if tuple(p) in truth}
        v.update(candidate_pairs=len(s.atoms),support_components=components(s,range(len(s.atoms))),
                 truth_n=len(truth),supported=len(pos),terminal_sha=hash_t(r['T'],r['R']),last=json.dumps(last))
        def add_eval(event,sel,score=None,ztop=None):
            event.update(tp=len(pos&sel.keys()),fp=len(sel.keys()-pos),missing=len(truth)-len(pos&sel.keys()))
            if score is not None:
                event.update(above_half=int((score>=0).sum()),true_positive_threshold=sum(float(score[e])>=0 for e in pos),
                    true_score=float(score[sorted(pos)].mean()) if pos else None,
                    highest_template_on_true=float(ztop[sorted(pos)].mean()) if pos else None,
                    truth_prob=float(score[sorted(pos)].sigmoid().mean()) if pos else None,
                    truth_max_template_logits={e:float(ztop[e]) for e in pos},
                    selected_pair_logits={e:float(score[e]) for e in sel})
        prev=None;corr=lost=newwrong=fixedwrong=0
        switched=[]
        for raw in r['trace']:
            a=raw.copy();sel=a['selected']
            b=a.pop('condition').copy()
            b['condition_count']=b.pop('selected')
            logits=b.pop('pair_logit',None);ztop=b.pop('template_top',None)
            a.update(b);a.update(id=i,arm=r['arm'],seed=r['seed'],split=v['split'])
            if pred:
                add_eval(a,sel,logits,ztop)
                if a['refreshed'] and prev is not None:
                    ch=change(prev,sel);switched.append(ch);a.update(ch)
                    plus=sel.keys()-prev.keys();minus=prev.keys()-sel.keys()
                    corr+=len(plus&pos);lost+=len(minus&pos)
                    newwrong+=len(plus-pos);fixedwrong+=len(minus-pos)
                prev=sel
            trace.append(a)
        v['status']='decode_error'
        if pred:
            t=time.perf_counter();sel,limited,passed=assess.final(s,r['logits'])
            v.update(decode_s=time.perf_counter()-t,limited=limited,threshold_pass=passed)
        else:sel=last;v['decode_s']=0.
        v['status']='geometry_error'
        obs=pose(s,r['T'],r['R'],17)
        q=assess.quality(s,r['T'],r['R'],sel,obs)
        q0=assess.quality(s,r['T'],r['R'],last,obs)
        v.update({f'last_{k}':val for k,val in q0.items()})
        v.update(q);v.update(output=json.dumps(sel),output_n=len(sel),last_n=len(last),graph_changed=int(set(sel)!=set(last)),
            assignment_changed=int(sel!=last),all_atoms=int(len(s.f)==s.mol.GetNumAtoms()),
            final_bad='|'.join(k for k in ['valid','connected','geometry','collision_ok','region_ok'] if not q[k]))
        v.update({'readout_'+k:x for k,x in change(last,sel).items()})
        v['status']='evaluation_error'
        if pred:
            v.update(assess.compare(s,sel,q))
            v.update({'last_'+k:value for k,value in assess.compare(s,last,q0).items()})
        else:
            v.update(oracle_complete=int(len(last)==len(truth)),unrepresented=len(truth)-len(last))
        startv,endv=trace[0],trace[-1]
        for a in ['dummy','dummy_active','virtual','anchor',*names,'translation_A','rotation_rad','bond_mae_A','dummy_mae_A','tri_mae_A']:
            v['mean_'+a]=avg(trace,a)
        for a in ['bond_mae_A','dummy_mae_A','tri_mae_A']:
            delta=[z['post_same_edges'][a]-z[a] for z in trace if z[a] is not None]
            v['same_'+a+'_change']=float(np.mean(delta)) if delta else None
            v['same_'+a+'_steps']=len(delta)
        v.update(first_n=startv['condition_count'],first_connected=int(startv['components']==1),
            first_status=startv['status'],last_status=endv['status'],
            connected_steps=sum(z['components']==1 for z in trace),
            empty_steps=sum(z['condition_count']==0 for z in trace),
            partial_steps=sum(z['status']=='partial' for z in trace),
            masked_steps=sum(z['dummy_active']<z['dummy'] for z in trace),
            incompatible_steps=sum('incompatible' in z['rejections'] for z in trace),
            budget_steps=sum('budget' in z['rejections'] for z in trace),
            actual_refreshes=sum(z['refreshed'] for z in trace),
            weak_steps=sum(z['weak_edges']>0 for z in trace))
        if pred:
            v.update(added_true=corr,lost_true=lost,added_wrong=newwrong,removed_wrong=fixedwrong,
                stability=avg(switched,'jaccard'),first_tp=startv['tp'],last_condition_tp=endv['tp'],
                first_truth_prob=startv['truth_prob'],last_condition_truth_prob=endv['truth_prob'],
                wrong_survived=len((set(trace[0]['selected'])&set(last))-pos),
                first_template_logit=startv['highest_template_on_true'],last_template_logit=endv['highest_template_on_true'])
            for k in ('added','removed','replaced','swaps'):v[k]=sum(z[k] for z in switched)
        ev=dict(id=i,seed=r['seed'],arm=r['arm'],split=v['split'],k=17,readout=v['readout'],selected=sel,
                before=last,geometry=q,geometry_last=q0)
        if pred:
            z=r['logits']['z'];top=torch.tensor([x.max() for x in z.split(s.count)]) if len(z) else z
            add_eval(ev,sel,r['logits']['diff'],top)
            v.update(terminal_truth_prob=ev['truth_prob'],terminal_template_logit=ev['highest_template_on_true'])
            ev['selected_templates']={e:float(z[int(s.off[e])+k]) for e,k in sel.items()}
        trace.append(ev);v['status']='ok'
    except Exception:
        v.update(success=0,error=traceback.format_exc())
    finally:v['total_s']=r['clock']+time.perf_counter()-tic
    return v,trace

def post(paths):
    fp,jp=paths
    raw=load(fp)
    data=[];events=[]
    for r in raw:
        v,tr=evaluate_one(r);data.append(v);events.extend(tr)
    if all(v['status']=='ok' for v in data):
        assert len({v['initial_sha'] for v in data})==len({v['noise_sha'] for v in data})==1
        assert data[1]['first_sha']==data[2]['first_sha']
        assert all(v['NFE']==17 for v in data)
        assert raw[1]['trace'][2]['state']==raw[2]['trace'][2]['state']
    store_json(jp,dict(results=data,trace=events))
    return [(v['status'],v['error'][-300:]) for v in data if v['status']!='ok']
