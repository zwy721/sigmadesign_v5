"""Post-inference only. The reference, parent and feasibility labels enter here."""
from rollout import *
from postprocess import store_json,clean,init_post,header,change
import assess

@lru_cache(10)
def labels(i):
    z=load(assess.audit/'layouts'/f'{i}.pt')
    s=sample(i)
    assert tuple(z['keys'])==s.keys and torch.equal(z['pairs'],s.l.pairs)
    ref=assess.reference(i)[1]
    true={e for e,p in enumerate(s.atoms.tolist()) if tuple(p) in ref}
    assert true==set(z['positive'])
    return (ref,true,int(z['witness'] is not None and len(z['links'])==len(z['domains'])))

def endpoint_stats(edges,pos,truth):
    tp=len(set(edges)&pos)
    return dict(tp=tp,fp=len(edges)-tp,fn=len(truth)-tp,
                f1=2*tp/(len(edges)+len(truth)) if edges or truth else None)

def qfinal(s,r,sel,ob):
    q=assess.quality(s,r['T'],r['R'],sel,ob)
    q.update(output_n=len(sel),all_atoms=int(len(s.f)==s.mol.GetNumAtoms()==len(ob.core_pos)),
             assignment=json.dumps(sel,sort_keys=True),endpoint_hash=endpoint_hash(physical_edges(s,sel)),assignment_hash=graph_id(sel),
             absolute_pass=int(bool(sel) and q['long']==q['short']==0),
             raw_bonds_ok=int(bool(sel) and q['long']==q['short']==0 and q['rigid'] and q['collision_ok'] and q['region_ok'] and q['valid'] and q['connected']))
    q['success']=int(q['success'] and q['all_atoms'] and (bool(sel) or s.n==1))
    q['reasons']='|'.join(k for k in ('valid','all_atoms','connected','geometry','collision_ok','region_ok') if not q[k])
    return q

def add_fields(v,prefix,q):
    for k,value in q.items():v[prefix+k]=value

def evaluate(r):
    tic=clock();i,seed,arm=r['i'],r['seed'],r['arm']
    meta=dict(id=i,seed=seed,arm=arm,split=rows[i]['split'])
    s=sample(i)
    truth,pos,full=labels(i)
    v=header(i,seed,arm)
    v.update(full_joint_reference=full,truth=len(truth),supported=len(pos),initial_sha=r['init'],first_sha=r['first'],
             noise_sha=hashlib.sha256(str(r['noise']).encode()).hexdigest(),NFE=r['nfe'],head_calls=r['heads'],
             connector_backbone=r['connector_nfe'],sampling_s=r['clock'],pose_s=r['pose_s'],search_s=r['search_s'],
             build_s=r['build_s'],predict_s=r['predict_s'],last_success=0,
             restricted_success=0 if arm in (FIX,TPL) else None,
             K0_success=0 if arm in (FIX,TPL) else None)
    e0,k0=r['e0'],r['k0']
    ehash=endpoint_hash(e0)
    initial=endpoint_stats(k0,pos,truth)
    v.update(E0=json.dumps(e0),K0=json.dumps(k0,sort_keys=True),E0_hash=ehash,K0_hash=graph_id(k0),E0_n=len(e0),
             E0_options=sum(s.count[e] for e in k0),E0_multiple=sum(s.count[e]>1 for e in k0),
             E0_status=r['trace'][0]['status'] if r['trace'] else 'build_failed')
    add_fields(v,'E0_',initial)
    events=[];prev=k0;hist={e:[k] for e,k in k0.items()}
    cnt=Counter()
    for row in r['trace']:
        x={**meta,**row}
        sel=x['selected']
        stats=endpoint_stats(sel,pos,truth)
        if arm!=DYN:
            assert ehash==x['endpoint_hash'] and initial==stats
        if arm==FIX:assert sel==k0
        x.update(E0_hash=ehash,K0_hash=v['K0_hash'],**stats)
        if x['refreshed']:
            assert x['reset_A']==0
            if x['k']:
                cnt['refreshes']+=1
                assert x['old']==prev
                ch=change(prev,sel)
                x.update(ch)
                cnt['template_refreshes']+=int(ch['swaps']>0)
                cnt['endpoint_refreshes']+=int(ch['added']+ch['removed']>0)
                cnt['changed_inputs']+=int(x['input_changed'])
                cnt['changed_assignments']+=int(sel!=prev)
                for name in ('swaps','added','removed','replaced'):cnt[name]+=ch[name]
                for e,new in sel.items():
                    if e not in prev:
                        hist[e]=[new]
                    elif new!=prev[e]:
                        cnt['reversals']+=int(len(hist[e])>=2 and hist[e][-2]==new)
                        cnt['returns']+=int(new in hist[e])
                        hist[e].append(new)
                if arm==TPL:
                    info=x['rematch']
                    assert info['old_score']==x['score_old'] and info['new_score']==x['score_new']
                    assert info['gain']>=0 and (info['gain']>0 or prev==sel)
                    cnt[info['reason']]+=1
                    cnt['rematch_nodes']+=info['nodes']
                    cnt['rematch_gain']+=info['gain']
            cnt['search_nodes']+=x['search_nodes']
        prev=sel
        events.append(x)
    for name in ('refreshes','template_refreshes','endpoint_refreshes','changed_inputs','changed_assignments',
                 'swaps','added','removed','replaced','reversals','returns','improved','no_improvement',
                 'budget_keep','empty','rematch_nodes','rematch_gain','search_nodes'):
        v[name]=cnt[name]
    v.update(ever_updated=int(cnt['template_refreshes']>0),empty_steps=sum(not x['selected'] for x in events))
    if r['error']:
        v.update(status=r['status'],error=r['error'],failure_step=r['nfe'],total_s=r['clock']+clock()-tic)
        events.append({**meta,**r['failure'],'k':r['nfe'],'aborted':True,'status':v['status'],'error':r['error'].splitlines()[-1],
                       'E0_hash':ehash,'K0_hash':v['K0_hash']})
        return v,events
    assert len(events)==17 and r['last']==prev
    assert r['heads']==((2 if arm==FIX else 10) if len(s.atoms) else 0)
    ob=pose(s,r['T'],r['R'],17)
    v.update(terminal_sha=hash_t(r['T'],r['R']),xyz_sha=hash_t(ob.core_pos),status='ok')
    t0=clock()
    sel,limited,passed=assess.final(s,r['logits'])
    v.update(decode_s=clock()-t0,decoder_limited=limited,threshold_pass=passed)
    q=qfinal(s,r,sel,ob)
    qlast=qfinal(s,r,prev,ob)
    for prefix,g,quality in [('',sel,q),('last_',prev,qlast)]:
        add_fields(v,prefix,quality)
        add_fields(v,prefix,assess.compare(s,g,quality))
    v.update(output=q['assignment'],last=qlast['assignment'],
             readout_change='endpoints' if set(sel)!=set(prev) else 'template_only' if sel!=prev else 'unchanged',
             readout_gain=int(q['success']>qlast['success']),readout_loss=int(q['success']<qlast['success']))
    ev=dict(**meta,k=17,E0_hash=ehash,K0_hash=v['K0_hash'],selected=sel,last=prev,readout_change=v['readout_change'],
            free=q,last_metrics=qlast,state=v['terminal_sha'],**endpoint_stats(sel,pos,truth))
    if arm in (FIX,TPL):
        z=[z.numpy() for z in r['logits']['z'].split(s.count)] if len(s.atoms) else []
        t0=clock()
        chosen,score=rematch_fixed_edges(s,e0,z,k0,pol)
        v.update(restricted_search_s=clock()-t0,restricted_nodes=score['nodes'],restricted_reason=score['reason'])
        qr=qfinal(s,r,chosen,ob)
        q0=qfinal(s,r,k0,ob)
        for k in ('short','long','bond_lengths_A','absolute_pass','nonbond_clashes','hard_overlaps','pocket_clashes',
                  'collision_ok','region_ok','min_pocket_A','min_nonbond_A','connected','valid','raw_bonds_ok','endpoint_hash'):
            assert qr[k]==q0[k]==qlast[k],k
        add_fields(v,'restricted_',qr);add_fields(v,'K0_',q0)
        if arm==FIX:assert q0==qlast
        ev.update(restricted=qr,restricted_selection=chosen,restricted_search=score,initial_template_metrics=q0)
    events.append(ev)
    v['total_s']=r['clock']+clock()-tic
    return v,events

def post(paths):
    fp,jp=paths
    raw=load(fp)
    data=[];events=[]
    for r in raw:
        v,tr=evaluate(r);data.append(v);events.extend(tr)
    assert len({v['initial_sha'] for v in data})==len({v['first_sha'] for v in data})==1
    assert len({v['E0_hash'] for v in data})==len({v['K0_hash'] for v in data})==1
    if raw[0]['trace']:
        for k in (0,1):
            assert len({r['trace'][k]['next_state'] for r in raw})==1
    else:assert all(v['status']=='condition_error' for v in data)
    store_json(jp,dict(results=data,trace=events))
    return [(v['status'],v['error'][-220:]) for v in data if v['status']!='ok']
