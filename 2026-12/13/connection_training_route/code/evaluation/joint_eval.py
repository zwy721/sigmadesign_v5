"""Prediction on fixed geometry. Scores from both trainable heads are recomputed at each evaluation."""
from collections import Counter
from types import SimpleNamespace
import csv,time
import numpy as np
import torch
from scipy.special import expit
from cohort import CAL,OLD,pinned
from common import read_json as read,write_json as write,sha,layout_hash,tensors_hash,content_hash,save_pt,load_pt,write_table
from diagnose import checked,PRE,FIX,check_protocol
from capture_frozen import input_only
from sigmadesign.joint.runtime import seed_all
from capture import score_heads
from choose import problems,pack
from logit_d import decode
from evaluate import project
from probe import entropy
from sigmadesign5.connection_input import (HPARAMS,Data,get_global_interaction_graph,Observation,supervision)
from sigmadesign5.evaluation import precision_recall_curve

LEVELS=('low','medium','high')
SETS=('calibration_check','diagnostic')
def mode(enc,dec,train):
    enc.eval()
    dec.train(train)
    assert not any(m.training for m in enc.modules())
    assert all(m.training==train for m in dec.modules())
    assert all(not p.requires_grad and p.grad is None for p in enc.parameters())

def observation(r,ds,layouts,tm):
    inputs=input_only(ds,r['id'])
    assert content_hash(inputs)==r['inputs']
    keys=tuple(f['body'] for f in inputs['fragments'])
    l=layouts.get(keys)
    assert keys==tuple(r['keys']) and layout_hash(l)==r['layout'] and len(l.pairs)==r['n']
    pocket,_=ds.pocket(inputs)
    if r['split']=='diagnostic':
        fp=PRE/'fixed'/f"{r['id']:03d}_{r['noise']}.pt"
        assert tm['artifacts'][str(fp.relative_to(PRE.parent))]==r['fixed_sha256']
        x=load_pt(checked(fp,r['fixed_sha256']))
        core,tips,xyz=x['pos'],x['tips'],x['pocket']
        graph=SimpleNamespace(x=pocket.graph['x'])
        h=x['features']
        assert tensors_hash(h)==r['features']
    else:
        # Only the three coordinate tensors enter the model. No cached logits or old context.
        stored=load_pt(checked(CAL/r['file'],r['sha256']))
        core,tips,xyz=stored['core'],stored['tips'],stored['pocket']
        del stored
        ligand=dict(pos=core,x=l.x,edge_index=l.edge,edge_attr=l.attr,
            edge_entity=torch.full((l.edge.shape[1],),HPARAMS.get_edge_idx('ligand_bonds')),
            node_entity=torch.full((len(core),),HPARAMS.get_node_idx('ligand_atom')),
            mask=torch.ones(len(core),dtype=torch.bool),frag_counter=l.atom_fragment,
            frag_atom_idx=torch.arange(len(core)),frag_idx_map=l.atom_fragment)
        graph=Data(**get_global_interaction_graph(pocket.graph,ligand))
        h=None
    assert torch.equal(xyz,pocket.xyz) and tensors_hash(xyz,core,tips)==r['geometry']
    return Observation(l,graph,core,tips,xyz,torch.tensor(r['t'])),h

@torch.no_grad()
def predict(out,folder,step,records,train,test,layouts,tm,enc,dec,progress):
    mode(enc,dec,False)
    policy=check_protocol()
    assert (policy['threshold'],policy['per_conflict_nodes'],policy['per_input_nodes'])==(.5,4096,32768)
    cache=out/'encoder_only'
    cache.mkdir(exist_ok=True)
    old=read(out/'encoder_index.json') if (out/'encoder_index.json').exists() else {}
    assert old or step==0
    result=[]
    tensors={}
    hashes={}
    start=time.monotonic()
    for j,r in enumerate(records,1):
        tag=f"{r['split']}_{r['id']}_{r['noise']}"
        row=dict(split=r['split'],id=r['id'],noise=r['noise'],status=r['status'],tag=tag,choice=None)
        result.append(row)
        if not r['n']:continue
        obs,h=observation(r,test if r['split']=='diagnostic' else train,layouts,tm)
        if h is None:
            fp=cache/(tag+'.pt')
            if old:h=load_pt(checked(fp,old[tag]['file']))
            else:
                # Even in eval, init_edge_rot_mat calls torch.rand_like on device.
                # Use the original per-observation seed before computing its scalar tap.
                # Only the original, stored geometry enters this forward.
                seed_all(r['seed'])
                h,=enc([obs])
                h=h.cpu().contiguous().clone()
                save_pt(fp,h)
            hashes[tag]=dict(file=sha(fp),features=tensors_hash(h))
        else:hashes[tag]=dict(file=r['fixed_sha256'],features=tensors_hash(h))
        if old:assert hashes[tag]==old[tag]
        torch.use_deterministic_algorithms(True)
        try:
            values=score_heads(dec,obs,[h.cuda()])
        finally:torch.use_deterministic_algorithms(False)
        b=values['bond_logits'].double()
        s=(b[:,1]-b[:,0]).numpy()
        z=values['templates']
        assert len(z)==r['n_templates'] and np.isfinite(s).all()
        p=next(problems(obs.layout,dict(scores=s,pre=z),dict(threshold=0.)))
        t=time.perf_counter()
        answer=decode(p,policy)
        ms=1000*(time.perf_counter()-t)
        choice=pack(obs.layout,p,answer,[ms])
        assert all(ev['nodes']<=4096 for ev in choice['events'])
        row.update(choice=choice,thresholded=p.order,template_hash=tensors_hash(z))
        tensors[tag]=dict(bond=values['bond_logits'],templates=z)
        if j%25==0:progress(evaluation_inputs=j)
        if j%100==0:print('fixed inputs',j,round(time.monotonic()-start,1),flush=True)
    assert len(hashes)==len(tensors)==603 and len(result)==684
    if not old:write(out/'encoder_index.json',hashes)
    else:assert old==hashes
    save_pt(folder/'scores.pt',tensors)
    write(folder/'predictions.json',result)
    lock=dict(step=step,score_sha256=sha(folder/'scores.pt'),prediction_sha256=sha(folder/'predictions.json'),
        encoder_sha256=sha(out/'encoder_index.json'),input_sha256=sha(out/'evaluation_inputs.json'),
        forward_select_s=time.monotonic()-start)
    write(folder/'sealed.json',lock)
    print('sealed before labels',lock,flush=True)
    return lock

def counts(tp,fp,n):
    return dict(tp=tp,fp=fp,fn=n-tp,precision=tp/(tp+fp) if tp+fp else None,recall=tp/n,f1=2*tp/(n+tp+fp))
def avg(rows,k):
    v=[r[k] for r in rows if r[k] is not None]
    return float(np.mean(v)) if v else None

def measure(out,folder,step,records,train,test,layouts,lock):
    preds=read(checked(folder/'predictions.json',lock['prediction_sha256']))
    tensors=load_pt(checked(folder/'scores.pt',lock['score_sha256']))
    assert lock['input_sha256']==sha(out/'evaluation_inputs.json')
    sources={}
    with (FIX/'label_before_after.csv').open() as f:
        for v in csv.DictReader(f):
            if v['split'] in ('train','test'):sources[v['split'],int(v['id'])]=v
    stats=[]
    cases=[]
    trows=[]
    scope=[]
    if step:
        zero=read(out/'eval_000000.json')
        prior={(v['split'],v['noise'],v['id']):v for v in zero['cases']}
    for split in SETS:
        diag=split=='diagnostic'
        ds=test if diag else train
        for noise in LEVELS:
            start=len(cases)
            first=len(trows)
            prob=[]
            y=[]
            for r,a in zip(records,preds,strict=True):
                if (r['split'],r['noise'])!=(split,noise):continue
                i=r['id']
                assert (a['id'],a['split'],a['noise'],a['status'])==(i,split,noise,r['status'])
                m=sources['test' if diag else 'train',i]
                n=int(m['singles'])
                supported=m['supervised_joint']=='1'
                info=dict(joint_phase_step=step,split=split,noise=noise,id=i)
                labels=[]
                scores=np.array([],dtype=float)
                layout=None
                if r['n']:
                    item=ds[i]
                    assert content_hash(item['inputs'])==r['inputs']
                    layout=layouts.get(tuple(r['keys']))
                    assert layout_hash(layout)==r['layout']
                    lab,signals=supervision(layout,item['targets'])
                    assert len(signals)==int(m['valid'])
                    labels=(lab>0).tolist()
                    vals=tensors[a['tag']]
                    b=vals['bond'].double()
                    scores=(b[:,1]-b[:,0]).numpy()
                    assert tensors_hash(vals['templates'])==a['template_hash']
                    chunks=vals['templates'].split([len(v) for v in layout.options])
                    assert a['thresholded']==np.flatnonzero(scores>=0)[np.argsort(-scores[scores>=0],kind='stable')].tolist()
                    for e,t in signals.items():
                        z=chunks[e]
                        ix=int(z.argmax())
                        ok=bool(t.mask[ix])
                        cost=excess=None
                        if ok:
                            cost=float(t.cost[int(t.mask[:ix].sum())])
                            excess=cost-float(t.cost.min())
                        ce=float(t.loss(z))
                        h=entropy(t)
                        assert np.isfinite([ce,h]).all()
                        trows.append(dict(**info,edge=e,U=len(z),K=len(t.cost),top1=ix,in_K=int(ok),
                            ce=ce,h=h,kl=ce-h,cost_A=cost,excess_A=excess))
                        scope.append([split,noise,i,e,len(z),tensors_hash(t.mask,t.cost)])
                hist=dict(truth=labels,scores=expit(scores).tolist(),status=r['status'],singles=n,layout=r.get('layout'))
                decision=project(layout,hist,a['choice'])
                y.extend(labels)
                prob.extend(scores.tolist())
                raw=set(np.flatnonzero(scores>=0).tolist())
                chosen=set(decision['selected'])
                pos={e for e,v in enumerate(labels) if v}
                ev=decision['events']
                row=dict(**info,status=r['status'],singles=n,positive=sorted(pos),candidates=len(labels),
                    supported=int(supported),raw=sorted(raw),D=sorted(chosen),exact=decision['exact'],
                    decode_ms=decision['ms'],conflicts=ev['conflicts'],limited=ev['limited'],nodes=ev['nodes'],
                    accepted=ev['success'],raw_tp=len(raw&pos),raw_fp=len(raw-pos),D_tp=decision['tp'],D_fp=decision['fp'])
                old=prior[split,noise,i] if step else row
                assert old['positive']==row['positive'] and old['supported']==row['supported']
                row['delta_exact']=row['exact']-old['exact']
                for k in ('raw','D'):
                    gain=set(row[k])-set(old[k])
                    lost=set(old[k])-set(row[k])
                    for name,vals in [('added_tp',gain&pos),('lost_tp',lost&pos),('added_fp',gain-pos),('lost_fp',lost-pos)]:
                        row[k+'_'+name]=sorted(vals)
                cases.append(row)
            rows=cases[start:]
            templates=trows[first:]
            n=sum(v['singles'] for v in rows)
            full=sum(v['supported'] for v in rows)
            nonempty=sum(bool(v['singles']) for v in rows)
            assert (len(rows),n,sum(y),full,nonempty,len(templates))==((100,353,258,56,94,257) if diag else (128,531,531,128,128,531))
            _,ap,_=precision_recall_curve(np.array(y,dtype=bool),np.array(prob),n-sum(y))
            v=dict(joint_phase_step=step,split=split,noise=noise,total=len(rows),nonempty_n=nonempty,support_n=full,
                truth_n=n,candidates=len(y),positive=sum(y),missing=n-sum(y),ap=ap,exact=sum(q['exact'] for q in rows),
                nonempty=sum(q['exact'] for q in rows if q['singles']),supported=sum(q['exact'] for q in rows if q['supported']),
                gained=[q['id'] for q in rows if q['delta_exact']==1],lost=[q['id'] for q in rows if q['delta_exact']==-1],
                unavailable=sum(q['status']=='input_unavailable' for q in rows),empty=sum(q['status']=='no_candidates' for q in rows),
                decode_s=sum(q['decode_ms'] or 0 for q in rows)/1000,limited_inputs=sum(q['limited']>0 for q in rows),
                template_n=len(templates),multi=sum(q['U']>1 for q in templates),top1_in_K=sum(q['in_K'] for q in templates),
                top1_rate=avg(templates,'in_K'),ce=avg(templates,'ce'),h=avg(templates,'h'),kl=avg(templates,'kl'),
                cost_A=avg(templates,'cost_A'),excess_A=avg(templates,'excess_A'))
            for k in ['conflicts','nodes','limited','accepted']:v[k]=sum(q[k] for q in rows)
            for method in ('raw','D'):
                tp,fp=[sum(q[method+'_'+k] for q in rows) for k in ('tp','fp')]
                v.update({method+'_'+k:x for k,x in counts(tp,fp,n).items()})
                for k in ('added_tp','lost_tp','added_fp','lost_fp'):
                    name=method+'_'+k
                    v[name]=sum(len(q[name]) for q in rows)
            stats.append(v)
            print('metric',step,split,noise,v['ap'],v['D_tp'],v['D_fp'],v['nonempty'],v['kl'],flush=True)
    if step:assert content_hash(scope)==zero['supervision_sha256']
    else:
        write(out/'fixed_template_scope.json',scope)
        prior_results=read(pinned('RESULTS.json'))
        history={(v['split'],v['noise']):v for v in prior_results['metrics'] if v['arm']=='C'}
        comparison=[]
        for v in stats:
            old=history[v['split'],v['noise']]
            fields=['raw_tp','raw_fp','D_tp','D_fp','exact','nonempty','supported','candidates','positive']
            diff={k:v[k]-old[k] for k in fields}
            comparison.append(dict(split=v['split'],noise=v['noise'],differences=diff,ap_delta=v['ap']-old['ap']))
        write(out/'baseline_comparison.json',comparison)
        assert all(not any(r['differences'].values()) and abs(r['ap_delta'])<1e-6 for r in comparison),comparison
    write_table(folder/'TEMPLATES.csv',trows)
    return dict(step=step,metrics=stats,cases=cases,supervision_sha256=content_hash(scope),sealed=lock)
