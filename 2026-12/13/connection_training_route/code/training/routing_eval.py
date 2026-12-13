import csv,time,math,json
from collections import Counter,defaultdict
import numpy as np
import torch
import joint_eval as je
from common import sha,load_pt,write_table,layout_hash,save_pt,content_hash,tensors_hash
from report import read,write,table
from choose import problems,pack
from logit_d import decode,occupancy
from joint import mode,rng,restore,supervision
from evaluate import project
from scipy.special import expit

def competitors(l,pos):
    # A true edge's complete orbit under permutations of identical fragments and
    # chemical automorphisms. Each single image extends to a whole graph mapping.
    orbit=[]
    for f,j in l.ends:
        b=l.bodies[f]
        orbit.append((b['key'],int(b['permutations'][:,int(b['site'][j])].min())))
    pairs=l.pairs.tolist()
    tags=[tuple(sorted((orbit[u],orbit[v]))) for u,v in pairs]
    groups=defaultdict(set)
    for j,t in enumerate(tags):groups[t].add(j)
    protected={tags[j] for j in pos}
    wrong=defaultdict(list)
    for j,(u,v) in enumerate(pairs):
        if tags[j] not in protected:
            wrong[u].append(j)
            wrong[v].append(j)
    out={}
    for j in pos:
        out[j]=[]
        for site in pairs[j]:
            f,q=l.ends[site]
            b=l.bodies[f]
            lo,hi=b['offsets'][q:q+2]
            rows=[{d for d in r if lo<=d<hi} for r in b['patterns']]
            rows=[r for r in rows if len(r)>1]
            if not rows:
                out[j].extend(wrong[site])
                continue
            def directions(e):
                return {x-l.candidate_offsets[f] for x in l.options[e][:,pairs[e].index(site)].tolist()}
            u=directions(j)
            for k in wrong[site]:
                v=directions(k)
                if not any(r&u and r&v and len(r&(u|v))>=2 for r in rows):out[j].append(k)
        assert len(set(out[j]))==len(out[j])
    return out,{e:groups[tags[e]] for e in pos}

def rank_info(l,s,c,choice):
    pos=c['positive']
    chosen=set(c['D'])
    events={v['edge']:v for v in choice['events']} if choice else {}
    neg,images=competitors(l,pos) if pos else ({},{})
    rows=[]
    for e in pos:
        higher=[j for j in neg[e] if s[j]>s[e]]
        winner=sorted(chosen.intersection(higher))
        missed=not bool(images[e]&chosen) and not c['exact']
        event=events.get(e,{})
        limited=bool(event.get('limited'))
        blocked=bool(missed and s[e]>=0 and not higher and not limited and event)
        rows.append(dict(edge=e,missing=0,s=float(s[e]),selected=int(e in chosen),equivalent_selected=sorted(images[e]&chosen),
            ambiguous=int(e not in chosen and not missed),missed=int(missed),below=int(s[e]<0),miss_below=int(missed and s[e]<0),
            competitors=len(neg[e]),higher=len(higher),wins=sum(int(s[j]<s[e]) for j in neg[e]),higher_chosen=winner,
            ranking=int(missed and bool(higher)),rank_selected=int(missed and bool(winner)),block=int(blocked),
            limit=int(limited),input_limit=int(c['limited']>0),reason=event.get('result',''),
            joint=int(event.get('result') in ('insufficient_joint_sites','no_compatible_pair','no_improving_assignment'))))
    for j in range(c['singles']-len(pos)):
        rows.append(dict(edge=f'missing_{j}',missing=1,missed=1,reason='absent_candidate'))
    return rows
def annotate(o,ctx,name,val,attribute=False):
    folder=o/name
    seal=val['sealed']
    for f,k in [('predictions.json','prediction_sha256'),('scores.pt','score_sha256')]:assert sha(folder/f)==seal[k]
    scores=load_pt(folder/'scores.pt')
    pred=read(folder/'predictions.json')
    rec={p['tag']:(r,p) for r,p in zip(ctx.records,pred,strict=True)}
    detail=[]
    totals=defaultdict(Counter)
    for c in val['cases']:
        tag=f"{c['split']}_{c['id']}_{c['noise']}"
        r,p=rec[tag]
        if r['n']:
            l=ctx.layouts.get(tuple(r['keys']))
            b=scores[tag]['bond'].double()
            s=(b[:,1]-b[:,0]).numpy()
        else:l=s=None
        info=rank_info(l,s,c,p['choice'])
        t=Counter({k:sum(int(x.get(k,0)) for x in info) for k in ['competitors','wins','higher','ranking','rank_selected','block','miss_below','ambiguous']})
        t.update(local_eligible=sum(x.get('competitors',0)>0 for x in info),local_top=sum(x.get('competitors',0)>0 and x.get('higher')==0 for x in info))
        c.update(t,parent=r.get('graph'))
        totals[c['split'],c['noise']].update(t)
        if attribute:
            for x in info or [dict(edge='none',missing=0)]:
                detail.append(dict(model=name,split=c['split'],noise=c['noise'],id=c['id'],parent=r.get('graph'),singles=c['singles'],exact=c['exact'],**x))
    for m in val['metrics']:
        m.update(totals[m['split'],m['noise']])
        m.update(local_top_rate=m['local_top']/max(1,m['local_eligible']),local_win_rate=m['wins']/max(1,m['competitors']),
                 limit_rate=m['limited_inputs']/m['total'],sealed_s=seal['forward_select_s'],geometry_n=m['top1_in_K'])
        rows=[c for c in val['cases'] if (c['split'],c['noise'])==(m['split'],m['noise'])]
        m['by_singles']={n:[sum(c['exact'] for c in rows if c['singles']==n),sum(c['singles']==n for c in rows)] for n in sorted({c['singles'] for c in rows})}
    if attribute:
        table(o/'ERROR_ATTRIBUTION.csv',detail)
        dev=[r for r in detail if r['split']=='calibration_check']
        counts={k:len({r['parent'] for r in dev if r.get(k)}) for k in ['ranking','rank_selected','block','miss_below','missing','joint','limit','ambiguous']}
        counts['choice']='R' if counts['ranking'] and counts['ranking']>=counts['block'] else 'Dplus' if counts['block'] else 'none'
        return counts

def beam(p):
    # Try a whole compatible assignment for each addition and single replacement.
    # The accumulated state always gives a legal lower bound, even at truncation.
    stats=Counter(nodes=0,outer=0,checks=0,scored=0,limited=0,pruned=0)
    order={e:np.argsort(-p.logits[e],kind='stable') for e in p.order}
    maxz={e:float(p.logits[e].max()) for e in p.order}
    states={(): (0.,{})}
    events=[]
    for e in p.order:
        old=stats['nodes']
        if old>=32768:
            stats['limited']+=1
            events.append(dict(edge=e,nodes=0,changed=[],limited=True,result='budget'))
            break
        proposals={}
        seen=set()
        for edges,(score,selected) in states.items():
            if stats['nodes']>=32768:break
            stats['nodes']+=1
            stats['outer']+=1
            proposals[edges]=(score,selected)
            for drop in [None,*edges]:
                if stats['nodes']>=32768:break
                stats['nodes']+=1
                stats['outer']+=1
                group=tuple(j for j in edges if j!=drop)+(e,)
                if group in seen:continue
                seen.add(group)
                best=[-math.inf,{}]
                used=defaultdict(set)
                trial={}
                start=stats['nodes']
                bound=min(start+4096,32768)
                upper=sum(p.score[j] for j in group)
                cut=[False]
                def visit(d,value):
                    if d==len(group):
                        stats['scored']+=1
                        if value>best[0]:best[:]=value,trial.copy()
                        return
                    j=group[d]
                    (f,_),(g,_)=p.ends[j]
                    for kk in order[j]:
                        if stats['nodes']>=bound:
                            cut[0]=True
                            return
                        stats['nodes']+=1
                        k=int(kk)
                        v=value+(float(p.logits[j][k])-maxz[j])
                        if v<=best[0]:break
                        a,b=map(int,p.options[j][k])
                        stats['checks']+=1
                        if a in used[f] or b in used[g]:continue
                        if not all(any(used[u]|{x}<=pat for pat in p.patterns[u]) for u,x in [(f,a),(g,b)]):continue
                        trial[j]=k
                        used[f].add(a)
                        used[g].add(b)
                        visit(d+1,v)
                        used[f].remove(a)
                        used[g].remove(b)
                        del trial[j]
                        if cut[0]:return
                visit(0,upper)
                stats['limited']+=int(cut[0])
                events.append(dict(edge=e,nodes=stats['nodes']-start,changed=[],limited=cut[0],result='assignment'))
                if best[0]>-math.inf:proposals[group]=tuple(best)
        for key in states:proposals.setdefault(key,states[key])
        nodes=stats['nodes']-old-sum(v['nodes'] for v in events if v['edge']==e)
        events.append(dict(edge=e,nodes=nodes,changed=[],limited=stats['nodes']>=32768,result='outer'))
        stats['pruned']+=max(0,len(proposals)-32)
        states=dict(sorted(proposals.items(),key=lambda v:(-v[1][0],v[0]))[:32])
    assert stats['nodes']==sum(v['nodes'] for v in events)<=32768
    selected=next(iter(states.values()))[1]
    occupancy(p,selected)
    return (selected,events),dict(stats)
def plus(o,ctx,ref):
    dest=o/'Dplus'
    dest.mkdir(exist_ok=True)
    src=o/ref
    lock=read(src/'sealed.json')
    if not (dest/'scores.pt').exists():(dest/'scores.pt').symlink_to(src/'scores.pt')
    assert sha(dest/'scores.pt')==lock['score_sha256']
    scores=load_pt(dest/'scores.pt')
    start=time.monotonic()
    preds=[]
    details=[]
    for r in ctx.records:
        tag=f"{r['split']}_{r['id']}_{r['noise']}"
        v=dict(split=r['split'],noise=r['noise'],id=r['id'],status=r['status'],tag=tag,choice=None)
        preds.append(v)
        if not r['n']:continue
        l=ctx.layouts.get(tuple(r['keys']))
        b=scores[tag]['bond'].double()
        z=scores[tag]['templates']
        p=next(problems(l,dict(scores=(b[:,1]-b[:,0]).numpy(),pre=z),dict(threshold=0.)))
        t=time.perf_counter()
        answer,stats=beam(p)
        ms=(time.perf_counter()-t)*1000
        v.update(thresholded=p.order,template_hash=tensors_hash(z),choice=pack(l,p,answer,[ms]))
        details.append(dict(tag=tag,ms=ms,**stats))
    table(dest/'SEARCH.csv',details)
    write(dest/'predictions.json',preds)
    lock.update(prediction_sha256=sha(dest/'predictions.json'),forward_select_s=time.monotonic()-start,step=1)
    write(dest/'sealed.json',lock)
    result=je.measure(o,dest,1,ctx.records,ctx.train,ctx.test,ctx.layouts,lock)
    result.update(weights=read(src/'eval.json')['weights'],arm='Dplus',ref=ref)
    write(dest/'eval.json',result)
    return result

@torch.no_grad()
def probe(o,ctx,model,name,batches,plus_mode=False):
    dest=o/'probe'
    dest.mkdir(exist_ok=True)
    out=dest/(name+'.json')
    if out.exists():return
    pre=rng()
    mode(ctx.enc,model,False)
    try:
        vals=[]
        for obs,h,ys,_,proof in batches:
            for ob,x,i,t in zip(obs,h,proof['ids'],proof['times']):
                torch.use_deterministic_algorithms(True)
                try:v=je.score_heads(model,ob,[x])
                finally:torch.use_deterministic_algorithms(False)
                b=v['bond_logits'].double()
                s=(b[:,1]-b[:,0]).numpy()
                p=next(problems(ob.layout,dict(scores=s,pre=v['templates']),dict(threshold=0.)))
                start=time.monotonic()
                ans=beam(p)[0] if plus_mode else decode(p,je.check_protocol())
                choice=pack(ob.layout,p,ans,[1000*(time.monotonic()-start)])
                vals.append(dict(id=i,t=t,noise=je.LEVELS[min(int(t*3),2)],scores=s.tolist(),choice=choice,z=v['templates']))
        fp=dest/(name+'.pt')
        save_pt(fp,vals)
        write(dest/(name+'.seal.json'),dict(sha256=sha(fp)))
        rows=[]
        for v,(ob,y) in zip(vals,[(ob,y) for obs,_,ys,_,_ in batches for ob,y in zip(obs,ys)]):
            l=ob.layout
            lab,signals=supervision(l,y)
            pos=torch.where(lab>0)[0].tolist()
            n=len(pos)+sum('ends' not in z for z in y['unreachable'])
            s=np.array(v['scores'])
            raw=set(np.flatnonzero(s>=0).tolist())
            d=project(l,dict(truth=(lab>0).tolist(),scores=expit(s).tolist(),layout=layout_hash(l),singles=n),v['choice'])
            row=dict(id=v['id'],noise=v['noise'],t=v['t'],positive=pos,singles=n,D=list(d['selected']),exact=d['exact'],
                     limited=d['events']['limited'],D_tp=d['tp'],D_fp=d['fp'],raw_tp=len(raw&set(pos)),raw_fp=len(raw-set(pos)),
                     decode_ms=d['ms'],scores=s.tolist(),labels=(lab>0).tolist())
            r=rank_info(l,s,row,v['choice'])
            row.update(competitors=sum(x.get('competitors',0) for x in r),wins=sum(x.get('wins',0) for x in r))
            z=v['z'].split([len(x) for x in l.options])
            tpl=[]
            for j,target in signals.items():
                top=int(z[j].argmax())
                hit=bool(target.mask[top])
                cost=float(target.cost[int(target.mask[:top].sum())]) if hit else None
                tpl.append(dict(ce=float(target.loss(z[j])),h=je.entropy(target),hit=int(hit),cost=cost,excess=cost-float(target.cost.min()) if hit else None))
            row['templates']=tpl
            rows.append(row)
        mets=[]
        for noise in [*je.LEVELS,'all']:
            sub=[v for v in rows if v['noise']==noise or noise=='all']
            if not sub:continue
            n=sum(v['singles'] for v in sub)
            y=np.concatenate([v['labels'] for v in sub])
            ss=np.concatenate([v['scores'] for v in sub])
            ts=[x for v in sub for x in v['templates']]
            m=dict(split='training_probe',noise=noise,total=len(sub),truth_n=n,exact=sum(v['exact'] for v in sub),
                ap=je.precision_recall_curve(y,ss,n-int(y.sum()))[1],local_win_rate=sum(v['wins'] for v in sub)/max(1,sum(v['competitors'] for v in sub)),
                template_n=len(ts),ce=je.avg(ts,'ce'),h=je.avg(ts,'h'),top1_rate=je.avg(ts,'hit'),cost_A=je.avg(ts,'cost'),
                excess_A=je.avg(ts,'excess'),limited_inputs=sum(v['limited']>0 for v in sub),decode_s=sum(v['decode_ms'] for v in sub)/1000)
            m['kl']=m['ce']-m['h'] if ts else None
            for k in ['raw','D']:
                m.update({k+'_'+field:x for field,x in je.counts(sum(v[k+'_tp'] for v in sub),sum(v[k+'_fp'] for v in sub),n).items()})
            mets.append(m)
        write(out,dict(metrics=mets,cases=rows))
    finally:
        mode(ctx.enc,model,True)
        restore(pre)
