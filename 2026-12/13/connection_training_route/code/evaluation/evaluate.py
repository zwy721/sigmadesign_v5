"""Only here join committed predictions with truth, for fixed-denominator metrics."""
import math
from collections import Counter
import numpy as np
from capture_frozen import CASE,OUT,PRE,NOISE,FIX
from common import read_json,write_json,write_table,sha,layout_hash,load_pt
from sigmadesign5.connection_input import Layouts
from sigmadesign5.evaluation import graph_recovered
import torch

def project(layout,r,choice):
    true={e for e,x in enumerate(r['truth']) if x}
    n=r['singles']
    extra=Counter()
    selected={}
    if layout is None:
        assert not r['scores'] and choice is None
        exact=int(r['status']=='no_candidates' and n==0)
    else:
        assert layout_hash(layout)==r['layout']
        occupied=[set() for _ in layout.bodies]
        for e,k,ids in choice['links']:
            assert e not in selected and r['scores'][e]>=.5
            assert layout.options[e][k].tolist()==ids+[1]
            selected[e]=ids
            for d,s in zip(ids,layout.pairs[e].tolist(),strict=True):
                f,site=layout.ends[s]
                j=d-layout.candidate_offsets[f]
                assert j not in occupied[f]
                occupied[f].add(j)
        for t,b in zip(occupied,layout.bodies,strict=True):
            assert not t or any(t.issubset(row) for row in b['patterns'])
        def graph(indices):return {(*layout.pairs[e].tolist(),1) for e in indices}
        exact=int(len(true)==n and graph_recovered(layout,graph(true),graph(selected)))
        for event in choice['events']:
            extra.update(conflicts=1,nodes=event['nodes'],limited=int(event['limited']),
                         rewrites=len(event['changed']),success=int(event['result']=='accepted'),
                         rescued_true=int(event['result']=='accepted' and event['edge'] in true))
            extra[event['result']]+=1
        assert extra['nodes']<=32768
    pred=set(selected)
    tp=len(pred&true)
    return dict(tp=tp,fp=len(pred)-tp,fn=n-tp,exact=exact,selected=selected,
                ms=choice['median_ms'] if choice else None,events=extra)

def totals(rows,group):
    outcomes=[r[group] for r in rows]
    tp,fp,fn=[sum(a[k] for a in outcomes) for k in ('tp','fp','fn')]
    assert tp+fn==353
    ms=[v['ms'] for v in outcomes if v['ms'] is not None]
    assert len(ms)==73
    events=Counter()
    for v in outcomes:events.update(v['events'])
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp),recall=tp/353,candidate_recall=tp/258,
                f1=2*tp/(2*tp+fp+fn),exact=sum(v['exact'] for v in outcomes),
                nonempty=sum(r[group]['exact'] for r in rows if r['singles']),
                supported=sum(r[group]['exact'] for r in rows if r['expressible']),
                ms=sum(ms),mean_ms=np.mean(ms),median_ms=np.median(ms),p95_ms=np.percentile(ms,95),events=events)

def changes(rows,values,x,y,level,detail):
    gains=[]
    lost=[]
    effects=Counter()
    for r in rows:
        left,right=r[x],r[y]
        pred_a,pred_b=set(left['selected']),set(right['selected'])
        pos=set(r['positive'])
        new=pred_b-pred_a
        gone=pred_a-pred_b
        if right['exact']!=left['exact']:(gains if right['exact'] else lost).append(r['id'])
        effects.update(new_tp=len(new&pos),lost_tp=len(gone&pos),new_fp=len(new-pos),lost_fp=len(gone-pos),
                       changed_edge_sets=int(pred_a!=pred_b),changed_templates=sum(
                        left['selected'][e]!=right['selected'][e] for e in pred_a&pred_b))
        detail.append(dict(contrast=y+'-'+x,noise=level,id=r['id'],delta_exact=right['exact']-left['exact'],
                           added_true=sorted(new&pos),added_false=sorted(new-pos),
                           lost_true=sorted(gone&pos),lost_false=sorted(gone-pos)))
    metrics={k:values[y][k]-values[x][k] for k in ['tp','fp','fn','precision','recall','candidate_recall','f1','exact','nonempty','supported','ms']}
    assert metrics['tp']==effects['new_tp']-effects['lost_tp'] and metrics['fp']==effects['new_fp']-effects['lost_fp']
    return dict(**metrics,**effects,exact_gains=gains,exact_losses=lost,slowdown=values[y]['ms']/values[x]['ms'])

def main():
    torch.set_num_threads(1)
    assert sha(OUT/'blind_choices.json')==(OUT/'choices.sha256').read_text().split()[0]
    sealed=read_json(OUT/'blind_choices.json')
    assert sealed['score_index_sha256']==sha(OUT/'capture.json')
    blind={(r['noise'],r['id']):r for r in sealed['rows']}
    assert len(blind)==219
    scope=read_json(PRE/'fixed_scope.json')
    assert len(scope['nonempty'])==94 and len(scope['supported'])==56
    hist={k:read_json(PRE/f) for k,f in [('A','baseline.json'),('B','endpoint.json')]}
    tables=Layouts(load_pt(FIX/'bodies.pt'))
    metrics={}
    contrasts={}
    per=[]
    changes_csv=[]
    events=[]
    cache={(v['noise'],v['id']):v for v in read_json(OUT/'capture.json')['records']}
    for level in NOISE:
        rows=[]
        for i in range(100):
            a,b=[hist[k]['rows'][level][i] for k in 'AB']
            assert a['truth']==b['truth'] and a['singles']==b['singles']==scope['singles'][i]
            assert a['expressible']==b['expressible']==(i in scope['supported'])
            assert bool(a['scores'])==((level,i) in blind)
            layout=None
            if a['scores']:
                ref=cache[level,i]
                chunk=load_pt(OUT/ref['path'])
                layout=tables.get(tuple(chunk['keys']))
            row=dict(noise=level,id=i,singles=a['singles'],expressible=a['expressible'],
                     positive=[j for j,k in enumerate(a['truth']) if k])
            rows.append(row)
            for arm in 'ABCD':
                choice=blind.get((level,i),{}).get(arm)
                result=project(layout,a,choice)
                if arm in 'AB':
                    old=hist[arm]['rows'][level][i]
                    assert result['selected']=={l[0]:l[3] for l in old['links']}
                    assert all(result[k]==old[k] for k in ['tp','fp','fn','exact'])
                if choice:
                    for event in choice['events']:
                        events.append(dict(arm=arm,noise=level,id=i,was_true=int(event['edge'] in row['positive']),**event))
                row[arm]=result
                per.append(dict(noise=level,id=i,arm=arm,status=a['status'],nonempty=int(a['singles']>0),
                                supported=int(a['expressible']),singles=a['singles'],candidate_true=len(row['positive']),
                                **{k:v for k,v in result.items() if k!='events'},**result['events']))
        assert sum(r['singles'] for r in rows)==353 and sum(len(r['positive']) for r in rows)==258
        metrics[level]={k:totals(rows,k) for k in 'ABCD'}
        contrasts[level]={y+'-'+x:changes(rows,metrics[level],x,y,level,changes_csv)
                          for x,y in [('A','C'),('B','D'),('C','D')]}
    write_table(OUT/'PER_COMPLEX.csv',per)
    write_table(OUT/'EDGE_CHANGES.csv',changes_csv)
    write_table(OUT/'CONFLICTS.csv',events)
    write_table(OUT/'METRICS.csv',[dict(noise=l,arm=k,**{a:b for a,b in m.items() if a!='events'},**m['events'])
                                   for l,v in metrics.items() for k,m in v.items()])
    write_json(OUT/'RESULTS.json',dict(metrics=metrics,contrasts=contrasts))
    for level in NOISE:
        for k,m in metrics[level].items():print(level,k,*[m[a] for a in ['tp','fp','fn','exact','nonempty','supported']],round(m['ms'],1),m['events'])
if __name__=='__main__':main()
