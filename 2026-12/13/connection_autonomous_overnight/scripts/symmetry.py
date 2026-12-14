"""Post-selection audit only. Maximize shared edges under ONE consistent graph mapping."""
from control import *
import torch
from collections import defaultdict
from functools import lru_cache
from sigmadesign5.connection_input import Layouts
from sigmadesign5.evaluation import graph_recovered
def overlap(l,pos,pred):
    # Within a body, a bitset indexes the same full atom permutation for every
    # matched endpoint. Any partial injection on identical bodies extends by
    # bijection on the remaining copies. Distinct predicted edges are required.
    if not pos or not pred:return 0,0
    best=len(set(pos)&set(pred))
    ceiling=min(len(pos),len(pred))
    if best==ceiling:return best,0
    @lru_cache(None)
    def ends(e):
        return tuple((f,int(l.bodies[f]['site'][a])) for f,a in (l.ends[s] for s in l.pairs[e].tolist()))
    @lru_cache(None)
    def mask(f,i,g,j):
        if l.bodies[f]['key']!=l.bodies[g]['key']:return 0
        return sum(1<<k for k,x in enumerate(l.bodies[f]['permutations'][:,i].tolist()) if x==j)
    groups=[]
    for e in pos:
        (a,x),(b,y)=ends(e)
        options=[]
        for index,d in enumerate(pred):
            for (c,z),(f,w) in [ends(d),ends(d)[::-1]]:
                left,right=mask(a,x,c,z),mask(b,y,f,w)
                if left and right:options.append((1<<index,a,c,left,b,f,right))
        if options:groups.append(options)
    groups.sort(key=len)
    n=len(l.bodies)
    forward=[-1]*n
    inverse=[-1]*n
    bits=[-1]*n
    calls=0
    def visit(i,count,used):
        nonlocal calls,best
        calls+=1
        if count>best:best=count
        if best>=ceiling or count+len(groups)-i<=best:return
        for flag,a,c,left,b,f,right in groups[i]:
            if used&flag or forward[a] not in (-1,c) or inverse[c] not in (-1,a) or forward[b] not in (-1,f) or inverse[f] not in (-1,b):continue
            ma,mb=bits[a]&left,bits[b]&right
            if not ma or not mb:continue
            old=forward[a],inverse[c],bits[a],forward[b],inverse[f],bits[b]
            forward[a],inverse[c],bits[a],forward[b],inverse[f],bits[b]=c,a,ma,f,b,mb
            visit(i+1,count+1,used|flag)
            forward[a],inverse[c],bits[a],forward[b],inverse[f],bits[b]=old
            if best>=ceiling:return
        visit(i+1,count,used)
    visit(0,0,0)
    return best,calls
def main():
    torch.set_num_threads(1)
    assert get('FINAL_SELECTION.json')
    bodies=Path('experiments/2026-12/12/library_label_fix/runs/data/train/bodies.pt')
    assert sha(bodies)==get('PROTOCOL.json')['train']['bodies.pt']
    layouts=Layouts(torch.load(bodies,map_location='cpu',weights_only=True))
    data={(r['split'],r['id']):tuple(r['keys']) for r in get('evaluation_inputs.json') if r['n']}
    cache={}
    rows=[]
    for path in sorted((O/'eval').glob('*/*/*.json')):
        if path.name not in ('D.json','plus.json'):continue
        for x in get(path)['cases']:
            k=(x['split'],x['id'])
            ix=(k,tuple(x['positive']),tuple(x['selected']))
            if ix not in cache:
                cache[ix]=overlap(layouts.get(data[k]),*ix[1:]) if k in data else (0,0)
            tp,nodes=cache[ix]
            assert x['tp']<=tp<=min(len(x['positive']),len(x['selected']))
            if k in data:
                assert bool(x['exact'])==(len(x['selected'])==tp==x['singles']),x
            rows.append(dict(**{k:x[k] for k in ('model','seed','split','noise','id','exact','singles','missing','tp','fp','fn')},
                consistent_tp=tp,consistent_fp=len(x['selected'])-tp,consistent_fn=x['singles']-tp,states=nodes))
    table('SYMMETRY_CASES.csv',rows)
    groups=defaultdict(list)
    for v in rows:groups[v['model'],v['seed'],v['split'],v['noise']].append(v)
    items=[]
    for (m,b,s,z),vs in groups.items():
        t={k:sum(v[k] for v in vs) for k in ['tp','fp','fn','consistent_tp','consistent_fp','consistent_fn']}
        for prefix in ['','consistent_']:
            a,c,d=[t[prefix+k] for k in ('tp','fp','fn')]
            t[prefix+'f1']=2*a/(2*a+c+d)
            t[prefix+'precision']=a/(a+c) if a+c else None
            t[prefix+'recall']=a/(a+d)
        items.append(dict(model=m,seed=b,split=s,noise=z,**t))
    table('SYMMETRY.csv',items)
    print('Consistent matches',len(rows),'distinct',len(cache),'max DFS states',max(r['states'] for r in rows))
if __name__=='__main__':main()
