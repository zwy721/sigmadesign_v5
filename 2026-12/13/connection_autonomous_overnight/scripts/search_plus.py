"""Label-blind search. No dataset, labels, record IDs, or desired edge counts."""
from collections import defaultdict,Counter
import math,time
import numpy as np
from logit_d import occupancy,decode,Problem
TOL=1.e-10
class Search:
    def __init__(self,p):
        self.p=p
        self.dom={}
        self.prices={}
        self.end={}
        for e in p.order:
            z=p.logits[e].astype(np.float64)
            self.prices[e]=(p.score[e]+(z-z.max())).tolist()
            self.end[e]=tuple(x[0] for x in p.ends[e])
        self.bits={}
        for f,rows in p.patterns.items():
            masks=defaultdict(int)
            for j,r in enumerate(rows):
                for d in r:masks[d]|=1<<j
            self.bits[f]=masks
        self.stats=Counter(nodes=0,outer=0,checks=0,visits=0,scored=0,assignments=0,local_cut=0,global_cut=0,pruned=0)
    def score(self,x):
        return math.fsum(self.prices[e][k] for e,k in x.items())
    def assign(self,edges,seed=None,cap=4096):
        p=self.p
        stats=self.stats
        stats['assignments']+=1
        start=stats['nodes']
        stop=min(32768,start+cap)
        todo=sorted(edges,key=lambda e:len(p.options[e]))
        bound=math.fsum(p.score[e] for e in edges)
        best=seed
        value=self.score(seed) if seed is not None else -math.inf
        if seed is not None:
            assert set(seed)==set(edges)
            occupancy(p,seed)
        used=[0]*len(p.patterns)
        masks=[-1]*len(p.patterns)
        current={}
        cut=False
        def visit(j,upper):
            nonlocal best,value,cut
            if j==len(todo):
                stats['scored']+=1
                v=self.score(current)
                if v>value:value,best=v,current.copy()
                return
            e=todo[j]
            if e not in self.dom:self.dom[e]=np.argsort(-p.logits[e],kind='stable').tolist()
            a,b=self.end[e]
            ma,mb,ua,ub=masks[a],masks[b],used[a],used[b]
            for k in self.dom[e]:
                if stats['nodes']>=stop:
                    cut=True
                    return
                stats['nodes']+=1
                stats['visits']+=1
                v=upper+(self.prices[e][k]-p.score[e])
                if v<=value:break
                x,y=map(int,p.options[e][k])
                stats['checks']+=1
                if ua>>x&1 or ub>>y&1:continue
                mx,my=ma&self.bits[a][x],mb&self.bits[b][y]
                if not mx or not my:continue
                masks[a],masks[b],used[a],used[b]=mx,my,ua|(1<<x),ub|(1<<y)
                current[e]=k
                visit(j+1,v)
                del current[e]
                masks[a],masks[b],used[a],used[b]=ma,mb,ua,ub
                if cut or value>=upper:return
        visit(0,bound)
        assert stats['nodes']-start<=cap
        if cut:
            stats['local_cut' if stop<32768 else 'global_cut']+=1
        if best is not None:occupancy(p,best)
        return best,value,cut
    def choose(self,original):
        p=self.p
        occupancy(p,original)
        old=self.score(original)
        best,score=original,old
        states={(): (0.,{})}
        st=self.stats
        for e in p.order:
            proposals={}
            seen=set()
            for keys,res in states.items():
                if st['nodes']>=32768:break
                st['nodes']+=1
                st['outer']+=1
                proposals[keys]=res
                for drop in [None,*keys]:
                    if st['nodes']>=32768:break
                    st['nodes']+=1
                    st['outer']+=1
                    group=tuple(j for j in keys if j!=drop)+(e,)
                    if group in seen:continue
                    seen.add(group)
                    sol,v,_=self.assign(group)
                    if sol is None:continue
                    proposals[group]=(v,sol)
                    if v>score+TOL:score,best=v,sol
            if st['nodes']>=32768:
                st['global_cut']=1
                break
            st['pruned']+=max(0,len(proposals)-32)
            states=dict(sorted(proposals.items(),key=lambda item:(-item[1][0],item[0]))[:32])
        occupancy(p,best)
        assert self.score(best)>=old-TOL and st['outer']+st['visits']==st['nodes']<=32768
        assert score>old+TOL or best==original
        return best,dict(st,D_score=old,score=score,fallback=int(best==original),truncated=int(bool(st['global_cut'] or st['local_cut'])))
def test():
    # Two actual directions on the central fragment cannot be mixed across records.
    p=Problem([0,1,2],{0:3.,1:2.,2:2.},{0:((0,0),(1,0)),1:((0,0),(2,0)),2:((0,1),(3,0))},
        {i:np.array([[i,0]]) for i in range(3)},{i:np.array([0.]) for i in range(3)},
        {0:[{0},{1,2}],1:[{0}],2:[{0}],3:[{0}]},{0:[0,0,1],1:[0],2:[0],3:[0]})
    s=Search(p)
    assert s.assign((0,2))[0] is None
    assert s.assign((1,2))[0] is not None
    s=Search(p)
    result,stats=s.choose({0:0})
    assert result=={1:0,2:0} and stats['score']==4.
    assert Search(p).choose(result)[1]['fallback']==1
    s=Search(p)
    s.stats.update(nodes=32767,outer=32767)
    assert s.choose({0:0})[0]=={0:0}
    assert Search(p).assign((1,2),cap=1)[2]
    return dict(fallback=True,tie_D=True,swap=True,record_consistency=True,budget=True)
