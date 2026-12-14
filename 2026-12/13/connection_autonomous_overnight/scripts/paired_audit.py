"""CPU-only, post-selection paired analysis. Run in the result directory or the GitHub archive."""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import gzip
import random

def read(name):
    p = Path(name + '.csv')
    with (p.open(newline='') if p.exists() else gzip.open(str(p)+'.gz','rt',newline='')) as f:
        for r in csv.DictReader(f):
            if r['split']=='calibration_check':
                yield (r['model'], int(r['seed']), r['noise'], int(r['id'])), r

def write(name,rows):
    with Path(name+'.csv').open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def stratum(n):
    assert n>0
    return '1' if n==1 else '2-3' if n<4 else '4+'

def main():
    case=dict(read('PER_COMPLEX'))
    audit=dict(read('SYMMETRY_CASES'))
    assert case.keys()==audit.keys()
    info={}
    for k,r in case.items():
        v=(int(r['parent']),int(r['singles']))
        assert info.setdefault(k[3],v)==v
        assert r['exact']==audit[k]['exact']
    ids=sorted(info)
    assert len(ids)==len({x[0] for x in info.values()})==128
    groups=['1','2-3','4+','all']
    by={g:[i for i in ids if g=='all' or stratum(info[i][1])==g] for g in groups}
    noises=['low','medium','high']
    seeds=range(910001,910004)
    pairs=[('base_D','C_D'),('base_D','base_plus'),('C_D','C_plus'),('base_plus','C_plus'),
           ('base_D','H3000_D'),('base_D','Hslow3000_D'),('H3000_D','Hslow3000_D')]
    def exact(m,b,z,i):
        return int(case[m,b,z,i]['exact'])
    results=[]
    trace=[]
    for a,m in pairs:
        for g in groups:
            delta=Counter()
            parent_delta=Counter()
            hits=0
            for i in by[g]:
                for z in noises:
                    changes=[]
                    for b in seeds:
                        x,y=exact(a,b,z,i),exact(m,b,z,i)
                        hits+=x
                        delta[y-x]+=1
                        parent_delta[info[i][0]]+=y-x
                        changes.append(y-x)
                    if g=='all' and exact(m,0,z,i)>exact(a,0,z,i):
                        trace.append(dict(reference=a,model=m,id=i,parent=info[i][0],noise=z,
                            singles=info[i][1],**{'delta_'+str(b):d for b,d in zip(seeds,changes)},
                            net=sum(changes)))
            n=len(by[g])*9
            assert sum(delta.values())==n
            net=delta[1]-delta[-1]
            lo=hi=''
            if g=='all':
                # All models share draws. Each of the 128 parents contributes all nine observations.
                rng=random.Random(20261214)
                vals=[parent_delta[p] for p in sorted(parent_delta)]
                draws=sorted(sum(rng.choices(vals,k=len(vals))) for _ in range(20000))
                lo,hi=[round(100*draws[j]/n,4) for j in [499,19499]]
            results.append(dict(reference=a,model=m,singles=g,n=n,ref_exact=hits,exact=hits+net,
               gain=delta[1],loss=delta[-1],net=net,delta_pp=round(100*net/n,4),
               lower95_pp=lo,upper95_pp=hi,parents_up=sum(x>0 for x in parent_delta.values()),
               parents_down=sum(x<0 for x in parent_delta.values())))
    write('PAIRED_BY_SINGLES',results)
    write('FIXED_GAINS_RETEST',trace)
    details=[]
    for i in ids:
        c=Counter()
        for b in range(920001,920006):
            for z in noises:
                v=audit['base_D',b,z,i]
                fn,fp=int(v['consistent_fn']),int(v['consistent_fp'])
                assert int(v['exact'])==int(fn==fp==0)
                c['both' if fn and fp else 'only_fn' if fn else 'only_fp' if fp else 'exact']+=1
        details.append(dict(id=i,parent=info[i][0],singles=info[i][1],**{k:c[k] for k in ['exact','only_fn','only_fp','both']}))
    write('FINAL_BY_COMPLEX',details)
    profile=[]
    for g in groups:
        t=[v for v in details if v['id'] in by[g]]
        counts={k:sum(v[k] for v in t) for k in ['exact','only_fn','only_fp','both']}
        assert sum(counts.values())==15*len(t)
        profile.append(dict(singles=g,n=len(t)*15,**counts,parents=len(t),never=sum(v['exact']==0 for v in t),
                            once=sum(v['exact']==1 for v in t),always=sum(v['exact']==15 for v in t)))
    write('FINAL_ERROR_PROFILE',profile)

if __name__=='__main__':
    main()
