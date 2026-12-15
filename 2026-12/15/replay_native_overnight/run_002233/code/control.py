from metrics import *
index("train");setup(net=False)
batch=readj(O/'pair_stream.json')[1953]
rows0=[]
for i,sd,k in batch:
 y,z=supervision(sample(i).l,labels(i)['targets'])
 print(i,sd,k,'positive',(y>0).sum().item(),'template mask domain sizes',[len(t.mask) for t in z.values()])
 rows0.append(dict(id=i,seed=sd,k=k,positive=int((y>0).sum()),mask_domains=[len(t.mask) for t in z.values()]))
assert all(all(n<=1 for n in a['mask_domains']) for a in rows0)
dump(O/'checks/step1954.json',rows0)
def a(t):return saved(O/f'models/r{t}/A_03000.pt')['decoder']
a0,a1=a(0),a(1)
res=dict(elements=sum(x.numel() for x in a0.values()),different=[k for k in a0 if not torch.equal(a0[k],a1[k])],maxdiff=max(float((a0[k]-a1[k]).abs().max()) for k in a0))
def reco(name):
 return {f.name:readj(f) for j in range(2) for f in (O/f'samples/dev{j}_{name}_A_03000').glob('[0-9]*.json')}
x,y=reco("r0"),reco("r1")
assert x.keys()==y.keys()
res.update(paired_jobs=len(x),common_initials=sum(x[k]['row']['init']==y[k]['row']['init'] for k in x),unchanged_rows=sum({a:b for a,b in x[k]['row'].items() if a!='model'}=={a:b for a,b in y[k]['row'].items() if a!='model'} for k in x),identical_trajectories=sum(x[k]['steps']==y[k]['steps'] for k in x))
print(res)
dump(O/'checks/A_repeat.json',res)
