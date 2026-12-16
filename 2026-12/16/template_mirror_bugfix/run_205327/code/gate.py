from common_io import *
import pandas as pd,numpy as np,torch
C=O/'checks'
def data(name):return pd.read_csv(C/(name+'.csv'))
test=dict(protocol=digest(O/'PROTOCOL.json'),ok=False)
def run():
 d=data('library_audit');reject=data('rejected_orders');cat=data('catalog')
 assert digest(C/'library_audit.csv')==readj(C/'static_lock.json')['audit']
 q=d.merge(reject[['row_id','order_id','drop']].drop_duplicates(),how='left')
 kept=q[q['drop'].isna()]
 assert d.body.nunique()==cat.body.nunique()==kept.body.nunique()==3578
 assert d.row_id.nunique()==12255 and not kept.empty
 assert d.drop_duplicates(['row_id','order_id']).shape[0]==23770
 test['focus']={}
 for name in ['CFFF','OOOP','CCCC','CCCO','CCCCOOO']:
  s=kept[kept.skeleton==name]
  a=s.min_13_angle_mapped.min();dist=s.min_13_dist_mapped.min()
  test['focus'][name]=dict(min_angle=a,min_distance=dist,retained=int(s.port.count()),removed=int((reject.skeleton==name).sum()))
  assert a>=80 and dist>=1.75
 test['planar']={}
 old=torch.load('experiments/2026-12/12/library_label_fix/runs/bodies.pt',map_location='cpu',weights_only=True)
 clean=torch.load(O/'bodies_clean.pt',map_location='cpu',weights_only=True)
 for key in ['0/c1ccccc1','7/c1ccncc1','5/CCC','23/CC(N)=O']:
  assert not (reject.body==key).any()
  for k,v in old[key].items():assert torch.equal(v,clean[key][k]) if torch.is_tensor(v) else v==clean[key][k]
  test['planar'][key]=[len(old[key]['tip']),len(old[key]['patterns'])]
 t=d[(d['rank']<3)&(d.core_RMSD<=.3)&(d.delta_rmsd<=.16)]
 assert not set(zip(t.row_id,t.order_id))&set(zip(reject.row_id,reject.order_id))
 test['low_rank_aligned']=len(t.drop_duplicates(['row_id','order_id']))
 test['global_changed_signatures_bodies']=int((cat.lost_chemical_patterns>0).sum())
 p=data('parents');r=data('ref_compatibility')
 assert len(p)==128 and len(r)==541 and p.parent.nunique()==128
 test['capacity_preexisting']=p[p.capacity_pass==0].id.tolist()
 assert test['capacity_preexisting']==[160195]
 for m in ['old','M1','M2']:
  test[m]=dict(edges=int(r[m+'_legal'].sum()),patterns=int(p[m+'_feasible'].sum()))
  assert r[m+'_legal'].min()==p[m+'_feasible'].min()==1
  if m!='old':
   delta=r[[m+'_delta_min_'+i for i in '01']].values
   test[m].update(worse=int((delta>1e-8).sum()),better=int((delta<-1e-8).sum()),max_increase=float(delta.max()))
 base=listed(Path(os.environ['ARCHIVE'])/'PER_TRAJECTORY_RESULTS.csv')
 for a,n in zip('P_ZERO_TRIG P_ZERO_UNCOND P_W1_TRIG P_W1_UNCOND R_BASE R_W1 R_W2'.split(),[253,244,263,253,251,266,269]):
  s=[r for r in base if r['report']==a];assert len(s)==384 and sum(int(r['success']) for r in s)==n
 assert data('hop2_taxonomy').groupby('arm').size().to_dict()=={'P_W1_TRIG':27,'R_W2':36}
 assert len(data('hop2_pairs'))==76
 test['ok']=True
try:run()
finally:dump(C/'unit_tests.json',test);print(test)
frozen='CONFIG_FROZEN.yaml GEOMETRY_GUARDS.json INPUT_MANIFEST.csv ASSETS.json PROTOCOL.json checks/calibration.json checks/static_lock.json checks/unit_tests.json mask.json bodies_clean.pt'.split()
dump(O/'FROZEN.json',{p:digest(O/p) for p in frozen})
dump(O/'SAMPLER_LOCK.json',{str(p.relative_to(O)):digest(p) for p in [O/'start.sh',*sorted((O/'code').glob('*.py'))]})
