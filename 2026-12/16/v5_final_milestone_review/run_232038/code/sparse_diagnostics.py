from review_io import *
from collections import Counter
import numpy as np
def audit(p):
 d=ROOT/p
 final={(r['arm'],r['id'],r['seed']):r for r in listed(d/'PER_TRAJECTORY_RESULTS.csv')}
 obs=[]
 for c in listed(d/'checks/sparse_comparison.csv'):
  k=c['id'],c['seed']
  def sel(a):return final[(a,)+k]
  x,y=[readj(d/'samples'/a/('%s_%s.json'%k)) for a in (SP,W)]
  a,b=x['row'],y['row']
  assert a['init']==b['init']==sel(BASELINE)['terminal']
  assert a['locked_hash']==b['locked_hash'] and x['protocol']==y['protocol']
  assert len(x['steps'])==len(y['steps'])==9
  changed=[];post=[];fchg=[]
  for xx,yy in zip(x['steps'],y['steps']):
   for field in ['native_frame','reverse','alpha','t','dt','noise','k','refresh','reset_A']:assert xx[field]==yy[field]
   if xx['post']!=yy['post']:post.append(xx['k'])
   if xx.get('graph')!=yy.get('graph'):changed.append(xx['k'])
   if xx['force']!=yy['force']:fchg.append(xx['k'])
  assert set(json.loads(a['output']))==set(json.loads(b['output']))
  assert int(sel(FINAL)['success'])-int(sel(DENSE)['success'])==int(c['success_delta'])
  assert int(sel(FINAL)['physical'])-int(sel(DENSE)['physical'])==int(c['physical_delta'])
  assert (sel(FINAL)['adopt']==sel(DENSE)['adopt'])==bool(int(c['selected_equal']))
  assert (a['terminal']==b['terminal'])==bool(int(c['hash_equal']))
  diff=[m for m in metrics if sel(FINAL)[m]!=sel(DENSE)[m]]
  obs.append(dict(dataset=p,**c,first_different_post_k=min(post,default=''),first_different_force_k=min(fchg,default=''),different_template_steps=json.dumps(changed),different_terminal_template=int(json.loads(a['output'])!=json.loads(b['output'])),base_min_A=sel(BASELINE)['min_nonbond_A'],raw_sparse_min_A=a['min_nonbond_A'],raw_dense_min_A=b['min_nonbond_A'],sparse_adopt=sel(FINAL)['adopt'],dense_adopt=sel(DENSE)['adopt'],policy_flag_changes=' '.join(diff),sparse_failure=sel(FINAL)['failure'],dense_failure=sel(DENSE)['failure']))
 export(d/'checks/batch_diagnostics.csv',obs)
 diffs=np.asarray([float(x['max_A']) for x in obs])
 v=dict(panel=p,n=len(obs),identical_init_edges_rng=True,first_post=Counter(str(z['first_different_post_k']) for z in obs),max_A=float(diffs.max()),median_A=float(np.median(diffs)),p95_A=float(np.quantile(diffs,.95)),over_001A=int(sum(diffs>.01)),over_05A=int(sum(diffs>.5)),template_steps_changed=sum(z['different_template_steps']!='[]' for z in obs),final_templates_changed=sum(z['different_terminal_template'] for z in obs),adopt_changes=sum(z['selected_equal']=='0' for z in obs),flag_changes=Counter(k for z in obs for k in z['policy_flag_changes'].split()))
 print(v);dump(d/'checks/batch_diagnostics.json',v)
if __name__=='__main__':
 for p in panels:audit(p)
