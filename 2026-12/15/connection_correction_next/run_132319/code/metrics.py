"""Denominators, contrasts and prospective compute gates."""
from offline import *
def stats(g):
 assert g
 ok=[x for x in g if x['status']=='ok']
 r=dict(planned=len(g),attempted=len(g),complete=len(ok),failed=len(g)-len(ok),unrun=0,
    parents=len(set(x['parent'] for x in g)),causes=dict(Counter(x['error'].split(':')[0] for x in g if x['status']!='ok')))
 for field in 'a_success b_success c_success a_physical b_physical c_physical a_absolute b_absolute c_absolute template_change readout_endpoint_change retry_events aromatic_rejected success valid connected all_atoms geometry absolute physical collision_ok region_ok warnings steps heads short long bad_length bad_direction nonbond_clashes hard_overlaps pocket_clashes escaped reference_success novel_success exact_sym exact_index last_success template_only_flip pred truth tp fp'.split():
  r[field]=sum(v.get(field,0) for v in g)
 for left,right in [('a','b'),('b','c')]:
  r[right+'_win']=sum(x.get(right+'_success',0)>x.get(left+'_success',0) for x in g)
  r[right+'_loss']=sum(x.get(right+'_success',0)<x.get(left+'_success',0) for x in g)
  r[right+'_gain']=r[right+'_success']-r[left+'_success']
 r['retry_trajectories']=sum(v['retry_events']>0 for v in g)
 r['precision']=r['tp']/max(1,r['pred'])
 r['recall']=r['tp']/max(1,r['truth'])
 r['fn']=r['truth']-r['tp']
 r['f1']=2*r['tp']/max(1,r['truth']+r['pred'])
 r['rate']=100*r['success']/r['planned']
 r['warning_traj']=sum(v['warnings']>0 for v in g)
 lengths=[d for v in ok for d in json.loads(v['bond_lengths_A'])]
 r['lengths_A']=dict(n=len(lengths),median=float(np.median(lengths)) if lengths else None,p95=float(np.percentile(lengths,95)) if lengths else None)
 for k in ('max_atom_jump','peak_radius','max_COM_jump'):
  r[k]=max((v[k] for v in g if k in v),default=None)
 return r
def compare(g,h):
 a=sorted(g,key=lambda x:(x['parent'],x['seed']));b=sorted(h,key=lambda x:(x['parent'],x['seed']))
 assert len(a)==len(b)
 assert all((x['id'],x['parent'],x['seed'],x['init'])==(y['id'],y['parent'],y['seed'],y['init']) for x,y in zip(a,b))
 groups=sorted({v['parent'] for v in a})
 ix=np.random.default_rng(81271).integers(len(groups),size=(10000,len(groups)))
 count=Counter(v['parent'] for v in a)
 den=np.array([count[p] for p in groups])[ix].sum(1)
 out={}
 for fld in ('success','absolute','physical','collision_ok','region_ok','geometry','connected','reference_success','novel_success','last_success','b_success','a_physical'):
  d=Counter();wins=Counter();seeds=Counter();pairs=Counter()
  for x,y in zip(a,b):
   delta=int(x.get(fld,0))-int(y.get(fld,0));d[x['parent']]+=delta;seeds[x['seed']]+=delta;pairs[delta]+=1
   if delta>0:wins[x['parent']]+=1
  draws=100*np.array([d[p] for p in groups])[ix].sum(1)/den
  out[fld]=dict(win=pairs[1],loss=pairs[-1],tie=pairs[0],pp=100*sum(d.values())/len(a),parents_win=len(wins),parents_net_positive=sum(n>0 for n in d.values()),seed_delta=dict(seeds),ci=np.percentile(draws,[2.5,97.5]).tolist())
 return out

def stages(n):
 if n==32:return [('mini',ids_for('dev',32),proto['eval_seeds'][:1])]
 assert n in (64,128)
 return [(f'dev{j}',ids_for('dev')[j*64:(j+1)*64],proto['eval_seeds']) for j in range(n//64)]
def specs_for(arms,step,n,test=False):
 out={}
 parts=stages(n) if not test else [('test',readj(O/'TEST_LOCK.json')['ids'],proto['eval_seeds'])]
 for arm in list(dict.fromkeys(['C0','CTRL',*arms])):
  ckpt=None if arm=='C0' else path_for(arm,step)
  tag='C0' if arm=='C0' else tag_for(arm,step)
  out[arm]=[(ids,seeds,folder+'_'+tag,'DYNAMIC',tag,ckpt,folder=='mini' and tag=='C0') for folder,ids,seeds in parts]
 return out
def test_members(n):
 return ids_for('test',n)
def data_for(specs,section):
 grouped=defaultdict(list)
 manifest=listed(O/(section+'_manifest.csv'))
 for arm,series in specs.items():
  for ids,seeds,name,mode,tag,p,cache in series:
   path=O/'samples'/name
   assert readj(path/'version.json')==dict(model=tag,sha=digest(p or ck),protocol=version,arm=mode,batch=4)
   batch=[getrow(path,a) for a in jobs_for(ids,seeds,manifest)]
   assert len(batch)==len(ids)*len(seeds)
   assert all(x['status']=='ok' or x['status']=='condition_error' for x in batch)
   grouped[arm].extend(batch)
 return grouped
def summarize_groups(groups):
 multi={k:[v for v in g if v['N']>1] for k,g in groups.items()}
 singles={k:stats([v for v in g if v['N']==1]) for k,g in groups.items() if any(v['N']==1 for v in g)}
 arms={k:stats(g) for k,g in multi.items()}
 contrasts={}
 for x in multi:
  for y in ['C0','CTRL','FULL']:
   if y not in multi or x==y or x=='C0' or (x=='CTRL' and y!='C0'):continue
   contrasts[x+'-'+y]=compare(multi[x],multi[y])
 by_seed={k:{str(sd):stats([v for v in g if v['seed']==sd]) for sd in sorted(set(x['seed'] for x in g))} for k,g in multi.items()}
 by_N={k:{str(n):stats([v for v in g if v['N']==n]) for n in sorted(set(x['N'] for x in g))} for k,g in multi.items()}
 return dict(arms=arms,contrasts=contrasts,singles=singles,seeds=by_seed,by_N=by_N)
def evidence(arm,step):
 vals={}
 for k in [step-1000,step]:
  a=scores(arm,k);z=scores('CTRL',k)
  vals[str(k)]=dict(micro_F1_pp=100*(a['f1']-z['f1']),net_tp=a['tp']-z['tp'],competition_pp=100*(a['rank_accuracy']-z['rank_accuracy']))
 return vals,[key for key in vals[str(step)] if all(v[key]>1e-10 for v in vals.values())]
def distributed(row):
 return row['parents_win']>=3 and sum(v>=0 for v in row['seed_delta'].values())>=2
def decide(arm,summary,groups,step):
 a,z=summary['arms'][arm],summary['arms']['CTRL']
 d=summary['contrasts'][arm+'-CTRL']
 d0=summary['contrasts'][arm+'-C0']
 p,s=d['physical']['pp'],d['success']['pp']
 p0,s0=d0['physical']['pp'],d0['success']['pp']
 def issues(group):
  bad=defaultdict(set)
  for v in groups[group]:
   if v['status']!='ok':bad[v['failure_class']].add(v['parent'])
  return bad
 previous,current=issues('CTRL'),issues(arm)
 recurrent=[k for k,v in current.items() if not previous[k] and len(v)>=3]
 safe=not (O/'STOP.json').exists() and (a['failed']-z['failed'])/a['planned']<=.03 and not recurrent
 beyond_template=(a['a_success']>z['a_success'] or p>0 or a['c_gain']>z['c_gain'])
 clear=safe and ((p>=3 and s>=-1.5 and distributed(d['physical'])) or
                  (s>=3 and p>=0 and beyond_template and distributed(d['success'])))
 ev,consistent=evidence(arm,step)
 explore=safe and min(p,s)>=-2 and bool(consistent)
 onward=safe and min(p,s)>=0 and ((p0>=3 and s0>=0 and distributed(d0['physical'])) or (s0>=3 and p0>=1 and distributed(d0['success'])))
 return dict(clear=clear,explore=explore,long=onward,physical_pp=p,success_pp=s,physical_C0_pp=p0,success_C0_pp=s0,
    consistent=consistent,mechanism=ev,safe=safe,new_errors=recurrent,more_than_template=beyond_template,
    plausible=safe and (min(p,s)>=-3 or max(p,s)>0))
def eval_name(arms,step,n,test):
 return ('test' if test else 'dev')+f'_{n:03d}_{step:05d}_'+'-'.join(arms)
def evaluate(arms,step,n,until,test=False):
 dest=O/'evaluation'/(eval_name(arms,step,n,test)+'.json')
 if dest.exists():return readj(dest)
 section='test' if test else 'train'
 series=specs_for(arms,step,n,test)
 todo=[sp for specs in series.values() for sp in specs if not (O/'samples'/sp[2]/'results.csv').exists()]
 if todo:sweep(todo,until,section)
 groups=data_for(series,section)
 actual=summarize_groups(groups)
 gates={a:decide(a,actual,groups,step) for a in arms} if not test and step>=3000 else {}
 result=dict(step=step,n=n,candidates=arms,test=test,wall=time.time(),groups={a:[sp[2] for sp in parts] for a,parts in series.items()},gates=gates,**actual)
 dump(dest,result)
 msg='，'.join(f"{a} {v['physical']}/{v['success']}/{v['planned']}" for a,v in actual['arms'].items())
 logdecision(f"{'新留出' if test else '开发'} {n} 父体，{step} 步，依次为 physical、success、计划数。{msg}。")
 print('evaluated',dest.name,msg)
 return result
