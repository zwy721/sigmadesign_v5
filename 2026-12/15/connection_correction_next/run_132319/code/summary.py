"""Offline export, hashes and checks only. Does not read candidate weights into a model."""
from data import *
import numpy as np
def get(p,default=None):
 return readj(O/p) if (O/p).exists() else default
def render(p,items,fields=()):
 p=O/p
 p.parent.mkdir(exist_ok=True,parents=True)
 with p.with_suffix('.writing').open('w',newline='') as f:
  keys=list(dict.fromkeys([*fields,*(k for x in items for k in x)]))
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
  for item in items:
   w.writerow({k:json.dumps(v,ensure_ascii=False,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in item.items()})
 p.with_suffix('.writing').replace(p)
def logs():
 for f in sorted((O/'curves').glob('*.jsonl')):
  with f.open() as fp:
   for line in fp:
    if line.endswith('\n'):yield json.loads(line)
def training(all_evals):
 rows=list(logs());rows.sort(key=lambda x:(x['arm'],x['step']))
 render('TRAINING_CURVES.csv',rows,['arm','step','wall_s','bond','template','rank','total','preclip','clipped','n','pairs'])
 keys={(r['arm'],r['step']):r for r in rows};assert len(keys)==len(rows)
 for (a,t),x in keys.items():
  assert x['n']==len(x['sigs'])==4 and x['pairs']<=16*x['eligible']
  if a=='RANK' and ('FULL',t) in keys and t<=3000:assert x['sigs']==keys['FULL',t]['sigs']
 checkpoints=[];blocks=[];best=get('best.json',{}).get('paired',{})
 for f in sorted((O/'models').glob('*/[0-9]*.json')):
  v=readj(f);a=v['arm'];t=v['step']
  assert digest(v['path'])==v['sha']
  closed=[x for x in all_evals if x['step']==t and a in x['arms']]
  v['closed_evaluations']=[dict(test=x['test'],n=x['n'],planned=x['arms'][a]['planned']) for x in closed]
  v['fixed_state_evaluated']=(O/'offline'/f'{t:05d}'/(a+'_scores.json')).exists()
  v['fully_evaluated']=any(x['n']>=64 and not x['test'] for x in closed) and v['fixed_state_evaluated']
  v['selected']=v['sha']==best.get(a,{}).get('sha')
  v['latest']=get('models/'+a+'/latest.json',{}).get('step')==t
  checkpoints.append(v)
  g=[keys[a,j] for j in range(t-999,t+1)]
  assert all(x['plan']==v['plan'] for x in g)
  avg={k:float(np.mean([x[k] for x in g])) for k in ['total','template','rank','bond','keep','preclip','clipped']}
  sums={k:sum(x[k] for x in g) for k in ['n','pairs','eligible','empty','empty_nonprior','right','true','unsupported','template_multi','template_valid','nprior']}
  blocks.append(dict(arm=a,ending_step=t,**avg,**sums,preclip_max=max(x['preclip'] for x in g),preclip_p95=float(np.percentile([x['preclip'] for x in g],95)),wall_s=g[-1]['wall_s']))
 render('TRAINING_BLOCKS.csv',blocks,['arm','ending_step'])
 dump(O/'CHECKPOINT_INDEX.json',dict(protocol=digest(O/'PROTOCOL.json'),best=best,checkpoints=checkpoints,training_lock=digest(O/'TRAIN_LOCK.json') if (O/'TRAIN_LOCK.json').exists() else None))
 return blocks
def offline():
 rows=[]
 for p in sorted((O/'offline').glob('*/**/*_scores.json')):
  name=p.name.removesuffix('_scores.json');step=int(p.parent.name)
  for cat,vals in readj(p).items():
   domain,k=cat.split('_')
   rows.append(dict(step=step,arm=name,source=domain,bucket=k,**vals))
 render('OFFLINE.csv',rows,['step','arm','source','bucket'])
 return rows
def names_for(p,splits):
 sd=p['eval_seeds']
 out={'train_C0':(splits['train'],p['train_seeds']),'mini_C0':(splits['dev'][:32],sd[:1]),'dev0_C0':(splits['dev'][:64],sd)}
 for path in (O/'banks').glob('*.json'):
  z=readj(path);out[path.stem]=(z['ids'],z['seeds'])
 for path in (O/'samples').iterdir():
  if not path.is_dir():continue
  base=path.name.partition('_')[0]
  if base=='mini':out[path.name]=(splits['dev'][:32],sd[:1])
  if base.startswith('dev'):
   k=int(base[-1]);out[path.name]=(splits['dev'][k*64:k*64+64],sd)
 if (O/'TEST_LOCK.json').exists():
  q=get('TEST_LOCK.json')
  for a in ['C0',*(a+'_'+str(v['step']).zfill(5) for a,v in q['files'].items())]:
   out['test_'+a]=(q['ids'],sd)
 for study in (O/'evaluation').glob('*.json'):
  for folders in readj(study)['groups'].values():
   for dest in folders:assert dest in out
 return out
def external_count(g):
 return sum(v['status']=='ok' for v in g),sum(v['status']=='condition_error' for v in g),sum(v['status']=='NOT_RUN' for v in g)
def sampling(protocol):
 splits=defaultdict(list)
 for row in protocol['samples']:splits[row['split']].append(row['id'])
 inp={int(x['id']):x for name in ['train','test'] if (O/(name+'_manifest.csv')).exists() for x in listed(O/(name+'_manifest.csv'))}
 collection={};records=[];alerts=[];motion=[];coverage=[];failure=[]
 for name,(ids,seeds) in sorted(names_for(protocol,splits).items()):
  path=O/'samples'/name
  frames=[];miss=Counter()
  stages=[Counter() for _ in range(3)]
  batch=[];meta=get(path/'version.json',{})
  for i in ids:
   for seed in seeds:
    tag=str(i)+'_'+str(seed);q=get(path/(tag+'.json'))
    counts=inp.get(i,{})
    if q:
     x=q['row'];assert x['id']==i and x['seed']==seed and x['init']
     assert x['N']==int(counts['N']) and q['version']==digest0 and x['model']==meta['model']
     assert x['a_physical']==x['b_physical'] and x['physical']==x['c_physical'] and x['success']==x['c_success']
     if x['status']=='ok':
      assert x['steps']==17 and x['a_bond_lengths_A']==x['b_bond_lengths_A']
      assert x['success']<=x['physical'] or x['N']==1
      for a in ['a','b','c']:
       expected=int(bool(json.loads(x[a+'_bond_lengths_A'])) and all(x[a+'_'+k] for k in ['valid','connected','absolute','all_atoms','collision_ok','region_ok']))
       assert expected==x[a+'_physical']
     else:failure.append(dict(source=name,id=i,seed=seed,error=x['error'],stage=x['steps'],category=x['failure_class']))
     assert x['steps']==len(q['steps'])
     for k,item in enumerate(q['steps']):
      assert k==item['k'] and item['dt']==protocol['dt'][k] and item['t']==protocol['time'][k] and item['noise']==protocol['noise'][k]
      z=stages[0 if k<4 else 1 if k<=10 else 2]
      z['moves']+=1;z['warnings']+=int(bool(item['warnings']))
      for m in ['centroid_step_A','atom_step_A','max_radius_A','atom_radius_A','ortho_det_max','reset_A']:
       z[m]=max(z[m],item[m])
      if item['warnings']:alerts.append(dict(source=name,id=i,seed=seed,**item))
     if x['saved']:
      frames.append(x['saved'])
      miss[x['failure_class'] or 'ok']+=1
    else:
     x=dict(id=i,seed=seed,parent=counts.get('parent'),N=counts.get('N'),status='NOT_RUN',model=meta.get('model'),success=0,physical=0,truth=counts.get('truth'))
    rec=dict(source=name,split=counts.get('split','test'),low_rank=counts.get('low_rank'),mono=counts.get('mono'),**x)
    records.append(rec);batch.append(rec)
  collection[name]=batch
  ok,bad,unrun=external_count(batch)
  coverage.append(dict(source=name,planned=len(batch),attempted=ok+bad,complete=ok,failed=bad,unrun=unrun,frames=sum(frames),missing_from_attempted=len(frames)*10-sum(frames),statuses_with_frames=dict(miss),model_sha=meta.get('sha')))
  for j,z in enumerate(stages):motion.append(dict(source=name,stage=j,**z))
 render('PER_TRAJECTORY_RESULTS.csv',records,['source','split','model','id','parent','seed','N','status','steps','physical','success'])
 render('CACHE_COVERAGE.csv',coverage,['source','planned','attempted','complete','failed','unrun'])
 render('checks/motion_summary.csv',motion)
 render('checks/motion_warnings.csv',alerts,['source','id','seed','k','warnings'])
 render('checks/failures.csv',failure,['source','id','seed','category','stage'])
 return collection,coverage

def reports(collection,evals):
 results=[];strata=[];paired=[]
 def summarize(g,context):
  m=len(g);ok,bad,miss=external_count(g)
  for choice,label in [('a','motion'),('b','templates_only'),('c','free')]:
   counted={k:sum(v.get(choice+'_'+k,0) for v in g) for k in ['physical','success','all_atoms','valid','connected','absolute','geometry','collision_ok','region_ok','nonbond_clashes','pocket_clashes','short','long','bad_direction']}
   data=dict(**context,readout=choice,rule=label,planned=m,attempted=m-miss,complete=ok,failures=bad,unrun=miss,
         **counted,physical_pct=100*counted['physical']/m,success_pct=100*counted['success']/m,
         retries=sum(v.get('retry_events',0)>0 for v in g),warning_trajectories=sum(v.get('warnings',0)>0 for v in g))
   if choice!='a':
    prev='a' if choice=='b' else 'b'
    delta=[v.get(choice+'_success',0)-v.get(prev+'_success',0) for v in g]
    data.update(flips_plus=delta.count(1),flips_minus=delta.count(-1),net=sum(delta))
   if choice=='c':
    d={k:sum(int(v.get(k,0) or 0) for v in g) for k in ['truth','tp','pred','fp','reference_success','novel_success','exact_sym','exact_index']}
    data.update(d,fn=d['truth']-d['tp'],F1=2*d['tp']/max(1,d['pred']+d['truth']),precision=d['tp']/max(1,d['pred']),recall=d['tp']/max(1,d['truth']))
   results.append(data)
 for ev in evals:
  h=dict(panel='test' if ev['test'] else 'dev',parents=ev['n'],step=ev['step'],trial=ev['trial'])
  for arm,dirs in ev['groups'].items():
   g=[v for name in dirs for v in collection[name]]
   expected=ev['arms'][arm]
   assert len(g)==ev['n']*(1 if ev['n']==32 else 3)
   multi=[x for x in g if x['N']>1]
   for k in ['physical','success','a_success','b_success','a_physical','c_success']:
    assert sum(x[k] for x in multi)==expected[k]
   for key,group in [('multi',multi),('single',[x for x in g if x['N']==1])]:
    if group:summarize(group,dict(h,arm=arm,population=key))
   for column in ['N','seed','mono','low_rank']:
    for level in sorted({v[column] for v in multi}):
     subset=[v for v in multi if v[column]==level]
     strata.append(dict(h,arm=arm,by=column,level=level,planned=len(subset),physical=sum(x['physical'] for x in subset),
       success=sum(x['success'] for x in subset),failed=sum(x['status']!='ok' for x in subset)))
  for contrast,values in ev['contrasts'].items():
   for metric,d in values.items():paired.append(dict(h,contrast=contrast,metric=metric,**d))
 render('SUMMARY.csv',results,['trial','panel','parents','step','population','arm','readout','rule','planned','attempted','complete','failures','unrun','physical','success'])
 render('STRATA.csv',strata,['trial','arm','by','level'])
 render('PAIRED.csv',paired,['trial','contrast','metric','pp','ci'])
 return results
digest0=digest(O/'PROTOCOL.json')
def run():
 for file,sha in readj(O/'FROZEN.json').items():assert digest(O/file)==sha
 if (O/'TRAIN_LOCK.json').exists():
  for file,sha in get('TRAIN_LOCK.json')['code'].items():assert digest(O/'code'/file)==sha
 studies=sorted([dict(readj(p),trial=p.stem) for p in (O/'evaluation').glob('*.json')],key=lambda x:x['wall'])
 blocks=training(studies)
 offline_rows=offline()
 collection,coverage=sampling(readj(O/'PROTOCOL.json'))
 results=reports(collection,studies)
 print('verified',len(studies),'evaluations',len(blocks),'blocks',len(offline_rows),'offline rows',len(results),'endpoints',sum(v['attempted'] for v in coverage),'trajectories')
if __name__=='__main__':run()
