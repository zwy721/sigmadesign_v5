"""Locked real/marginal development states and matched correction counts."""
from learn import *
def offline_root(step):return O/'offline'/f'{step:05d}'
def off_file(arm,step):return offline_root(0 if arm=='C0' else step)/(arm+'.json')
def load_checkpoint(arm,step):
 m=copy.deepcopy(c.dec)
 p=path_for(arm,step);meta=readj(p.with_suffix('.json'))
 assert digest(p)==meta['sha']
 state=saved(p)
 assert state['step']==step and state['arm']==arm
 m.load_state_dict(state['decoder']);m.eval()
 assert digest_model(m)==meta['model_sha']
 return m

def per_state(s,ob,h,f,kind,anchor):
 raw=heads(s,ob,h)
 sel,num,above=assess.final(s,logits(raw))
 truth=int(label_index()[s.i]['truth'])
 y,K=supervision(s.l,labels(s.i)['targets'])
 pos=set((y>0).nonzero().flatten().tolist())
 chosen=set(sel);tp=len(chosen&pos)
 score,match=[],0
 for e,v in K.items():
  if e in sel and v.mask[sel[e]]:match+=1
  if len(v.mask)>1:score.append(float(v.loss(torch.from_numpy(raw[1][e]))))
 stats=assess.compare(s,sel,{'valid':0,'connected':0,'success':0})
 assert stats['tp']==tp and stats['truth']==truth
 try:options(s,sel);legal=True
 except (AssertionError,StopIteration):legal=False
 values=raw[0]
 local=hard_pairs(s.i,f['k'],values)
 if anchor is None:anchor=local
 def right(pairs):return sum(int(values[a]>values[b]) for a,b in pairs)
 old=set(f['old']) if kind=='real' else set()
 return dict(truth=truth,supported=len(pos),expressible=int(len(pos)==truth),tp=tp,fp=len(chosen)-tp,fn=truth-tp,pred=len(chosen),exact=stats['exact_sym'],
     corrected=len((chosen-old)&pos),removed=len(old-chosen-pos),lost=len((old-chosen)&pos),new_fp=len(chosen-old-pos),kept=len(pos&old&chosen),
     compatible=int(legal and bool(chosen)),nonempty=int(bool(chosen)),full_reference_templates=int(legal and match==truth==len(sel)),
     matched_templates=match,template_edges=len(K),multi_edges=len(score),template_loss=float(np.mean(score)) if score else None,
     template_sum=sum(score),limited=num,candidates=len(y),above=above,n_rank=len(local),right_local=right(local),
     pool_pairs=anchor,right_common=right(anchor),pair_states=int(bool(anchor)),pred_graph=sel,positive=sorted(pos))

def aggregate(g):
 vals={k:sum(v[k] for v in g) for k in ('tp fp fn truth supported pred exact expressible corrected removed lost kept new_fp compatible nonempty full_reference_templates matched_templates template_edges multi_edges template_sum n_rank right_common right_local pair_states candidates above'.split()+
  [a+'_vs_'+b for b in ('C0','CTRL') for a in ('recover','delete','remove','extra_fp','retain','stay_negative')])}
 vals.update(n=len(g),parents=len({r['parent'] for r in g}),expressible_exact=sum(r['exact']*r['expressible'] for r in g),
   f1=2*vals['tp']/max(1,vals['pred']+vals['truth']),precision=vals['tp']/max(1,vals['pred']),recall=vals['tp']/max(1,vals['truth']),
   template_ce=vals['template_sum']/max(1,vals['multi_edges']),rank_accuracy=vals['right_common']/max(1,vals['n_rank']),
   molecule_template_ce=sum((r['template_loss'] or 0.) for r in g)/max(1,len(g)),
   exact_rate_expressible=sum(r['exact']*r['expressible'] for r in g)/max(1,vals['expressible']))
 return vals

def rollup(g):
 grouped=defaultdict(list)
 for v in g:grouped[v['parent']].append(v)
 agg=aggregate(g)
 macro=[aggregate(h) for h in grouped.values()]
 for k in ['f1','precision','recall','template_ce','exact_rate_expressible','rank_accuracy']:
  values=[p[k] for p in macro if (k!='rank_accuracy' or p['n_rank']) and (k!='template_ce' or p['multi_edges']) and (k!='exact_rate_expressible' or p['expressible'])]
  agg['parent_'+k]=float(np.mean(values)) if values else None
 for k in ['pred','tp','fp','fn','recover_vs_C0','delete_vs_C0','remove_vs_C0','extra_fp_vs_C0','recover_vs_CTRL','delete_vs_CTRL','remove_vs_CTRL','extra_fp_vs_CTRL']:
  agg['parent_'+k]=float(np.mean([p[k]/p['n'] for p in macro]))
 return agg

def group_labels(k):
 return ['all','k'+str(k)]+(['decision','middle' if k<=10 else ('late' if k<17 else 'terminal')] if k>0 else ['prior'])
def repack(data,ctrl,base,arm,step):
 a=data['records'];b=ctrl['records'];z=base['records']
 groups=defaultdict(list)
 for v,w,u in zip(a,b,z,strict=True):
  assert v['sig']==w['sig']==u['sig'] and v['pool_pairs']==w['pool_pairs']==u['pool_pairs']
  def selected(r):return set(map(int,r['pred_graph']))
  pos=set(v['positive']);out=selected(v)
  for key,ref in [('CTRL',w),('C0',u)]:
   ini=selected(ref)
   metrics=dict(recover=len((out-ini)&pos),delete=len((ini-out)&pos),retain=len(out&ini&pos),remove=len(ini-out-pos),
      extra_fp=len(out-ini-pos),stay_negative=v['candidates']-len(ini|out|pos))
   assert metrics['recover']-metrics['delete']==v['tp']-ref['tp']
   assert metrics['extra_fp']-metrics['remove']==v['fp']-ref['fp']
   v.update({k+'_vs_'+key:t for k,t in metrics.items()})
  for label in group_labels(v['k']):groups[v['domain']+'_'+label].append(v)
 stats={k:rollup(g) for k,g in groups.items()}
 dump(offline_root(step)/(arm+'_scores.json'),stats)
 export(offline_root(step)/(arm+'_states.csv'),[dict(v,arm=arm,step=step,pred_graph=json.dumps(v['pred_graph'],sort_keys=True)) for v in a])
 return stats

@torch.no_grad()
def diagnose(arms,step,until):
 start=time.time()
 requested=list(dict.fromkeys(['C0','CTRL',*arms]))
 todo=[a for a in requested if not off_file(a,step).exists()]
 if not todo and all((offline_root(step)/(a+'_scores.json')).exists() for a in requested):return
 progress('fixed_states',active=requested,checkpoint=step,planned=32,done=0)
 orig=c.dec
 try:
  models={a:(orig if a=='C0' else load_checkpoint(a,step)) for a in todo}
  rec={a:[] for a in todo}
  sd=proto['eval_seeds'][0]
  anchors={}
  if 'C0' not in models:
   for r in readj(off_file('C0',step))['records']:anchors[r['sig']]=r['pool_pairs']
  if todo:
   for j,i in enumerate(ids_for('dev',32)):
    if time.time()>until:raise TimeoutError('fixed state budget')
    obj=record(i,sd,'mini_C0')
    for kind in ('real','noise'):
     frames=[f for f in obj['frames'] if kind=='real' or f['k']>0]
     for off in range(0,len(frames),4):
      block=frames[off:off+4]
      points=reads([(i,sd,f,int(kind=='noise')) for f in block])
      for f,(ob,h,sig) in zip(block,points):
       for a,m in models.items():
        c.dec=m
        if a!='C0':assert sig in anchors
        v=per_state(sample(i),ob,h,f,kind,anchors.get(sig))
        anchors[sig]=v['pool_pairs']
        rec[a].append(dict(id=i,parent=int(rows[i]['parent']),seed=sd,N=int(rows[i]['N']),k=f['k'],t=f['t'],domain=kind,sig=sig,**v))
    if (j+1)%8==0:progress('fixed_states',active=requested,checkpoint=step,done=j+1)
   for a in todo:
    dump(off_file(a,step),dict(source=digest(__file__),protocol=version,sha=digest(ck if a=='C0' else path_for(a,step)),records=rec[a]))
 finally:c.dec=orig
 data={a:readj(off_file(a,step)) for a in requested}
 for a,d in data.items():
  assert d['protocol']==version and d['sha']==digest(ck if a=='C0' else path_for(a,step))
  repack(d,data['CTRL'],data['C0'],a,step)
 with open(O/'logs/performance.jsonl','a') as f:print(json.dumps(dict(group='offline_'+str(step),n=32,arms=len(todo),wall_s=time.time()-start)),file=f)
 gc.collect();torch.cuda.empty_cache()

def scores(arm,step,kind='real_decision'):
 return readj(offline_root(step)/(arm+'_scores.json'))[kind]

