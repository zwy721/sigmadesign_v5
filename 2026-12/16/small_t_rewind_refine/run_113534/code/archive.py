from analysis_io import *
from tree_decode import check
hashes={v:k for k,v in (line.split('  ',1) for line in (H/'SAMPLES.sha256').read_text().splitlines())}
base_names=['OLD18_BASE','REF25_BASE']
metrics='ok_nonbond collision_ok ok_protein ok_overlap absolute ok_target ok_direction region_ok physical success valid connected all_atoms'.split()
def archive_files(a,i,sd):
 fn='samples/'+spec(a)['origin']+'/'+pkey(i,sd)
 for ext in ('.json','.pt'):
  p=fn+ext
  if ext=='.pt' and not (H/p).exists():
   assert p not in hashes
   yield None
  else:
   assert digest(H/p)==hashes[p],p
   yield readj(H/p) if ext=='.json' else saved(H/p)
def raw_selected(v):
 return {int(e):int(k) for e,k in v.items()}
def load_base(a,i,sd):
 obj,v=archive_files(a,i,sd)
 r=obj['row'].copy()
 assert obj['protocol']==proto['previous'] and r['id']==i and r['seed']==sd
 if v is None:
  assert i==160195 and a=='REF25_BASE' and r['status']=='reference_capacity'
 else:
  assert v['protocol']==proto['previous'] and v['id']==i and v['seed']==sd
  T,R=v['T'],v['R'];x,err=validate(sample(i),T,R)
  assert hash_t(T,R)==r['terminal']==obj['steps'][-1]['post']
  assert hash_t(x)==hash_t(v['core_A']) and torch.equal(x,v['core_A'])
  assert v['output']==raw_selected(obj['output'])
  check(sample(i),v['output'])
 r.update(arm=a)
 return r,v
def verify():
 c.archive=PREV;setup('cpu',False)
 for path,h in proto['hashes'].items():assert digest(H/path)==h
 report=[]
 for fname in ('checks/engineering.csv','PER_TRAJECTORY_RESULTS.csv'):
  for a in base_names:
   activate(a)
   for src in listed(H/fname):
    if src['arm']!=spec(a)['origin']:continue
    i,sd=int(src['id']),int(src['seed']);r,v=load_base(a,i,sd)
    assert r['status']==src['status']
    rec=dict(id=i,seed=sd,base=a,status=r['status'],eligible=int(r.get('connected',0)),sample_sha=hashes.get('samples/'+src['arm']+'/'+pkey(i,sd)+'.pt',''))
    if v is not None:
     s=sample(i);ob=pose(s,v['T'],v['R'],spec(a)['terminal'])
     assert torch.equal(ob.core_pos,v['core_A'])
     q=rawscore(s,SimpleNamespace(**v),v['output'],ob)
     for k,x in q.items():assert r[k]==x and src[k]==('' if x is None else str(x)),(i,k,x,src[k])
     assert r['terminal']==src['terminal'] and json.loads(src['output'])==json.loads(r['output'])
     rec.update(core_sha=hash_t(ob.core_pos),terminal=r['terminal'],metrics=len(q),success=r['success'],physical=r['physical'],ok_nonbond=r['ok_nonbond'])
    else:assert src['physical']==src['success']=='0'
    report.append(rec)
  if fname.startswith('checks'):assert len(report)==12
 assert len(report)==780
 for a,z in zip(base_names,[[341,219,235,289],[381,251,270,306]]):
  t=[x for x in report[12:] if x['base']==a]
  assert len(t)==384 and [sum(x.get(f,0) for x in t) for f in ('eligible','success','physical','ok_nonbond')]==z
 export(O/'checks/archive.csv',report)
 dump(O/'checks/archive.json',dict(ok=True,protocol=version,rows=len(report),states=sum('core_sha' in r for r in report),metric_errors=0,matched_files=True))
 note('归档核验通过。12 条工程与 768 条开发记录。对每份可用终态核对文件 SHA、T/R 哈希、核心实原子逐位复算及全部原始指标。')
 progress('ARCHIVE_PASSED')
if __name__=='__main__':
 try:verify()
 except BaseException:
  dump(O/'STOP.json',dict(stage='archive',reason=traceback.format_exc()));raise
