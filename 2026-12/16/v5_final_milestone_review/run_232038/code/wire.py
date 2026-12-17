from common_io import *
M=Path(os.environ['MIRROR']);D=Path(os.environ['ROOT'])/'code'
s=(M/'code/probe.py').read_text()
s=s[:s.index('fixed=set')] + '''fixed=set(arms)-{'M2_OPEN_BASE'}
def select_bank(arm):
 if not hasattr(c,'m2'):
  p=O.parent/'bodies_clean.pt'
  assert digest(p)==proto['bank']['new']==proto['bank']['pinned']
  c.m2=c.Layouts(saved(p))
 if c.layouts is not c.m2:
  c.sample.cache_clear();c.layouts=c.m2
''' + s[s.index('floor=cfg'):]
s=s.replace('verified_heads(active,k) if arm.startswith("M1") else predict(active,k)','predict(active,k)')
s=s[:s.index(" elif arm in ('R_M2_MAIN'")]+s[s.index(' if arm in fixed:',s.index(" elif arm in ('R_M2_MAIN'")):]
s=s.replace("  if row.get('eligible'):", "  if arm.endswith('SPARSE'):assert row['eligible'] and not row['success']\n  if row.get('eligible'):")
(D/'probe.py').write_text(s)
s=(M/'code/runner.py').read_text()
s=s.replace("O/'checks/main.sha256'","O.parent/'checks/source.sha256'").replace(" assert readj(O/'checks/unit_tests.json')['protocol']==version and readj(O/'checks/unit_tests.json')['ok']"," assert readj(O.parent/'checks/stage0.json')[O.name]['protocol']==version")
s=s.replace(' assert all(digest(O/p)==v for p,v in lock.items())',' assert all(digest(O.parent/p)==v for p,v in lock.items())')
s=s.replace(" print('worker',",""" assert not torch.backends.cudnn.allow_tf32 and not torch.is_autocast_enabled()
 assert torch.get_float32_matmul_precision()=='highest'
 for module in (c.enc,c.dec,c.d):
  assert all(x.dtype==torch.float32 and not x.requires_grad for x in module.parameters())
 select_bank(arms[0]);torch.cuda.synchronize()
 print('fp32 tf32 off',os.getpid(),flush=True)
 print('worker',""")
s=s.replace('   reply.put((\'batch\'',"""   torch.cuda.synchronize()
   reply.put(('batch'""")
s=s.replace("  for panel in ['first32','next96']:\n   packs=batches(panel)","  for panel in ['test','singles']:\n   if not proto[panel]:continue")
s=s.replace('    todo=[v for v in packs if not all(done(arm,j) for j in v)]','''    start=time.perf_counter()
    packs=batches(panel)
    if arm.endswith('SPARSE'):
     chosen=[]
     for i,sd in sum(packs,[]):
      r=readj(loc(arms[0],i,sd))['row']
      if r['eligible'] and not r['success']:chosen.append((i,sd))
     dump(O/'checks'/(panel+'_trigger.json'),chosen)
     packs=[chosen[j:j+4] for j in range(0,len(chosen),4)]
    todo=[v for v in packs if not all(done(arm,j) for j in v)]
    if not packs:
     with open(O/'logs/performance.jsonl','a') as f:print(json.dumps(dict(panel=panel,arm=arm,n=0,wall_s=time.perf_counter()-start,steps=0)),file=f)''')
s=s.replace('    start=time.perf_counter();completed=0','    completed=0')
s=s.replace("    info=dict(panel=panel","""    if arm.endswith('SPARSE'):
     picks=[]
     for i,sd in chosen:
      b=readj(loc(arms[0],i,sd))['row'];v=readj(loc(arm,i,sd))['row']
      assert v['complete'] and v['steps']==9
      adopt=v['success'] or (v.get('min_nonbond_A') or 0)>(b.get('min_nonbond_A') or 0)
      picks.append([i,sd,int(adopt)])
     dump(O/'checks'/(panel+'_adopt.json'),picks)
    info=dict(panel=panel""")
(D/'runner.py').write_text(s)
