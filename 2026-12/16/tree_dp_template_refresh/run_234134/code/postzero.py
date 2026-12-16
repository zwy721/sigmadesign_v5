from results import *
from collections import defaultdict
def run():
 guardfiles()
 assert readj(O/'checks/zero_pass.json')['protocol']==version
 diag=listed(O/'OFFLINE_DIRECTION_DIAG.csv')
 for r in diag:
  for k in ['id','parent','seed','N','cycles']:r[k]=int(r[k])
 cols=['physical_fail_direction','ok_direction','success','physical','ok_target','geometry']
 prs=[];directions=[]
 co=set.intersection(*[{grp(x) for x in diag if x['arm']==a} for a in ['LOCK25','REF25']])
 for a in ['LOCK25','REF25']:
  for group in ['all','shared','acyclic','cyclic','7+']:
   subgroup=[x for x in diag if x['arm']==a and (group=='all' or group=='shared' and grp(x) in co or group=='acyclic' and not x['cycles'] or group=='cyclic' and x['cycles'] or group=='7+' and x['N']>=7)]
   if not subgroup:continue
   for u,v in [('b','a'),('c','a'),('c','b')]:
    l,r=[[x for x in subgroup if x['mode']==j] for j in [u,v]]
    prs.extend(pair(l,r,group,a+' '+u+' - '+v,cols))
  for mode in 'abc':
   for scope in ['all','physical']:
    physical={(x['id'],x['seed']) for x in diag if x['arm']==a and x['physical']=='1'}
    ends=[r for r in listed(O/'checks/direction_ends.csv') if r['arm']==a and r['mode']==mode and (scope=='all' or (int(r['id']),int(r['seed'])) in physical)]
    for label in ['any','deg1_single','small_deg1_single','sp2/arom','sp3_deg2','other']:
     g=[v for v in ends if label=='any' or label==v['environment'] or (label=='small_deg1_single' and v['environment']=='deg1_single' and int(v['size']) in [3,4])]
     angles=[float(v['angle']) for v in g if v['angle']]
     quantiles=np.quantile(angles,[.1,.25,.5,.75,.9]).tolist() if angles else [None]*5
     directions.append(dict(arm=a,mode=mode,scope=scope,environment=label,ends=len(g),n=len(ends),pct=100*len(g)/len(ends) if ends else None,**dict(zip(['p10','q1','median','q3','p90'],quantiles))))
 export(O/'checks/offline_pairs.csv',prs);export(O/'checks/angle_summary.csv',directions)
 original=[r for r in listed(O/'checks/ARCHIVE.csv') if r['arm']=='EDM25' and r['panel']!='engineering']
 cycle=[x for x in original if int(x['cycles'])>0]
 assert len(original)==384
 note(f'开发集归档核对。原 EDM25 连通含环 {sum(int(r["connected"]) for r in cycle)} 条，断连含环 {sum(not int(r["connected"]) for r in cycle)} 条。方向端按度数与内部键型优先分类，角度取编号最小的片段内邻居。')
 print([r for r in directions if r['mode']=='a' and r['environment']=='small_deg1_single'])
 lock={str(p.relative_to(O)):digest(p) for p in [O/'FROZEN.json',O/'checks/zero_pass.json',O/'checks/tree_dp.json',O/'OFFLINE_DIRECTION_DIAG.csv',*sorted((O/'code').glob('*.py'))]}
 f=O/'SAMPLER_LOCK.json'
 if f.exists():assert lock==readj(f)
 else:dump(f,lock)
 note('阶段零通过。冻结正式求解器、推理、统计脚本与 CPU 检查哈希，允许六例工程验证。')
if __name__=='__main__':run()
