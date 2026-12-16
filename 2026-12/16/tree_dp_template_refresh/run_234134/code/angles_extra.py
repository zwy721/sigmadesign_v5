"""Descriptive angular decomposition for terminal single-neighbor sites. Never used in sampling."""
from results import *
from collections import defaultdict
def inspect():
 c.archive=PREV;setup('cpu',net=False)
 activate('EDM25')
 states={(r['arm'],int(r['id']),int(r['seed']),r['mode']):r for r in listed(O/'OFFLINE_DIRECTION_DIAG.csv')}
 detail=[]
 def angle(a,b):
  return math.degrees(math.acos(max(-1.,min(1.,float(torch.dot(unit(a),unit(b)))))))
 @lru_cache(4)
 def get(arm,i,sd):
  v=saved(H/'samples'/arm/(pkey(i,sd)+'.pt'))
  return pose(sample(i),v['T'],v['R'],24)
 for r in listed(O/'checks/direction_ends.csv'):
  if r['environment']!='deg1_single' or r['mode']!='a':continue
  arm=r['arm'];i,sd,e,a,b=map(int,(r['id'],r['seed'],r['e'],r['a'],r['b']))
  ob=get(arm,i,sd);s=sample(i);x=ob.core_pos.double()
  n=json.loads(r['neighbors'])[0]
  axis=unit(x[n]-x[a]);peer=unit(x[b]-x[a])
  alpha=angle(axis,peer)
  side=s.atoms[e].tolist().index(a)
  item={k:r[k] for k in ['id','parent','seed','arm','a','b','e','size']}
  item.update(angle=alpha,physical=states[arm,i,sd,'a']['physical'])
  for tag in 'abc':
   sel=json.loads(states[arm,i,sd,tag]['graph'])
   j=int(s.l.options[e][sel[str(e)],side])
   tip=unit(ob.tips[j].double()-x[a])
   beta=angle(axis,tip)
   u=peer-peer.dot(axis)*axis;v=tip-tip.dot(axis)*axis
   phi=angle(u,v) if min(float(u.norm()),float(v.norm()))>1e-6 else None
   item.update({tag+'_option':sel[str(e)],tag+'_cos':float(peer.dot(tip)),tag+'_template_angle':beta,
       tag+'_abs_torsion':phi,tag+'_best_free_axial_cos':math.cos(math.radians(alpha-beta))})
  assert abs(item['a_cos']-float(r['cos']))<1e-5
  detail.append(item)
 export(O/'checks/axis_decomposition.csv',detail)
 for arm in ['LOCK25','REF25']:
  part=[v for v in detail if v['physical']=='1' and v['arm']==arm and int(v['size']) in [3,4]]
  print(arm,len(part),'phi',np.median([x['a_abs_torsion'] for x in part if x['a_abs_torsion'] is not None]),'polar angle diff',np.median([abs(x['angle']-x['a_template_angle']) for x in part]),'pass_if_free',sum(x['a_best_free_axial_cos']>=.35 for x in part),'pass_b',sum(x['b_cos']>=.35 for x in part),'pass_c',sum(x['c_cos']>=.35 for x in part))
if __name__=='__main__':inspect()
