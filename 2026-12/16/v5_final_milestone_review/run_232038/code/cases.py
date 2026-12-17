from review_io import *
from collections import defaultdict
from rdkit import Chem,rdBase
from shutil import copyfile
import math
rdBase.DisableLog('rdApp.warning')
p=ROOT/'presentation';d=ROOT/'official';src=Path(readj('experiments/2026-12/12/library_label_fix/runs/data/test/manifest.json')['data_root'])
info={r['id']:r for r in listed(d/'INPUT_MANIFEST.csv')}
idx=defaultdict(dict)
for r in listed(d/'PER_TRAJECTORY_RESULTS.csv'):
 if int(r['N'])>1:idx[r['id'],r['seed']][r['arm']]=r
def dist(r):return float(r['min_nonbond_A'] or 0.)
def faults(x):
 res=[k for k in metrics[:7] if not int(x['raw_'+k])]
 return '完整通过' if int(x['success']) else '、'.join(res) or '绝对键长或化学图'
used=set();cases=[]
def select(kind,aa,bb,pred,order):
 eligible=[]
 for key,rr in idx.items():
  x,y=rr[aa],rr[bb]
  if key[0] in used or x['success']!='0' or y['success']!='1' or x['complete']!='1' or not pred(x,y):continue
  eligible.append((order(x,y),key,x,y))
 assert eligible,kind
 _,key,x,y=max(eligible,key=lambda z:z[0]);used.add(key[0]);cases.append((kind,x,y))
for limit in [6,2]:
 select('双未见',ORIG,FINAL,lambda a,b:int(a['N'])>=limit and a['OFFICIAL_C0_UNSEEN_STRICT']=='1',lambda a,b:(int(a['N']),int(a['connected']),int(a['nonbond_clashes'])))
for body in ['27/','13/']:
 def good(a,b):return [f for f in json.loads(a['folds']) if f['body'].startswith(body) and f['tip_A']<1.6 and f['mapped_deg']<80]
 select('倒伞',OPEN,BASELINE,lambda a,b:bool(good(a,b)),lambda a,b:(a['atom_pairs']==b['atom_pairs'],a['connected']=='1',-min(f['tip_A'] for f in good(a,b))))
for limit in [3,3]:
 select('W1',ZERO,W,lambda a,b:int(a['hop3'])+int(a['hop4plus'])>0 and a['hop2']=='0' and a['atom_pairs']==b['atom_pairs'] and int(a['pocket_clashes'])==0 and int(b['pocket_clashes'])==0,lambda a,b:(int(a['nonbond_clashes']),dist(b)-dist(a)))
cases=cases[2:]+cases[:2]
sdf={}
for a in {r['arm'] for k,x,y in cases for r in (x,y)}:
 for block in (d/'structures'/(a+'.sdf')).read_bytes().split(b'$$$$\n'):
  if block.strip():sdf[block.splitlines()[0].decode()]=block+b'$$$$\n'
notes=['# PyMOL 结构对照 · 官方面板','每例均取同一复合物、种子、冻结权重和起始姿态。按预定义机制从成功转化中挑选，案例不用于成功率估计。蛋白为原始 pocket10 截取，所有配体均在原蛋白坐标系，未做事后叠合。红色为优化前，青色为优化后。进入各子目录后在 PyMOL 中执行 `@view.pml`。原始配体只供展示，未用于自检选优。','表中列出有坐标时原始自检失败项。全分母统计另将断连轨迹各项记为 0。观察原子对的距离与全分子最短非键距离分别列出，原子编号从 1 开始。PyMOL 请使用空白会话，脚本会重置当前对象。']
checks=[]
for j,(kind,x,y) in enumerate(cases,1):
 i=x['id'];id0=f"{j:02d}_id{i}_s{x['seed']}";fld=p/'cases'/id0;fld.mkdir(exist_ok=True)
 orig=info[i]
 for key,f in [('pocket','pocket.pdb'),('ligand','reference.sdf')]:
  copyfile(src/orig[key],fld/f);assert digest(src/orig[key])==digest(fld/f)
 mols=[]
 for tag,r in [('before',x),('after',y)]:
  f=fld/(tag+'.sdf');f.write_bytes(sdf[r['sdf_name']]);m=Chem.SDMolSupplier(str(f),removeHs=False)[0];assert m.GetProp('_Name')==r['sdf_name'];mols.append(m)
  assert m.GetProp('success')==r['success'] and m.GetProp('output_hash')==r['output_hash']
 assert [a.GetAtomicNum() for a in mols[0].GetAtoms()]==[a.GetAtomicNum() for a in mols[1].GetAtoms()]
 line=''
 if kind=='倒伞':
  f=min(json.loads(x['folds']),key=lambda t:t['tip_A']);a,b=f['peer'],f['other']
  msg=f"历史模板 `{f['body']}` 的 donor {f['donor']}、映射 {f['order']} 命中筛除规则，最小角度从 {f['donor_deg']:.1f}° 映射到 {f['mapped_deg']:.1f}°。tip 至邻居为 {f['tip_A']:.3f} Å。改用 M2 后通过。"+('两组最终选边一致。' if x['atom_pairs']==y['atom_pairs'] else '两组选边也有变化，不能单独归因于这一个端口。')
 elif kind=='W1':
  a,b,h,_=min(json.loads(x['contacts']),key=lambda v:v[-1]);msg=f"同一 M2 首遍起点、同一组固定原子端点。零排斥时存在 hop {h} 的非键碰撞，加入 W1 后消失，前后蛋白碰撞均为零。"
 else:
  msg='同一严格双未见复合物的全配方对照，涉及解码、模板和精修多项变化。'
  if json.loads(x['contacts']):a,b,h,_=min(json.loads(x['contacts']),key=lambda v:v[-1])
  else:a=b=None
 if a is not None:
  import numpy as np
  vals=[np.linalg.norm(m.GetConformer().GetPositions()[a]-m.GetConformer().GetPositions()[b]) for m in mols]
  msg+=f' 观察原子 {a+1}、{b+1}，距离 {vals[0]:.3f} → {vals[1]:.3f} Å。'
  line=f'distance d_old, before and index {a+1}, before and index {b+1}\ndistance d_new, after and index {a+1}, after and index {b+1}\ncolor salmon, d_old\ncolor teal, d_new\ndisable d_new\n'
 (fld/'view.pml').write_text('''reinitialize
set retain_order, 1
load pocket.pdb, pocket
load reference.sdf, reference
load before.sdf, before
load after.sdf, after
hide everything
bg_color white
show cartoon, pocket
color gray80, pocket
set cartoon_transparency, 0.4
show sticks, before or after
color salmon, before
color teal, after
set stick_radius, 0.16
show lines, byres (pocket within 3.5 of after)
disable reference
set label_color, black
set dash_width, 3
'''+line+'''orient before or after
zoom before or after, 4
set ray_opaque_background, on
''')
 links=' · '.join(f'[{tag}](cases/{id0}/{f})' for tag,f in [('口袋','pocket.pdb'),('参考','reference.sdf'),('优化前','before.sdf'),('优化后','after.sdf'),('PyMOL','view.pml')])
 notes.extend([f"## {j}　{kind}　ID {i}　N = {x['N']}　种子 {x['seed']}",f"父体 {x['parent']}，严格双未见{'是' if x['OFFICIAL_C0_UNSEEN_STRICT']=='1' else '否'}。{links}",f"原始口袋 `{orig['pocket']}`  \n原始配体 `{orig['ligand']}`",msg])
 table=['|方案|未通过项|非键最短 Å|非键对|蛋白最短 Å|蛋白对|方向错误|目标超差|physical|success|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in (x,y):
  table.append(f"|{r['arm']}|{faults(r)}|{dist(r):.3f}|{float(r['min_pocket_A']):.3f}|".replace(f"|{float(r['min_pocket_A']):.3f}|",f"|{r['nonbond_clashes']}|{float(r['min_pocket_A']):.3f}|")+ '|'.join(r[k] for k in ('pocket_clashes','bad_direction','n_targets_bad','physical','success'))+'|')
 notes.append('\n'.join(table))
 checks.append(dict(kind=kind,folder=id0,id=i,parent=x['parent'],seed=x['seed'],N=x['N'],strict=x['OFFICIAL_C0_UNSEEN_STRICT'],left=x['arm'],right=y['arm'],old_min=dist(x),new_min=dist(y),ligand=orig['ligand'],protein=orig['pocket']))
(p/'CASES_ZH.md').write_text('\n\n'.join(notes)+'\n')
export(p/'cases/index.csv',checks);print([(r['kind'],r['folder'],r['N']) for r in checks])
