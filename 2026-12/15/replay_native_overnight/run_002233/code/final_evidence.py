"""Descriptive attribution only, invoked after the four locked groups have completed."""
from data import *
def audit_endpoints():
 test=readj(O/'TEST_RESULTS.json')
 decision=readj(O/'TEST_LOCK.json')
 proof=readj(O/'checks/evaluation_integrity.json')
 assert proof['ok'] and proof['test_hash']==digest(O/'TEST_RESULTS.json')
 assert decision['time']<=(O/'test_manifest.csv').stat().st_mtime
 labels=listed(O/'train_manifest.csv')+listed(O/'test_manifest.csv')
 assert len(labels)==len({x['parent'] for x in labels})
 for row in labels:
  for folder,key in (('labels','label_sha'),('inputs','input_sha')):
   assert digest(O/folder/(row['id']+'.pt'))==row[key]
 with gzip.open(L/'plans.jsonl.gz') as f:smiles={v['graph']:v['smiles'] for v in map(json.loads,f)}
 old=listed(D/'INPUT_MANIFEST.csv')
 known={x['parent'] for x in old}
 assert not {hashlib.sha256(smiles[int(row['parent'])].encode()).hexdigest()[:20] for row in labels}&known
 checksum={}
 for path in sorted((O/'models').glob('r*/*.pt')):
  checksum[str(path.relative_to(O))]=digest(path)
 dump(O/'checks/checkpoint_sha256.json',checksum)
 all_groups=[]
 for arm in ('C0','A','B','B_FIXED'):
  raw=listed(O/'samples'/('test_'+arm)/'results.csv')
  g=[x for x in raw if int(x['N'])>1]
  tab=test['arms'][arm]
  good=[x for x in g if x['status']=='ok']
  phys=[x for x in good if int(x['physical'])]
  assert len(phys)==tab['physical']
  failures=Counter((int(x['bad_length'])>0,int(x['bad_direction'])>0) for x in phys)
  assert failures[False,False]==tab['success']
  swaps=Counter((json.loads(x['output']).keys()==json.loads(x['last']).keys(),int(x['success'])-int(x['last_success'])) for x in good)
  assert sum(k[1]*v for k,v in swaps.items())==tab['success']-tab['last_success']
  row=dict(arm=arm,physical=len(phys),target_only=failures[True,False],direction_only=failures[False,True],both=failures[True,True],
           success=tab['success'],last_success=tab['last_success'],template_promote=swaps[True,1],template_demote=swaps[True,-1],
           endpoint_promote=swaps[False,1],endpoint_demote=swaps[False,-1],
           build_k0=sum(x['status']!='ok' and int(x['steps'])==0 for x in g),build_later=sum(x['status']!='ok' and int(x['steps'])>0 for x in g))
  all_groups.append(row)
 export(O/'checks/physical_to_joint.csv',all_groups)
 passing=[v for v in listed(O/'checks/offline_by_step.csv') if v['pair']==f"{decision['recipe']['name']}_pair_{decision['step']:05d}" and v['domain']=='replay']
 report=[]
 for k in range(2,17,2):
  v={z['arm']:z for z in passing if int(z['k'])==k}
  a,b=v['A'],v['B']
  report.append(dict(k=k,n=int(b['states']),tp=int(b['tp'])-int(a['tp']),fp=int(b['fp'])-int(a['fp']),
   f1_pp=100*(float(b['f1'])-float(a['f1'])),template_ce=float(b['template_ce'])-float(a['template_ce'])))
 dump(O/'checks/attribution.json',dict(checked_input_and_label_pairs=len(labels),old_parents=len(known),old_shared=0,
    test_model=decision['recipe'],ckpt_count=len(checksum),dev=report,holdout=all_groups))
 return report,all_groups
def findings(proof):
 if not proof:return []
 t=proof['holdout']
 c,a,b,f=t
 out=['','### 实际几何与终态读出','',
 '先保留实原子完整、化学有效、连通、绝对键长、碰撞及区域全部合格的轨迹，再检查模板目标和方向。以下三列扣减互斥。','',
 '|组|物理组合|仅目标误差超限|仅方向不符|两者皆有|原始联合成功|','|---|---|---|---|---|---|']
 for q in t:out.append('|'+'|'.join(str(q[k]) for k in ('arm','physical','target_only','direction_only','both','success'))+'|')
 gain=b['success']-a['success'];net=b['physical']-a['physical']
 out+=['',f"B 相对 A 的联合成功净增 {gain:+d}。物理组合净增 {net:+d}，模板目标或方向额外淘汰的条数减少 {gain-net}。这解释了两个计数方向不同。两组经历了不同的运动和端点选择，本分解无法将差异单独归给模板解释。",'',
 '再固定每条轨迹的终态坐标，以末运动图和终态自由读出各评一次。下表比较同一坐标下仅换模板或连同端点一起更换时的判定变化。','',
 '|组|末运动图成功|仅换模板转成功/转失败|换端点转成功/转失败|共同读出成功|首次/后续构图异常|','|---|---|---|---|---|---|']
 for q in t:out.append(f"|{q['arm']}|{q['last_success']}|{q['template_promote']}/{q['template_demote']}|{q['endpoint_promote']}/{q['endpoint_demote']}|{q['success']}|{q['build_k0']}/{q['build_later']}|")
 out+=['',f"在末运动图上，B 动态比固定多 {b['last_success']-f['last_success']} 条成功。FIXED 在坐标不变时仅靠模板重判净增 {f['template_promote']-f['template_demote']} 条，共同读出后两组只差 {b['success']-f['success']} 条。动态额外出现 {b['build_later']} 条后续构图失败，均保留在分母。不能由末运动图的差距推出反复刷新改善了刚体运动。",'',
 '### 开发集按时间的离线诊断','',
 '以下为所选配对在 C0 真实帧上的 B−A，按刷新前时刻分解，不作为选模条件。','',
 '|步|帧|真边命中差|错边数差|F1 差 pp|模板 CE 差|','|---|---|---|---|---|---|']
 for v in proof['dev']:
  out.append(f"|{v['k']}|{v['n']}|{v['tp']:+d}|{v['fp']:+d}|{v['f1_pp']:+.3f}|{v['template_ce']:+.4f}|")
 early=sum(x['tp'] for x in proof['dev'] if x['k']<=10)
 late=sum(x['tp'] for x in proof['dev'] if x['k']>10)
 out+=['',f"在 k=2–10 合计真边命中差 {early:+d}，k=12–16 合计 {late:+d}。同一父分子贡献多帧，以上计数只用于定位。模板 CE 后期下降并未伴随全程真边净增加。详见 checks/offline_by_step.csv 和 checks/physical_to_joint.csv。"]
 return out
if __name__=='__main__':print(audit_endpoints()[1])
