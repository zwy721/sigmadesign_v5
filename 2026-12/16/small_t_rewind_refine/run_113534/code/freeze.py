from common_io import *
import torch, numpy,rdkit,scipy,copy
assert not (O/'PROTOCOL.json').exists()
old=readj(H/'PROTOCOL.json')
env=readj(H/'ENVIRONMENT.json')
for p in ['INPUT_MANIFEST.csv','GEOMETRY_GUARDS.json','ASSETS.json','CONFIG_FROZEN.yaml']:
 assert digest(O/p)==readj(H/'FROZEN.json')[p]
for f,h in env['source_sha256'].items():assert digest(f)==h,f
for k in ['torch','numpy','rdkit','scipy']:assert env[k]==globals()[k].__version__
env.update(local_git=None,base_run=rel(H),archive_commit='92151e678ec4933b9ab2fc7d2f4a96443fd0ef9d2255b99daf7bbbd2c22f0870',observed='physical 0 A100-SXM4-80GB MIG off, 1 MiB occupied before setup')
dump(O/'ENVIRONMENT.json',env)
p={k:old[k] for k in ['calibration','first32','next96','engineering','seeds','scale','allocation','bootstrap','assets']}
p.update(previous=digest(H/'PROTOCOL.json'),archive=rel(H),hashes={k:digest(H/k) for k in ['SAMPLES.sha256','PER_TRAJECTORY_RESULTS.csv','checks/engineering.csv']},grids={},
 primary='Unconditional planned n=384 vs original archive, failed refinements score zero. Also symmetrical zero for ineligible disconnected sources in both arms.',
 gate='5 noiseless comparisons vs original base. Net gain >=2pp and lower 95% >0 in physical or ok_nonbond. Max qualifying effect, then physical, success, then protocol order. One X2 only.',
 policy='Supplementary on reachable only. trigger on !success or !ok_nonbond. Use refined if trigger metric passes, otherwise prefer larger min_nonbond_A, ties keep original. Ineligible tasks score zero. No reference lookup.',
 motion='Original native indices including random streams. R3/SO3 forward marginal only for SDEdit in native core units. No new force. Fixed single endpoints and exact DP. Small t restart including first head and final read.',
 drift='median and p95 of per-trajectory max COM radius change, sum of fragment COM net displacements and path length. Severe bins by baseline min nonbond [0,.8,1.1,1.45,1.6).',
 selection='Prefer unchanged single pass unless deployment or unconditional refinement improves assembly with positive paired lower bound, no loss of physical and no material increase in escape.')
for a,k in [('OLD18_BASE',17),('REF25_BASE',24),('OLD18_RW_T07',10),('OLD18_RW_T15',8),('OLD18_RW_T27',6),('OLD18_RW_T15_ORIGNOISE',8),('REF25_RW_T07',17),('REF25_RW_T14',14),('REF25_SDE_T14',14)]:
 o=a.startswith('OLD');g=copy.deepcopy(old['grids']['old' if o else 'edm'])
 if not a.endswith(('BASE','ORIGNOISE')):g['noise']=[0.]*len(g['noise'])
 g.update(start=k,base=a[:5]+'_BASE',origin='OLD18_TREE' if o else 'REF25_REFRESH_T',forward='SDE' in a,refresh=[j for j in g['refresh'] if j>=k])
 assert k==g['terminal'] or k==g['refresh'][0]
 p['grids'][a]=g
p['arms']=list(p['grids'])[2:]
p['eligible_x2']=[a for a in p['arms'] if '_RW_' in a and not a.endswith('ORIGNOISE')]
dump(O/'PROTOCOL.json',p)
note('冻结上一轮终态、原下标时间与随机流、五个无噪候选、门控和两类部署策略。基线按归档 289 条非键通过，另报断连双侧置零。先 CPU 验证全部终态，工程回归通过才允许正式推理。')
progress('CPU_VERIFY')
