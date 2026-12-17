from common_io import *
r=Path(os.environ['ROOT']);m=Path(os.environ['MIRROR'])
checks=readj(r/'checks/history.json');assert len(checks)==2
assert readj(r/'checks/bank.json')['new']==digest(m/'bodies_clean.pt')==digest(r/'bodies_clean.pt')
stage={}
for n,w in [('official',77),('holdout',256)]:
 d=r/n;cov=readj(d/'checks/coverage.json')
 assert cov['n']==cov['body_support']==cov['M2_active_bodies']==w and cov['prior_count']==w*3
 p=readj(d/'PROTOCOL.json');assert p['seeds']==[14317,28109,46703]
 calib=readj(d/'checks/calibration.json')
 assert calib['alpha']['L']==0.12724007666110992 and calib['cap']==0.978546142578125
 for row in listed(d/'checks/coverage.csv'):
  assert row['old_connected_domain']==row['M2_connected_domain'] and row['old_tree_witness']==row['M2_tree_witness']
 stage[n]=dict(protocol=digest(d/'PROTOCOL.json'),coverage=cov,measure='same frozen parent order, panel then independent sparse suffix filtering eligible unsuccessful sources. Median not used. Four workers, packs up to four. Model load excluded. GPU synchronized. Report actual sparse and dense policy independently.')
 dump(d/'FROZEN.json',{k:digest(d/k) for k in ['CONFIG_FROZEN.yaml','GEOMETRY_GUARDS.json','ASSETS.json','INPUT_MANIFEST.csv','PROTOCOL.json','checks/coverage.csv','checks/prior.csv','checks/calibration.json']})
dump(r/'checks/stage0.json',stage)
files=[r/'start.sh',r/'checks/stage0.json',r/'checks/history.json',r/'checks/source.sha256',*sorted((r/'patch').rglob('*.py')),*sorted((r/'code').glob('*.py'))]
for n in stage:dump(r/n/'SAMPLER_LOCK.json',{str(p.relative_to(r)):digest(p) for p in files})
