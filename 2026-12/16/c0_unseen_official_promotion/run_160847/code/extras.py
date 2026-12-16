from common_io import *
import torch
from sigmadesign.joint.runtime import paths
official=torch.load(paths()['split'],weights_only=True)
occupied=set(l for k in ('train','test') for p,l,*_ in official[k])
roots=[Path('/home/zhouwanyao/denovo/Voxbind-main/voxbind/dataset/data/crossdocked_pocket10'),Path('/data2/zhouwanyao/crossdocked_pocket10'),Path('/home/zhouwanyao/denovo/funcbind-main/funcbind/dataset/data/crossdocked_pocket10')]
if os.getenv('CROSSDOCKED_ROOT'): roots.append(Path(os.getenv('CROSSDOCKED_ROOT')))
more={};stats={}
for root in dict.fromkeys(roots):
 names={str(x.relative_to(root)) for x in root.rglob('*.sdf')}
 extra=names-occupied
 stats[str(root)]=dict(sdf=len(names),named_extra=len(extra),matched=len(names&occupied))
 print(root,stats[str(root)])
 for n in sorted(extra):
  if n not in more:more[n]=str(root)
dump(O/'tmp/scan.json',dict(roots=stats,names=more))
