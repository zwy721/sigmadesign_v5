from pathlib import Path
import torch,os,json
p=Path(os.environ['PREV'])
for k in ['labels','inputs']:
 x=torch.load(p/k/'160195.pt',weights_only=True,map_location='cpu')
 print(k,[(i,str(type(v)),str(v)[:170]) for i,v in x.items()])
