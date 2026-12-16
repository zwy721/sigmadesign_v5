from banklib import *
z=pt(F/'bodies.pt')['19/C[C@@H]1CNCCN1']
print(z['site'],z['offsets'],z['patterns'])
for i,(ori,code) in enumerate(zip(z['origins'],z['codes'])):print(i,ori,code.tolist())
import pandas as pd
d=pd.read_csv(C/'library_audit.csv')
f=d[d.skeleton.isin(['CFFF','OOOP','CCCC','CCCO','CCCCOOO'])]
print(f[(f.max_angle_shift_deg>25)&(f.delta_rmsd<=.16)&(f.min_13_dist_mapped>=1.75)&(f.min_13_angle_mapped>=80)].groupby('body').agg({'min_13_angle_mapped':['min','size'],'max_angle_shift_deg':'max'}).head(20))
print(d[d['rank']<3].groupby('rank').agg({'min_13_angle_mapped':['min','size'],'max_angle_shift_deg':'max'}))
