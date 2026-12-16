import pandas as pd,os
from pathlib import Path
d=pd.read_csv(Path(os.environ['OUT'])/'checks/library_audit.csv')
single=d.groupby('row_id').order_id.transform('max')==0
a=(d.max_angle_shift_deg>10)&(((d.min_13_angle_mapped<80)&(d.min_13_angle_donor>=80))|((d.min_13_dist_mapped<1.75)&(d.min_13_dist_donor>=1.75)))
f=single&~a&(d.max_angle_shift_deg>25)&(d.core_RMSD>.30)
print(d[f].groupby('skeleton').size().sort_values(ascending=False).head(12))
print(d[f&d.skeleton.isin('CFFF OOOP CCCC CCCO CCCCOOO'.split())][['body','row_id','min_13_angle_mapped','max_angle_shift_deg']].head(15))
print(d[f].max_angle_shift_deg.describe())
print(d[f].groupby('rank').size())
print(d[~a&(d.min_13_angle_mapped<80)].groupby('body').size().head(20))
sub=d[single&a&d.skeleton.isin('CFFF OOOP CCCC CCCO CCCCOOO'.split())]
print(sub[['body','min_13_angle_mapped','min_13_dist_mapped']].round(3).to_string()[:800])
print(d[single&a].shape,d[single&a&(d.min_13_dist_mapped>=1.75)].shape)
