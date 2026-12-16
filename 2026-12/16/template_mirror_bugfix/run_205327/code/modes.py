import os,pandas as pd,numpy as np
from pathlib import Path
c=Path(os.environ['OUT'])/'checks'
d=pd.read_csv(c/'library_audit.csv')
cols=['body','rank','row_id','order_id','orientation','core_RMSD','delta_rmsd','min_13_angle_mapped','min_13_dist_mapped','min_13_angle_donor','min_13_dist_donor','max_angle_shift_deg']
s=d[d.skeleton.isin(['CFFF','OOOP','CCCC','CCCO','CCCCOOO','CCC'])]
print(s.groupby(['body','orientation']).agg(n=('row_id','size'),r=('core_RMSD','max'),d=('delta_rmsd','max'),a=('min_13_angle_mapped','min'),l=('min_13_dist_mapped','min'),shift=('max_angle_shift_deg','max')).round(3).to_string()[:3500])
print(d[(d.min_13_angle_donor<80)|(d.min_13_dist_donor<1.75)].drop_duplicates(['row_id','port'])[cols].round(2).to_string()[:1100])
print(d.groupby('rank').agg(n=('row_id','size'),ms=('max_angle_shift_deg','max')))
x=d[d['max_angle_shift_deg']>20]
print(pd.crosstab(pd.cut(x.max_angle_shift_deg,np.arange(20,155,5)),pd.cut(x.core_RMSD,[0,.1,.2,.3,.4,.5,.6,1,3])))
print(s[(s.min_13_angle_mapped<85)&(s.max_angle_shift_deg<26)][cols].round(2).head(15))
