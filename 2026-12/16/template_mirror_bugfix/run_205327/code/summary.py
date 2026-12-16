from pathlib import Path
import os,numpy as np,pandas as pd
c=Path(os.environ['OUT'])/'checks'
d=pd.read_csv(c/'library_audit.csv');g=d.groupby(['row_id','order_id'])
target=d.body.str.contains('^21/FC|^13/O=|^20/CC|^34/CC|^27/')&d.skeleton.isin('CFFF OOOP CCCC CCCO CCCCOOO'.split())
planar=d.body.str.contains('^0/c1ccccc1$|/c1ccncc1$|^5/CCC$|/CNC=O$|/CC\\(N\\)=O$')
for x in [target,planar]:
 print(d[x].groupby('body').agg(n=('row_id','size'),rank=('rank','max'),r=('core_RMSD','max'),delta=('delta_rmsd','max'),shift=('max_angle_shift_deg','max'),a=('min_13_angle_mapped','min')).round(3).to_string())
print('angle donor under80',d[(d.min_13_angle_donor<80)|(d.min_13_dist_donor<1.75)].drop_duplicates(['row_id','port']).shape)
print('delta all 4',pd.crosstab(pd.cut(d[target].delta_rmsd,[-1,.03,.06,.09,.12,.15,.18,.21,.24,.27,.30,.33,.36,.39,.42,.45,.48,.51,.54,.57,.60,2]),d[target].orientation))
print('rmsd all 4',pd.crosstab(pd.cut(d[target].core_RMSD,[-1,.05,.1,.15,.2,.25,.3,.35,.4,.45,.50,.55,.60,.65,2]),d[target].orientation))
print('rmsd high min',d[d.min_rmsd>.3].row_id.nunique())
