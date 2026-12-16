import pandas as pd,numpy as np,os
from pathlib import Path
c=Path(os.environ['OUT'])/'checks'
d=pd.read_csv(c/'library_audit.csv')
o=d.drop_duplicates(['row_id','order_id'])
print(d.shape,d.body.nunique(),d.row_id.nunique(),len(o),d.port.notna().sum())
print(d.groupby('orientation').agg({'row_id':'size','min_13_angle_donor':'min','min_13_dist_donor':'min','core_RMSD':['min','max'],'delta_rmsd':['min','max'],'max_angle_shift_deg':'max'}).to_string())
print('donor',d[['min_13_angle_donor','min_13_dist_donor']].min(),d[d.small_ring==1][['min_13_angle_donor','min_13_dist_donor']].agg(['min','count']))
print(o.groupby('rank').core_RMSD.max(),o.min_rmsd.max())
print(pd.crosstab(pd.cut(o.delta_rmsd,[-1,1e-5,.01,.02,.03,.04,.05,.06,.08,.1,.12,.14,.16,.18,.2,.22,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,1,2,4]),o.orientation).to_string())
print(d[d.min_13_angle_mapped.lt(80)|d.min_13_dist_mapped.lt(1.75)].groupby(['skeleton','orientation']).agg({'row_id':'size','core_RMSD':['min','max'],'delta_rmsd':'min','min_13_angle_mapped':'min','min_13_dist_mapped':'min','max_angle_shift_deg':'min'}).to_string()[:2100])
print(d.nlargest(5,'min_rmsd').iloc[:,:12].to_string())
