import os,pandas as pd,numpy as np
from pathlib import Path
c=Path(os.environ['OUT'])/'checks'
d=pd.read_csv(c/'library_audit.csv')
d['shift']=d.groupby(['row_id','order_id']).max_angle_shift_deg.transform('max').fillna(0)
g=d[d.body.str.startswith(('21/','13/','20/','34/','27/'))]
print(g.groupby(['body','orientation']).agg(rmin=('core_RMSD','min'),rmax=('core_RMSD','max'),delmin=('delta_rmsd','min'),delmax=('delta_rmsd','max'),minangle=('min_13_angle_mapped','min'),smin=('shift','min'),smax=('shift','max')).round(3).to_string()[:2000])
print(g[(g.body=='13/O=[PH](O)O')&(g.min_13_angle_mapped<82)].sort_values('shift').iloc[:6,[0,2,3,6,7,8,9,15,16,17,18,19]].to_string())
for k in [d[d.body.isin(['0/c1ccccc1','5/CCC','1/c1ccncc1'])],d[d.body.str.contains('c1ccncc1|c1ccccc1|CNC=O')&(d['rank']<=2)]]:
 print(k.groupby('body').agg({'core_RMSD':'max','shift':'max','min_13_angle_mapped':'min'}).round(3).head(15).to_string())
for v in [15,20,25,30,35]:
 t=d[d['shift']<=v];u=t[t.body.str.startswith(('21/','13/','20/','34/','27/'))]
 print(v,len(t),len(t.body.unique()),len(t.row_id.unique()),u.min_13_angle_mapped.min(),u.min_13_dist_mapped.min())
