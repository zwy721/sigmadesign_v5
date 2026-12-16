import pandas as pd,os
from pathlib import Path
d=pd.read_csv(Path(os.environ['OUT'])/'checks/rejected_orders.csv')
s=d[d['rank']<=2]
print(s.groupby('body').agg({'row_id':'nunique','min_13_angle_mapped':'min','core_RMSD':'min','min_rmsd':'min','delta_rmsd':'max'}).round(3).to_string()[:1250])
