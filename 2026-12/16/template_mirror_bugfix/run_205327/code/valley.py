import pandas as pd,os
from pathlib import Path
d=pd.read_csv(Path(os.environ['OUT'])/'checks/library_audit.csv')
t=d.body.str.contains('^21/FC|^13/O=|^20/CC|^34/CC|^27/')&d.skeleton.isin('CFFF OOOP CCCC CCCO CCCCOOO'.split())
print(d[t&(d.min_13_angle_mapped<80)].groupby('body').agg({'core_RMSD':'min','max_angle_shift_deg':'min','min_13_angle_donor':'min'}))
print(d[(d.min_13_angle_mapped<80)&(d.max_angle_shift_deg>=10)].sort_values('core_RMSD')[['body','row_id','core_RMSD','max_angle_shift_deg','min_13_angle_mapped']].head(8).to_string())
print(d[t&(d.delta_rmsd<.18)&(d.orientation=='reflection')].groupby('row_id').agg({'core_RMSD':'min','max_angle_shift_deg':'max','min_13_angle_mapped':'min'}).head(15))
print(d[(d.body=='11/CNC=O')&(d.max_angle_shift_deg>10)].shape)
