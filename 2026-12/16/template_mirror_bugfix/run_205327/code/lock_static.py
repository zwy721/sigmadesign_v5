from pathlib import Path
import pandas as pd,json,os,hashlib
O=Path(os.environ['OUT']);c=O/'checks'
d=pd.read_csv(c/'library_audit.csv')
bad=(d.max_angle_shift_deg>10)&(((d.min_13_angle_mapped<80)&(d.min_13_angle_donor>=80))|((d.min_13_dist_mapped<1.75)&(d.min_13_dist_donor>=1.75)))
multi=d.groupby('row_id').order_id.transform('max')>0
# For single conformer-to-core mappings reserve a full merge radius above the 1-3 guard.
bad &= multi | (d.min_13_dist_mapped < 1.75+0.20)
fold=multi&((d.delta_rmsd>.16)|(d.core_RMSD>.30))&(d.max_angle_shift_deg>25)
d['suspect']=bad|fold
d['drop']=d.groupby(['row_id','order_id']).suspect.transform('max')
d['all_removed']=d.groupby('row_id')['drop'].transform('min')
d['donor_low']=(d.min_13_angle_donor<80)|(d.min_13_dist_donor<1.75)
d[d.donor_low].drop_duplicates(['row_id','port']).to_csv(c/'donor_low.csv',index=False)
d[d['drop']].to_csv(c/'rejected_orders.csv',index=False)
d[d.min_rmsd>.3].drop_duplicates('row_id').to_csv(c/'high_minimum.csv',index=False)
d.groupby('skeleton').agg(bodies=('body','nunique'),suspect=('suspect','sum'),removed=('drop','sum')).sort_values('suspect',ascending=False).to_csv(c/'skeleton.csv')
s=d[d.suspect]
print(s.shape,s.body.nunique(),d[d['drop']].shape,d[d['all_removed']].row_id.nunique())
print(d[~d['drop']].body.nunique(),d[d['drop']].groupby('rank').size())
print(d[d['drop']].groupby('body').size().sort_values(ascending=False).head(10))
print(d.groupby('rank').size())
print(d[~d['drop'] & d.skeleton.isin(['CFFF','OOOP','CCCC','CCCCOOO','CCCO'])][['min_13_dist_mapped','min_13_angle_mapped']].min())
lock=dict(rule='reject complete order if any port shifts >10 degrees and newly crosses 80 degrees or 1.75 A vs donor (unique maps require mapped distance <1.75+MERGE_ANGSTROM), or if multiple orders exist and shift >25 degrees and (delta_RMSD>0.16 A or RMSD>0.30 A)',basis='Static only. CF3/tBu/PO3/CCCO/identity 27 C4O3 delta gap 0.15-0.18; absolute valley 0.25-0.30 before main reflection mode. Named planar controls max shift <10. CF3 >=46, tBu and C4O3 sub80 >=25.8. Absolute-only misses donor outliers and best-order opposite puckers. No forced best-order fallback. Unique mappings cannot be symmetry permutations. Require short contact or acute angle within one merge radius of the short-distance guard there, never infer an umbrella flip solely from alternative conformer RMSD.',audit=hashlib.sha256((c/'library_audit.csv').read_bytes()).hexdigest(),suspect=len(s),affected=s.body.nunique(),orders=len(d[d['drop']].drop_duplicates(['row_id','order_id'])),all_removed=d[d['all_removed']].row_id.nunique(),removed_ports=int(d['drop'].sum()))
with (c/'static_lock.json').open('w') as f:json.dump(lock,f,indent=2)
