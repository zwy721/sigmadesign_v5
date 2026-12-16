from banklib import *
b=bank()
g=defaultdict(list);cases=defaultdict(list)
for r in listed(C/'library_audit.csv'):
 key=r['body'];row=int(r['row_id']);core=b.library.cores[row]
 inv=np.argsort(np.array(r['order'].split(),int))
 sig=tuple(sorted((int(inv[p.anchor]),p.kind,p.bond,tuple(p.accepts)) for p in core.ports))
 k=key,sig
 g[k].append(r)
for (key,sig),data in g.items():
 if len(set(r['row_id'] for r in data))!=1 or len(set(r['order_id'] for r in data))>1:continue
 if min(float(r['min_13_dist_mapped'] or 10) for r in data)<1.75:continue
 if any(float(r['min_13_angle_mapped'] or 180)<80 and float(r['max_angle_shift_deg'] or 0)>10 for r in data):
  cases[key].append((data[0]['row_id'],round(min(float(r['min_13_angle_mapped'] or 180) for r in data),1)))
print(dict(cases))
