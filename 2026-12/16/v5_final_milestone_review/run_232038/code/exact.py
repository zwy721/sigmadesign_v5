from pathway import *
from tree_decode import assign,groups,domain,capacity
from itertools import combinations
c.archive=PREV;c.refs=readj(fix/'adapted_refs.json')
res={}
for name,p in [('old',fix/'bodies.pt'),('M2',O.parent/'bodies_clean.pt')]:
 c.layouts=c.Layouts(saved(p));sample.cache_clear();s=sample(119593)
 z=[np.zeros(n) for n in s.count]
 cases=[x for x in combinations(range(len(z)),s.n-1) if not groups(domain(s),x)[1] and capacity(s,x)]
 good=[x for x in cases if assign(s,x,z) is not None]
 res[name]=dict(capacity_trees=len(cases),joint_trees=len(good))
print(res);dump(O/'checks/exact119593.json',res)
