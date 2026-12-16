from analyze import *
c.archive=PREV;setup('cpu',False);activate('R_ZERO')
guardfiles()
data=[]
for i in [proto['first32'][0],160195,proto['first32'][1]]:
 for sd in proto['seeds']:
  data.append({a:state(a,i,sd) for a in [*ARCH,*arms[:5]]})
  for a,d in data[-1].items():assert all(k in d for k in counts)
print('OK',len(data),len(recaps),flush=True)
