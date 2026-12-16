from banklib import *
# Match previous best directions to retained representatives at the same site and condition.
src=(O/'code/references.py').read_text()
src=src.replace("ids,rows,seeds=dev()","ids,rows,seeds=dev(); ids=sorted({r['id'] for r in read(C/'reference_issues.json')});traces=[]").replace("    cost=np.sqrt",'''     k=keys[h];body=l.bodies[h]
     arg=opt[good,z][ds[-1].argmin()]
     p=body['origins'][arg]; old_key=(k,int(arg))
     item=dict(id=i,edge=j,side=z,body=k,mode=name,idx=int(arg),donor=p['record_id'],port=p['port'],distance=rr[name+'_min_'+str(z)],masked_old=int(name=='old' and arg in mask[k]))
     if name=='old':
      item.update({k:v for k,v in masked.get(old_key,{}).items() if k in ['row_id','order_id']})
      oldtip=body['tip'][arg]
      item['nearest_new_same_code']=min((float((new[k]['tip'][j]-oldtip).norm()) for j in range(len(new[k]['tip'])) if torch.equal(new[k]['codes'][j],body['codes'][arg]) and int(new[k]['site'][np.searchsorted(new[k]['offsets'][1:],j,side='right')])==int(l.ends[int(l.pairs[e,z])][1] if False else body['site'][l.ends[int(l.pairs[e,z])][1]])),default=None)
     traces.append(item)
    cost=np.sqrt''')
src=src[:src.index(" export(C/'ref_compatibility")] + """
 delta={(r['id'],r['edge'],z):r for r in results for z in [0,1] if any(abs(r[m+'_delta_min_'+str(z)])>1e-8 for m in ['M1','M2'])}
 selected=[t for t in traces if (t['id'],t['edge'],t['side']) in delta]
 export(C/'endpoint_changes.csv',selected)
"""
masked={(r['body'],int(r['idx'])):r for r in listed(C/'mask.csv')}
exec(compile(src,'condition_trace','exec'))
main()
