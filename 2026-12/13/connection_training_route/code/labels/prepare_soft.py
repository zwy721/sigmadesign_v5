"""Build a soft-only SQLite overlay and full-denominator paired ledgers. CPU only."""
import os,base64,csv,sys
from observations import *
from training_labels import feasible,index_patterns
from sigmadesign5.templates import fit_core,label_distance,legal_options,BOND_NAMES
from sigmadesign5 import soft_labels as soft
from sigmadesign5.connection_input import Layouts

def initialize():
    global tables,support,train_plans,status,diagnostic,frames,source,layouts,remap,aliased
    torch.set_num_threads(1)
    rdBase.DisableLog('rdApp.*')
    tables=[cached(OUT/name) for name in ('baseline.pt','bodies.pt')]
    support=list(map(index_patterns,tables))
    train_plans={p['graph']:p for p in map(json.loads,gzip.open(OUT/'plans.jsonl.gz'))}
    status={int(r['id']):r['status'] for r in csv.DictReader(open(SNAPSHOT/'cache/training_label_status.csv'))}
    diagnostic=read('test_plans.json')
    layouts=Layouts(tables[1])
    remap=read('old_to_new.json')
    aliased=set(read('adapter.json')['updated'])

def fitted(plan,xyz):
    poses=[]
    owner={}
    for i,s in enumerate(plan['slots']):
        key=s['key']
        if key not in tables[1]:return None,None
        atoms=s['atoms']
        if xyz is None:
            order=s['orders'][0]
        else:
            order,R,T=fit_core(tables[1][key]['q'].double().numpy(),xyz[atoms],np.asarray(s['orders']))
            poses.append(dict(body=key,R0=R.tolist(),T0=T.tolist()))
        owner.update({atoms[a]:j for j,a in enumerate(order)})
    return poses,owner

@lru_cache(32000)
def domain(v,key_a,ia,key_b,ib,x,y):
    a,b=tables[v][key_a],tables[v][key_b]
    if ia not in a['site'].tolist() or ib not in b['site'].tolist():
        return 'site_absent',None,None,None,None,None
    sa,sb=a['site'].tolist().index(ia),b['site'].tolist().index(ib)
    opts=legal_options(a,sa,b,sb).numpy()
    u=opts[opts[:,2]==1,:2]
    if not len(u):
        def has(body,s,l,r):
            lo,hi=body['offsets'][s:s+2]
            return ((body['codes'][lo:hi].numpy()==[1,l,r]).all(1)).any()
        why='length_tolerance' if has(a,sa,x,y) and has(b,sb,y,x) else 'no_reciprocal_condition'
        return why,(sa,sb),u,None,None,None
    mask=(a['codes'].numpy()[u[:,0],1:]==[x,y]).all(1)
    k=u[mask]
    options=soft.domain_bytes(u)
    support_bytes=np.packbits(mask).tobytes()
    digest=hashlib.sha256(options+b'|'+support_bytes).hexdigest()
    return ('ok' if len(k) else 'wrong_chemistry'),(sa,sb),u,k,tuple(map(tuple,k.tolist())),(digest,options,support_bytes)

@lru_cache(65536)
def solve(v,keys,spec):
    edges=[]
    for i,j,ia,ib,x,y in spec:
        edges.append((i,j,domain(v,keys[i],ia,keys[j],ib,x,y)[4]))
    return feasible(keys,edges,support[v])

def assess(v,p,owner,poses,xyz,generate):
    keys=tuple(s['key'] for s in p['slots'])
    core=all(s['core'] is not None for s in p['slots'])
    variant=core and all(k in tables[v] for k in keys)
    n=sum(e[4]=='SINGLE' for e in p['edges'])
    reason='no_core_id' if not core else ('cap_mapping' if None in keys else 'isolated_variant_absent') if not variant else ''
    out=dict(core=int(core),variant=int(variant),site=0,candidate=0,chem=0,joint=0,reason=reason)
    labels=dict(method=soft.METHOD,bonds=[],unreachable=[])
    domains={}
    details=[]
    if not variant:return out,labels,domains,[reason]*n
    spec=[]
    for i,j,l,r,name,x,y in p['edges']:
        if name!='SINGLE':continue
        ia,ib=owner[l],owner[r]
        why,sites,u,k,pairs,record=domain(v,keys[i],ia,keys[j],ib,x,y)
        details.append(why)
        out['site']+=int(sites is not None)
        out['candidate']+=int(record is not None)
        out['chem']+=int(why=='ok')
        if why!='ok' and not out['reason']:out['reason']=why
        if record is None:
            labels['unreachable'].append(dict(atoms=[[i,ia],[j,ib]],bond='SINGLE',reason=why,valid=False))
            continue
        sa,sb=sites
        spec.append((i,j,ia,ib,x,y))
        digest,options,bits=record
        label=dict(ends=[[i,sa],[j,sb]],bond=1,domain=digest,condition=[x,y],valid=bool(len(k)),
                   reason=None if len(k) else why,cost=None)
        labels['bonds'].append(label)
        if not generate:continue
        domains[digest]=(options,bits)
        if not len(k):continue
        distances=[]
        for side,(f,site,peer) in enumerate(((i,sa,r),(j,sb,l))):
            pose=poses[f]
            local=(xyz[peer]-pose['T0'])@np.asarray(pose['R0'])
            distances.append(label_distance(tables[v][keys[f]],site,k[:,side],local))
        cost=np.sqrt((distances[0]**2+distances[1]**2)/2)
        if not np.isfinite(cost).all():
            label.update(valid=False,reason='nonfinite_geometry')
        else:
            label['cost']=base64.b64encode(cost.astype('<f8').tobytes()).decode()
    if n==out['chem']:
        out['joint']=int(solve(v,keys,tuple(spec)))
        out['reason']='' if out['joint'] else 'joint_record_or_distinct_port'
    return out,labels,domains,details

def legacy_check(old,p,owner,base):
    keys=tuple(s['key'] for s in p['slots'])
    old_s=[b for b in old['targets']['bonds'] if b['bond']==1]
    assert [b['ends'] for b in old_s]==[b['ends'] for b in base['bonds']],old['id']
    edges=[]
    for b,t in zip(old_s,base['bonds'],strict=True):
        (i,sa),(j,sb)=b['ends']
        ia,ib=int(tables[0][keys[i]]['site'][sa]),int(tables[0][keys[j]]['site'][sb])
        exact=domain(0,keys[i],ia,keys[j],ib,*t['condition'])[4]
        tied=list(map(tuple,b['equivalent']))
        assert bool(tied)==bool(exact) and set(tied)<=set(exact)
        edges.append((i,j,tied))
    if len(edges)!=sum(e[4]=='SINGLE' for e in p['edges']):return False
    return feasible(keys,edges,support[0])

@lru_cache(None)
def frames_db():return sql(OUT/'frames.sqlite')
def sample(job):
    split,i=job
    is_lib=split=='library'
    xyz=old=payload=error=None
    ok=False
    if is_lib:
        p=train_plans[i]
    else:
        folder=TRAIN if split=='train' else TEST
        ok,raw=db(folder).execute('select ok,record from examples where id=?',(i,)).fetchone()
        old=json.loads(raw)
        src=old.get('source',old)
        inp=old.get('inputs',old)
        if split=='train':
            p=train_plans[src['graph_id']]
            _,digest,psha,mapping,indices,blob,payload,error=frames_db().execute('select * from frames where id=?',(i,)).fetchone()
            if blob is not None:xyz=np.frombuffer(blob,dtype='<f8').reshape(-1,3)
        else:
            p=diagnostic[i]
            digest,psha,mapping=p['digest'],p['psha'],p['mapping']
            xyz=np.asarray(p['xyz'])
            if not ok:payload=pack_pocket(*read_pocket(ROOT/inp['pocket'],psha))
    poses,owner=fitted(p,xyz)
    n=sum(e[4]=='SINGLE' for e in p['edges'])
    other=len(p['edges'])-n
    before,base,_,original=assess(0,p,owner,poses,xyz,False)
    after,labels,domains,current=assess(1,p,owner,poses,xyz,xyz is not None)
    for field in ('core','variant','site','candidate','chem','joint'):
        assert after[field]>=before[field],(job,field,before,after)
    if ok:
        assert poses==old['inputs']['fragments'],(job,'pose mismatch')
        hard=int(legacy_check(old,p,owner,base))
        assert [b['ends'] for b in base['bonds']]==[b['ends'] for b in labels['bonds']]
    else:hard=''
    group=status[i] if split=='train' and ok else ('registered' if is_lib else 'accepted' if ok else old['category'])
    if group in ('joint_gold','chemistry_only','no_joint_chemistry'):
        assert hard==int(group=='joint_gold') and before['joint']==int(group!='no_joint_chemistry'),(job,group)
    accepted=bool(after['variant'] and xyz is not None)
    problem=''
    if not is_lib:
        if error:problem='stereo_mismatch' if 'stereo' in error else 'unusable_pocket'
        elif not after['variant']:problem=after['reason']
        elif split=='train':
            if other:problem='non_single_present'
            elif not n:problem='no_cross_edge'
            elif not after['candidate'] and not len(layouts.get(tuple(s['key'] for s in p['slots'])).pairs):
                problem='no_candidate_pair'
        accepted=not problem
    keys=[s['key'] for s in p['slots']]
    changes=[]
    if after['variant']>before['variant']:changes.append('restored_variant')
    if after['joint']>before['joint']:changes.append('restored_joint')
    if not is_lib and not ok and accepted and group.startswith('Empty'):changes.append('pocket_repair')
    if 'joint_record' in after['reason']:changes.append('retained_joint_rule')
    graph=p['graph']
    meta=p.get('metrics',{}) if graph is None else train_plans[graph]['metrics']
    row=dict(split=split,id=i,graph=graph,parent=graph if graph is not None else p['smiles'],version=p['version'],
             full_vocab=meta.get('full_vocab'),lookup=meta.get('all_slot_lookup'),fit=meta.get('all_slot_fit'),
             fragments=len(keys),singles=n,other=other,old_ok='' if is_lib else int(ok),new_ok='' if is_lib else int(accepted),
             input_issue=problem,history=group,hard=hard,
             **{prefix+'_'+k:v for prefix,x in [('before',before),('after',after)] for k,v in x.items()},
             change='|'.join(changes),alias_keys='|'.join(sorted(aliased.intersection(keys))),
             edge_before='|'.join(original),edge_after='|'.join(current),
             valid_costs=sum(b['cost'] is not None for b in labels['bonds']),
             mapping='partition' if is_lib else mapping,ligand='' if is_lib else src['ligand'])
    if is_lib:return row,None,None,{}
    if xyz is not None and after['variant']:
        item=dict(id=i,split=split,inputs=dict(pocket=inp['pocket'],pocket_sha256=psha,fragments=poses),
                  source=dict(ligand=src['ligand'],ligand_sha256=digest,graph_id=graph,smiles=p['smiles']),
                  targets=labels)
        if problem:item['excluded']=problem
    else:
        item=dict(id=i,split=split,pocket=inp['pocket'],ligand=src['ligand'],graph_id=graph,fragments=len(keys),
                  reason=error or problem,cut_bonds=n,cut_bond_types=['SINGLE']*n)
    return row,json.dumps(item,allow_nan=False,separators=(',',':')),payload if accepted else None,domains

def run(split,count,pool,stream):
    folder=OUT/'data'/split
    if split!='library':
        folder.mkdir(parents=True,exist_ok=True)
        body=folder/'bodies.pt'
        if not body.exists():body.symlink_to('../../bodies.pt')
        target=folder/'building.sqlite'
        if target.exists():raise FileExistsError(target)
        con=sqlite3.connect(target)
        con.executescript("""
        CREATE TABLE examples(id INTEGER PRIMARY KEY,ok INTEGER,record TEXT NOT NULL);
        CREATE TABLE pockets(sha TEXT PRIMARY KEY,payload BLOB NOT NULL);
        CREATE TABLE domains(digest TEXT PRIMARY KEY,options BLOB,support BLOB);
        CREATE TABLE provenance(fingerprint TEXT PRIMARY KEY);
        """)
    seen=set()
    counts=Counter()
    for n,(row,text,payload,domains) in enumerate(pool.imap(sample,((split,i) for i in range(count)),32)):
        if n==0 and split=='library':
            global writer
            writer=csv.DictWriter(stream,fieldnames=row)
            writer.writeheader()
        writer.writerow(row)
        counts[row['after_reason']]+=1
        if split=='library':continue
        con.execute('insert into examples values(?,?,?)',(n,row['new_ok'],text))
        if payload:
            con.execute('insert or ignore into pockets values(?,?)',(json.loads(text)['inputs']['pocket_sha256'],payload))
        for digest,record in domains.items():
            if digest not in seen:
                con.execute('insert into domains values(?,?,?)',(digest,*record))
                seen.add(digest)
        if n%5000==4999:
            con.commit()
            print(split,n,len(seen))
    print(split,counts)
    if split!='library':
        con.commit()
        con.close()
        target.replace(folder/'official.sqlite')

if __name__=='__main__':
    initialize()
    if '--check' in sys.argv:
        for j in [('train',0),('train',87),('test',0),('test',1),('test',9),('library',7843)]:
            print(sample(j)[0])
    else:
        with mp.get_context('fork').Pool(18) as pool, (OUT/'coverage_before_after.csv').open('w') as f:
            for split,count in [('library',8765),('test',100),('train',100000)]:run(split,count,pool,f)
