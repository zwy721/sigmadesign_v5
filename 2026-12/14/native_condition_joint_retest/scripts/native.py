"""One compiler for all arms. No lookup of a ligand, pose or evaluation cache."""
import core as c
from core import *
from logit_d import repair
from sigmadock.chem import fragmentation as fr
from sigmadock.chem.processing import get_global_interaction_graph,get_global_ligand_graph
from torch_geometric.data import Batch,Data
from assess import compose
EID=HPARAMS.get_edge_idx
NID=HPARAMS.get_node_idx
names=('ligand_torsional_bond','ligand_anchor_dummy','fragment_triangulation')
boundary=torch.tensor([EID(n) for n in names])

def components(s,edges):
    g=nx.Graph();g.add_nodes_from(range(s.n))
    g.add_edges_from(s.f[s.atoms[j]].tolist() for j in edges)
    return nx.number_connected_components(g)

def options(s,sel):
    used=defaultdict(set);taken=Counter()
    for e,k in sel.items():
        for atom,opt in zip(s.atoms[e].tolist(),s.l.options[e][k,:2].tolist()):
            f=int(s.f[atom]);slot=opt-s.l.candidate_offsets[f]
            assert slot not in used[f] and int(s.l.site_atom[s.l.candidate_site[opt]])==atom
            used[f].add(slot);taken[atom]+=1
    assert all(n<=s.cap[a] for a,n in taken.items())
    return {f:next(j for j,row in enumerate(s.l.bodies[f]['patterns']) if active<=set(row)) for f,active in used.items()}

def select(s,values=None,*,oracle_pairs=None):
    """Only the oracle call receives endpoint pairs. No graph or coordinates in either call."""
    oracle=oracle_pairs is not None
    assert oracle!=(values is not None)
    n=len(s.atoms);reject=Counter()
    if oracle:
        lookup={tuple(x):j for j,x in enumerate(s.atoms.tolist())}
        order=[]
        for pair,t in sorted(oracle_pairs.items()):
            if t!='SINGLE':reject['unsupported_type']+=1
            elif pair not in lookup:reject['unsupported_sites']+=1
            else:order.append(lookup[pair])
        score=np.full(n,-1.,np.float32);score[order]=100.
        z=[-np.abs(s.lengths[a[:,0]].numpy()-s.lengths[a[:,1]].numpy()) for a in s.l.options]
    else:
        score,z=values
        assert np.isfinite(score).all()
        floor=cfg['provisional']['join_logit_floor']
        order=np.argsort(-score,kind='stable').tolist()
        order=[e for e in order if score[e]>=floor]
    # The D problem object only materializes options for nonnegative priorities.
    priority=np.full(n,-1.,np.float32);priority[order]=1.
    p=problem(s.l,priority,z);sel={};avail={};cap=s.cap.copy()
    graph=nx.Graph();graph.add_nodes_from(range(s.n))
    spent=0
    for e in order:
        u,v=s.atoms[e].tolist();a,b=int(s.f[u]),int(s.f[v])
        join=not nx.has_path(graph,a,b)
        if not oracle and not join and score[e]<0:continue
        if min(cap[u],cap[v])<=0:reject['capacity']+=1;continue
        p.score[e]=max(0.,float(score[e])-(floor if join and not oracle else 0.))
        k=greedy(p,e,avail)
        if k is None:
            limit=min(pol['per_conflict_nodes'],pol['per_input_nodes']-spent)
            changed,event=repair(p,sel,e,limit);spent+=event['nodes']
            if changed is None:reject['budget' if event['limited'] else 'incompatible']+=1;continue
            sel.update(changed)
        else:sel[e]=int(k)
        avail=occupancy(p,sel);cap[u]-=1;cap[v]-=1;graph.add_edge(a,b)
    sel={int(e):int(sel[e]) for e in sorted(sel)}
    patterns=options(s,sel);cc=nx.number_connected_components(graph)
    if s.n==1:status='single'
    elif not sel:status='no_condition'
    elif cc>1 or (oracle and len(sel)!=len(oracle_pairs)):status='partial'
    else:status='connected'
    info=dict(status=status,components=cc,selected=len(sel),joint_patterns=patterns,search_nodes=spent,rejections=dict(reject),
              weak_edges=sum(float(score[j])<0 for j in sel),candidates=n,
              support_components=components(s,range(n)))
    if not oracle:
        info.update(above_half=int((score>=0).sum()),max_logit=float(score.max()) if n else None,
           selected_logits={e:float(score[e]) for e in sel},template_logits={e:float(z[e][v]) for e,v in sel.items()})
    return sel,info

def rigid(q,f,T,R):return (R[f]@q.unsqueeze(-1)).squeeze(-1)+SCALE*T[f]
def graph_id(sel):return hashlib.sha256(repr(sorted(sel.items())).encode()).hexdigest()[:20]

def build(s,sel):
    options(s,sel)
    m=len(s.f)
    # Unique temporary RDKit coordinates serve ONLY to identify copied dummy endpoints.
    # The chemistry builder tests coordinate equality to locate the mate. Never pass these to the GNN.
    index_xyz=torch.arange(m,dtype=torch.float32)[:,None]*torch.tensor([[2.,3.,5.]])
    whole=compose(s,sel,index_xyz)
    Chem.SanitizeMol(whole)
    cuts=[whole.GetBondBetweenAtoms(*s.atoms[e].tolist()).GetIdx() for e in sel]
    frag=fr.fragment_on_bonds_with_mapping(whole,cuts,ignore_conjugated=False)
    links=fr.get_fragment_map(frag)['torsional_bonds']
    pairs=[tuple(b['bond']) for b in links]
    assert pairs==[tuple(s.atoms[e].tolist()) for e in sel]
    anchors,dummies=map(np.array,fr.get_fragmented_anchors_dummies(frag))
    mask=np.ones(frag.GetNumAtoms(),dtype=bool)
    over={a for b in links for a,x in zip(b['bond'],b['dofs']) if x==1}
    for a,j in zip(anchors,dummies):
        if a in over:mask[j]=False
    pieces=fr.get_fragments_as_mols(frag,asMols=False)
    assert len(pieces)==s.n and all(int(s.f[j])==i for i,ids in enumerate(pieces) for j in ids if j<m)
    # Dummy IDs are assigned from their actual covalent neighbor and copied partner, never assumed by order.
    xyz=frag.GetConformer().GetPositions()
    q=torch.empty((len(mask),3));q[:m]=s.l.q
    tip={};matches={};dummy_rows=[]
    for a,j in zip(anchors.tolist(),dummies.tolist()):
        mate=int(xyz[j,0]/2)
        assert np.array_equal(xyz[j],xyz[mate])
        tip[a,mate]=j
    for e,k in sel.items():
        a,b=s.atoms[e].tolist()
        for u,v,direction in zip((a,b),(b,a),s.l.options[e][k,:2].tolist()):
            j=tip[u,v];q[j]=s.l.tips[direction]
            matches[v,u]=(j,e,k)
            dummy_rows.append(dict(id=j,owner=int(s.f[u]),anchor=u,mate=v,direction=direction,edge=e,active=bool(mask[j])))
    assert len(tip)==len(dummy_rows)==2*len(sel)
    # Virtual nodes use true *local template* coordinates, with native atom mass and mask conventions.
    loc=Chem.Mol(frag)
    for j,p in enumerate(q.tolist()):loc.GetConformer().SetAtomPosition(j,p)
    virt=fr.get_all_virtual_nodes_per_fragment(loc,pieces,atom_mask=mask)
    tri=fr.get_triangle_equality_mapping(frag,fr.get_torsional_neighbors(pairs))
    kw=dict(anchors=torch.tensor(anchors,dtype=torch.long),dummies=torch.tensor(dummies,dtype=torch.long),
         frag_atom_idx=torch.tensor(np.concatenate(pieces),dtype=torch.long),
         frag_counter=torch.repeat_interleave(torch.arange(len(pieces)),torch.tensor(list(map(len,pieces)))),
         virtual_nodes=virt,triangulation_indexes=[tri],mask=torch.from_numpy(mask))
    lg=get_global_ligand_graph(frag,**kw)
    lg['pos'][:len(q)]=q
    g=Data(**get_global_interaction_graph(s.pk.graph,lg))
    f=lg['frag_idx_map'];x=lg['pos'];assert torch.equal(f[:m],s.f)
    valid=lg['mask']&(lg['node_entity']!=NID('ligand_virtual'))
    mass=torch.bincount(f[valid],minlength=s.n)
    delta=torch.zeros(s.n,3).index_add_(0,f[valid],x[valid])/mass[:,None]/SCALE
    # Predict per-edge targets in precisely the traversal used by the native builder.
    targets=[];order=[];kind=[]
    def add(a,b,name,length):
        order.extend([(a,b),(b,a)]);kind.extend([EID(name)]*2);targets.extend([float(length)]*2)
    for src,ms in tri.items():
        for mapping in ms:
            u=mapping['neighbor'];dummy,e,k=matches[src,u]
            for v in mapping['linked_atoms']:
                assert f[v]==f[u]
                add(src,v,names[2],norm(x[dummy]-x[v]))
            add(src,u,names[0],s.target[s.off[e]+k])
            add(src,dummy,names[1],0.)
    hits=torch.isin(lg['edge_entity'],boundary)
    assert lg['edge_index'][:,hits].T.tolist()==[list(t) for t in order]
    assert lg['edge_entity'][hits].tolist()==kind
    ends=torch.tensor(order,dtype=torch.long).reshape(-1,2)
    keep=lg['mask'][ends].all(1)
    ends=ends[keep];types=torch.tensor(kind,dtype=torch.long)[keep]
    target=torch.tensor(targets,dtype=torch.float32)[keep]/SCALE
    stats={name:int((types==EID(name)).sum()) for name in names}
    stats.update(dummy=len(dummy_rows),dummy_active=sum(v['active'] for v in dummy_rows),
        virtual=int((lg['node_entity']==NID('ligand_virtual')).sum()),anchor=int((lg['node_entity']==NID('ligand_anchor')).sum()),
        mass=mass.tolist(),nodes=len(g.x),global_edges=len(g.edge_entity),condition_hash=graph_id(sel))
    assert not sel or stats[names[0]]>0
    return SimpleNamespace(g=g,q=x,f=f,delta=delta,mass=mass,sel=sel,ends=ends,types=types,target=target,stats=stats,
                           dummy=dummy_rows,valid=valid,m=m,offset=len(s.pk.xyz))

def snapshot(h,T,R,full=False):
    x=rigid(h.q,h.f,T,R)
    r=norm(x[h.ends[:,0]]-x[h.ends[:,1]])
    gap=(r-h.target*SCALE).abs()
    info={}
    for name,label in zip(names,['bond','dummy','tri']):
        v=gap[h.types==EID(name)]
        info[label+'_mae_A']=float(v.mean()) if len(v) else None
    if full:
        info.update(real_A=x[:h.m].tolist(),dummy_A=x[h.m:h.m+len(h.dummy)].tolist(),dummy_map=h.dummy,
             edges=h.ends.tolist(),edge_types=h.types.tolist(),target_A=(h.target*SCALE).tolist(),
             current_A=r.tolist(),deviation_A=gap.tolist(),T_A=(T*SCALE).tolist(),R=R.tolist())
    return info
