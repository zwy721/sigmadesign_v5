"""Label-blind template selection. No access to sample identifiers, targets or archive files."""
from dataclasses import dataclass
from collections import Counter,defaultdict
from functools import lru_cache
import math
import numpy as np


@dataclass
class Problem:
    order: list               # thresholded edges in stable connection-score order
    score: dict
    ends: dict                # edge -> two (fragment, site) endpoints
    options: dict             # candidates in full U order, local direction IDs
    logits: dict
    patterns: dict            # per fragment, one row per indivisible record
    site_by_direction: dict


def fragments(p,e):
    (f,_),(g,_)=p.ends[e]
    return f,g


def occupancy(p,selected):
    used=defaultdict(set)
    for e,k in selected.items():
        for f,a in zip(fragments(p,e),p.options[e][k]):
            assert a not in used[f]
            used[f].add(a)
    permitted={}
    for f,taken in used.items():
        records=[row for row in p.patterns[f] if taken<=row]
        assert records
        permitted[f]=set().union(*records)-taken
    return permitted


def greedy(p,e,permitted):
    mask=None
    for side,f in enumerate(fragments(p,e)):
        if f not in permitted:continue
        allowed=permitted[f]
        if not allowed:return None
        ok=np.isin(p.options[e][:,side],list(allowed))
        mask=ok if mask is None else mask&ok
        if not mask.any():return None
    z=p.logits[e]
    return int(np.argmax(z if mask is None else np.where(mask,z,-np.inf)))


def component(p,selected,pending):
    touched=set(fragments(p,pending))
    while True:
        n=len(touched)
        for e in selected:
            a,b=fragments(p,e)
            if a in touched or b in touched:touched.update((a,b))
        if len(touched)==n:break
    return [e for e in selected if fragments(p,e)[0] in touched]+[pending]


def repair(p,selected,pending,limit):
    """Maximize locked objective over the affected edges, keeping their endpoints fixed."""
    edges=component(p,selected,pending)
    event=dict(edge=pending,component=edges,nodes=0,limited=False,changed=[],gain=0.)
    required=defaultdict(Counter)
    for e in edges:
        for f,s in p.ends[e]:required[f][s]+=1
    viable={}
    for f,need in required.items():
        # Only a necessary site-count test. Never remove a feasible assignment.
        sites=p.site_by_direction[f]
        viable[f]=[row for row in p.patterns[f] if len(row)>=sum(need.values())
                   and need<=Counter(sites[a] for a in row)]
        if not viable[f]:
            event['result']='insufficient_joint_sites'
            return None,event
    if limit==0:
        event.update(limited=True,result='budget')
        return None,event
    # Each edge uses a bitset ordered by descending score, breaking ties by U index.
    # Each fragment carries the intersection of compatible record bits plus used IDs.
    support={}
    for f,rows in viable.items():
        bits=defaultdict(int)
        for j,row in enumerate(rows):
            for a in row:bits[a]|=1<<j
        support[f]=dict(bits)
    ids={}
    incident={}
    losses={}
    endpoint={e:fragments(p,e) for e in edges}
    old_loss=0.
    for e in edges:
        z=p.logits[e].astype(np.float64)
        regret=z.max()-z
        if e in selected:old_loss+=regret[selected[e]]
        a,b=endpoint[e]
        domains=p.options[e]
        valid=np.isin(domains[:,0],list(support[a]))&np.isin(domains[:,1],list(support[b]))
        eligible=np.flatnonzero(valid)
        if not len(eligible):
            event['result']='no_compatible_pair'
            return None,event
        seq=eligible[np.argsort(-z[eligible],kind='stable')]
        ids[e]=seq.tolist()
        losses[e]=regret[seq].tolist()
        for side,f in enumerate((a,b)):
            by_id=defaultdict(int)
            for k,direction in enumerate(domains[seq,side].tolist()):
                by_id[direction]|=1<<k
            incident[f,e]=dict(by_id)
    log_odds=p.score[pending]
    assert math.isfinite(log_odds) and log_odds>=0
    threshold=old_loss+log_odds
    event['loss_limit']=float(threshold)
    best_loss=threshold
    best=None
    masks={f:(1<<len(viable[f]))-1 for f in viable}
    used={f:0 for f in viable}
    @lru_cache(maxsize=4096)
    def eligible_bits(f,e,mask,taken):
        value=0
        for direction,options in incident[f,e].items():
            if mask&support[f][direction] and not (taken>>direction)&1:
                value|=options
        return value
    current={}
    def visit(todo,loss):
        nonlocal best_loss,best
        if not todo:
            if loss<best_loss:
                best_loss,best=loss,current.copy()
            return
        if event['nodes']>=limit:
            event['limited']=True
            return
        event['nodes']+=1
        smallest=math.inf
        lower=0.
        for e in todo:
            a,b=endpoint[e]
            choices=eligible_bits(a,e,masks[a],used[a])&eligible_bits(b,e,masks[b],used[b])
            if not choices:return
            low=losses[e][(choices&-choices).bit_length()-1]
            lower+=low
            size=choices.bit_count()
            if size<smallest:
                smallest,edge,options,first=size,e,choices,low
        if loss+lower>=best_loss:return
        a,b=endpoint[edge]
        saved=masks[a],masks[b],used[a],used[b]
        remaining=[e for e in todo if e!=edge]
        while options:
            bit=options&-options
            options^=bit
            ix=bit.bit_length()-1
            newloss=loss+losses[edge][ix]
            if newloss+(lower-first)>=best_loss:break
            k=ids[edge][ix]
            x,y=map(int,p.options[edge][k])
            masks[a]&=support[a][x]
            masks[b]&=support[b][y]
            used[a]|=1<<x
            used[b]|=1<<y
            current[edge]=k
            visit(remaining,newloss)
            del current[edge]
            masks[a],masks[b],used[a],used[b]=saved
            if event['limited']:break
    visit(edges,0.)
    eligible_bits.cache_clear()
    if best is None:
        event['result']='budget' if event['limited'] else 'no_improving_assignment'
        return None,event
    event.update(result='accepted',gain=float(threshold-best_loss),
                 changed=[[e,selected[e],best[e]] for e in edges[:-1] if selected[e]!=best[e]])
    assert event['changed'] and event['gain']>0
    return {e:best[e] for e in edges},event


def decode(p,policy=None):
    selected={}
    allowed={}
    events=[]
    spent=0
    for e in p.order:
        k=greedy(p,e,allowed)
        if k is None:
            if policy is None:continue
            limit=min(policy['per_conflict_nodes'],policy['per_input_nodes']-spent)
            solution,event=repair(p,selected,e,limit)
            events.append(event)
            spent+=event['nodes']
            if solution is None:continue
            selected.update(solution)
            allowed=occupancy(p,selected)
        else:
            selected[e]=k
            allowed=occupancy(p,selected)
    return selected,events
