"""Re-optimize a complete assignment without changing any physical endpoint.

The bitset search is specialized from the frozen logit_d.repair. There is no
pending edge or edge score. Ordering, domains, and legality use the old IDs.
"""
from native import options, problem, occupancy, cfg, pol
from logit_d import fragments
from functools import lru_cache
from collections import defaultdict, Counter
import math
import hashlib
import json
import numpy as np


def physical_edges(s, assignment):
    result = []
    for e, k in sorted(assignment.items()):
        assert 0 <= e < len(s.atoms) and 0 <= k < len(s.l.options[e])
        u, v = s.atoms[e].tolist()
        bond = int(s.l.options[e][k, 2])
        assert bond == 1
        result.append((e, u, v, bond))
    return tuple(result)


def endpoint_hash(edges):
    return hashlib.sha256(json.dumps(edges, separators=(',', ':')).encode()).hexdigest()


def score_at(z, assignment):
    return math.fsum(float(z[e][k]) for e, k in sorted(assignment.items()))


def components_of_fixed(p):
    # Two edges interact if they share a fragment, including different sites.
    pending = set(p.order)
    while pending:
        seed = min(pending)
        pending.remove(seed)
        edges = [seed]
        touched = set(fragments(p, seed))
        while True:
            new = [e for e in sorted(pending) if touched.intersection(fragments(p, e))]
            if not new:
                break
            for e in new:
                pending.remove(e)
                edges.append(e)
                touched.update(fragments(p, e))
        yield sorted(edges)


def search_component(p, edges, incumbent, limit):
    best = {e: incumbent[e] for e in edges}
    event = dict(edges=edges, nodes=0, limited=False, complete_visits=0)
    if limit <= 0:
        event['limited'] = True
        return best, event
    required=defaultdict(Counter)
    for e in edges:
        for f,s in p.ends[e]:required[f][s]+=1
    viable={}
    for f,need in required.items():
        # Only a necessary site-count test. Never remove a feasible assignment.
        sites=p.site_by_direction[f]
        viable[f]=[row for row in p.patterns[f] if len(row)>=sum(need.values())
                   and need<=Counter(sites[a] for a in row)]
        assert viable[f], "incumbent must witness a record"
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
        old_loss+=regret[incumbent[e]]
        a,b=endpoint[e]
        domains=p.options[e]
        valid=np.isin(domains[:,0],list(support[a]))&np.isin(domains[:,1],list(support[b]))
        eligible=np.flatnonzero(valid)
        assert incumbent[e] in eligible
        seq=eligible[np.argsort(-z[eligible],kind='stable')]
        ids[e]=seq.tolist()
        losses[e]=regret[seq].tolist()
        for side,f in enumerate((a,b)):
            by_id=defaultdict(int)
            for k,direction in enumerate(domains[seq,side].tolist()):
                by_id[direction]|=1<<k
            incident[f,e]=dict(by_id)
    best_loss=old_loss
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
            event['complete_visits'] += 1
            if loss<best_loss and score_at(p.logits, current)>score_at(p.logits, best):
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
    assert set(best)==set(edges)
    event['candidate_gain']=score_at(p.logits,best)-score_at(p.logits,{e:incumbent[e] for e in edges})
    return best,event


def rematch_fixed_edges(sample, fixed_edges, template_logits, incumbent, budget=None):
    """Use only the template scores for the exact physical endpoints in E0."""
    budget = pol if budget is None else budget
    s, z = sample, template_logits
    assert physical_edges(s, incumbent) == fixed_edges
    options(s, incumbent)
    old = {e: int(incumbent[e]) for e in sorted(incumbent)}
    for e in old:
        assert len(z[e]) == s.count[e] and np.isfinite(z[e]).all()
    # 0 and -1 here only define the domain passed to the shared Problem factory.
    # They never take part in the objective or in ranking fixed edges.
    included = np.full(len(s.atoms), -1., dtype=np.float32)
    included[list(old)] = 0
    p = problem(s.l, included, z)
    assert p.order == list(old)
    occupancy(p, old)
    best = old.copy()
    spent, events, exhausted = 0, [], False
    for edges in components_of_fixed(p):
        limit = min(budget['per_conflict_nodes'], budget['per_input_nodes'] - spent)
        proposal, info = search_component(p, edges, old, limit)
        events.append(info)
        spent += info['nodes']
        assert info['nodes'] <= limit
        best.update(proposal)
        if info['limited']:
            exhausted = True
            break
    assert spent <= budget['per_input_nodes']
    a, b = score_at(z, old), score_at(z, best)
    if exhausted or b <= a:
        best = old.copy()
    reason = ('empty' if not old else 'budget_keep' if exhausted else
              'improved' if best != old else 'no_improvement')
    occupancy(p, best)
    witness = options(s, best)
    assert physical_edges(s, best) == fixed_edges
    new_score = score_at(z, best)
    assert new_score >= a and (new_score > a or best == old)
    return best, dict(reason=reason, nodes=spent, limited=exhausted, components=events,
                      old_score=a, new_score=new_score, best_seen=b, gain=new_score-a,
                      changes=sum(old[e] != best[e] for e in old), joint_patterns=witness,
                      multiple_options=sum(s.count[e] > 1 for e in old))
