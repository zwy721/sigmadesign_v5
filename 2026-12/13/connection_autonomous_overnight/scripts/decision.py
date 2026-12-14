from control import *
from functools import lru_cache
@lru_cache(maxsize=160)
def metrics(name,b):
    w,d=name.rsplit('_',1)
    return get(f'eval/{b}/{w}/{d}.json')['metrics']
def calc(name,seeds):
    rows=[m for b in seeds for m in metrics(name,b) if m['split']==DEV]
    assert len(rows)==len(seeds)*3 and all(r['total']==128 for r in rows)
    n=[sum(r['exact'] for r in rows if r['noise']==z) for z in LEVELS]
    f=[mean(r['f1'] for r in rows if r['noise']==z) for z in LEVELS]
    return dict(name=name,n=n,q=sum(n)/(384*len(seeds)),exact=sum(n),f1=f,mean_f1=mean(f),seeds=seeds)
def gate(name,ref,seeds,threshold=.02,safe=True):
    a,b=calc(name,seeds),calc(ref,seeds)
    dif=[x-y for x,y in zip(a['n'],b['n'])]
    f=[x-y for x,y in zip(a['f1'],b['f1'])]
    delta=a['q']-b['q']
    guard=sum(v>=0 for v in dif)>=2 and min(dif)>=-2*len(seeds) and min(f)>=-.02-1e-12
    return dict(qualified=delta>=threshold-1e-12 and (guard or not safe),threshold=threshold,
                model=a,ref=ref,delta=delta,delta_cases=sum(dif),per_level=dif,delta_f1=f,safeguards=guard)
def pair(name,ref,threshold=.02,safe=True):
    fixed=gate(name,ref,[0],threshold,safe)
    dev=gate(name,ref,B,threshold,safe)
    return dict(fixed=fixed,dev=dev,passed=fixed['qualified'] and dev['qualified'])
def order(name):
    a=calc(name,B)
    return (a['q'],calc(name,[0])['q'],a['mean_f1'],name.endswith('_D'),name.startswith('base_'))
def confirm(name):
    save('BEST_CONFIRMED.json',dict(winner=name,ranking=order(name),fixed=calc(name,[0]),new=calc(name,B)))
def selectB():
    gd={w:pair(w+'_plus',w+'_D',.01) for w in ['base','C']}
    decoder='plus' if gd['C']['passed'] else 'D'
    c='C_'+decoder
    g=pair(c,BASE)
    same={d:pair('C_'+d,'base_'+d,.01,False) for d in ['D','plus']}
    evidence=g['passed'] and same[decoder]['passed']
    eligible=[BASE]+(['base_plus'] if gd['base']['passed'] else [])+([c] if g['passed'] else [])
    winner=max(eligible,key=order)
    branch=3 if winner==BASE else 1 if winner==c and evidence else 2
    result=dict(GD=gd,G=g,same_decoder=same,C_training_evidence=evidence,C_decoder=decoder,eligible=eligible,winner=winner,
        ranking={n:order(n) for n in eligible},branch=branch,follow='short' if branch!=2 else 'final')
    lock('B_SELECTION.json',result)
    confirm(winner)
    note('6–7','固定输入与三组复验联合选择',**result)
    return result
def selectShort():
    b=get('B_SELECTION.json')
    d=b['C_decoder']
    results={}
    for arm in ['H','Hslow']:
        n=arm+'3000_'+d
        a=gate(arm+'2500_'+d,BASE,[0])
        g=pair(n,BASE)
        c=pair(n,'C_'+d,-.01)
        results[n]=dict(at1000=a,endpoint=g,retention=c,qualified=a['qualified'] and g['passed'] and c['passed'])
    eligible=[n for n in results if results[n]['qualified']]
    win=max(eligible,key=lambda n:(*order(n)[:3],n.startswith('Hslow'))) if eligible else None
    confirmed=max([b['winner']]+([win] if win else []),key=order)
    result=dict(arms=results,eligible=eligible,winner=win,confirmed=confirmed,follow='long' if win else 'final')
    lock('SHORT_SELECTION.json',result)
    confirm(confirmed)
    note('8','两个评价点、三组复验及对 C 起点的保留条件',**result)
    return result
