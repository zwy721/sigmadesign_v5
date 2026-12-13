"""Shared-connector phase with two trainable heads."""
import sys,os,time,random,json,traceback,subprocess,csv,fcntl,gc
from pathlib import Path
from collections import Counter
from report import stamp,write,read

OUT=Path(sys.argv[1])
DEADLINE=float(sys.argv[2])
RESUME='--resume' in sys.argv
STATE=dict(phase='imports',joint_phase_step=0,auto_continued=False,evaluated=[],checkpoint=None,
           train_s=0.,reserve_s=1800.,oom_retries=0,microbatch=4,error=None)
def progress(**kw):
    STATE.update(kw,worker_at=stamp())
    write(OUT/'progress.json',STATE)
    if 'phase' in kw:print(stamp(),kw,flush=True)
import numpy as np
import torch
from common import ROOT,load_pt,sha,content_hash,SNAPSHOT
from sigmadesign.joint.runtime import paths,save_checkpoint,rng_state,restore_rng,seed_all
from sigmadesign5.train_connection import device_info,read_checkpoint
from sigmadesign5.connection_data import Dataset,SCHEMA
from sigmadesign5.connection_input import Layouts,build_connection_inputs,FrozenEncoder
from sigmadesign5.net.connection_decoder import ConnectionDecoder
from sigmadesign5.objective import connection_loss
from probe import entropy
from diagnose import verify,checked,FIX,PRE,INIT,D,CASE,check_protocol

DEVICE='cuda:0' # physical 7 only
SCRIPTS=Path(__file__).resolve().parent
MILESTONES=(0,1,3000,10000,20000,30000)
def rng():
    d=rng_state()
    alg,key,pos,has,cache=d['numpy']
    d['numpy']=(alg,key.tolist(),pos,has,cache)
    return d

def restore(d):
    alg,key,pos,has,cache=d['numpy']
    restore_rng(dict(d,numpy=(alg,np.asarray(key,dtype=np.uint32),pos,has,cache)))

def signature(p):
    s=p.stat()
    return [s.st_ino,s.st_size,s.st_mtime_ns]

from cohort import CAL,OLD,prepare,pinned
from joint_eval import mode,predict,measure
from common import tensors_hash
from sigmadesign5.connection_input import supervision

TAU=0.43945141729210935
LR={'shared':1e-5,'heads':1e-4}

def setup_optimizer(enc,dec):
    # Use the actual module objects on the two paths. Check every tensor against
    # separate backward passes before allowing the first step.
    modules={'shared':(dec.time,dec.site_proj,dec.pocket_proj,dec.site_bias,dec.pocket_bias,dec.layers),
             'edge':(dec.bond_head,), 'template':(dec.candidate_proj,dec.bond_embedding,dec.template_head)}
    membership={id(p):tag for tag,ms in modules.items() for m in ms for p in m.parameters()}
    assert len(membership)==sum(1 for ms in modules.values() for m in ms for p in m.parameters())
    assert set(membership)=={id(p) for p in dec.parameters()} and set(membership).isdisjoint(id(p) for p in enc.parameters())
    enc.requires_grad_(False)
    dec.requires_grad_(True)
    mode(enc,dec,True)
    named=dict(dec.named_parameters())
    parts={tag:[k for k,p in named.items() if membership[id(p)]==tag] for tag in modules}
    groups={'shared':parts['shared'],'heads':parts['edge']+parts['template']}
    opt=torch.optim.AdamW([dict(params=[named[k] for k in keys],name=key,lr=LR[key])
                          for key,keys in groups.items()],weight_decay=1e-4)
    assert not opt.state and sum(len(g['params']) for g in opt.param_groups)==len(named)
    rows=[]
    for prefix,model in [('SigmaDock',enc),('connector',dec)]:
        for kind,items in [('parameter',model.named_parameters()),('buffer',model.named_buffers())]:
            for k,t in items:
                branch=membership.get(id(t),'fixed')
                group=('shared' if branch=='shared' else 'heads') if branch!='fixed' else None
                rows.append(dict(module=prefix,name=k,branch=branch,kind=kind,shape=list(t.shape),numel=t.numel(),
                          trainable=t.requires_grad,group=group,lr=LR.get(group),initial_sha256=tensors_hash(t)))
    params=dict(tensors=rows,group_names=groups,branch_names=parts,counts={b:sum(named[k].numel() for k in ks) for b,ks in parts.items()},
                frozen_encoder=sum(p.numel() for p in enc.parameters()))
    return named,parts,opt,params

def norms(named,parts,grad):
    def norm(seq):
        return torch.stack([v.detach().norm() for v in seq]).norm().item() if seq else 0.
    return {tag:norm([grad[k] for k in keys if grad[k] is not None]) for tag,keys in parts.items()}

def frozen(enc,dec):
    assert not any(m.training for m in enc.modules())
    assert all(p.grad is None and not p.requires_grad for p in enc.parameters())
    return {name:content_hash({k:tensors_hash(v) for k,v in seq}) for name,seq in
            [('encoder_parameter',enc.named_parameters()),('encoder_buffer',enc.named_buffers()),('constant_buffers',dec.named_buffers())]}

def head_state(named):
    return {k:tensors_hash(t) for k,t in named.items()}

def main():
    progress(phase='verify')
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise OSError('无法访问物理 GPU 7')
    torch.set_num_threads(1)
    torch.cuda.set_device(DEVICE)
    seed_all(2026)
    gpu=device_info(DEVICE)
    line=subprocess.check_output(['nvidia-smi','-i','7','--query-gpu=uuid,name,memory.free,utilization.gpu','--format=csv,noheader'],text=True).strip()
    assert gpu['gpu_uuid'].lower().replace('gpu-','').replace('-','') in line.lower().replace('-','')
    progress(gpu=dict(**gpu,physical_index=7),gpu_at_start=line)
    tm=verify()
    prior=read(OLD/'config.json')
    inventory=read(OLD/'parameters.json')
    assert prior['freeze_sha256']==content_hash(inventory) and prior['trainable']==['bond_head']
    assert read(OLD/'STATUS.json')['status']=='COMPLETED'
    latest=read(OLD/'latest.json')
    assert latest['step']==30000 and latest['sha256']=='7ee9559bc46a4659027fa2b10525530d72d116d84bfda8cf7683082af5033a35'
    init=checked(OLD/latest['file'],latest['sha256'])
    assert prior['start_sha256']==sha(INIT) and prior['start_path']==str(INIT)
    checked(paths()['checkpoint'],prior['native_sha256'])
    checked(CAL/'scripts/logit_d.py','f204c638d84d0e566c29603e5d478452187c5bc2ec92519d5609e5ae7845b035')
    code=dict(prior['code'])
    for p in [*SCRIPTS.glob('*.py'),SCRIPTS/'runner.sh',CAL/'scripts/logit_d.py',SCRIPTS.parent/'SigmaDesign_v5_shared_connector_joint_training_prompt.md']:
        code[str(p.relative_to(ROOT))]=sha(p)
    for p,h in code.items():checked(ROOT/p,h)
    manifest,records=prepare()
    ids=manifest['ids']
    graphs=dict(zip(ids,manifest['graph_by_id'],strict=True))
    excluded={g for v in manifest['excluded'].values() for g in v['graphs']}
    assert not excluded.intersection(graphs.values())
    print('pool and exclusions',manifest['counts'],flush=True)
    train,test=[Dataset(FIX/'data'/s) for s in ('train','test')]
    files={}
    for ds,split in [(train,'train'),(test,'test')]:
        m=ds.manifest
        assert m['files']==prior[split+'_files'] and m['labels']==prior['labels']
        assert m['schema']=='sigmadesign-v5/soft-2' and ds.tau==TAU and m['labels']['method']=='rms-soft-ce-v1'
        assert m['fingerprint']==prior['label_fingerprint'] and all(b['single_only'] for b in ds.bodies.values())
        for f in list(m['files'])+['manifest.json']:
            p=FIX/'data'/split/f
            files[str(p)]=signature(p)
    assert sorted(ids+[i for v in manifest['excluded'].values() for i in v['ids']])==train.splits['train']
    layouts=Layouts(train.bodies)
    enc=FrozenEncoder(paths()['checkpoint'],paths()['cache'],DEVICE)
    dec=ConnectionDecoder(enc.width).to(DEVICE)
    saved=read_checkpoint(init,dec,prior['native_sha256'],train)
    assert saved['step']==saved['edge_phase_step']==30000 and saved['config']==prior and saved['dataset']==prior['train_files']
    assert all(int(v['step'])==30000 for v in saved['optimizer']['state'].values())
    del saved
    named,parts,opt,params=setup_optimizer(enc,dec)
    initial=frozen(enc,dec)
    for k in ('encoder_parameter','encoder_buffer'):assert initial[k]==inventory['frozen'][k]['hash']
    assert initial['constant_buffers']==inventory['frozen']['decoder_buffer']['hash']
    initial_weights=head_state(named)
    assert initial_weights==dict(inventory['frozen']['decoder_parameter']['items'],**read(OLD/'checks_030000.json')['head'])
    print('trainable',params['counts'],'encoder frozen',params['frozen_encoder'],flush=True)
    config=dict(**gpu,physical='cuda:7',seed=2026,steps=30000,short=3000,deadline=DEADLINE,torch_version=str(torch.__version__),
        native_sha256=prior['native_sha256'],initialization=str(init),initial_sha256=sha(init),previous_template_sha256=sha(INIT),
        labels=prior['labels'],label_fingerprint=prior['label_fingerprint'],template_tau=TAU,label_schema=m['schema'],
        release=m['release'],adapter=prior['adapter'],train_files=prior['train_files'],test_files=prior['test_files'],
        code=code,data=files,counts=manifest['counts'],cohort=content_hash(manifest),inputs=content_hash(records),
        source_config=sha(OLD/'config.json'),source_params=sha(OLD/'parameters.json'),frozen=initial,params=content_hash(params),
        optimizer='fresh AdamW',lr=LR,weight_decay=1e-4,clip=1.,batch_size=4,scheduler=None,
        objective='connection_loss: molecule-balanced CE, all negatives + rms-soft-ce-v1 (1:1), no coordinate updates',
        stream='concatenated Random(2026+epoch) shuffled filtered ids; seed 2026+1000003*(draw+1); t=.01+.99*rand(4)',
        eval_score='Single-NoBond float64, >=0, stable descending; no calibration',threshold=.5,
        protocol_sha256=prior['protocol_sha256'],protocol={k:v for k,v in check_protocol().items() if k in
            ['version','trigger','objective','search','per_conflict_nodes','per_input_nodes','threshold']})
    stream=[]
    for epoch in range(3):
        order=ids.copy()
        random.Random(2026+epoch).shuffle(order)
        stream.extend(order)
    seen=set()
    totals=Counter()
    step=draw=0
    micro=4
    entry=OUT/'training.jsonl'
    def account(row):
        seen.update(row['ids'])
        totals.update({k:row[k] for k in ['updated','positives','negatives','valid_templates','learnable','missing_template','no_candidate']})
    def coverage():
        return dict(totals,draws=draw,examples=draw*4,unique=len(seen),repeats=draw*4-len(seen),
            parents=len({graphs[i] for i in seen}),excluded_seen=len({graphs[i] for i in seen}&excluded))
    def stable():
        assert all(signature(Path(p))==v for p,v in files.items()),'Data changed'
        assert initial==frozen(enc,dec),'Frozen state changed'
        assert set(seen)<=graphs.keys() and coverage()['excluded_seen']==0
        assert all(g['lr']==LR[g['name']] for g in opt.param_groups)
        assert torch.isfinite(torch.cat([v.detach().flatten() for v in named.values()])).all()
        assert totals['updated']==step
        if step:
            assert all(int(opt.state[named[k]]['step'])==step for k in parts['shared']+parts['edge'])
            assert all(0<int(v['step'])<=step for v in opt.state.values())
        else:assert not opt.state
    def changed(before):
        now=head_state(named)
        return {tag:[k for k in keys if before[k]!=now[k]] for tag,keys in parts.items()}
    if RESUME:
        assert read(OUT/'config.json')==config and read(OUT/'parameters.json')==params
        assert read(OUT/'manifest.json')==manifest and read(OUT/'evaluation_inputs.json')==records
        tag=read(OUT/'latest.json')
        path=checked(OUT/tag['file'],tag['sha256'])
        ck=load_pt(path)
        assert ck['config']==config and ck['joint_phase_step']==tag['step']
        dec.load_state_dict(ck['decoder'],strict=True)
        opt.load_state_dict(ck['optimizer'])
        step,draw=ck['joint_phase_step'],ck['draw']
        STATE.update(ck['state'],checkpoint=str(path),checkpoint_step=step)
        micro=STATE['microbatch']
        with entry.open('rb+') as f:
            for idx in range(draw):
                r=json.loads(f.readline())
                assert r['ids']==stream[idx*4:idx*4+4]
                account(r)
            f.truncate(f.tell())
        assert ck['coverage']==coverage()
        stable()
        restore(ck['rng'])
        del ck
        progress(phase='restored',joint_phase_step=step,coverage=coverage())
    else:
        for k,v in [('manifest',manifest),('evaluation_inputs',records),('config',config),('parameters',params)]:
            write(OUT/(k+'.json'),v)
    journal=entry.open('a',buffering=1)
    def checkpoint(final=False):
        stable()
        journal.flush()
        os.fsync(journal.fileno())
        name=f'step_{step:06d}/checkpoint.pt' if final or step in MILESTONES else f'rolling_{(step//250)%2}.pt'
        path=OUT/name
        path.parent.mkdir(exist_ok=True)
        stats=coverage()
        state={k:STATE[k] for k in ('train_s','reserve_s','auto_continued','microbatch','oom_retries','evaluated')}
        save_checkpoint(path,dict(schema=SCHEMA,step=step,joint_phase_step=step,draw=draw,config=config,decoder=dec.state_dict(),
             optimizer=opt.state_dict(),rng=rng(),state=state,coverage=stats,native_sha256=config['native_sha256'],
             dataset=train.manifest['files'],release_key=train.manifest['release_key']))
        info=dict(step=step,file=name,sha256=sha(path))
        if step in MILESTONES or final:
            ck=load_pt(path)
            assert ck['joint_phase_step']==step and ck['coverage']==stats and ck['config']==config
            assert all(torch.equal(t.cpu(),ck['decoder'][k]) for k,t in dec.state_dict().items())
            assert len(ck['rng']['cuda'])==1 and len(ck['optimizer']['param_groups'])==2
            assert [g['lr'] for g in ck['optimizer']['param_groups']]==list(LR.values())
        write(path.with_suffix('.json'),info)
        write(OUT/'latest.json',info)
        progress(checkpoint=str(path),checkpoint_step=step,coverage=stats,joint_phase_step=step)
        print(stamp(),'saved',name,stats,flush=True)
    def evaluate():
        progress(phase='evaluation',joint_phase_step=step,evaluation_inputs=0)
        start=time.monotonic()
        stable()
        folder=OUT/f'step_{step:06d}'
        verify()
        assert sha(init)==config['initial_sha256'] and sha(paths()['checkpoint'])==config['native_sha256']
        assert all(sha(ROOT/p)==h for p,h in code.items())
        assert read(OUT/'manifest.json')==manifest and read(OUT/'evaluation_inputs.json')==records
        assert sha(pinned('INPUTS.json'))==manifest['inputs_sha256'] and sha(pinned('SPLIT.json'))==manifest['split_sha256']
        before=head_state(named)
        updates=changed(initial_weights)
        if step:assert all(updates.values())
        seal=predict(OUT,folder,step,records,train,test,layouts,tm,enc,dec,progress)
        progress(phase='measure',evaluation_inputs=len(records))
        report=measure(OUT,folder,step,records,train,test,layouts,seal)
        stable()
        assert before==head_state(named)
        check=dict(step=step,frozen=initial,frozen_identical=True,changed=updates,
            excluded_seen=coverage()['excluded_seen'],optimizer_steps={k:int(opt.state[t]['step']) if t in opt.state else 0 for k,t in named.items()})
        write(folder/'health.json',check)
        elapsed=time.monotonic()-start
        report.update(elapsed_s=elapsed,train_s=STATE['train_s'],coverage=coverage(),health=check)
        write(OUT/f'eval_{step:06d}.json',report)
        mode(enc,dec,True)
        progress(phase='health',evaluated=sorted(set(STATE['evaluated']+[step])),eval_s=elapsed,
                 reserve_s=max(STATE['reserve_s'],2*elapsed+300))
    if not RESUME:checkpoint()
    if step in (0,3000) and step not in STATE['evaluated']:evaluate()
    assert 0 in STATE['evaluated'] and (step<3000 or 3000 in STATE['evaluated'])
    mode(enc,dec,True)
    def train_batch(rows,seed,probe):
        opt.zero_grad(set_to_none=True)
        seed_all(seed)
        times=.01+.99*torch.rand(4)
        obs=build_connection_inputs([r['inputs'] for r in rows],train,layouts,enc.native.diffuser,times)
        ys=[r['targets'] for r in rows]
        ent=[]
        active=[]
        pos=valid=missing=0
        for o,y in zip(obs,ys):
            lab,signals=supervision(o.layout,y)
            assert len(lab) and (lab<=1).all()
            pos+=int((lab>0).sum())
            valid+=len(signals)
            terms=[entropy(t) for t in signals.values() if len(t.mask)>1]
            active.append(len(terms))
            missing+=sum('ends' not in v for v in y['unreachable'])
            ent.append(sum(terms)/len(terms) if terms else 0.)
        info=dict(times=times.tolist(),positives=pos,negatives=sum(len(o.layout.pairs) for o in obs)-pos,
            valid_templates=valid,learnable=sum(active),missing_template=pos-valid,no_candidate=missing,
            microbatch=micro,accumulation=4//micro,lr_shared=opt.param_groups[0]['lr'],lr_heads=opt.param_groups[1]['lr'])
        values=np.zeros(3,dtype=float)
        probe_data={}
        for offset in range(0,4,micro):
            part=obs[offset:offset+micro]
            h=enc(part)
            assert not any(v.requires_grad for v in h)
            contexts=dec(part,h)
            assert all(c.z.requires_grad and c.candidate_h.requires_grad for c in contexts)
            loss,bond,ce=connection_loss(dec,contexts,ys[offset:offset+micro],template_weight=1.)
            if not torch.isfinite(torch.stack([loss,bond,ce])).all():raise FloatingPointError('Nonfinite loss')
            if probe and not probe_data and sum(active[offset:offset+micro]):
                for label,obj,branch in [('edge',bond,'edge'),('template',ce,'template')]:
                    gradients=torch.autograd.grad(obj,list(named.values()),allow_unused=True,retain_graph=True)
                    grads=dict(zip(named,gradients))
                    measured=norms(named,parts,grads)
                    connected={k for k,g in grads.items() if g is not None}
                    assert connected==set(parts['shared']+parts[branch]),(branch,connected)
                    assert measured['shared']>0 and measured[branch]>0 and all(np.isfinite(list(measured.values())))
                    probe_data[label]=dict(norm=measured,connected=sorted(connected),loss=obj.item())
                del gradients,grads
                assert all(p.grad is None for p in enc.parameters())
                if not offset:assert all(p.grad is None for p in named.values())
                # autograd.grad does not accumulate .grad; preserve any prior microbatch.
            (loss*(micro/4)).backward()
            values+=np.array([bond.item(),ce.item(),loss.item()])*(micro/4)
        if probe and sum(active):assert probe_data
        assert all(p.grad is None for p in enc.parameters())
        grads={k:t.grad for k,t in named.items()}
        branch_norm=norms(named,parts,grads)
        gn=torch.nn.utils.clip_grad_norm_(list(named.values()),1.,error_if_nonfinite=True).item()
        if probe:
            assert branch_norm['shared']>0 and branch_norm['edge']>0
            if sum(active):assert branch_norm['template']>0
        h0=sum(ent)/4
        info.update(updated=1,L_edge=float(values[0]),template_ce=float(values[1]),H=h0,KL=float(values[1]-h0),
            L_total=float(values[2]),grad_norm=gn,grad_shared=branch_norm['shared'],grad_edge=branch_norm['edge'],
            grad_template=branch_norm['template'],grad_heads=float(np.hypot(branch_norm['edge'],branch_norm['template'])),
            clip_factor=min(1.,1./(gn+1e-6)),clipped=int(gn>1.))
        return info,probe_data

    def remaining():return DEADLINE-STATE['reserve_s']-time.time()
    progress(phase='short_train' if step<3000 else 'long_train')
    while step<30000 and remaining()>0:
        if step==3000 and not STATE['auto_continued']:
            assert 3000 in STATE['evaluated']
            progress(phase='long_train',auto_continued=True)
        begin=time.monotonic()
        batch=stream[4*draw:4*draw+4]
        assert len(batch)==4
        rows=[train[i] for i in batch]
        assert all(r['source']['graph_id']==graphs[i] and graphs[i] not in excluded for r,i in zip(rows,batch))
        seed=2026+1000003*(draw+1)
        probe=not totals['learnable']
        while True:
            try:
                r,probe_data=train_batch(rows,seed,probe)
                break
            except torch.cuda.OutOfMemoryError:
                if micro==1 or STATE['oom_retries']>=2:raise
                micro//=2
                progress(oom_retries=STATE['oom_retries']+1,microbatch=micro)
                print(stamp(),'OOM retry before optimizer step',step,micro,flush=True)
            opt.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
        if probe:before=head_state(named)
        opt.step()
        step+=1
        draw+=1
        STATE['joint_phase_step']=step
        if not torch.isfinite(torch.cat([v.detach().flatten() for v in named.values()])).all():
            raise FloatingPointError('Non-finite connector after update')
        STATE['train_s']+=time.monotonic()-begin
        r.update(ids=batch,draw=draw,seed=seed,joint_phase_step=step,train_s=STATE['train_s'])
        print(json.dumps(r,allow_nan=False),file=journal)
        account(r)
        if probe:
            after=changed(before)
            stable()
            assert after['edge'] and after['shared'] and (not r['learnable'] or after['template'])
            if probe_data:
                write(OUT/'gradient_probe.json',dict(step=step,separate=probe_data,changed=after,first_update=r,
                      frozen_identical=True,extra_optimizer_steps=0))
                print('gradient paths confirmed',step,{k:v['norm'] for k,v in probe_data.items()},flush=True)
        if step<=5 or step%25==0:
            progress(joint_phase_step=step,draw=draw,L_edge=r['L_edge'],KL=r['KL'],L_total=r['L_total'],grad_norm=r['grad_norm'])
            print(stamp(),'update',step,'edge',round(r['L_edge'],6),'KL',round(r['KL'],6),'grad',round(r['grad_norm'],5),
                  'train_s',round(STATE['train_s'],1),flush=True)
        if step==1 or step%250==0 or probe_data:checkpoint()
        if step==3000:evaluate()
    if STATE.get('checkpoint_step')!=step or step not in MILESTONES:checkpoint(final=True)
    if step not in STATE['evaluated']:evaluate()
    stable()
    journal.close()
    assert read(OUT/'latest.json')['step']==step==totals['updated']
    done=step==30000
    progress(phase='report',result='COMPLETED' if done else 'PARTIAL_TIME_LIMIT',
             stop_reason='已达到预定的 30,000 次联合更新' if done else '到达训练时间上限，已评估当前权重',
             peak_memory_bytes=torch.cuda.max_memory_allocated(),coverage=coverage())

if __name__=='__main__':
    with (OUT/'.worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            progress(phase='imports')
            main()
        except BaseException as exc:
            traceback.print_exc()
            progress(error=type(exc).__name__+' '+str(exc))
            sys.exit(78 if STATE['phase']=='verify' and isinstance(exc,OSError) else 1)
