from control import *
import subprocess,signal,traceback
def worker(file,reserve):
    child=subprocess.Popen([sys.executable,'-B','-u',str(SCRIPTS/file)],start_new_session=True)
    print(now(),'spawn',file,child.pid,flush=True)
    try:
        while True:
            try:return child.wait(timeout=4)
            except subprocess.TimeoutExpired:
                s=get('RUN_STATE.json')
                margin=reserve if file!='worker.py' or s['phase'] in ('report','final') else 5400
                if left()<margin+20:
                    print(now(),'watchdog',child.pid,s['phase'],left(),flush=True)
                    return 124
    finally:
        if child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL)
                child.wait()
def main():
    initialize()
    s=get('RUN_STATE.json')
    if s['status'] in ('completed','budget_exhausted','failed','blocked_by_constraint_error'):
        print(now(),'terminal',s['status'])
        return
    if left()<=0:
        state(status='budget_exhausted',reason='original deadline reached')
        return
    state(supervisor_pid=os.getpid())
    save('CODE_'+str(os.getpid())+'.json',{f.name:sha(f) for f in SCRIPTS.iterdir() if f.is_file()})
    while get('RUN_STATE.json')['phase']!='report' and left()>330:
        rc=worker('worker.py',300)
        s=get('RUN_STATE.json')
        phase=s['phase']
        if rc==0:break
        if rc==124:
            nxt='report' if phase in ('final','report') else 'final'
            note('3','watchdog 达到时间边界',stage=phase,next=nxt)
            state(budget_stop=True,phase=nxt)
            continue
        retries=s['retries']
        if sum(retries.values())<2 and not retries.get(phase):
            retries[phase]=1
            note('3','阶段子进程异常，记录后只重试一次',stage=phase,returncode=rc)
            state(retries=retries)
            time.sleep(35)
            continue
        nxt='report' if phase in ['prepare','final','report'] else 'final'
        note('3','未恢复的运行故障，保留可评价候选',stage=phase,next=nxt,returncode=rc)
        state(error=phase,phase=nxt)
    s=get('RUN_STATE.json')
    status='failed' if s.get('error') else 'budget_exhausted' if s.get('budget_stop') or len(s.get('final_seeds',[]))<5 else 'completed'
    state(phase='report',next='exit',outcome=status)
    rc=worker('summarize.py',10) if left()>30 else 124
    if rc and rc!=124 and sum(s['retries'].values())<2 and not s['retries'].get('report') and left()>60:
        state(retries=dict(s['retries'],report=1))
        note('3','重试报告生成')
        time.sleep(20)
        rc=worker('summarize.py',10)
    if rc:
        status='budget_exhausted' if rc==124 else 'failed'
        if not (O/'REPORT_ZH.md').exists():(O/'REPORT_ZH.md').write_text('# 任务未完成\n\n详见 progress.log 和 RUN_STATE.json。')
    note('11','终态',status=status,updates=s['updates'])
    state(status=status,phase='done',next=None,reason=s.get('error') or ('完成预留长测' if status=='completed' else status),ended=now())
    if (O/'review').is_dir():
        for name in ('RUN_STATE.json','DECISIONS.jsonl'):shutil.copyfile(O/name,O/'review'/name)
if __name__=='__main__':main()
