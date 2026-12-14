import os,sys,json,subprocess,time
from pathlib import Path
import torch
out=Path(os.environ['OUT'])
def verify_gpu():
    assert torch.cuda.device_count()==1,torch.cuda.device_count()
    prop=torch.cuda.get_device_properties(0)
    assert str(prop.uuid).lower().removeprefix('gpu-')==os.environ['CUDA_VISIBLE_DEVICES'].lower().removeprefix('gpu-')
    t=torch.arange(5,device='cuda:0')
    assert int(t.square().sum())==30
    torch.cuda.synchronize()
    return torch.cuda.mem_get_info()
def check():
    free,total=verify_gpu()
    def query(q):return subprocess.check_output(['nvidia-smi','-i','7',q,'--format=csv'],text=True)
    r=dict(utc=time.time(),physical=7,logical='cuda:0',uuid=os.environ['CUDA_VISIBLE_DEVICES'],torch=torch.__version__,
           hardware=query('--query-gpu=index,name,uuid,memory.total,memory.free,mig.mode.current,utilization.gpu'),
           processes=query('--query-compute-apps=pid,process_name,used_memory'),python=sys.executable,
           free=free,total=total,affinity=sorted(os.sched_getaffinity(0)),cuda=torch.version.cuda,
           note='synchronized tensor probe only')
    (out/'checks/device.json').write_text(json.dumps(r,indent=2))
    print(r['hardware'],r['processes'],r['logical'],r['free'])
if __name__=='__main__':check()
