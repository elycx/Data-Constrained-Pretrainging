"""Check exact CPU/GPU FP64 objective/gradient and converged fits, without model forwards."""
import json
import os
import time
import numpy as np
from cim_common import BASE,atomic_json
from cim_select import Fits,em30

def main():
    folder=BASE/'runs/d4_B100000000000000000_s0'
    run=json.loads((folder/'complete.json').read_text())
    snaps=run['snapshots'];data=np.stack([np.memmap(s['calib']['path'],dtype=np.float32,mode='r') for s in snaps])
    ids=[f'backend-audit-s{i}' for i in range(len(snaps))]
    os.environ['CIM_WEIGHT_DEVICE']='cpu';cpu=Fits(data,ids,BASE/'backend_check_cpu')
    os.environ['CIM_WEIGHT_DEVICE']='cuda';gpu=Fits(data,ids,BASE/'backend_check_gpu')
    cases=[]
    for k in [2,8,len(snaps)]:
        subset=np.rint(np.linspace(0,len(snaps)-1,k)).astype(int).tolist()
        a=cpu.fit(subset);b=gpu.fit(subset)
        assert abs(a['loss']-b['loss'])<1e-9,(k,a['loss'],b['loss'])
        assert abs(cpu.loss(subset,b['weights'])-b['loss'])<1e-9
        ea,eb=em30(cpu,subset),em30(gpu,subset)
        assert abs(ea['loss']-eb['loss'])<1e-10
        cases.append(dict(k=k,CPU_seconds=a['seconds'],GPU_seconds=b['seconds'],CPU_loss=a['loss'],GPU_loss=b['loss'],
                          max_weight_difference=float(np.max(abs(np.asarray(a['weights'])-b['weights']))),CPU_gap=a['gap'],GPU_gap=b['gap'],
                          EM30_loss_difference=abs(ea['loss']-eb['loss'])))
    atomic_json(BASE/'weight_backend_audit.json',dict(passed=True,calibration_tokens=data.shape[1],cases=cases,numerics='Both FP64; GPU only changes matrix arithmetic backend; same simplex optimization and stopping rules'))
    print(json.dumps(cases,indent=2),flush=True)

if __name__=='__main__':main()
