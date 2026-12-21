"""Read the q=1 search without calling Slurm from a page request."""
import json
from pathlib import Path
BASE=Path(__file__).resolve().parents[2]/'outputs/q1_joint'
def read(p):return json.loads(p.read_text())
def collect():
    return rows(BASE)+rows(BASE.parent/'q1_3e18')

def rows(folder):
    if not (folder/'jobs.json').exists():return []
    jobs=read(folder/'jobs.json')
    states=read(folder/'states.json') if (folder/'states.json').is_file() else {}
    out={}
    for jid,job in jobs.items():
        key=job['key'];p=folder/key;c=read(p/'config.json')
        row={k:c[k] for k in ('label','N','depth','A','y','lr','wd','epochs','first','decays','peak_lr','peak_wd','reuse')}
        row.update(job=jid,stage=job.get('stage',key),roles=''.join(t[0] for t in c['stages']))
        if (p/'result.json').exists():
            r=read(p/'result.json')
            row.update(state='已完成',cal=r['calibration_nll'],val=r['validation_nll'],weights=r['weights'],active=sum(r['active'].values()),mass=r['mass']['decay'])
        else:
            log=Path(job['log'])
            lines=log.read_text().splitlines() if log.exists() else []
            if not lines and job.get('prior_part'):
                first=job['prior_part']
                log=Path(jobs[first]['log'])
                lines=log.read_text().splitlines() if log.exists() else []
                row['job']=first
            state=states.get(row['job'],{}).get('state','PENDING')
            if any('DUE TO PREEMPTION' in l for l in lines):
                state='被抢占'
            if state not in ('PENDING','RUNNING','COMPLETING','COMPLETED'):row['state']=state
            elif not lines:row['state']='排队中'
            elif 'Waiting up to' in lines[-1]:row['state']='等待重试'
            else:
                i=next((int(l.split()[1]) for l in reversed(lines) if l.startswith(('EPOCH ','RESTORED '))),0)
                row['state']='拟合中' if i==c['epochs'] else f'{i} / {c["epochs"]}' if i else '启动中'
            if 'prior_part' in job and 'VERIFIED first 74 epochs' in lines:
                row.update(job=jid,state='74 / 148 · 后半段排队')
        out[key]=row
    return list(out.values())
