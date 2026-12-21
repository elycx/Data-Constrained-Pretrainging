"""Lightweight live view of the eight Slurm jobs. No Slurm calls on HTTP requests."""
import csv,json,re
from pathlib import Path
DIR=Path(__file__).resolve().parents[2]/'outputs/u10_power'
def read(p):return json.loads(p.read_text())
def progress(job):
    p=Path(job['log'])
    if not p.is_file():return 0,'排队中'
    text=p.read_text(errors='replace')
    epochs=re.findall(r'^EPOCH (\d+) ',text,re.MULTILINE)
    done=int(epochs[-1]) if epochs else 0
    state='训练中' if done else '启动中'
    if done==226:state='联合拟合'
    if 'Waiting up to 600 seconds' in text.split('[session] Run ')[-1] or 'CANCELLED' in text:state='待检查'
    return done,state

def data(current=False,third=False):
    directory=DIR.with_name("u10_power_next") if current else DIR
    if third:directory=DIR.with_name('u10_power_third')
    if not (directory/'jobs.json').exists():return None
    jobs={j['key']:dict(j,job=uid) for uid,j in read(directory/'jobs.json').items()}
    if current:
        jobs['y2_A9_q5']=dict(read(DIR/'jobs.json')['161134'],job='161134')
    plans=read(directory/'plan.json')['configs'][2:]
    meta=read(directory/'summary.json') if (directory/'summary.json').is_file() else {}
    prefix,ps=progress(jobs['prefix'])
    end=max(c['reuse'] for c in plans)
    ready=(directory/f'p{end}'/'ready.json').exists()
    rows=[]
    for c in plans:
        k=c['key'];v=c['params'];folder=directory/k
        with (directory/(k+'.csv')).open() as f:seq=list(csv.DictReader(f))
        ids=[int(r['anchor']) for r in seq if r['role']=='decay']
        assert len(ids)==c['decays'] and ids[0]==c['reuse']+1
        j=jobs[k];done,state=progress(j)
        if not ready and (c['reuse']==end or (not current and not third)):state='等待前缀'
        item=dict(key=k,y=v[0]/10,A=v[1]/10,q=v[2]/10,job=j['job'],done=done,state=state,ids=ids,
                  input=[float(s['frequency']) for s in seq],reuse=c['reuse'])
        if (folder/'result.json').is_file():
            r=read(folder/'result.json')
            assert r['config']==c and len(r['weights'])==226 and r['gap']<=1e-7
            item.update(done=226,state='复用' if current and j['job']=='161134' else '已完成',cal=r['calibration_nll'],val=r['validation_nll'],
                        weights=r['weights'],active=sum(r['active'].values()),mass=r['mass']['decay'])
        rows.append(item)
    return dict(rows=rows,ready=ready,prefix=prefix,prefixState=ps,paired=meta.get('paired',[]))
