"""Audit all completed runs and tabulate per-trajectory ensembles. Never pool runs."""
import csv,os
import numpy as np
from audit import interval
from train import q,PRE,ROOT,BASE,read,atomic_json
from tune import SEARCH

def report():
    groups={'history95':BASE}
    groups.update({k:ROOT/k for k in ['b95','b70','b80','b90','b60','b94','b96','b97','b98','b99']})
    groups.update({d.name:d for d in sorted(SEARCH.glob('trial*')) if d.is_dir()})
    scores,rows,snaps={},{},[]
    ref=read(BASE/'config.json')
    for name,d in groups.items():
        if not (d/'result.json').exists():continue
        r=read(d/'result.json')
        c=r['config']
        record=read(d/'complete.json')
        assert c==record['config']==read(d/'config.json')
        assert c['data']==ref['data'] and c['U']==10**7 and c['C']==10**18 and .99999e18<c['flops']<=1e18
        assert c['rows']==c['epochs']*c['E']+c['leading']
        s=record['snapshots']
        w=np.array(r['weights'])
        n=c['epochs']
        assert len(w)==len(s)==n and min(w)>=0 and abs(sum(w)-1)<1e-9 and r['gap']<=1e-7
        assert [a['anchor'] for a in s]==list(range(1,n+1))
        assert [a['role'] for a in s]==c['stages']
        assert r['ids']==[f"{a['role']}-{a['anchor']}" for a in s]
        if c.get('shared'):assert s[:97]==read(PRE/'complete.json')['snapshots']
        if 'momentum' in c:
            assert [a['momentum'] for a in s]==c['momentum']
            assert all(a['updates']==(c['leading']+239)//240+21*a['anchor'] for a in s)
        assert all(a['calib']['tokens']==2097152 and a['val']['tokens']==9998336 for a in s)
        rows[name]=np.array(read(d/'rows.json'))
        loss=r['validation_nll']
        assert len(rows[name])==4882 and abs(rows[name].mean()-loss)<1e-9
        val=np.array([a['val']['nll'] for a in s])
        best=int(np.argmin([a['calib']['nll'] for a in s]))
        one=val[best]
        cuts=np.array_split(w[c['first']-1:],3)
        score=dict(name=name,job=r['job'],beta=c.get('beta_min',.95),depth=c['depth'],N=c['N'],lr=c['lr'],wd=c['wd'],A=c['A'],y=c['y'],peak_lr=c['peak_lr'],peak_wd=c['peak_wd'],epochs=n,decay_epochs=c['decays'],first=c['first'],flops=c['flops'],cal=r['calibration_nll'],val=loss,active=int((w>1e-10).sum()),ess=float(1/(w@w)),gap=r['gap'],best_cal_epoch=best+1,single_val=float(one),last_val=float(val[-1]),gain_vs_single=float(one-loss),weighted_single_val=float(w@val),jensen_gap=float(w@val-loss),decay_mass=r['mass']['decay'],pre=float(w[:c['first']-1].sum()),early=float(cuts[0].sum()),middle=float(cuts[1].sum()),late=float(cuts[2].sum()))
        assert score['active']==sum(r['active'].values())
        scores[name]=score
        snaps.extend([name,a['anchor'],a['role'],a.get('momentum',.95),a['calib']['nll'],a['val']['nll'],wi] for a,wi in zip(s,w))
    ordered=sorted(scores.values(),key=lambda v:v['cal'])
    for name,items in [('scores', [list(ordered[0])]+[list(v.values()) for v in ordered]),('all_snapshots',[['name','epoch','stage','momentum','cal','val','weight']]+snaps)]:
        tmp=ROOT/(name+'.csv.tmp')
        with tmp.open('w') as f:csv.writer(f).writerows(items)
        tmp.replace(ROOT/(name+'.csv'))
    candidates=[v for v in ordered if v['name'] not in ('history95','b95')]
    rows['pair']=np.array(read(ROOT.parent/'q1_pair/rows.json'))
    assert abs(rows['pair'].mean()-4.295268314709586)<1e-9
    lines=['# FineWeb 10M 单轨迹快照集成','', '按校准 NLL 从低到高排列。每行独立拟合一条训练轨迹的快照。历史固定动量为 history95，本次同前缀固定动量为 b95。','',
           '| 实验 | β 末值 | D | LR × | WD × | A | y | 校准 NLL | 验证 NLL | 单体验证 | 有效数 / 总数 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for v in ordered:
        lines.append('| {name} | {beta:.3f} | {depth} | {lr:.2f} | {wd:.2f} | {A:.2f} | {y:.2f} | {cal:.6f} | {val:.6f} | {single_val:.6f} | {active}/{epochs} |'.format(**v))
    diffs={}
    if candidates:
        k=candidates[0]['name']
        lines+=['',f'## 动量调度中校准 NLL 最低的配置 {k}','', 'β 为从 0.95 出发的终值，超过 0.95 表示逐渐提高动量。该排名不含两组固定动量对照。','']
        for refname in ['b95','history95','pair']:
            if refname not in rows:continue
            delta=rows[k]-rows[refname]
            lo,hi=interval(delta,32)
            diffs[refname]=dict(delta=float(delta.mean()),ci95=[lo,hi])
            lines.append(f'- 相对 {refname} 的验证 NLL 差为 {delta.mean():+.6f}，95% 配对区间 [{lo:+.6f}, {hi:+.6f}]。')
    lines+=['','pair 为历史两条独立轨迹的参考值。负差表示验证 NLL 更低。按连续 32 行分块配对抽样 10,000 次，区间只衡量验证文本波动，未覆盖训练随机性或超参选择。','',
            '单体按最低校准 NLL 选取。有效数为权重大于 1e−10 的快照数，ESS 为 1/Σw²。Jensen gap 是加权单体 NLL 减集成 NLL，受单体质量和权重共同影响。','',
            'scores.csv 包含各组权重分布。pre 为首次 decay 前的权重，此后的轮次均分为早、中、晚三段。all_snapshots.csv 记录各轮动量、单体 NLL 和混合权重。每组训练预算均包括复用前缀，不包括搜索和评估开销。']
    atomic_json(ROOT/'summary.json',dict(scores=ordered,selected=candidates[0]['name'] if candidates else None,selected_minus_reference=diffs))
    tmp=ROOT/'README.md.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(ROOT/'README.md')
    print('Reporting',len(ordered),'runs',diffs)
if __name__=='__main__':report()
