"""Check the saved q=1 comparison and render a short report after training."""
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'reproduction/outputs/q1_reset'
PAIR = OUT.parent/'q1_pair'


def read(path):
    return json.loads(path.read_text())


def read_rows(path, expected):
    x = read(path)
    assert len(x) == 4882 and abs(statistics.fmean(x)-expected) < 1e-10
    return x


def baselines(plan):
    full = OUT.parent/'q1_joint'/plan['full_key']
    pair, long = read(PAIR/'comparison.json'), read(full/'result.json')
    assert pair == plan['pair'] and long['validation_nll'] == pair['baseline']
    assert long['config']['data'] == plan['first']['data'] == plan['second']['data']
    assert long['config']['q'] == 1 and long['config']['N'] == plan['first']['N']
    a = read_rows(PAIR/'rows.json',pair['joint']['val'])
    b = read_rows(full/'rows.json',pair['baseline'])
    return a,b


def report(job, plan, refs):
    result = read(OUT/'comparison.json')
    log = (ROOT/f'slurm-{job}.out').read_text()
    assert result['job'] == job and 'VERIFIED no warmup' in log and 'succeeded' in log
    assert result['flops'] == plan['total_flops'] and result['updates'] == [2376,2176]
    raw = subprocess.check_output(['sacct','-j',job,'-P','--format=JobID,State,Elapsed,AllocTRES,ExitCode'],text=True)
    assert any(l.startswith(job+'|COMPLETED|') and l.endswith('|0:0') for l in raw.splitlines())
    (OUT/'accounting.txt').write_text(raw)
    boundary = read(OUT/'second/boundary.json')
    assert boundary['optimizer_states'] == 0 and boundary['weights'] == read(OUT/'first/weights.json')['sha256']
    assert boundary['row'] == 46472 and boundary['data_seed'] == 1
    selection = read(OUT/'selection.json')
    labels = []
    for i,k in enumerate(['first','second']):
        record = read(OUT/k/'complete.json')
        expected = plan[k].copy()
        if i:
            expected['initial_sha256'] = boundary['weights']
        assert record['config'] == expected
        assert read(OUT/k/'weights.json')['updates'] == plan['updates'][i]
        assert (OUT/k/'last.pt').stat().st_size > 100000000
        assert [s['role'] for s in record['snapshots']] == expected['stages']
        labels += [f"{k}-{s['anchor']}-{s['calib']['sha256']}" for s in record['snapshots']]
        read_rows(OUT/f'{k}_rows.json',result[k]['val'])
    assert len(labels) == 216
    for key, ids in [('first',labels[:113]),('second',labels[113:]),('joint',labels)]:
        fit = selection[key]
        w = fit['weights']
        assert ids == fit['ids'] and len(w) == len(ids)
        assert abs(sum(w)-1)<1e-9 and min(w)>=0 and fit['gap']<=1e-7
        assert fit['loss'] == result[key]['cal'] and sum(x>1e-10 for x in w) == result[key]['active']
    joint = result['joint']
    rows = read_rows(OUT/'rows.json',joint['val'])
    pair = plan['pair']
    lines = ['# U=10M、q=1，清空优化器后接续训练','',
             '| 方案 | 实际训练 FLOPs | 校准 NLL | 验证 NLL ↓ | 有效快照 / 候选 |',
             '|---|---:|---:|---:|---:|',
             f"| 两段串行 | {result['flops']:.8e} | {joint['cal']:.6f} | {joint['val']:.6f} | {joint['active']}/216 |",
             f"| 两条独立 | {2*plan['first']['flops']:.8e} | {pair['joint']['cal']:.6f} | {pair['joint']['val']:.6f} | {pair['joint']['active']}/226 |",
             f"| 一条长训 | {read(OUT.parent/'q1_joint'/plan['full_key']/'config.json')['flops']:.8e} | {pair['baseline_cal']:.6f} | {pair['baseline']:.6f} | {pair['baseline_active']}/226 |",'']
    for key,name,ref in zip(['independent','long'],['两条独立','一条长训'],refs):
        v = result[key]
        delta = statistics.fmean(a-b for a,b in zip(rows,ref))
        assert abs(delta-v['new_minus_ref'])<1e-10
        lo,hi = v['ci95']
        lines.append(f"- 串行减去{name}的验证 NLL 为 {delta:+.6f} nats/token，95% 配对区间 [{lo:+.6f}, {hi:+.6f}]，困惑度变化 {100*math.expm1(delta):+.3f}%。")
    lines += ['',f"仅用第一段、仅用第二段的快照各自拟合时，验证 NLL 为 {result['first']['val']:.6f}、{result['second']['val']:.6f}。联合拟合时，两段权重为 {joint['mass'][0]:.2%}、{joint['mass'][1]:.2%}。",
              f"第一段和第二段末尾单个模型的验证 NLL 分别为 {result['final_single_val']['first']:.6f} 和 {result['final_single_val']['second']:.6f}。",'',
              '两段均用 D9，N=64,806,912，半预算的 LR ×1.15、WD ×0.82、A=0.90、y=0.35。第一段以 seed 0 从头训练 2,376 步。第二段仅加载第一段末尾权重，重建 Muon/AdamW，按 seed 1 的训练顺序跳过前 200 步，直接从峰值学习率训练 2,176 步，保留原定的 31 轮 decay。第二段开头 2,963 行不足一整轮，取后面 103 个整轮末尾快照。两段串行比两条独立少用约 4.21% 训练算力。长训对照采用此前按校准 NLL 选出的独立配方。','',
              '权重仅在 2,097,152 个校准 token 上联合拟合，有效快照按权重大于 1e-10 计。验证集包含 9,998,336 个 token，区间按连续 32 行分块配对抽样 10,000 次，仅衡量文本波动。只跑了一条串行轨迹，无法分离初始化、预算和优化器重置各自的影响。','',
              f"训练及评分作业 {job}，核验作业 {os.getenv('SLURM_JOB_ID','local')}。详见 [比较数据](comparison.json)、[训练计划](plan.json)、[权重](selection.json)、[提交记录](jobs.txt) 和 [记账](accounting.txt)。"]
    target = OUT/'README.md'
    tmp = target.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(target)
    print(target.read_text())


if __name__ == '__main__':
    plan = read(OUT/'plan.json')
    refs = baselines(plan)
    if sys.argv[1] == 'check':
        print('Verified validation rows',*[statistics.fmean(x) for x in refs])
    else:
        report(sys.argv[1],plan,refs)
