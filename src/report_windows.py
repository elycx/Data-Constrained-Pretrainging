from experiment import OUT,BASE,PCTS,read,choose,K,NPOOL
import os,sys
final='--final' in sys.argv
r=['# U20 D13 R110 · M=1 · seed 0 · paper-v1','',
'每组按 6NUR 计 1.9778863104 × 10¹⁸ FLOPs。每轮 40 步，每步 491,520 个 token，固定截断到 19,660,800 个有效训练目标。前 200 步 warmup，之后 stable 至第 55 轮末。使用论文 LR 和 WD 公式，eLR 0.4718，峰值 WD 1.895，Muon β 固定 0.95。Decay 轮内进度为 j/40，j 从 1 开始。','',
'第 6 至 110 轮共 105 个快照，使用 FP32 逐 token 预测联合拟合。在第 56 至 110 轮寻找 6、11、17、22 轮的连续窗口，按全池校准权重和最小选择，1e-12 以内并列取最早。各组仅将对应窗口的 LR、WD 倍率改为 1。窗口内仍采集快照。另列后 55 个快照的独立拟合与作者 FP16 评分。','']
def pct(x): return f'{x*100:.3f}%'
if (BASE/'results.json').exists():
    b=read(BASE/'results.json')
    wins=read(BASE/'windows.json')
    assert wins==choose(b['weights'])
    r+=['## 基线权重分布','',f"有效快照数 ESS 为 {b['ess']:.2f}，最大权重位于第 {b['peak_epoch']} 轮，占 {pct(b['peak_weight'])}。",'','|轮次|权重|','|---|---:|',f"|6–55|{pct(b['initial_mass'])}|"]
    for i,m in enumerate(b['quintiles']): r.append(f'|{56+11*i}–{66+11*i}|{pct(m)}|')
    r+=['','|比例|轮数|选中轮次|全池权重和|全池均匀权重下占比|','|---|---:|---|---:|---:|']
    for name,w in wins.items():
        assert w['mass']<=min(w['all_masses'])+1e-12
        r.append(f"|{name}%|{w['length']}|{w['first_epoch']}–{w['last_epoch']}|{pct(w['mass'])}|{pct(w['length']/NPOOL)}|")
    r+=['','## 五组比较','','Δ 为变体减基线，负值表示改善。窗口仅依据基线校准集选择。','','|组别|校准 NLL|验证 NLL|Δ|ESS|窗口新权重|最佳单体|末轮单体|后 55 联合 val|后 55 作者 val|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name in ['base']+PCTS:
        f=OUT/name/'results.json'
        if not f.exists():
            assert not final
            continue
        a=read(f)
        assert a['window']==wins.get(name) and len(a['weights'])==105 and len(a['cycle_weights'])==55 and max(a['gap'],a['cycle_gap'])<=1e-7
        mass=pct(a['new_mass']) if name!='base' else '—'
        r.append(f"|{name}|{a['calib_nll']:.6f}|{a['val_nll']:.6f}|{a['val_nll']-b['val_nll']:+.6f}|{a['ess']:.2f}|{mass}|{a['best_single']:.6f}|{a['last_single']:.6f}|{a['cycle_val']:.6f}|{a['paper_val']:.6f}|")
    r+=['','单种子结果仅作配对描述。改变窗口也会影响后续的训练轨迹。']
else:
    assert not final
    r.append('等待基线完成。')
r+=['','逐轮权重和单体分数见各组 weights.csv。所有候选区间的原始权重和见 base/windows.json。test_* 仅为合成数据自检。']
tmp=OUT/f'report-{os.getpid()}.tmp'
tmp.write_text('\n'.join(r)+'\n')
tmp.replace(OUT/'README.md')
