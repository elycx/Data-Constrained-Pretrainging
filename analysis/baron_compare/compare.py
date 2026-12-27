"""Compare M=1 response surfaces to Baron et al. (arXiv:2610.37842, §4.1).
Run with python -B analysis/baron_compare/compare.py. No training.
"""
import csv
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
SRC = OUT.parent / 'joint'
sys.path.insert(0, str(SRC))
import joint_fit as fit


def save(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8-sig') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def paper(u, n, r):
    return np.array([3.95e4 * u**(-1.014) * n**.273 * r**.120,
                     1.08e2 * u**(-.870) * n**.398 * r**.660])


def ratio(v):
    return v[0] / v[1]


def dimensions(c, mode):
    u, n = int(c['U_M']) * 10**6, int(c['N'])
    length = int(c['LS']) + int(c['LI'])
    # Two proxies because the two recipes have different warmup/cycle conventions.
    if mode == 'incl_warmup':
        length += 200 / (u // 491520)
    return u, n, length


def evaluate():
    read = fit.hp.read
    opts = {r['anchor']: r for r in read(SRC / 'local_optima.csv')}
    samples = read(SRC / 'observed.csv')
    loo = {r['held']: r for r in read(SRC / 'grid_holdout.csv')
           if r['sample'] == 'strict' and r['model'] == 'all' and r['status'] == 'inside'}
    assert len(opts) == 13 and len(samples) == 117
    ref = 'H00'
    base = np.array([float(opts[ref][k]) for k in ('fit_eLR', 'fit_WD')])
    rows = []
    for k, c in opts.items():
        data = [r for r in samples if r['anchor'] == k]
        f = fit.local_opt(data)
        v = np.exp(f['bound'])
        assert abs(ratio(v) - float(c['fit_eta'])) < 1e-9
        for mode in ('post_warmup', 'incl_warmup'):
            dim = dimensions(c, mode)
            raw = paper(*dim)
            anchored = raw / paper(*dimensions(opts[ref], mode)) * base
            policies = {'Baron_raw': raw, 'Baron_H00_rescaled': anchored}
            if k in loo and mode == 'post_warmup':
                policies['our_strict_5var_leave_one_out'] = np.array(
                    [float(loo[k][key]) for key in ('predicted_eLR', 'predicted_WD')])
            for name, pair in policies.items():
                z = np.log(pair)
                inside = np.all((f['low']-1e-10 <= z) & (z <= f['high']+1e-10))
                matches = [r for r in data if np.allclose(
                    [float(r['elr']), float(r['peak_wd'])], pair, atol=1e-9, rtol=1e-8)]
                row = dict(anchor=k, U_M=c['U_M'], N=c['N'], LS=c['LS'], LI=c['LI'], A=c['A'],
                           rule=name, R_proxy=mode if name.startswith('Baron') else '',
                           R=dim[2] if name.startswith('Baron') else '', local_eta=ratio(v),
                           local_elr=v[0], local_wd=v[1], local_status=f['status'],
                           predicted_eta=ratio(pair), predicted_elr=pair[0], predicted_wd=pair[1],
                           in_grid=inside, surface_dev_gap=max(0., f['pred'](z)-f['minimum']) if inside else '',
                           loo_surface_rmse=f['loo'], exact_grid_match=matches[0]['run'] if matches else '',
                           dev_selected_run=c['winner'])
                for metric in ['dev_nll', 'test_nll']:
                    row['observed_gap_' + metric] = (float(matches[0][metric]) - float(c[metric])) if matches else ''
                rows.append(row)
    save('comparison.csv', rows)
    for r in rows:
        if r['anchor'] in ['H08', 'H12']:
            print(r['anchor'],r['rule'],r['R_proxy'],r['predicted_eta'],r['surface_dev_gap'],
                  r['exact_grid_match'],r['observed_gap_test_nll'])
    return {r['anchor']:r for r in rows if r['rule']=='Baron_H00_rescaled' and r['R_proxy']=='post_warmup'}


def plot(table):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,
                         'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    ink, teal, rust = '#182F47','#007B71','#BB5425'
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 4.9), sharey=True)
    fig.subplots_adjust(top=.71, bottom=.25, left=.074, right=.98, wspace=.10)
    fig.text(.028,.90,'数据量和区间长度对最优 LR multiplier 的影响',color=ink,fontsize=17,weight='bold')
    fig.text(.029,.825,'统一以 10M、初始 Stable 36 轮、interval 90 轮的局部最优值为基准。模型 64.81M，A = 0.32。',color=ink)
    ref = table['H00']['local_eta']
    for ax, names, key, heading in [
        (axes[0], ['H07','H00','H11','H08','H12'], 'U_M', '改变 U，固定 interval 为 90 轮'),
        (axes[1], ['H03','H00','H04'], 'LI', '改变 interval 长度，固定 U 为 10M')]:
        x=np.array([int(table[k][key]) for k in names])
        t=np.linspace(x[0],x[-1],200)
        r=t/10 if key=='U_M' else (36+t)/126
        curve=ref*r**(-.144 if key=='U_M' else -.540)
        ax.plot(t,curve,'--',color=rust,lw=2.1)
        y=[table[k]['local_eta'] for k in names]
        ax.plot(x,y,color=teal,lw=2.2)
        for xx,yy,k in zip(x,y,names):
            face=teal if table[k]['local_status']=='interior' else 'white'
            ax.plot(xx,yy,'o',mec=teal,mfc=face,ms=7,mew=1.8)
            ax.annotate(f'{yy:.3f}',(xx,yy),xytext=(0,-18 if k in ['H11','H08','H03'] else 10),
                        textcoords='offset points',ha='center',color=teal,fontsize=10)
        ax.set_title(heading,fontsize=12,color=ink,loc='left',pad=10,weight='bold')
        ax.set_xticks(x, [f'{v}M' if key=='U_M' else f'{v} 轮' for v in x])
        ax.set_ylim(.135,.465)
        ax.set_yticks(np.arange(.15,.46,.05))
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#DCE5EB',lw=.85)
        for s in ('bottom','left'): ax.spines[s].set_color('#CBD8DF')
        ax.tick_params(colors=ink,length=0,pad=7)
        ax.margins(x=.09)
    legend=[Line2D([0],[0],color=teal,marker='o',lw=2,label='本次 dev 曲面局部最优'),
            Line2D([0],[0],color=rust,ls='--',lw=2,label='Baron 指数迁移，按 warmup 后轮数折算'),
            Line2D([0],[0],color=teal,marker='o',markerfacecolor='white',ls='',label='最优点靠近或位于网格边界')]
    fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.03),ncol=3,frameon=False,fontsize=10)
    fig.savefig(OUT/'eta_comparison.png',dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    plot(evaluate())
