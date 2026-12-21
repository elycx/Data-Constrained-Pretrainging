"""Self-contained report for the paired middle-stable experiment."""
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
STARTS = HERE.parents[1] / 'outputs/u10_periodic_starts'
RUN = STARTS / 'middle_stable'
PAGE = RUN / 'index.html'

def load(path):
    return json.loads(path.read_text())

def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def data():
    scores = {r['name']:r for r in table(RUN/'scores.csv')}
    pairs = {r['A']+'-'+r['B']:[float(r[k]) for k in ('delta','lo95','hi95')]
             for r in table(RUN/'paired.csv')}
    history = STARTS/'d9_l140_w60_p90_n2_m3'
    early = load(STARTS/'prefix/complete.json')['snapshots']
    common = load(RUN/'common/complete.json')['snapshots']
    series = {}
    for name,folder in [('stable',RUN/'stable'),('control',RUN/'control'),('original',history)]:
        result = load(folder/'result.json')
        c = result['config']
        assert (c['seed'],c['start'],c['n'],c['m'],c['lr'],c['wd'],c['N'],c['flops']) == (
            0,90,2,3,1.4,.6,64806912,999999694280982528)
        snaps = early + ([] if name=='original' else common) + load(folder/'complete.json')['snapshots']
        assert [s['anchor'] for s in snaps] == list(range(1,227))
        roles = ['prefix' if i<=90 else 'stable' if name=='stable' and 146<=i<=175
                 else 'decay' if (i-91)%5<2 else 'stable' for i in range(1,227)]
        assert roles == [s['role'] for s in snaps]
        assert result['ids'] == [f'{role}-{i}' for i,role in enumerate(roles,1)]
        series[name] = dict(val=[s['val']['nll'] for s in snaps],role=roles)
        if name=='original':
            masked = load(STARTS/'midcycle/40/result.json')['plans']['all']
            assert masked['anchors']==list(range(146,176))
        else:
            masked = load(folder/'without_middle/result.json')
        for key,fit in [('full',result),('mask',masked)]:
            score = scores[name+('_mask' if key=='mask' else '')]
            w = fit['weights']
            assert len(w)==226 and abs(sum(w)-1)<1e-9 and min(w)>=0 and fit['gap']<=1e-7
            if key=='mask':assert not any(w[145:175])
            assert sum(x>1e-10 for x in w)==int(score['active'])
            for a,b,col in [(0,90,'prefix'),(90,145,'early'),(145,175,'middle'),(175,226,'late')]:
                assert abs(sum(w[a:b])-float(score[col+'_mass']))<1e-10
            nll = float(score['validation'])
            assert math.isclose(nll,fit.get('validation_nll',fit.get('val')),abs_tol=1e-11)
            series[name][key] = dict(w=w,nll=nll,active=int(score['active']),cal=float(score['calibration']))
    assert series['stable']['val'][:145]==series['control']['val'][:145]
    return dict(series=series,pairs=pairs,offset=c['prefix_epochs']-90,zero=load(STARTS/'initial_validation.json')['nll'])

def fge_data():
    folder=STARTS/'fge'
    if not (folder/'verified.json').exists():
        return None
    snapshots=table(folder/'snapshots.csv')
    scores=table(folder/'scores.csv')
    assert [int(s['anchor']) for s in snapshots]==list(range(1,227))
    assert [s['role'] for s in snapshots]==['prefix']*90+['decay','rise']*68
    assert [s['name'] for s in scores]==['all','valleys','prefix_valleys']
    for s in scores:
        val=[float(row[s['name']]) for row in snapshots]
        assert abs(sum(val)-1)<1e-9 and min(val)>=0
        assert sum(w>1e-10 for w in val)==int(s['active'])
    return dict(scores=scores,cycles=table(folder/'cycles.csv'),
                csv=(folder/'snapshots.csv').read_text())

def freq_data():
    folder=STARTS.parent/'u10_frequency'
    if not (folder/'summary.json').exists():return None
    meta=load(folder/'summary.json')
    groups={}
    for d in [9,10]:
        for y in sorted({round(r["y"]*10) for r in meta["status"] if r["depth"]==d}):
            schedule=table(folder/f'schedule_d{d}_y{y}.csv')
            assert all(float(r['target_cumulative'])-1e-9<=int(r['actual_cumulative'])<float(r['target_cumulative'])+1 for r in schedule)
            decays=[int(s['anchor']) for s in schedule if s['role']=='decay']
            groups[f'{d}-{y}']=dict(size=len(schedule),decays=decays,
                start=sum(s['role']=='prefix' for s in schedule),frequency=[float(s['f']) for s in schedule])
    for probe in meta['probes']:
        ref=next(r for r in meta['results'] if all(probe[k]==r[k] for k in ('depth','lr','wd')))
        probe.update(peak_lr=ref['peak_lr'],peak_wd=ref['peak_wd'])
    meta['schedules']=groups
    return meta

def render():
    obj=data()
    obj['fge']=fge_data()
    obj['freq']=freq_data()
    import power_view,joint_view
    recipe=joint_view.BASE/'fit/model.json'
    if recipe.is_file():obj['recipe']=load(recipe)
    obj["joint"]=joint_view.collect()
    obj["tripleCSV"]=(joint_view.BASE.parent/'q1_3e18/summary.json').is_file()
    obj["jointCSV"]=(joint_view.BASE/"scores.csv").exists()
    obj['power']=power_view.data()
    obj['powerNext']=power_view.data(True)
    obj['powerThird']=power_view.data(third=True)
    counts=STARTS.parent/'u10_frequency/decay_counts/viewer.json'
    if counts.is_file():
        obj['ab']=load(counts)
        if (counts.parent/'pair_summary.csv').exists():
            obj['ab']['pairs']=table(counts.parent/'pair_summary.csv')
            obj['ab']['mass']=table(counts.parent/'position_mass.csv')
    markup=(HERE/'transfer.html').read_text().replace('/*REPORT_DATA*/null',json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':')))
    markup=markup.replace('<!--RECIPE-->',(HERE/'recipe.html').read_text()).replace('/*RECIPE*/',(HERE/'recipe.js').read_text())
    return markup.replace('<!--JOINT-->',(HERE/'joint.html').read_text()).replace('/*JOINT*/',(HERE/'joint.js').read_text())

def export():
    markup=render()
    tmp=PAGE.with_suffix('.tmp')
    tmp.write_text(markup)
    tmp.replace(PAGE)
    print(PAGE, PAGE.stat().st_size)


def embedded():
    """Keep the new interactive figures and the original viewer in separate DOM scopes."""
    source=render()
    css=source.split('<style>',1)[1].split('</style>',1)[0]
    css=css.replace(':root{',':host{display:block;').replace('body{',':host{')
    body,js=source.split('<body>',1)[1].split('<script>',1)
    js=js.split('</script>',1)[0]
    return ('<div id="middle"></div><template id="paired-template"><style>'+css+'</style>'+body+
        '</template><script>(()=>{const host=document.getElementById("middle").attachShadow({mode:"open"});'
        'host.append(document.getElementById("paired-template").content.cloneNode(true));'
        +js+'\n})();</script>')

if __name__=='__main__':export()
