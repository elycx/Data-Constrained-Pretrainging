"""Loopback-only cycle weight viewer. Run with python3 serve.py or export with --export."""
import csv, io, json, math, sys, time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/'outputs'
OUT=BASE/'u10_periodic_decay'
OLD=BASE/'u10_periodic_2h'
STARTS=BASE/'u10_periodic_starts'
PORT=9876
RUNS=[(OLD,2,3),(OLD,2,2),(OUT,2,3),(OUT,2,1),(OUT,4,1),(OUT,4,2),(OUT,8,1),(OUT,4,0)]

def collect(starts=False):
    items=[]
    jobs=[(root,n,m,113,None) for root,n,m in RUNS]
    if starts:
        jobs=[(STARTS,2,3,68,'30%'),(STARTS,2,3,90,'40%'),(OUT,2,3,113,'50%'),(OLD,2,3,113,'50% 旧')]
    for root,n,m,p,target in jobs:
        folder=root/f'd9_l140_w60_p{p}_n{n}_m{m}'
        path=folder/'result.json'
        info=dict(id=('old' if root==OLD else 'new')+f'-{n}-{m}',source='上轮' if root==OLD else '本轮',
                  n=n,m=m,k=n+m,label=f'{n}+{m}',ready=path.exists(),start=p)
        if starts:
            info.update(id=f'prefix-{p}'+('-old' if root==OLD else ''),source=target)
        items.append(info)
        if not path.exists():
            continue
        r=json.loads(path.read_text())
        c=r['config']
        assert (c['start'],c['epochs'],c['n'],c['m'],c['lr'],c['wd'],c['seed'],c['depth'])==(p,226,n,m,1.4,.6,0,9)
        w=r['weights']
        assert len(w)==226 and all(math.isfinite(y) and y>=0 for y in w) and abs(sum(w)-1)<1e-9
        assert r['gap']<=1e-7
        prefix=sum(w[:p])
        assert abs(prefix-r['mass']['prefix'])<1e-9
        cycles=[]
        for a in range(p,len(w),n+m):
            ys=w[a:a+n+m]
            b=a+len(ys)
            for j in range(len(ys)):
                kind='decay' if j<n else 'stable'
                assert r['ids'][a+j]==f'{kind}-{a+j+1}'
            cycles.append(dict(i=len(cycles)+1,first=a+1,last=b,weights=ys,full=len(ys)==n+m,
                               decay=sum(ys[:n]),stable=sum(ys[n:]),mass=sum(ys)))
        assert abs(sum(g['mass'] for g in cycles)+prefix-1)<1e-9
        assert sum(g['full'] for g in cycles)==(226-p)//(n+m)
        full=[g['mass'] for g in cycles if g['full']]
        avg=sum(full)/len(full)
        for g in cycles:g['ratio']=g['mass']/avg
        info.update(cycles=cycles,prefix=prefix,avg=avg,nll=r['validation_nll'],cal=r['calibration_nll'],
                    active=sum(y>1e-10 for y in w),job=r['job'],full=len(full))
    return items

def as_csv(items):
    s=io.StringIO()
    writer=csv.writer(s)
    writer.writerow(['source','pattern','job','validation_nll','prefix_mass','cycle','first_snapshot','last_snapshot',
                     'complete','decay_mass','stable_mass','cycle_mass','mean_full_cycle_mass','relative_to_full_mean'])
    for x in items:
        if not x['ready']:continue
        for c in x['cycles']:
            writer.writerow([x['source'],x['label'],x['job'],x['nll'],x['prefix'],c['i'],c['first'],c['last'],
                             c['full'],c['decay'],c['stable'],c['mass'],x['avg'],c['ratio']])
    return s.getvalue()

def payload(items):
    return json.dumps(items,ensure_ascii=False,separators=(',',':'),allow_nan=False)

def html(items):
    page=(HERE/'index.html').read_text()
    if items[0]['id'].startswith('prefix-'):
        from transfer import embedded
        page=page.replace('<!--MIDDLE_REPORT-->',embedded())
    return page.replace('/*DATA*/null',payload(items)).replace('/*CSV*/null',json.dumps(as_csv(items),ensure_ascii=False))

def export(starts=False):
    items=collect(starts)
    for name,content in [('cycles.csv',as_csv(items)),('cycles.html',html(items))]:
        dest=STARTS if starts else OUT
        tmp=dest/(name+'.tmp')
        tmp.write_text(('\ufeff' if name.endswith('.csv') else '')+content)
        tmp.replace(dest/name)
    for item in items:
        if item['ready']:
            ys=[c['mass'] for c in item['cycles'] if c['full']]
            print(item['id'],len(ys),f"first={ys[0]:.4%}, avg={item['avg']:.4%}, max={max(ys):.4%}, last full={ys[-1]:.4%}, tail={item['cycles'][-1]['mass']:.4%}, ratio={ys[0]/item['avg']:.2f}")
    return items

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path=urlsplit(self.path).path
        if path=='/starts':
            self.send_response(302)
            self.send_header('Location','/starts/')
            self.end_headers()
            return
        starts=path.startswith('/starts/')
        if starts:path=path[len('/starts'):]
        types={'png':'image/png','csv':'text/csv; charset=utf-8','pdf':'application/pdf'}
        curves={f'/{name}.{ext}':mime for name in ('validation_curve','validation_starts')
                for ext,mime in types.items()}
        if starts and path in ('/all_snapshots.csv','/predictions.csv','/metrics.csv','/collisions.csv','/forecast.csv','/model.json','/pairs.csv','/pair_summary.csv','/position_mass.csv','/schedule_mae.csv'):
            file=STARTS.parent/'u10_frequency/decay_counts'/path[1:]
            if not file.is_file():return self.send_error(404)
            return self.respond('application/json' if file.suffix=='.json' else types['csv'],file.read_bytes())
        if starts:
            for tag,folder in [('power','u10_power'),('next','u10_power_next'),('third','u10_power_third'),('joint','q1_joint'),('triple','q1_3e18')]:
                if path in [f'/{tag}_{name}.csv' for name in ('scores','snapshots','paired')]:
                    file=BASE/folder/path[len(tag)+2:]
                    if path=='/joint_scores.csv':file=BASE/'q1_joint/fit/scores_absolute.csv'
                    if not file.is_file():return self.send_error(404)
                    return self.respond(types['csv'],file.read_bytes())
        if starts and path in {f'/fit_{x}.csv' for x in ('observations','folds','cells','cv')}:
            file=BASE/'q1_joint/fit'/(path[5:-4]+'_absolute.csv')
            if not file.is_file():return self.send_error(404)
            return self.respond(types['csv'],file.read_bytes())
        if starts and path in curves:
            file=STARTS/path[1:]
            if not file.is_file():return self.send_error(404)
            return self.respond(curves[path],file.read_bytes())
        if path not in ('/','/index.html','/data.json','/cycles.csv'):
            return self.send_error(404)
        items=collect(starts)
        if path=='/data.json':mime,body='application/json',payload(items)
        elif path=='/cycles.csv':mime,body='text/csv','\ufeff'+as_csv(items)
        else:mime,body='text/html',html(items)
        self.respond(mime+'; charset=utf-8',body.encode('utf-8'))
    def respond(self,mime,data):
        self.send_response(200)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; frame-ancestors 'self'")
        self.end_headers()
        self.wfile.write(data)
    def log_message(self,*args):
        pass

if __name__=='__main__':
    if '--export' in sys.argv:export('--starts' in sys.argv)
    else:
        http=ThreadingHTTPServer(('127.0.0.1',PORT),Handler)
        print(f'http://127.0.0.1:{PORT}/',flush=True)
        http.serve_forever()
