"""One fixed exponent per experiment, with a separate, optional shared prefix."""
import datetime, fcntl, math, os, re, shlex, shutil, subprocess, sys, tempfile, time
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import q1_joint as base
import q1_3e18 as large
from q1_joint import SRC, ROOT, read, digest, atomic_json

PARENT = base.OUT.parent
SMALL = base.config
HOME = Path('/cfs/homes/xcyle')
SOURCES = ['q_sweep.py','q_sweep.sh','q1_joint.py','q1_3e18.py','q1_recipe.py',
           'period2h.py','frequency.py','power_third.py','../u10_trunk/worker.py',
           '../cycle_grid/runtime.py','../cim_fine/cim_select.py']

def stages(n, warm, A, y, q, precision):
    with localcontext() as ctx:
        ctx.prec=precision
        z=Fraction(str(y))
        amplitude=Fraction(str(A))
        total=0
        used=0
        seq=['prefix']*warm
        for j in range(n-warm):
            t=max(Fraction(0),Fraction(j,n-warm-1)-z)/(1-z)
            rate=amplitude*t
            if q!=1:
                rate=(Decimal(str(A))*(Decimal(t.numerator)/t.denominator)**Decimal(str(q)))
            total+=rate
            decay=total>used
            used+=int(decay)
            assert used==math.ceil(total)
            seq.append('decay' if decay else 'stable')
        return seq

def same_prefix(c,p):
    keys=('U','N','seed','batch','leading','E','transfer_epochs','peak_lr','peak_wd','data')
    return all(c[k]==p[k] for k in keys) and c['stages'][:p['epochs']]==p['stages']

class Sweep:
    def __init__(self, name):
        assert re.fullmatch('u(10|20)_q[12][02468]_tune',name)
        self.out=PARENT/name
        self.big=name.startswith('u20')
        self.q=int(name.split('_')[1][1:])/10
        assert self.q<=2
        self.cache=HOME/'project_artifacts'/name
        self.sources={s:digest(SRC/s) for s in SOURCES}
        self.spec=read(self.out/'first.json')
        self.params=self.spec['params'][:]
        if (self.out/'second.json').is_file():
            self.params.extend(read(self.out/'second.json')['params'])
        assert len(self.params) in (8,12)
        self.cases={}
        self.prefix=None
        for idx,v in enumerate(self.params,1):
            c=self.make(idx,v)
            cut=self.spec.get('cut',0)
            if self.big and cut:
                if idx==1:
                    assert cut<c['first']
                    self.prefix=dict(c,epochs=cut,key='prefix',stages=c['stages'][:cut],
                        decays=0,first=None,rows=c['leading']+cut*c['E'])
                    self.prefix['flops']=self.prefix['rows']*(c['flops']//c['rows'])
                if same_prefix(c,self.prefix):
                    c['reuse']=cut
            self.cases[c['key']]=c
        assert len({(c['N'],c['peak_lr'],c['peak_wd'],tuple(c['stages'])) for c in self.cases.values()})==len(self.params)

    def make(self,i,v):
        d,l,w,a,y=v
        assert 0<a<=1 and 0<=y<.85 and .8<l<1.8 and .4<w<1.1
        if self.big:
            c=large.config({12:'formula',13:'larger'}[d])
            assert stages(c['epochs'],c['warm'],c['A'],c['y'],1,45)==c['stages']
        else:
            assert d==9
            c=SMALL('u10',9,140,60,85,40)
        seq=stages(c['epochs'],c['warm'],a,y,self.q,45)
        assert seq==stages(c['epochs'],c['warm'],a,y,self.q,85)
        start=seq.index('decay')
        reuse=0
        if not self.big and (l,w)==(1.4,.60):
            reuse=max([0]+[k for k in base.history.HISTORY if k<=start])
        c.update(key=f't{i:02d}',q=self.q,lr=l,wd=w,A=a,y=y,peak_lr=c['base_lr_multiplier']*l,
                 peak_wd=c['base_wd']*w,stages=seq,first=start+1,decays=seq.count('decay'),
                 reuse=reuse,sources=self.sources)
        if reuse:
            ref=base.history.config(f'p{reuse}')
            for k in ('peak_lr','peak_wd'):
                assert abs(c[k]-ref[k])<1e-12
                c[k]=ref[k]
        return c

    def history(self):
        if not self.prefix:
            return base.history
        p=self.prefix
        end=p['epochs']
        def load(n):
            assert n==end
            rec=read(self.out/'prefix/complete.json')
            assert rec['config']==p
            return rec['snapshots']
        return SimpleNamespace(OUT=self.cache,HISTORY=[end],config=lambda key:p,prefix=load,history=load)

    def plan(self):
        assert shutil.which('zstd') and shutil.which('sbatch')
        for c in self.cases.values():
            if self.big:
                base.verify(dict(c,reuse=0))
                for name in large.CASES:
                    ref=read(large.OUT/name/'config.json')
                    assert not (c['N']==ref['N'] and c['peak_lr']==ref['peak_lr'] and c['peak_wd']==ref['peak_wd'] and c['stages']==ref['stages'])
            else:
                base.verify(c)
            print(c['key'],c['q'],c['depth'],c['lr'],c['wd'],c['A'],c['y'],c['first'],c['decays'],c['reuse'],c['flops'])
        for k,meta in c['data'].items():
            assert digest(base.data(c['U'])/f'{k}.bin')==meta['sha256']

    def submit(self,retry=None):
        self.plan()
        path=self.out/'jobs.json'
        with (self.out/'submit.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            jobs=read(path) if path.exists() else {}
            last={r['key']:jid for jid,r in jobs.items()}
            targets=dict(prefix=self.prefix) if self.prefix else {}
            targets.update(self.cases)
            for key,c in targets.items():
                if retry:
                    if retry!=key:continue
                    st=subprocess.check_output(['sacct','-X','-j',last[key],'-nP','-o','State'],text=True)
                    assert st.strip().split()[0] in ('PREEMPTED','FAILED','TIMEOUT','NODE_FAIL','CANCELLED','OUT_OF_MEMORY','DEADLINE')
                elif key in last:continue
                folder=self.out/key
                if not (folder/'config.json').exists():atomic_json(folder/'config.json',c)
                assert read(folder/'config.json')==c and not (folder/'result.json').exists()
                seconds={9:27,12:75,13:92}[c['depth']]
                mins=math.ceil((c['epochs']-c['reuse'])*seconds*1.15/60)+10
                cmd=['sbatch','-p','gpu','--qos=normal','-N1','-n1','-c8','--mem=64G','--gres=gpu:h100:1',
                    '-t',str(mins),'--no-requeue','-J',self.out.name+'_'+key,'-o','slurm-%j.out']
                if self.prefix and c['reuse']:
                    cmd.extend(['--dependency=afterok:'+last['prefix'],'--kill-on-invalid-dep=yes'])
                cmd.extend(['/cfs/software/slurm/session.sbatch','bash','reproduction/u10_branch/q_sweep.sh',self.out.name,key])
                rec=dict(key=key,command=cmd,time=datetime.datetime.now().astimezone().isoformat(),
                      git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),files=self.sources,
                      environment='llmenv + .venv, torch 2.14.0+cu130, H100 BF16',config_sha256=digest(folder/'config.json'))
                msg=subprocess.check_output(cmd,cwd=ROOT,text=True).strip()
                jid=re.fullmatch(r'Submitted batch job (\d+)',msg).group(1)
                rec['log']=str(ROOT/f'slurm-{jid}.out')
                jobs[jid]=rec
                last[key]=jid
                atomic_json(path,jobs)
                with (self.out/'jobs.txt').open('a') as f:print(rec['time'],shlex.join(cmd),msg,rec['log'],sep='\n',file=f)
                print(msg,key,mins)

    def train_prefix(self):
        from cycle_grid import runtime as rt
        p=self.prefix
        folder=self.out/'prefix'
        assert p==read(folder/'config.json')
        base.verify(dict(self.cases['t01'],reuse=0))
        assert same_prefix(self.cases['t01'],p)
        for k,m in p['data'].items():assert digest(base.data(p['U'])/f'{k}.bin')==m['sha256']
        dst=self.cache/f"p{p['epochs']}"
        if dst.exists():
            assert read(dst/'complete.json')['config']==p and rt.restart_pointer(dst)['update']==p['epochs']
            atomic_json(folder/'complete.json',read(dst/'complete.json'))
            return
        free=int(os.getxattr(HOME,'ceph.quota.max_bytes'))-int(os.getxattr(HOME,'ceph.dir.rbytes'))
        assert free>4500000000+p['epochs']*44000000,free
        self.cache.mkdir(parents=True,exist_ok=True)
        build=rt.build
        active=[]
        def remember(*args):
            bundle=build(*args)
            active.extend(bundle[:2])
            return bundle
        with tempfile.TemporaryDirectory(dir=self.cache,prefix='construct_') as tmp:
            bulk=Path(tmp)
            with patch.object(rt,'build',remember):
                base.train(p,bulk,bulk)
            result=read(bulk/'complete.json')
            seq=result['snapshots']
            assert [s['role'] for s in seq]==p['stages']
            rt.save_state(bulk,*active,p,p['epochs'],p['rows'],seq)
            bulk.rename(dst)
            atomic_json(folder/'complete.json',result)
        print('VERIFIED prefix',p['epochs'])

    def run(self,key):
        assert os.environ['SLURM_JOB_ID']
        from cim_fine import cim_select
        score=base.engine.score
        def fresh_score(*args):
            with patch.object(cim_select,'JOB_START',time.monotonic()):
                return score(*args)
        with patch.object(base,'STOP',base.engine.STOP),patch.object(base,'OUT',self.out):
            if key=='prefix':
                return self.train_prefix()
            with patch.object(base,'history',self.history()),patch.object(base,'config',lambda *args:self.cases[key]),patch.object(base.engine,'score',fresh_score):
                base.run(key)

    def status(self):
        import q08_report as common
        path=self.out/'jobs.json'
        jobs=read(path)
        data=subprocess.check_output(['sacct','-X','-nP','-j',','.join(jobs),
             '--format=JobID,State%30,ElapsedRaw,AllocTRES%120,ExitCode,Start,End,NodeList'],text=True)
        (self.out/'accounting.txt').write_text('JobID|State|ElapsedRaw|AllocTRES|ExitCode|Start|End|NodeList\n'+data)
        rows=[]
        for line in data.splitlines():
            jid,state,t,res,code,start,end,node=line.split('|')
            job=jobs[jid];key=job['key'];folder=self.out/key
            path=Path(job['log'])
            log=path.read_text() if path.exists() else ''
            ep=[l.split() for l in log.splitlines() if l.startswith('EPOCH ')]
            m=read(folder/'config.json')['epochs']
            eta=''
            if len(ep)>3 and state=='RUNNING':
                dt=(int(ep[-1][-1])-int(ep[0][-1]))/(len(ep)-1)
                eta=datetime.datetime.fromtimestamp(int(ep[-1][-1])+dt*(m-int(ep[-1][1]))+120).strftime('%H:%M')
            cal=''
            if state=='COMPLETED':
                assert code=='0:0' and 'succeeded' in log and (folder/'complete.json').is_file()
                if key!='prefix':
                    r=read(folder/'result.json')
                    assert r['job']==jid and 'VERIFIED '+key in log
                    cal=r['calibration_nll']
            rows.append(dict(job=jid,key=key,state=state,seconds=int(t),epoch=ep[-1][1] if ep else 0,eta=eta,cal=cal))
            print(jid,key,state,rows[-1]['epoch'],eta,cal or (log.splitlines()[-1][:100] if log else ''))
        with patch.object(common,'OUT',self.out):
            common.write_csv('progress.csv',rows)

if __name__=='__main__':
    exp=Sweep(sys.argv[1])
    mode=sys.argv[2]
    if mode=='plan':exp.plan()
    elif mode=='submit':exp.submit(*sys.argv[3:])
    elif mode=='status':exp.status()
    else:exp.run(mode)
