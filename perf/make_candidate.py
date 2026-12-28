"""Construct an isolated performance candidate. Never mutate a release or a job."""
import ast
import hashlib
from pathlib import Path
import difflib

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
SRC = BASE/'src'
LAB = HERE/'.lab'


def replace(s, before, after):
    if s.count(before) != 1:
        raise RuntimeError(f'Unexpected source layout: {before!r}')
    return s.replace(before, after)


def change(name, s):
    if name == 'runtime.py':
        s = replace(s, '    nll = 0.', '''    from fastpath import ordered_loss, device_rows
    indices = device_rows(loader, begin, ids, next(model.parameters()).device)
    parts = []''')
        s = replace(s, 'loader.get(ids[offset:offset+batch])',
                    'loader.get(indices[offset:offset+batch])')
        s = replace(s, '        nll += float(loss.detach())',
                    '        parts.append(loss.detach())\n    nll = ordered_loss(parts)')
        s = replace(s, '    optimizer = uncompiled.setup_optimizer', '''    from fastpath import cache_masks
    cache_masks(uncompiled)
    optimizer = uncompiled.setup_optimizer''')
    if name == 'engine.py':
        s = replace(s, "idx=torch.tensor(ids,device='cuda')",
                    "idx=ids if isinstance(ids,torch.Tensor) else torch.tensor(ids,device='cuda')")
    if name == 'state.py':
        s = replace(s, 'import engine as h', '''import engine as h
from fastpath import ForkCache
forks = ForkCache()''')
        s = replace(s, "    tmp.replace(p)", """    tmp.replace(p)
    if len(ids)>1:
        forks.remember(p,content,bank,snaps)""")
        s = replace(s, """        f.seek(0)
        raw=f.read(mark)
        assert h.sha(raw)==meta['state_sha']""", """        cached=forks.lookup(p,meta)
        if cached is None:
            f.seek(0)
            raw=f.read(mark)
            assert h.sha(raw)==meta['state_sha']""")
        s = replace(s, "    meta['bank']=[h.load_prediction(s) for s in meta['snaps']]", """    if cached is None:
        content=io.BytesIO(raw)
        meta['bank']=[h.load_prediction(s) for s in meta['snaps']]
    else:
        content,meta['bank']=cached""")
        s = replace(s, 'restore(io.BytesIO(raw),bundle,n)', 'restore(content,bundle,n)')
    if name == 'worker.py':
        s = replace(s, 'def run(task):', """def run(task):
    from fastpath import Writer, configure_cache
    from state import forks
    def report(s):
        logged('SNAPSHOT',s['epoch'],s['role'],s['step'],s['epoch'],s['val']['nll'])
    try:
        with Writer(store,report) as writer:
            return _run(task,writer,forks,configure_cache)
    finally:
        forks.clear()


def _run(task,writer,forks,configure_cache):""")
        s = replace(s, '    bundle=rt.build(spec,batch)', '''    configure_cache(cp.ROOT,cp.U,c['depth'],batch)
    bundle=rt.build(spec,batch)''')
        s = replace(s, '    def progress(ids,step,ns):', '''    def progress(ids,step,ns):
        writer.flush()''')
        start = s.index('                for name,x in rec.items():')
        end = s.index('            if step==1', start)
        s = s[:start]+"""                bank.append(writer.submit(rec,meta))
                snaps.append(meta)
"""+s[end:]
        s = replace(s, "            if time.time()>=deadline or (HOME/'STOP').exists():",
                    "            if time.time()>=deadline or (HOME/'STOP').exists():\n                writer.flush()")
        s = replace(s, '            if step%1000==0 and step-start>=450 and end-step>=350:',
                    '            if step%1000==0 and step-start>=450 and end-step>=350:\n                writer.flush()')
        s = replace(s, '        if not saved or start<end:', '        writer.flush()\n        if not saved or start<end:')
        s = replace(s, '        if p.is_file() and not p.is_symlink():p.unlink()',
                    '        forks.forget(p)\n        if p.is_file() and not p.is_symlink():p.unlink()')
    return s


def build():
    if not __debug__:
        raise RuntimeError('Enable assertions for CPU verification')
    diff = []
    for path in [*sorted(SRC.glob('*.py')), HERE/'fastpath.py']:
        text = path.read_text(encoding='utf8')
        before = '' if path.parent == HERE else text
        after = change(path.name, text)
        ast.parse(after)
        if before != after:
            diff.extend(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                       fromfile='a/src/'+path.name if before else '/dev/null', tofile='b/src/'+path.name))
        target = LAB/'candidate'/'src'/path.name
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(after.encode())
    (HERE/'candidate.patch').write_bytes(''.join(diff).encode())
    assert (LAB/'candidate/src/training_recipe.py').read_bytes()==(SRC/'training_recipe.py').read_bytes()
    print('Isolated candidate (src only)',hashlib.sha256((HERE/'candidate.patch').read_bytes()).hexdigest())


if __name__ == '__main__':
    build()
