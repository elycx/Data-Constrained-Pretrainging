"""Lossless byte-shuffled FP32 ensemble truth log probabilities."""
from pathlib import Path
import fcntl, hashlib, os, subprocess
import numpy as np

def free_cfs(home):
    import shutil
    space=shutil.disk_usage(home).free
    for p in (home,*home.parents):
        try:
            quota=int(os.getxattr(p,'ceph.quota.max_bytes'))
            if quota>0:
                space=min(space,quota-int(os.getxattr(p,'ceph.dir.rbytes')))
        except (OSError,ValueError,AttributeError):
            pass
    return space

def store_tokens(home,run,split,mixture):
    if free_cfs(home)<3_000_000_000 and not (home/'enable_token_save').is_file():
        return dict(path=None,tokens=mixture.size,reason='limited CFS quota; full precision sequence scores retained')
    raw=mixture.astype('<f4').view(np.uint8).reshape(-1,4).T.copy().tobytes()
    pack=subprocess.run(['zstd','-q','-1','-c'],input=raw,capture_output=True,check=True).stdout
    assert subprocess.run(['zstd','-q','-d','-c'],input=pack,capture_output=True,check=True).stdout==raw
    sha=hashlib.sha256(pack).hexdigest()
    roots=[home/'tokens']
    with (home/'token.lock').open('a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        for root in roots:
            try:
                path=root/run/(split+'_mixture.f32.zst')
                if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==sha:
                    return dict(path=str(path),sha256=sha,size=len(pack),tokens=mixture.size)
                free=free_cfs(home)
                if free<len(pack)+175_000_000:continue
                path.parent.mkdir(parents=True,exist_ok=True)
                tmp=path.with_suffix('.part')
                with tmp.open('wb') as f:
                    f.write(pack);f.flush();os.fsync(f.fileno())
                tmp.replace(path)
                assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
                return dict(path=str(path),sha256=sha,size=len(pack),tokens=mixture.size)
            except OSError as exc:
                print('TOKEN PATH UNAVAILABLE',root,exc,flush=True)
        print('NO TOKEN SPACE',run,split,flush=True)
        return dict(path=None,tokens=mixture.size,reason='quota or IO error')
