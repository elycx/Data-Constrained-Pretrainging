"""Keep the per-token validation and calibration log probabilities for reuse."""
import os
from pathlib import Path
import shutil
import tempfile

from q1_joint import atomic_json, digest
from cycle_grid.runtime import pack_path, SPLITS


def archive(out, records):
    home = Path('/cfs/homes/xcyle')
    dest = home / 'project_artifacts' / out.name
    local = [Path(rec['path']) for rec in records]
    assert all(p.parent == Path('/tmp') and p.name.startswith('xcyle_pair_') for p in local)
    sources = [(i, pack_path(p, split)) for i, p in enumerate(local) for split in SPLITS]
    sizes = sum(p.stat().st_size for _, p in sources)
    manifest = dict(host=records[0]['host'], paths=list(map(str,local)), bytes=sizes, shared=False)
    atomic_json(out / 'predictions.json', manifest)
    for p in local:
        for f in (p/'work').glob('restart_*.pt'):
            f.unlink()
        (p/'work/restart.json').unlink(missing_ok=True)
    try:
        free = int(os.getxattr(home,'ceph.quota.max_bytes')) - int(os.getxattr(home,'ceph.dir.rbytes'))
        if free < sizes + 2_000_000_000 or dest.exists():
            print('Keeping predictions on compute node', manifest)
            return
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix='q1_u20_') as tmp:
            stage = Path(tmp) / 'packs'
            hashes = {}
            for i, src in sources:
                target = stage / f'seed{i}' / src.name
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(src, target)
                sha = digest(target)
                assert sha == digest(src)
                hashes[str(target.relative_to(stage))] = sha
            stage.rename(dest)
        manifest.update(shared=True, paths=[str(dest/f'seed{i}') for i in range(2)], sha256=hashes)
        atomic_json(out / 'predictions.json', manifest)
        for _, src in sources:
            src.unlink()
        print('Archived prediction packs', dest)
    except OSError as err:
        print('See predictions.json for retained packs', err)
