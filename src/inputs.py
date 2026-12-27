"""Read-only checks against the exact input bytes of the submitted runs."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF = json.loads((ROOT/'configs/data.json').read_bytes())


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def data_dir(u):
    return Path(os.environ.get('LS_DATA', ROOT/'data')).resolve()/f'u{u//10**6}'


def verify(u, directory=None):
    folder = directory or data_dir(u)
    hashes = {}
    for name, meta in REF['splits'].items():
        file = folder/(name+'.bin')
        tokens = u if name == 'train' else meta['tokens']
        expected = REF['nested']['sha256'][str(u//10**6)] if name=='train' else meta['sha256']
        if file.stat().st_size != tokens*2 or digest(file) != expected:
            raise ValueError(f'Unexpected data: {file}')
        hashes[name] = expected
    with (folder/'train.bin').open('rb') as f:
        raw = f.read()
    for n, expected in REF['nested']['sha256'].items():
        if int(n)*10**6 <= u and hashlib.sha256(raw[:int(n)*2000000]).hexdigest()!=expected:
            raise ValueError(f'Wrong {n}M prefix')
    return hashes


def checked_sources():
    if not __debug__:
        raise RuntimeError('Python optimization disables mandatory checks')
    for name, expected in REF['upstream'].items():
        if digest(ROOT/'upstream'/name) != expected:
            raise ValueError('Unexpected upstream revision: '+name)
    import importlib.metadata as pkg
    import sys
    if sys.version_info[:2] != (3,12):
        raise RuntimeError('Use Python 3.12 for training')
    for line in (ROOT/'requirements.txt').read_text().splitlines():
        if line and not line.startswith('#'):
            package, version = line.split('==')
            if pkg.version(package) != version:
                raise RuntimeError(f'Expected {line}, found {pkg.version(package)}')
    files = [*sorted((ROOT/'src').glob('*.py')), ROOT/'configs/data.json',
             ROOT/'configs/initial_points.csv', ROOT/'requirements.txt']
    if os.environ.get('LS_U')=='40':
        files.extend([ROOT/'configs/u40/initial_points.csv', ROOT/'run40.sh', ROOT/'worker40.slurm'])
    return {str(path.relative_to(ROOT)):digest(path) for path in files}
