"""Create the nested splits once from upstream, or verify an existing 30M or 40M set."""
import argparse
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from inputs import ROOT, data_dir, verify, REF, digest


def prepare(source=None, u40=False):
    target = 40_000_000 if u40 else 30_000_000
    base = data_dir(target).parent
    base.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=base) as tmp:
        raw = Path(tmp)/'raw'
        if source:
            raw = source.resolve()
        elif data_dir(target).is_dir():
            raw = data_dir(target)
        else:
            entry = ROOT/'upstream/prepare_data.py'
            if digest(entry) != REF['upstream'][entry.name]:
                raise ValueError('Unexpected data generator')
            subprocess.run([sys.executable, str(entry), '--train-tokens',str(target),
                            '--data-dir',str(raw)],check=True)
        verify(target,raw)
        for u in ((target,) if u40 else (20000000,30000000)):
            dest = data_dir(u)
            if dest.exists():
                verify(u)
                continue
            stage = Path(tmp)/dest.name
            stage.mkdir()
            for k in ('val.bin','calib.bin'):
                shutil.copyfile(raw/k,stage/k)
            (stage/'train.bin').write_bytes((raw/'train.bin').read_bytes()[:2*u])
            verify(u,stage)
            stage.rename(dest)
    print('Verified nested FineWeb train, calibration and validation splits')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--from-30m',type=Path,help='Directory with train.bin, calib.bin, val.bin')
    parser.add_argument('--u40',action='store_true')
    parser.add_argument('--from-40m',type=Path,help='Verified 40M raw splits')
    a = parser.parse_args()
    if a.from_30m and (a.from_40m or a.u40):
        parser.error('Cannot prepare 40M from 30M')
    prepare(a.from_40m or a.from_30m,a.u40 or a.from_40m is not None)
