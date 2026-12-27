"""Prepare one size from upstream or verify an existing split directory."""
import argparse
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from inputs import ROOT, data_dir, verify, REF, digest


def prepare(target, source=None):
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
        dest = data_dir(target)
        if not dest.exists():
            stage = Path(tmp)/dest.name
            stage.mkdir()
            for k in ('val.bin','calib.bin','train.bin'):
                shutil.copyfile(raw/k,stage/k)
            verify(target,stage)
            stage.rename(dest)
        elif raw != dest:
            verify(target)
    print('Verified nested FineWeb train, calibration and validation splits',target)


if __name__=='__main__':
    from grid import DEPTHS
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,help='Directory with train.bin, calib.bin, val.bin')
    parser.add_argument('--u',type=int,choices=DEPTHS,required=True)
    args=parser.parse_args()
    prepare(args.u*10**6,args.source)
