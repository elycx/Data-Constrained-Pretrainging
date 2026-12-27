"""Create the nested splits once from upstream, or verify an existing 30M set."""
import argparse
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from inputs import ROOT, data_dir, verify, REF, digest


def prepare(source):
    base = data_dir(30000000).parent
    base.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=base) as tmp:
        raw = Path(tmp)/'raw'
        if source:
            raw = source.resolve()
        elif data_dir(30000000).is_dir():
            raw = data_dir(30000000)
        else:
            entry = ROOT/'upstream/prepare_data.py'
            if digest(entry) != REF['upstream'][entry.name]:
                raise ValueError('Unexpected data generator')
            subprocess.run([sys.executable, str(entry), '--train-tokens','30000000',
                            '--data-dir',str(raw)],check=True)
        verify(30000000,raw)
        for u in (20000000,30000000):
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
    prepare(parser.parse_args().from_30m)
