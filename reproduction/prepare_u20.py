"""Prepare U=20M from the already staged FineWeb documents without new downloads."""
import hashlib
import json
from pathlib import Path
import sys
import pyarrow.parquet as pq
from run import OUT, UPSTREAM

DEST=OUT/'u20_n100_b64'
DATA=DEST/'data'
DATA.mkdir(parents=True,exist_ok=True)
for split in ('train','val','calib'):
    if (DATA/f'{split}.bin').exists(): raise RuntimeError('Refusing existing data; inspect before rerun')

def local_dataset(which):
    for batch in pq.ParquetFile(OUT/'source'/f'{which}.parquet').iter_batches(batch_size=1024,columns=['text']):
        for text in batch.column(0).to_pylist(): yield {'text':text}

path=UPSTREAM/'prepare_data.py'; source=path.read_text()
for old,new in {
    'load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True)': 'local_dataset("prefix")',
    'load_dataset("HuggingFaceFW/fineweb", data_files=LAST_SHARD, split="train", streaming=True)': 'local_dataset("tail")',
}.items():
    assert source.count(old)==1; source=source.replace(old,new)
sys.argv=[str(path),'--train-tokens','20000000','--data-dir',str(DATA)]
exec(compile(source,str(path),'exec'),{'__name__':'__main__','__file__':str(path),'local_dataset':local_dataset})
manifest={}
for split,expected in [('train',20_000_000),('val',10_000_000),('calib',None)]:
    p=DATA/f'{split}.bin'; count=p.stat().st_size//2
    assert p.stat().st_size%2==0 and (expected is None or count==expected)
    manifest[split]=dict(tokens=count,sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest())
    old=OUT/'data'/f'{split}.bin'
    if split!='train': assert manifest[split]['sha256']==hashlib.file_digest(old.open('rb'),'sha256').hexdigest()
# Verify U=20M extends the original training corpus in the same order.
with (DATA/'train.bin').open('rb') as new,(OUT/'data/train.bin').open('rb') as old:
    oldbytes=old.read(); assert new.read(len(oldbytes))==oldbytes
(DEST/'data_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest,indent=2))
