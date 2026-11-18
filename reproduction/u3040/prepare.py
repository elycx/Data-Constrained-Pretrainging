"""Tokenize local staged documents once; nested train prefixes, unchanged held-out splits."""
import hashlib,json,os,sys
from pathlib import Path
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'reproduction/outputs/u3040_law'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
full=BASE/'U40000000';data=full/'data';data.mkdir(exist_ok=True)
if not (full/'data_manifest.json').exists():
 if any(data.glob('*.bin')):raise RuntimeError('Incomplete data found; inspect before rerun')
 def local_dataset(which):
  for batch in pq.ParquetFile(ROOT/f'reproduction/outputs/source/{which}.parquet').iter_batches(batch_size=1024,columns=['text']):
   for text in batch.column(0).to_pylist():yield {'text':text}
 path=ROOT/'upstream/prepare_data.py';source=path.read_text()
 for a,b in {'load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True)':'local_dataset("prefix")','load_dataset("HuggingFaceFW/fineweb", data_files=LAST_SHARD, split="train", streaming=True)':'local_dataset("tail")'}.items():
  assert source.count(a)==1;source=source.replace(a,b)
 sys.argv=[str(path),'--train-tokens','40000000','--data-dir',str(data)]
 exec(compile(source,str(path),'exec'),{'__name__':'__main__','__file__':str(path),'local_dataset':local_dataset})
 old=ROOT/'reproduction/outputs/u20_n100_b64/data'
 with (data/'train.bin').open('rb') as new,(old/'train.bin').open('rb') as f:assert new.read(40_000_000)==f.read()
 for split in ['calib','val']:assert sha(data/f'{split}.bin')==sha(old/f'{split}.bin')
 manifest={split:dict(tokens=(data/f'{split}.bin').stat().st_size//2,sha256=sha(data/f'{split}.bin')) for split in ['train','calib','val']}
 (full/'data_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
small=BASE/'U30000000';sd=small/'data';sd.mkdir(exist_ok=True)
if not (small/'data_manifest.json').exists():
 if (sd/'train.bin').exists():raise RuntimeError('Incomplete U30 training file; inspect')
 with (data/'train.bin').open('rb') as f:(sd/'train.bin').write_bytes(f.read(60_000_000))
 for split in ['calib','val']:
  path=sd/f'{split}.bin'
  if not path.exists():path.symlink_to(data/f'{split}.bin')
 manifest={split:dict(tokens=(sd/f'{split}.bin').stat().st_size//2,sha256=sha(sd/f'{split}.bin')) for split in ['train','calib','val']}
 (small/'data_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
assert (sd/'train.bin').stat().st_size==60_000_000 and (data/'train.bin').stat().st_size==80_000_000
print('DATA_READY nested U20/U30/U40, identical held-out splits',flush=True)
