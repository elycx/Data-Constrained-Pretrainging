"""Stage ordered text-only parquet row groups on head using HTTP range reads.
Tokenization runs separately under Slurm. Preserves first shard prefix and the
last 10,000 documents of last shard used by official prepare_data.py.
"""
import io
import json
from pathlib import Path
import requests
import pyarrow.parquet as pq

OUT=Path(__file__).resolve().parent/'outputs'/'source'
OUT.mkdir(parents=True,exist_ok=True)
class RangeReader(io.RawIOBase):
    def __init__(self,url,size):
        self.url,self.size,self.pos=url,size,0
        self.session=requests.Session()
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self,offset,whence=0):
        self.pos=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
        return self.pos
    def read(self,n=-1):
        if n<0: n=self.size-self.pos
        n=min(n,self.size-self.pos)
        if n<=0: return b''
        start=self.pos
        # Unique query prevents intermediary caches from mixing range requests.
        response=self.session.get(self.url+f'?range_start={start}&range_len={n}',headers={'Range':f'bytes={start}-{start+n-1}'},timeout=180)
        response.raise_for_status()
        if response.status_code!=206 or len(response.content)!=n:
            raise RuntimeError(f'Invalid range response: {response.status_code}, {len(response.content)} != {n}')
        self.pos+=n
        return response.content

manifest=json.loads((OUT.parent/'fineweb-tree.json').read_text())
for which,filename in [('prefix','000_00000.parquet'),('tail','014_00000.parquet')]:
    dest=OUT/f'{which}.parquet'
    if dest.exists():
        print('Already staged:',dest,flush=True)
        continue
    path=f'sample/10BT/{filename}'
    size=next(x['size'] for x in manifest if x['path']==path)
    f=RangeReader(f'https://huggingface.co/datasets/HuggingFaceFW/fineweb/resolve/main/{path}',size)
    p=pq.ParquetFile(f)
    groups=[]; count=0
    indices=range(p.num_row_groups) if which=='prefix' else reversed(range(p.num_row_groups))
    target=100_000 if which=='prefix' else 10_000
    for i in indices:
        groups.append(i); count+=p.metadata.row_group(i).num_rows
        if count>=target: break
    print(which,'total rows',p.metadata.num_rows,'groups',groups,'selected rows',count,flush=True)
    table=p.read_row_groups(sorted(groups),columns=['text'])
    table=table.slice(0,target) if which=='prefix' else table.slice(max(0,len(table)-target))
    tmp=dest.with_suffix('.tmp')
    pq.write_table(table,tmp,compression='snappy')
    tmp.rename(dest)
    print('Staged',dest,len(table),'documents',flush=True)
# Prime the GPT-2 tokenizer cache for offline compute nodes.
import tiktoken
print('GPT-2 vocabulary',tiktoken.get_encoding('gpt2').n_vocab,flush=True)
