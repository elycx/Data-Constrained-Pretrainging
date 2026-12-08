"""Fetch pinned German input documents and aligned Belebele benchmark files."""
import io
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import requests

from common import OUTPUT, digest, save

FINEWEB = "af9c13333eb981300149d5ca60a8e9d659b276b9"
BELEBELE = "7899cdfa4e1e0d733fd77c848e2c273cb1d32be2"
SHARDS = {"train":(4_845_556_135,35_000),"test":(104_264_728,8_000)}
SOURCES = OUTPUT/"source"


class RangeReader(io.RawIOBase):
    def __init__(self,session,url,size):
        self.session,self.url,self.size,self.pos = session,url,size,0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self,offset,whence=0):
        self.pos = offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
        return self.pos

    def read(self,n=-1):
        n = min(n if n>=0 else self.size-self.pos,self.size-self.pos)
        if n<=0:
            return b""
        a = self.pos
        url = f"{self.url}?range_start={a}&range_len={n}"
        r = self.session.get(url,headers={"Range":f"bytes={a}-{a+n-1}"},timeout=120)
        r.raise_for_status()
        if r.status_code!=206 or len(r.content)!=n:
            raise RuntimeError(f"{r.status_code}: got {len(r.content)} bytes for range {a}+{n}")
        self.pos += n
        return r.content


def stage_docs(session,split,size,target):
    name = f"de_{split}.parquet"
    path = SOURCES/name
    url = f"https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/{FINEWEB}/data/deu_Latn/{split}/000_00000.parquet"
    if not path.exists():
        reader = RangeReader(session,url,size)
        parquet = pq.ParquetFile(reader)
        temp = path.with_suffix(".tmp")
        count = 0
        with pq.ParquetWriter(temp,pa.schema([parquet.schema_arrow.field("text")]),compression="snappy") as out:
            for i in range(parquet.num_row_groups):
                table = parquet.read_row_group(i,columns=["text"]).slice(0,target-count)
                out.write_table(table)
                count += len(table)
                if count==target:
                    break
        assert count==target
        temp.replace(path)
    print("STAGED",split,pq.ParquetFile(path).metadata.num_rows,flush=True)
    return dict(url=url,sha256=digest(path),rows=target)


def main():
    SOURCES.mkdir(parents=True,exist_ok=True)
    with requests.Session() as session:
        manifest = {split:stage_docs(session,split,*args) for split,args in SHARDS.items()}
        for name in ("eng_Latn","deu_Latn"):
            path = SOURCES/f"{name}.jsonl"
            url = f"https://huggingface.co/datasets/facebook/belebele/resolve/{BELEBELE}/data/{name}.jsonl"
            if not path.exists():
                r = session.get(url,timeout=30)
                r.raise_for_status()
                temp=path.with_suffix(".tmp")
                temp.write_bytes(r.content)
                temp.replace(path)
            manifest[name] = dict(url=url,sha256=digest(path))
    save(SOURCES/"manifest.json",manifest)


if __name__=="__main__":
    main()
