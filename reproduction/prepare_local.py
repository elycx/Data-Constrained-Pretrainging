"""Run pinned upstream preprocessing with the same ordered documents staged locally."""
from pathlib import Path
import sys
import pyarrow.parquet as pq
from run import OUT, UPSTREAM, validate_data

def local_dataset(which):
    for batch in pq.ParquetFile(OUT/'source'/f'{which}.parquet').iter_batches(batch_size=1024,columns=['text']):
        for text in batch.column(0).to_pylist():
            yield {'text':text}

path=UPSTREAM/'prepare_data.py'
source=path.read_text()
replacements={
    'load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True)': 'local_dataset("prefix")',
    'load_dataset("HuggingFaceFW/fineweb", data_files=LAST_SHARD, split="train", streaming=True)': 'local_dataset("tail")',
}
for original,replacement in replacements.items():
    if source.count(original)!=1: raise RuntimeError('Upstream preprocessing changed')
    source=source.replace(original,replacement)
sys.argv=[str(path),'--train-tokens','10000000','--data-dir',str(OUT/'data')]
exec(compile(source,str(path),'exec'),{'__name__':'__main__','__file__':str(path),'local_dataset':local_dataset})
validate_data()
