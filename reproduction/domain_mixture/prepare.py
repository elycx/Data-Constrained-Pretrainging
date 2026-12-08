"""Stage exact target train caps, disjoint held-out data, and benchmark prompts."""
import json

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from common import (BENCH, CAL, CORPUS, EOD, EXPERIMENT, L, OUTPUT, SOURCES, TARGET_DOMAIN, TOKENIZER, U, VAL, VOCAB,
                    WORK, digest, grid, read, save)


def corpus_file(source,split):
    manifest = read(CORPUS/source/split/"manifest.json")
    return manifest["files"][0]


def tokenized_documents(path,tokenizer):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256,columns=["text"]):
        for encoded in tokenizer.encode_batch(batch.column(0).to_pylist(),add_special_tokens=False):
            yield np.asarray([*encoded.ids,EOD],dtype="<u2")


def prepare_german(tokenizer):
    source = OUTPUT/"source"
    assert all(digest(source/f"de_{split}.parquet")==read(source/"manifest.json")[split]["sha256"]
               for split in ("train","test"))
    training = tokenized_documents(source/"de_train.parquet",tokenizer)
    heldout = tokenized_documents(source/"de_test.parquet",tokenizer)
    def consume(documents,n,path):
        remaining, count = n,0
        with path.open("wb") as stream:
            while remaining:
                values = next(documents)
                values[:remaining].tofile(stream)
                remaining -= min(remaining,len(values))
                count += 1
        return count
    files,first_doc = {},0
    for name,n,split,documents in (("train",U,"train",training),("calib",CAL+1,"test",heldout),
                                   ("val",VAL+1,"test",heldout)):
        path = WORK/f"german_{name}.bin"
        count = consume(documents,n,path)
        files[f"german_{name}"] = dict(path=str(path),source=str(source/f"de_{split}.parquet"),
            start_doc=first_doc,tokens=n,documents=count,sha256=digest(path))
        if split=="test":
            first_doc += count
    return files


def prepare_corpora(tokenizer):
    files = prepare_german(tokenizer) if EXPERIMENT=="de" else {}
    if EXPERIMENT=="math":
        math = corpus_file(SOURCES["math"],"train")
        source = CORPUS/math["path"]
        assert source.stat().st_size==math["bytes"]
        train = np.memmap(source,dtype="<u2",mode="r",shape=(U,))
        assert len(train)==U and train.max()<VOCAB
        path = WORK/"math_train.bin"
        train.tofile(path)
        files["math_train"] = dict(path=str(path),source=str(source),offset=0,tokens=U,sha256=digest(path))
    for name,source in SOURCES.items():
        if EXPERIMENT=="de" and name==TARGET_DOMAIN:
            continue
        item = corpus_file(source,"val")
        file = CORPUS/item["path"]
        vals = np.memmap(file,dtype="<u2",mode="r")
        offsets = np.load(CORPUS/item["offsets"],allow_pickle=False)
        boundary = int(offsets[np.searchsorted(offsets,CAL+1)])
        assert boundary>=CAL+1 and boundary+VAL+1<=len(vals)
        for split,a,n in (("calib",0,CAL),("val",boundary,VAL)):
            path = WORK/f"{name}_{split}.bin"
            vals[a:a+n+1].tofile(path)
            files[f"{name}_{split}"] = dict(path=str(path),source=str(file),offset=a,tokens=n+1,sha256=digest(path))
    generic = read(CORPUS/SOURCES["general"]/"train/manifest.json")
    needed = max(g["tokens_per_source_per_seed"]*g["M"] for g in grid())
    used = []
    count = 0
    for item in generic["files"]:
        assert (CORPUS/item["path"]).stat().st_size==item["bytes"]
        used.append(item)
        count+=item["tokens"]
        if count>=needed:
            break
    assert count>=needed
    save(WORK/"data.json",dict(files=files,general_shards=used,tokenizer_sha256=digest(TOKENIZER)))
    return files,used


def source_rows():
    arc = next((BENCH/"arc_easy").rglob("*.parquet"))
    hella = next((BENCH/"hellaswag").rglob("*.parquet"))
    for r in pq.read_table(arc).to_pylist():
        yield "arc_easy",r["question"].strip(),r["choices"]["text"],r["choices"]["label"].index(r["answerKey"]),None
    rows = pq.read_table(hella).to_pylist()
    selected = np.sort(np.random.default_rng(260512715).choice(len(rows),1024,replace=False))
    for i in selected:
        r = rows[i]
        yield "hellaswag",r["ctx"].strip(),r["endings"],int(r["label"]),None
    if EXPERIMENT=="math":
        for subset in ("elementary_mathematics","high_school_mathematics"):
            for r in pq.read_table(OUTPUT/"benchmarks"/f"{subset}.parquet").to_pylist():
                yield subset,r["question"].strip(),r["choices"],int(r["answer"]),None
    else:
        source = OUTPUT/"source"
        pairs = []
        for lang in ("eng_Latn","deu_Latn"):
            path = source/f"{lang}.jsonl"
            assert digest(path)==read(source/"manifest.json")[lang]["sha256"]
            pairs.append([json.loads(line) for line in path.read_text().splitlines()])
        assert len(pairs[0])==len(pairs[1])==900
        def key(r):
            return r["link"],r["question_number"]
        english,german = (sorted(rows,key=key) for rows in pairs)
        assert len({key(row) for row in english})==len(english)
        for index,(en,de) in enumerate(zip(english,german,strict=True)):
            assert (en["link"],en["question_number"],en["correct_answer_num"])==(
                de["link"],de["question_number"],de["correct_answer_num"])
            for language,r,q,a in (("en",en,"Question","Answer"),("de",de,"Frage","Antwort")):
                prompt = f"{r['flores_passage'].strip()}\n\n{q}: {r['question'].strip()}\n{a}:"
                yield f"belebele_{language}",prompt,[r[f"mc_answer{i}"] for i in range(1,5)],int(r["correct_answer_num"])-1,index


def prepare_benchmarks(tok):
    cases,options = [],[]
    cursor = 0
    for name,prompt,choices,answer,pair in source_rows():
        start = len(options)
        assert 0<=answer<len(choices)
        for choice in choices:
            prefix = prompt if name=="hellaswag" or name.startswith("belebele") else f"Question: {prompt}\nAnswer:"
            text = prefix+" "+choice.strip()
            seq = tok.encode(text,add_special_tokens=False)
            # The score includes tokens that extend beyond the prompt boundary.
            i = next(i for i,(_,b) in enumerate(seq.offsets) if b>len(prefix))
            ids = [EOD,*seq.ids]
            answer_tokens = len(seq.ids)-i
            assert 0<answer_tokens<L
            ids = ids[-(L+1):]
            options.append(dict(ids=ids,n=answer_tokens,offset=cursor))
            cursor += answer_tokens
        cases.append(dict(task=name,option_start=start,option_end=len(options),answer=answer,pair=pair))
    counts = {name:sum(r["task"]==name for r in cases) for name in sorted({r["task"] for r in cases})}
    assert all(counts.values())
    save(WORK/"benchmark_inputs.json",dict(cases=cases,options=options,answer_tokens=cursor,counts=counts))
    return counts


def main():
    WORK.mkdir(parents=True,exist_ok=True)
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    assert tokenizer.get_vocab_size()==VOCAB
    files,shards = prepare_corpora(tokenizer)
    counts = prepare_benchmarks(tokenizer)
    save(OUTPUT/"plan.json",dict(groups=grid(),data=files,general_shards=shards,benchmark_counts=counts,
                                benchmark_hashes={p.name:digest(p) for p in
                                    (OUTPUT/"source").glob("*.jsonl")} if EXPERIMENT=="de" else
                                    {p.name:digest(p) for p in (OUTPUT/"benchmarks").glob("*.parquet")},
                                scratch=str(WORK)))
    for g in grid():
        print(g["id"],g["N"],g["repeat"],g["snapshots"],g["training_flops"])
    print("DATA_READY",counts,flush=True)


if __name__=="__main__":
    main()
