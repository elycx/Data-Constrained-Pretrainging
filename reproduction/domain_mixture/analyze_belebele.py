"""Paired question-level analysis of English and German Belebele accuracy."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import I_GRID, OUTPUT, RUN_STORE, TARGET_DOMAIN, WORK, grid, read, save
from score import mixture


def write(name,rows):
    with (OUTPUT/name).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def case_index(bench):
    cases = {}
    for name in ("en","de"):
        cases[name] = sorted([c for c in bench["cases"] if c["task"]==f"belebele_{name}"],
                             key=lambda c:c["pair"])
        assert [c["pair"] for c in cases[name]]==list(range(900))
    assert [c["answer"] for c in cases["en"]]==[c["answer"] for c in cases["de"]]
    english = [json.loads(s) for s in (OUTPUT/"source/eng_Latn.jsonl").read_text().splitlines()]
    links = [r["link"] for r in sorted(english,key=lambda r:(r["link"],r["question_number"]))]
    _,passages = np.unique(links,return_inverse=True)
    return cases,passages


def evaluate(row,files,bench,cases):
    arrays = [np.memmap(files[(s["seed"],s["step"])],dtype=np.float16,mode="r") for s in row["selected"]]
    scores = mixture(arrays,[s["weight"] for s in row["selected"]],bench["answer_tokens"])
    lengths = np.array([o["n"] for o in bench["options"]])
    sums = np.add.reduceat(scores,[o["offset"] for o in bench["options"]])
    result = {}
    for lang in cases:
        for suffix,values in (("",sums/lengths),("_raw",sums)):
            pred = np.array([np.argmax(values[c["option_start"]:c["option_end"]]) for c in cases[lang]])
            correct = pred==[c["answer"] for c in cases[lang]]
            k = "belebele_"+lang+suffix
            assert abs(correct.mean()-row[k])<1e-12
            result[k] = correct.astype(float)
    return result


def main():
    assert TARGET_DOMAIN=="german"
    bench = read(WORK/"benchmark_inputs.json")
    cases,cluster = case_index(bench)
    n = int(cluster.max())+1
    rng = np.random.default_rng(20261127)
    sample = rng.multinomial(n,[1/n]*n,size=6000)
    denom = sample@np.bincount(cluster)
    contrasts,all_rows = [],[]
    outcomes = {}
    maximum = I_GRID[-1]

    def compare(label,a,b):
        d = a-b
        boots = sample@np.bincount(cluster,weights=d)/denom
        lo,hi = np.quantile(boots,[.025,.975])
        contrasts.append(dict(contrast=label,delta_pp=float(100*d.mean()),lo_pp=float(lo*100),hi_pp=float(hi*100),
                              positive=int((d>0).sum()),negative=int((d<0).sum())))

    for group in grid():
        name = group["id"]
        rows = read(OUTPUT/"groups"/f"{name}.json")["rows"]
        files = {}
        for seed in range(group["M"]):
            d = read(RUN_STORE/name/f"seed{seed}/complete.json")
            for s in d["snapshots"]:
                files[seed,s["step"]] = s["benchmark"]
        scored = {}
        for row in rows:
            if not row["feasible"]:
                continue
            key=tuple((s["seed"],s["step"],s["weight"]) for s in row["selected"])
            if key not in scored:
                scored[key]=evaluate(row,files,bench,cases)
            acc=scored[key]
            outcomes[(name,row["I"])]=acc
            all_rows.append(dict(group=name,N=group["N"],M=group["M"],I=row["I"],K=row["k"],
                                 **{k:float(v.mean()) for k,v in acc.items()}))
        available = [row["I"] for row in rows if row["feasible"]]
        for key in ("belebele_en","belebele_de","belebele_en_raw","belebele_de_raw"):
            compare(f"{name} max I − min I ({key})",outcomes[name,maximum][key],outcomes[name,available[0]][key])
        for tail in ("","_raw"):
            key = f"belebele_en{tail}"
            compare(f"{name} German − English max I ({tail or 'normalized'})",
                    outcomes[name,maximum][f"belebele_de{tail}"],outcomes[name,maximum][key])

    for d in sorted({g["depth"] for g in grid()}):
        for key in ("belebele_en","belebele_de","belebele_en_raw","belebele_de_raw"):
            compare(f"d{d} M2 − M1 max I ({key})",outcomes[f"d{d}_m2",maximum][key],
                    outcomes[f"d{d}_m1",maximum][key])

    for tail in ("","_raw"):
        en,de = (np.mean([outcomes[g["id"],maximum][f"belebele_{lang}{tail}"] for g in grid()],axis=0)
                 for lang in ("en","de"))
        compare(f"Eight-config mean German − English max I ({tail or 'normalized'})",de,en)

    for key in ("belebele_en","belebele_de","belebele_en_raw","belebele_de_raw"):
        for budget in I_GRID:
            if budget==maximum:
                continue
            names = [g["id"] for g in grid() if (g["id"],budget) in outcomes]
            left,right = (np.mean([outcomes[name,b][key] for name in names],axis=0) for b in (maximum,budget))
            compare(f"Config mean max I − {budget/1e9:g}G ({key})",left,right)

    for lang in ("en","de"):
        options = bench["options"]
        by_q = [options[c["option_start"]:c["option_end"]] for c in cases[lang]]
        lengths = np.asarray([[o["n"] for o in q] for q in by_q])
        gold = [c["answer"] for c in cases[lang]]
        print("BELEBELE_LENGTH",lang,"overall",lengths.mean(),"correct",lengths[np.arange(900),gold].mean(),
              "shortest_tiebreak_accuracy",float((lengths.argmin(axis=1)==gold).mean()),flush=True)
    print("PASSAGE_CLUSTERS",n,flush=True)
    for r in contrasts:
        print("CONTRAST",r,flush=True)

    write("belebele_accuracy_by_config.csv",all_rows)
    write("belebele_paired_contrasts.csv",contrasts)
    save(OUTPUT/"belebele_analysis.json",dict(passage_clusters=n,bootstrap_resamples=6000,contrasts=contrasts))
    fig,axes = plt.subplots(2,2,figsize=(11.4,7.1),layout="constrained")
    colors = dict(zip(sorted({r["N"] for r in all_rows}),("#096c90","#108365","#b2582b","#7850a2"),strict=True))
    for ax,key,title in zip(axes.flat,("belebele_en","belebele_de","belebele_en_raw","belebele_de_raw"),
                            ("English, length-normalized","German, length-normalized",
                             "English, summed log probability","German, summed log probability"),strict=True):
        for g in grid():
            rows = [r for r in all_rows if r["group"]==g["id"]]
            ax.plot([r["I"]/1e9 for r in rows],[r[key]*100 for r in rows],
                    label=f"{g['N']/1e6:.1f}M, M={g['M']}",color=colors[g["N"]],
                    ls="-" if g["M"]==1 else "--",marker="o",markersize=3)
        ax.axhline(25,ls=":",linewidth=1,color="#999999")
        ax.set(title=title,xlabel="Inference budget (GFLOPs/token)",ylabel="Accuracy (%)",
               xscale="log",ylim=(24.5,31.2))
        ax.set_xticks([i/1e9 for i in I_GRID],[f"{i/1e9:g}" for i in I_GRID])
        ax.minorticks_off()
        ax.grid(axis="y",alpha=.22)
    axes[0,0].legend(frameon=False,fontsize=7,ncol=2)
    for ext in ("png","pdf"):
        fig.savefig(OUTPUT/f"belebele_accuracy_analysis.{ext}",dpi=175)
    plt.close(fig)


if __name__=="__main__":
    main()
