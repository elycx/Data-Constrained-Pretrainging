"""Inventory nonfinite embedding rows and Adam buffers without altering checkpoints."""
import argparse

import torch

from common import OUTPUT, WORK, save, tasks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--indices",nargs="+",type=int,required=True)
    args = parser.parse_args()
    results = []
    for index in args.indices:
        g,seed = tasks()[index]
        file = WORK/"runs"/g["id"]/f"seed{seed}"/"restart.pt"
        state = torch.load(file,map_location="cpu",weights_only=False,mmap=True)
        embedding = state["model"]["transformer.wte.weight"]
        group = state["optimizer"]["param_groups"][1]
        params = state["optimizer"]["state"][group["params"][0]]
        rows = torch.where(~torch.isfinite(embedding).all(dim=1))[0].tolist()
        action = dict(index=index,completed=state["completed"],embedding_rows=rows,
                      other_nonfinite=[name for name,p in state["model"].items()
                                       if name!="transformer.wte.weight" and not bool(torch.isfinite(p).all())],
                      row_stats={str(row):{k:dict(nan=int(t[row].isnan().sum()),
                                                   inf=int(t[row].isinf().sum()),
                                                   nzero=int(t[row].count_nonzero()))
                                            for k,t in {"weight":embedding,**params}.items()
                                            if torch.is_tensor(t) and t.ndim==2}
                                 for row in rows})
        results.append(action)
        print("RESTART_INSPECTED",action,flush=True)
    save(OUTPUT/"restart_inspection.json",results)


if __name__=="__main__":
    main()
