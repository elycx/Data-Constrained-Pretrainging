"""Replicate the three shared-prefix methods on two more paired seed sets."""
import argparse
import csv
import itertools
import statistics

from fork_explore import BASE, check_inputs, read, save, score_run, train

METHODS = ("fully_shared","tail1","tail1_balanced")
NEW_SEEDS = ((4,5),(6,7))
TASKS = tuple(itertools.product(NEW_SEEDS,METHODS))
OUTPUT = BASE/"four_seed_pairs"


def label(seeds):
    return f"seed{seeds[0]}_{seeds[1]}"


def summarize():
    by_pair = {
        (0,1): {m:read(BASE/"selection.json")["results"][m if m!="fully_shared" else "fully_shared_historical"]
                for m in METHODS},
        (2,3): read(BASE/"confirmation_results.json")["results"],
    }
    for seeds in NEW_SEEDS:
        root = OUTPUT/label(seeds)
        by_pair[seeds] = {}
        for m in METHODS:
            assert tuple(read(root/m/"complete.json")["seeds"]) == seeds
            by_pair[seeds][m] = score_run(root,m)

    rows = []
    for seeds,scores in by_pair.items():
        base = scores["fully_shared"]["val"]["ensemble_nll"]
        for method in METHODS:
            metrics = scores[method]["val"]
            rows.append(dict(seed_pair=label(seeds),method=method,**metrics,
                             delta_to_fully_shared=metrics["ensemble_nll"]-base,
                             calibration_ensemble_nll=scores[method]["calib"]["ensemble_nll"]))
    summary = []
    for method in METHODS:
        values = [r for r in rows if r["method"]==method]
        losses = [v["ensemble_nll"] for v in values]
        deltas = [v["delta_to_fully_shared"] for v in values]
        summary.append(dict(method=method,n=len(values),mean_ensemble_nll=statistics.mean(losses),
                            sd_ensemble_nll=statistics.stdev(losses),
                            mean_paired_delta=statistics.mean(deltas),
                            sd_paired_delta=statistics.stdev(deltas),
                            wins_vs_fully_shared=sum(bool(delta<0) for delta in deltas),
                            mean_member_nll=statistics.mean(v["mean_member_nll"] for v in values),
                            mean_ensemble_gain=statistics.mean(v["ensemble_gain"] for v in values),
                            mean_token_nll_correlation=statistics.mean(v["token_nll_correlation"] for v in values)))
    summary.sort(key=lambda row:row["mean_ensemble_nll"])
    for name,data in (("by_seed_pair",rows),("summary",summary)):
        with (OUTPUT/f"{name}.csv").open("w",newline="") as handle:
            writer = csv.DictWriter(handle,fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    save(OUTPUT/"summary.json",dict(seed_pairs=list(by_pair),summary=summary,by_pair=rows,
                                   historical_seed01="matched screening run, one observation per method",
                                   routing="fixed 10/10 randomized route per epoch, same routing schedule as screening"))
    print("FOUR_PAIR_COMPARISON_COMPLETE",summary,flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("train","summarize"))
    parser.add_argument("--index",type=int,choices=range(len(TASKS)))
    args = parser.parse_args()
    if args.mode=="train":
        check_inputs()
        seeds,method = TASKS[args.index]
        train(method,seeds,OUTPUT/label(seeds))
    else:
        summarize()


if __name__ == "__main__":
    main()
