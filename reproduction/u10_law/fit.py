"""Fixed-U local loss and suffix scaling laws with trajectory-wise and budget-wise validation."""
import csv
import math

import numpy as np
from scipy.special import expit

from experiment import COSTS, OLD, OUT, atomic_json, digest, read

FEATURES = ("1","x","z","a","b","z^2","a^2","b^2","z*a","z*b","a*b","x*z","x*a","x*b","x^2")
PRIMARY = FEATURES[:11]
MODELS = (PRIMARY, FEATURES[:-1])
PENALTIES = (0.001, 0.03, 0.3, 2.0)
NREF = 81_346_560


def write_csv(name, rows):
    path = OUT / name
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def data(tags=None):
    plan = read(OUT/"plan.json")
    revised = read(OUT/"updated_grid.json")
    assert revised["catalog"] == digest(OUT/"plan.json")
    profile, curves = [], {}
    for tag in (COSTS if tags is None else tags):
        C = COSTS[tag]
        count = 0
        for d, i in revised["grid"]:
            base = OUT/tag/f"d{d}"
            p = read(base/"plan.json")
            assert digest(base/"plan.json") == plan["depth_plans"][f"{tag}/d{d}"]
            group = p["groups"][i]
            rel = f'd{d}/{group["id"]}/results.json'
            if d==11 and i!=4:
                path = OUT/tag/rel
                identity = dict(catalog=digest(OUT/"updated_grid.json"), budget=tag, depth=d, group=i)
            elif tag == "c10":
                path = OLD/rel
                assert digest(path) == plan["archived"][rel]
                identity = dict(catalog=digest(OLD/"plan.json"), depth=d, group=i)
            else:
                path = OUT/tag/rel
                identity = dict(catalog=digest(OUT/"plan.json"), budget=tag, depth=d, group=i)
            result = read(path)
            assert identity == result["identity"]
            curve = result["results"]
            for arm, r in zip(p["arms"], curve, strict=True):
                assert all(r[k]==v for k,v in arm.items())
                assert r["actual_flops"] == p["actual_flops"]
                assert 0 <= C-r["actual_flops"] < p["arch"]["row_flops"]
                assert r["trunk_rows"] + r["k"]*p["rows_per_epoch"] == p["rows"]
                assert r["solver_gap"] <= 1e-7 and np.isfinite([r["calibration_nll"],r["validation_nll"]]).all()
                assert (r["depth"],r["N"],r["lr"],r["wd"]) == (d,p["arch"]["N"],group["lr"],group["wd"])
            extra = dict(C=C, total_row_epochs=p["rows"]/p["rows_per_epoch"],
                         peak_lr_multiplier=p["base_lr_multiplier"]*group["lr"],
                         peak_wd=p["base_wd"]*group["wd"])
            best = min(curve, key=lambda r:(r["calibration_nll"],r["k"]))
            assert result["best"] == best
            profile.append(dict(**extra, **best))
            curves[C,d,i] = [dict(**extra, **r) for r in curve]
            count += len(curve)
        assert count == revised["counts"][tag]
    return profile, curves


def design(rows):
    x,z,a,b = np.log(np.array([[r["C"]/1e18,r["N"]/NREF,r["lr"]/.8,r["wd"]] for r in rows])).T
    return np.array([np.ones(len(x)),x,z,a,b,z*z,a*a,b*b,z*a,z*b,a*b,x*z,x*a,x*b,x*x]).T


def fitted(rows, target, fields, penalty):
    names = list(fields)
    if len({r["C"] for r in rows}) == 3:
        names.append("x^2")
    X = design(rows)[:,[FEATURES.index(n) for n in names]]
    if target == "suffix":
        # Half-count smoothing caps the odds when K is at the physical boundary.
        y = [math.log((r["k"]+.5)/(r["total_row_epochs"]-2*r["k"]+.5)) for r in rows]
    else:
        y = np.log([r[target] for r in rows])
    mean, scale = X.mean(axis=0), X.std(axis=0)
    mean[0], scale[0] = 0, 1
    scale[scale < 1e-12] = 1
    F = (X-mean)/scale
    ridge = np.eye(F.shape[1])*penalty
    ridge[0,0] = 0
    beta = np.linalg.solve(F.T@F+ridge, F.T@y)/scale
    beta[0] -= np.dot(mean,beta)
    return dict(zip(names,beta.tolist()))


def predict(rows, beta, target):
    raw = design(rows) @ np.array([beta.get(k,0) for k in FEATURES])
    if target == "suffix":
        # Invert the smoothed calibration target, then enforce integer K.
        f = expit(raw)
        R = np.array([r["total_row_epochs"] for r in rows])
        return np.clip(np.rint((f*(R+1)-.5)/(1+f)), 1, np.floor(R/2)).astype(int)
    return np.exp(raw)


def folds(rows):
    # Sort by group, then fixed permutation for balanced, reproducible fivefold CV.
    pairs = sorted({(r["depth"],r["lr"],r["wd"]) for r in rows})
    perm = np.random.default_rng(40518).permutation(len(pairs))
    keys = {pairs[j]:i%5 for i,j in enumerate(perm)}
    for fold in range(5):
        left, right = [], []
        for r in rows:
            (right if keys[r["depth"],r["lr"],r["wd"]]==fold else left).append(r)
        yield left,right


def cell(r):
    return r["C"],r["depth"],r["lr"],r["wd"]


def choose(train, lookup, target):
    # Select regularization and budget interactions on calibration inside each training set.
    # For K, tune the calibration loss paid at predicted K, rather than counting epochs.
    best = None
    for names in MODELS:
        for penalty in PENALTIES:
            errors = []
            for tr, te in folds(train):
                pred = predict(te, fitted(tr,target,names,penalty), target)
                if target == "suffix":
                    errors.extend(lookup[cell(r)][k-1]["calibration_nll"]-r["calibration_nll"]
                                  for r,k in zip(te,pred,strict=True))
                else:
                    errors.extend((r["calibration_nll"]-v)**2 for r,v in zip(te,pred,strict=True))
            obj = float(np.mean(errors))
            if best is None or obj < best[0]:
                best = (obj,names,penalty)
    return best[1:]


def model(train, lookup):
    loss_spec = choose(train,lookup,"calibration_nll")
    suffix_spec = choose(train,lookup,"suffix")
    return dict(calibration=fitted(train,"calibration_nll",*loss_spec),
                validation=fitted(train,"validation_nll",*loss_spec),
                suffix=fitted(train,"suffix",*suffix_spec),
                calibration_ridge=loss_spec[1],suffix_ridge=suffix_spec[1])


def evaluate(rows, lookup, law):
    losses = predict(rows,law["calibration"],"calibration_nll")
    vals = predict(rows,law["validation"],"validation_nll")
    ks = predict(rows,law["suffix"],"suffix")
    allrows = []
    for r,L,V,k in zip(rows,losses,vals,ks,strict=True):
        actual = lookup[cell(r)][k-1]
        allrows.append(dict(C=r["C"],depth=r["depth"],N=r["N"],lr=r["lr"],wd=r["wd"],
                            peak_lr_multiplier=r["peak_lr_multiplier"],peak_wd=r["peak_wd"],
                            k=int(k),suffix_pct=actual["suffix_pct"],trunk_epochs=actual["trunk_epochs"],
                            predicted_profile_calibration=float(L), predicted_profile_validation=float(V),
                            actual_calibration=actual["calibration_nll"],actual_validation=actual["validation_nll"],
                            optimal_k=r["k"],optimal_calibration=r["calibration_nll"],optimal_validation=r["validation_nll"]))
    return allrows


def summarize(rows):
    err = np.array([r["predicted_profile_validation"]-r["optimal_validation"] for r in rows])
    kregret = np.array([r["actual_calibration"]-r["optimal_calibration"] for r in rows])
    return dict(n=len(rows),validation_profile_rmse=float(np.mean(err*err)**.5),
                validation_profile_mae=float(np.mean(abs(err))),mean_suffix_calibration_regret=float(kregret.mean()),
                median_abs_k_error=float(np.median([abs(r["k"]-r["optimal_k"]) for r in rows])))


def main():
    rows, curves = data()
    lookup = {cell(c[0]):c for c in curves.values()}
    assert len(lookup) == len(rows) == 90
    full = model(rows,lookup)
    candidates = evaluate(rows,lookup,full)
    budget_hold = []
    for C in COSTS.values():
        train = [r for r in rows if r["C"]!=C]
        te = [r for r in rows if r["C"]==C]
        budget_hold.extend(evaluate(te,lookup,model(train,lookup)))
    config_hold = []
    for train, te in folds(rows):
        config_hold.extend(evaluate(te,lookup,model(train,lookup)))
    leaders, selections, sensitivity = [], [], []
    for C in COSTS.values():
        empirical = min((r for r in rows if r["C"]==C), key=lambda r:r["calibration_nll"])
        leaders.append(empirical)
        curve = lookup[cell(empirical)]
        admissible = [r["k"] for r in curve if r["calibration_nll"] <= empirical["calibration_nll"]+.001]
        runner = sorted((r for r in rows if r["C"]==C),key=lambda r:r["calibration_nll"])[1]
        sensitivity.append(dict(C=C, best_k=empirical["k"], within_001_k=admissible,
                                runner_depth=runner["depth"], runner_lr=runner["lr"],runner_wd=runner["wd"],
                                runner_k=runner["k"], runner_calibration_delta=runner["calibration_nll"]-empirical["calibration_nll"],
                                runner_validation_delta=runner["validation_nll"]-empirical["validation_nll"]))
        for name,table in (("full_fit",candidates),("held_out_budget",budget_hold)):
            best = min((r for r in table if r["C"]==C), key=lambda r:r["predicted_profile_calibration"])
            selections.append(dict(mode=name,**best,
                                   calibration_regret=best["actual_calibration"]-empirical["calibration_nll"],
                                   validation_delta=best["actual_validation"]-empirical["validation_nll"]))
    x = np.log([r["C"]/1e18 for r in leaders])
    y = np.log([r["validation_nll"] for r in leaders])
    slope, intercept = np.polyfit(x,y,1)
    diagnostics = dict(held_out_budgets=summarize(budget_hold),held_out_configs=summarize(config_hold))
    full["envelope"] = dict(A=float(np.exp(intercept)),s=float(slope),
                            max_abs_error=float(np.abs(np.exp(intercept+slope*x)-np.exp(y)).max()))
    full["features"] = dict(x="ln(C/1e18)",z=f"ln(N/{NREF})",a="ln(LR multiplier / 0.8)",b="ln(WD multiplier)")
    full["profile_equation"] = "exp(sum(beta_i * feature_i))"
    full["suffix_equation"] = "f = sigmoid(sum(gamma_i * feature_i)); K = clip(round((f*(R+1)-0.5)/(1+f)),1,floor(R/2)); R = total rows / rows per epoch"
    full["diagnostics"] = diagnostics
    full["near_optima"] = sensitivity
    atomic_json(OUT/"law.json",full)
    for fn, table in [("best_by_tuple.csv",rows),("all_suffixes.csv",[r for c in curves.values() for r in c]),
                      ("empirical_best.csv",leaders),("predictions.csv",selections),("fitted_grid.csv",candidates),
                      ("held_out_budgets.csv",budget_hold),("held_out_configurations.csv",config_hold)]:
        write_csv(fn,table)
    from law_report import report
    report(full,leaders,selections,curves,diagnostics)


if __name__ == "__main__":
    main()
