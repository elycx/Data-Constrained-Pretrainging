"""Lightweight planning arithmetic only: no torch, training, Slurm submission or NLL scan."""
import csv
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent
U, L, V, PAD_V = 20_000_000, 2048, 50257, 50304
ROWS = math.ceil(U / L)
CS, MS, IS = [5 * 10**16, 10**17, 2 * 10**17], [1, 2, 4], [600_000_000, 1_200_000_000, 2_400_000_000]
MODELS, GRID, RUNS = [], [], []


def save_csv(name, rows):
    with (BASE / name).open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def milestones(q):
    half = q // 2
    ends = list(range(half + ROWS, q, ROWS)) + [q]
    starts = [half] + ends[:-1]
    updates = math.ceil(half / 240) + sum(math.ceil((b-a) / 240) for a, b in zip(starts, ends))
    return ends, updates


for d in [4, 5, 6, 7, 8]:
    width = 64 * d
    n = 49152 * d**3 + 3219456 * d
    gates = math.ceil(d / 2) * 32 * d
    keys = [L if i % 4 == 3 or i == d-1 else L//2 + 1 for i in range(d)]
    pairs = sum(k*L - k*(k-1)//2 for k in keys)
    train = 6*(n+gates) + 12*width*pairs//L
    train_upper = 6*(n+gates) + 12*d*width*L
    infer = 2*(n+gates) + 4*width*sum(keys)
    budget_infer = infer + 3*V
    model = dict(depth=d, width=width, heads=d, N_paper=n, N_dense=n+gates,
                 N_total=n+gates+2*d+(1+math.ceil(d/2))*PAD_V*width,
                 short_layers=keys.count(L//2+1), long_layers=keys.count(L),
                 train_flops_per_padded_token=train,
                 train_dense_mask_upper_flops_per_padded_token=train_upper,
                 decode_matmul_flops_per_token=infer, decode_budget_flops_per_token=budget_infer,
                 kmax_I06=IS[0]//budget_infer, kmax_I12=IS[1]//budget_infer, kmax_I24=IS[2]//budget_infer)
    MODELS.append(model)
    for c in CS:
        for m in MS:
            q = c // (m * train * L)
            feasible = q >= ROWS
            targets = (q//ROWS)*U + (q % ROWS)*L
            r = targets/U
            ends, updates = milestones(q)
            native = m*len(ends) if feasible else 0
            GRID.append(dict(C=c, M=m, depth=d, N=n, budget_per_trajectory=c//m,
                             R_6N_approx=c/(6*U*n*m), R_attention_continuous=c/(U*train*m),
                             sequence_rows_per_trajectory=q, target_tokens_per_trajectory=targets,
                             R_actual=r, feasible=feasible,
                             reason='OK' if feasible else 'Cannot cover all 20M positions once per trajectory',
                             actual_train_flops=m*q*L*train, unused_budget_fraction=1-m*q*L*train/c,
                             updates_per_trajectory=updates, warmup_updates=min(200,max(1,updates//10)),
                             snapshots_per_trajectory=len(ends) if feasible else 0,
                             native_candidates=native,
                             elr=3.953e4*U**-1.0141*n**.2735*r**.1199,
                             wd=107.5*U**-.8702*n**.3978*r**.6600))
    for b in sorted({row['budget_per_trajectory'] for row in GRID if row['N']==n and row['feasible']}):
        groups = [row for row in GRID if row['N']==n and row['feasible'] and row['budget_per_trajectory']==b]
        max_m = max(row['M'] for row in groups)
        for seed in range(max_m):
            row = next(row for row in groups if row['M']==max_m)
            RUNS.append(dict(run_id=f'd{d}_B{b}_s{seed}', depth=d, N=n, budget_per_trajectory=b,
                             seed=seed, sequence_rows=row['sequence_rows_per_trajectory'], R=row['R_actual'],
                             updates=row['updates_per_trajectory'], snapshots=row['snapshots_per_trajectory'],
                             reuse_for=';'.join(f'C={g["C"]},M={g["M"]}' for g in groups if seed<g['M'])))

for c in CS:
    for model in MODELS:
        groups = [g for g in GRID if g['C']==c and g['N']==model['N_paper'] and g['feasible']]
        max_m = max(g['M'] for g in groups)
        common = min(g['native_candidates'] for g in groups)
        can_match = common >= max_m
        for g in groups:
            g['primary_pool'] = 'matched' if can_match else 'native_unmatched'
            g['primary_candidates'] = common if can_match else g['native_candidates']
            g['matching_note'] = 'Deterministic time thinning; per-trajectory quotas differ by at most one, all trajectories represented' if can_match else 'Common pool too small to represent all M trajectories; retain native pools and flag'
for g in GRID:
    if not g['feasible']:
        g.update(primary_pool='infeasible',primary_candidates=0,matching_note='Not trained')

save_csv('models.csv', MODELS)
save_csv('feasibility.csv', GRID)
save_csv('trajectory_reuse.csv', RUNS)

# Empirical H100 update ranges: d6 observed ~0.6 s at batch10, d8 ~0.75 s at
# batch40, d11 ~1.3 s at batch40. d15 is extrapolated, not measured here.
update_seconds = {4:(.3,.6),5:(.4,.7),6:(.5,.8),7:(.5,.9),8:(.6,1.0)}
snapshot_seconds = {4:(2,5),5:(2,5),6:(2,5),7:(3,7),8:(3,7)}
times=[]
for model in MODELS:
    d=model['depth']; runs=[r for r in RUNS if r['depth']==d]
    updates=sum(r['updates'] for r in runs);snaps=sum(r['snapshots'] for r in runs)
    low=(updates*update_seconds[d][0]+snaps*snapshot_seconds[d][0]+len(runs)*45)/3600
    high=(updates*update_seconds[d][1]+snaps*snapshot_seconds[d][1]+len(runs)*120)/3600
    times.append(dict(depth=d,trajectories=len(runs),updates=updates,snapshots=snaps,
                      estimated_gpu_hours_low=low,estimated_gpu_hours_high=high,
                      throughput_extrapolated=(d in [4,5,7])))

fits = 0; fit_work=0; native_fits=0; native_work=0
for g in GRID:
    if not g['feasible']:continue
    model=next(m for m in MODELS if m['N_paper']==g['N'])
    for pool in ('primary','native'):
        n=g[pool+'_candidates']; k=min(n,model['kmax_I24'])
        # Singleton losses are reductions, not an optimization call.
        count=sum(n-j for j in range(1,k))
        work=sum((n-j)*(j+1) for j in range(1,k))
        if pool=='primary':fits+=count;fit_work+=work
        if pool=='native':native_fits+=count;native_work+=work

summary=dict(status='PLANNING_ONLY_NO_JOBS_SUBMITTED',U=U,sequence_length=L,
             rows_per_full_epoch=ROWS,padded_slots_per_epoch=ROWS*L,
             groups_total=len(GRID),groups_feasible=sum(g['feasible'] for g in GRID),
             raw_trajectories=sum(g['M'] for g in GRID if g['feasible']),
             deduplicated_trajectories=len(RUNS),
             raw_nominal_training_flops=sum(g['C'] for g in GRID if g['feasible']),
             deduplicated_nominal_training_flops=sum(r['budget_per_trajectory'] for r in RUNS),
             total_snapshots_to_cache=sum(r['snapshots'] for r in RUNS),
             per_depth_time_estimates=times,
             total_gpu_hours_low=sum(t['estimated_gpu_hours_low'] for t in times),
             total_gpu_hours_high=sum(t['estimated_gpu_hours_high'] for t in times),
             float32_nll_cache_gib=sum(r['snapshots'] for r in RUNS)*(9998336+2097152)*4/2**30,
             greedy_primary_fits_upper=fits,greedy_native_fits_upper=native_fits,
             greedy_primary_token_member_passes_per_optimizer_iteration=fit_work*2097152,
             greedy_native_token_member_passes_per_optimizer_iteration=native_work*2097152,
             selection_time_caveat='New converged simplex solver not benchmarked; old GPU AdamW/CPU EM timings are reference only')
assert len(GRID)==45 and summary['groups_feasible']==45 and len(RUNS)==75
assert summary['raw_trajectories']==105
assert all(g['actual_train_flops']<=g['C'] for g in GRID)
assert all(g['target_tokens_per_trajectory']>=U for g in GRID if g['feasible'])
(BASE/'estimates.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
