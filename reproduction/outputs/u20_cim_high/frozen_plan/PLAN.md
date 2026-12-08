# U20M high-compute extension, 2026-11-17

Final user-selected depths: **7, 9, 11**. Earlier proposed depth sets were superseded before any GPU training submission.

- U=20,000,000 complete training target positions; identical train/calibration/validation files to previous scans.
- C=4e17 or8e17 architecture FLOPs; M=1 or2 independent initialization/data-order trajectories.
- N=39,395,328 /64,806,912 /100,835,328, width=448/576/704, head_dim64; muP base width384 unchanged.
- I=.6/1.2/2.4 GFLOPs per generated token,2048-token context, independent KV cache per selected snapshot.
- Exact model totals, attention/output projection compute, rounding, fractional endpoints, HP transfer and candidate counts: models.csv and feasibility.csv.
- Same recipe as completed fine scan: global maximum240 rows of2048, microbatch40, exact tail mask, half constant/half epoch cycles, final shortened cycle reaches floor. Uniform-start full-calibration FP64 simplex optimization and gap<=1e-7. Methods: weighted_greedy, paper30, paper_converged; latter retains heuristic candidates/shortlist and does not refit every candidate. No tuning or strategy change based on new validation outcomes.
- Fifteen unique trajectories instead of18 raw trajectories; reuse d7_B2e17_s0 andd11_B2e17_s0 after exact configuration/upstream-source checks. New13 trajectories cost5.6e18 nominal FLOPs; all15 cost6e18. No shared prefixes.
-381 total snapshots; prior27 reused. All methods/I reuse FP32 correct-token logp caches. Report verifies all762 checksums and independent log-sum-exp loss audits.
- Slurm training array **has no concurrency throttle** at the user's request. One GPU per trajectory, up to13 new training allocations subject to availability. Selection array also has no throttle, one GPU per task; no distributed trainer or unused multi-GPU allocation.
- Prelaunch estimated training6–12 GPU-hours before reuse; all-new-resource hard cap20 GPU-hours,64 CPU-only core-hours,8 wall-hours. Allocation controller triggers GPU stop at19.3h; checkpoint/recovery retained. Training task limit4h, soft checkpoint stop3h. Selection limit4h, soft stop3h45. Completed outputs preserved.
- Snapshot/resume/logp estimated incremental storage400GiB, prelaunch free516GiB. No old artifacts deleted.
- Gate31390; training array31391; full-model FP32 cached-decode/gradient audit31392; selection array31393; report31405. jobs.json records exact commands; selection_dependencies.json records per-task dependencies. Shared conda llmenv and existing project .venv, no installs.
- Outputs: reproduction/outputs/u20_cim_high/report, including all method/pool loss–N curves, selection comparison annotated with actualk, optima, member weights/provenance and seed0 snapshot NLL curves. Boundary optima, one seed bundle, HP extrapolation and conditional bootstrap limitations must be retained; no scaling law or extrapolation claims.
