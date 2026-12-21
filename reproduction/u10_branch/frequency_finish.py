"""Run the original schedule under its Slurm time limit, independent of check-in time."""
import os
import sys
import frequency

if __name__ == '__main__':
    jid = os.environ['SLURM_JOB_ID']
    jobs = frequency.read(frequency.OUT / 'jobs.json')
    args = list(map(int, sys.argv[1:]))
    assert args == jobs[jid]['v'] == jobs[jobs[jid]['replaces']]['v']
    # Only the allocation end applies to replacement jobs.
    end = int(os.environ.get('SLURM_JOB_END_TIME', '0')) or float('inf')
    frequency.engine.STOP = frequency.DEADLINE = end
    frequency.run(frequency.config(*args))
