"""Rebuild only the 40M extension. Existing U20/U30 tables stay byte-identical."""
import csv
import os
from pathlib import Path
import design
from reuse import paths, stats
from training_recipe import parameters, cost, schedule

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'configs/u40'
DEPTHS=(14,16,17)
SIZES=[(40,d) for d in DEPTHS]
LENGTHS=(49,65,97)


def coefficients():
    with (ROOT/'analysis/joint/coefficients.csv').open(encoding='utf-8-sig') as fp:
        return {row['target']:row for row in csv.DictReader(fp)
                if row['sample']=='strict' and row['model']=='UN'}


def center(u, d):
    rows=coefficients()
    def predict(name):
        r=rows[name]
        return float(r['center'])*(u/10)**float(r['U_M'])*(parameters(d)/64806912)**float(r['N'])
    wd=predict('WD')
    return predict('eLR')/wd, wd


def main():
    OUT.mkdir(exist_ok=True)
    design.OUT=OUT
    first=design.grid('first4',SIZES,LENGTHS,center)
    design.save('initial_points.csv',first)
    design.save('initial_paths.csv',paths(first))
    design.save('cells.csv',[{k:r[k] for k in ('depth','N','LI','A','steps_per_epoch','updates',
                'total_epoch_equiv','C','snapshots','decay_count','decay_epochs')}
                for r in first if r['i']==r['j']==0])
    design.save('costs.csv',[dict(mode=mode,**stats(design.grid(mode,SIZES,LENGTHS,center)))
                             for mode in ('first4','same7','same10','split7')])
    os.environ.update(LS_U='40',LS_SEED='0',LS_RUNS=str(ROOT/'runs'))
    import campaign as cp
    groups=[]
    for index, task in enumerate(cp.next_groups([])[0],1):
        configs=cp.configs(task)
        c=configs[0][0]
        tree=cp.tree({b['id']:list(schedule(a,b['updates'],cp.U)) for a,b in configs})
        updates=cp.counts(tree)
        groups.append(dict(index=index,task=task['key'],U_M=40,depth=c['depth'],N=c['N'],
            i=c['i'],j=c['j'],LR_multiplier=c['peak_lr_scale'],peak_WD=c['peak_wd'],
            eLR=c['elr'],steps_per_epoch=81,microbatch=c['device_batch'],scores=len(configs),
            training_updates=updates,shared_C=cost(c['N'],cp.U,updates)))
    assert abs(sum(r['shared_C'] for r in groups)-stats(first)['train_flops_shared'])<=len(groups)
    design.save('first_wave.csv',groups)
    print('40M reference',design.reference(40))
    print(len(groups),'groups',sum(r['training_updates'] for r in groups),'updates',stats(first))


if __name__=='__main__':main()
