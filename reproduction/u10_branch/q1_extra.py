"""Add the optional 20M/2e18 budget without modifying the frozen trainer."""
import sys
import q1_joint as q
q.BUDGET['double']=(20_000_000,2*10**18)
if __name__=='__main__':
    if sys.argv[1]=='plan':
        for d in [9,10,11,12]:
            c=q.config('double',d,125,80,90,35)
            q.verify(c)
            print(c['key'],c['epochs'],c['first'],c['flops'],c['peak_lr'],c['peak_wd'])
    else:
        q.run(sys.argv[1])
