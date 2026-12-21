"""Run the historical 2+3 configuration from the exact newly cached prefix."""
import sys
from period_decay import BASE,DEST,P,read,atomic_json,check,run

if __name__=='__main__':
    check()
    c=dict(BASE,reuse=P)
    file=DEST/'control.json'
    if not file.exists():
        assert sys.argv[1]=='plan'
        atomic_json(file,c)
    assert read(file)==c
    if sys.argv[1]=='control':
        run(c)
    else:
        assert sys.argv[1]=='plan'
        print(c)
