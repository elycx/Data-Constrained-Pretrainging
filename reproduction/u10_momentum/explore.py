"""Additional one-factor checks, including increasing momentum. Endpoints, not minima."""
import sys
import train
endpoints=(60,94,96,97,98,99)
train.MIN.update({f'b{i}':i/100 for i in endpoints})
train.main(sys.argv[1])
