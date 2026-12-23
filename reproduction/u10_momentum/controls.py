"""Extra matched runs. Keep the original trainer and shared state identity unchanged."""
import sys
import train
train.MIN.update(b70=.70,b95=.95)
train.main(sys.argv[1])
