"""Run exactly the historical and reserved comparisons recorded before accessing outcomes."""
import sys
from .common import Native
from .freeze import verify
from .score import run


if __name__=="__main__":
    ck=verify()
    native=Native()
    for role in sys.argv[1:]:
        for seed in ck["seeds"]:
            for task,arms in ck["panels"][role].items():
                for arm in arms:
                    if arm!="raw" or seed==42: run(role,task,arm,seed,native)
