"""Fill missing development baseline archives with the frozen original evaluation code."""
from research.observable_dynamics import score
from research.observable_dynamics.common import Native
from .analysis import refs,reference
from .record import OUT,SEEDS,experiment

if __name__=="__main__":
    native=Native()
    score.OUT=OUT/"reference";score.OUT.mkdir(exist_ok=True)
    with experiment("B-CAL","B0","Fill missing calibration baselines with identical frozen scorer",dict(seeds=list(SEEDS.values()))) as stat:
        for task in score.BASE:
            for name in refs(task):
                for s in SEEDS.values():
                    if name=="raw" and s!=42:continue
                    if not reference("calibration",task,name,s).exists():score.run("calibration",task,name,s,native)
        stat.update(calls=native.calls,result="reference/")
