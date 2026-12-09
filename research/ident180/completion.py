"""Measure the rest of a preregistered queue if the controller meets its target early."""
import json,sys
from .controller import SCHEDULE,family
from .common import RESULTS
def finish(label):
    task,queue=SCHEDULE[label];completed=[];iteration=0
    while True:
        run=label if iteration==0 else label+'-remaining-'+str(iteration)
        path=RESULTS/'controller'/run/'events.jsonl'
        if not path.exists():
            SCHEDULE[run]=(task,[n for n in queue if n not in completed]);family(run)
        names=[e['description'] for e in map(json.loads,path.read_text().splitlines()) if e['event']=='iteration']
        if not names:raise RuntimeError('controller produced no trial for '+run)
        completed.extend(names);assert completed==queue[:len(completed)]
        if completed==queue:return
        iteration+=1
if __name__=='__main__':finish(sys.argv[1])
