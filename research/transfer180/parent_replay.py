"""Compare every rerun inherited model with its previously published physical receipts."""
import pandas as pd
from .common import *

def run():
    records=[]
    for task,lock in load(HERE/'protocol/deploy.json').items():
        old=pd.read_csv(PARENT/'results'/task/'receipts.csv.gz')
        current=pd.read_csv(RESULTS/task/'receipts.csv.gz')
        cols=['seed','domain','file','start','k']
        for name,row in lock['arms'].items():
            if row['spec']['family']!='parent':continue
            o=old[old.arm==row['spec']['arm']].set_index(cols).sort_index()
            n=current[current.arm==name].set_index(cols).sort_index()
            assert o.index.equals(n.index) and len(n)==864
            result={c:int((o[c]==n[c]).sum()) for c in ['h','b','z','revealed','issue_frame','issue_time']}
            records.append(dict(task=task,arm=name,blocks=len(n),**result))
    save(RESULTS/'parent-replay.json',records)

if __name__=='__main__':run()
