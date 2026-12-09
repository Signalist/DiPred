"""Equal end-to-end source training time, charging a newly built tape to offline."""
import time
import torch
from .core import Endpoints, OUT, cases, reference_tape, dump
from .train import duration,train

def main():
    ep=Endpoints();seq,rows=cases('fit');valid,_=cases('selection')
    ids=list(range(len(seq)));limit=60.
    for regime in ('offline','stop','full'):
        name=f'A-corr-direct-{regime}-s42-n20000-h2-allfit-cold60'
        if (OUT/(name+'-cost.json')).exists():continue
        if (OUT/(name+'.json')).exists():raise RuntimeError('Incomplete timed run; use a fresh output directory')
        begin=duration()
        pre=reference_tape(ep,seq,'corr') if regime=='offline' else None
        setup=duration()-begin
        if limit-setup<1:raise RuntimeError('Cache build exceeded fixed cold budget')
        train(ep,seq,pre,rows,ids,valid,None,'A','corr','direct',regime,42,20000,2,False,False,True,limit-setup,'-cold60')
        import json
        spec=json.loads((OUT/(name+'.json')).read_text())
        dump(OUT/(name+'-cost.json'),dict(setup_seconds=setup,training_seconds=spec['training_seconds'],
            total_seconds=setup+spec['training_seconds'],native_sample_calls=spec['training_native_samples']+(len(seq)*9 if pre is not None else 0),
            note='Includes freshly computing reference fields for offline. Data reads, validation, optimizer construction and weight serialization excluded for all.'))
if __name__=='__main__':main()
