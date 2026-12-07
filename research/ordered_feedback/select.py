"""Lock all weights and both comparisons before the first confirmation forecast."""
import subprocess
import numpy as np
import pandas as pd
from .register import HERE, RESULT, SEEDS, read, save, sha
from .head import ARMS
from .train import checkpoint

def main():
    refs=read(RESULT/'reference.json')
    scores=[];weights={};choices={};ranked={}
    for protocol,method in refs.items():
        candidates={}
        ref=pd.read_csv(RESULT/'selection'/f'{protocol[0]}-{method}-blocks.csv.gz')
        ref_mse=ref.groupby('file').mse.mean().mean()
        for arm in ARMS[protocol[0]]:
            vals=[]
            for seed in SEEDS:
                name=f'{protocol}-{arm}-{seed}'
                path=checkpoint(protocol,arm,seed)
                weights[name]=sha(path.read_bytes())
                d=pd.read_csv(RESULT/'selection'/(name+'-blocks.csv.gz')).groupby('file').mean(numeric_only=True)
                vals.append(d.mse.mean())
                scores.append(dict(protocol=protocol,arm=arm,seed=seed,mse=vals[-1],gain_pct=100*(1-vals[-1]/ref_mse),
                                   alignment=d.A.mean(),energy=d.Q.mean(),reference=method))
            candidates[arm]=np.mean(vals)
        ranked[protocol]=min(candidates,key=candidates.get)
        threshold_ref=ref_mse
        if protocol=='Bstatic':
            overall=pd.read_csv(RESULT/'selection'/('B-'+refs['B']+'-blocks.csv.gz'))
            threshold_ref=overall.groupby('file').mse.mean().mean()
        choices[protocol]=ranked[protocol] if candidates[ranked[protocol]]<.97*threshold_ref else 'reference'
    pd.DataFrame(scores).to_csv(RESULT/'selection-scores.csv',index=False)
    paths=['head.py','train.py','stream.py','base.py','measure.py','protocol.json','source-lock.json','fork.py','archive.py','results/denominators.json','external.py','transfer-lock.json','confirm.py','legacy_scale.py','results/stack-normalizer.json','results/pulse-training/decision.json','pulse_train.py']
    save(HERE/'candidate-lock.json',dict(source_commit=read(HERE/'source-lock.json')['commit'],code={p:sha((HERE/p).read_bytes()) for p in paths},
        references=refs,selected=choices,source_best_new=ranked,primary='ordered',controls=ARMS,checkpoints=weights,replicates=SEEDS,
        primary_panel='locked12',replication_panel='historical22',thresholds=read(HERE/'protocol.json')['success'],
        decision='Retain incumbent on source if it wins. Report prespecified ordered and every matched contrast on both panels regardless of source rank. Bstatic is a separate attribution analysis. No refit or recalibration on either panel.'))
    print('locked',choices)
if __name__=='__main__':main()
