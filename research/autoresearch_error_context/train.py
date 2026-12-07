"""Baseline evaluation. loop.py binds the output directory and the allowed split."""
import os
from pathlib import Path
import pandas as pd
import torch
from data import batches
from scores import point,primary
from registry import save

@torch.inference_mode()
def baseline(output):
    rows=[]
    for z,_ in batches('validation'):
        for name,p in z['p'].items():
            rows+=point(z['rows'],name,p,z['y'])
    pd.DataFrame(rows).to_csv(output/'point.csv.gz',index=False)
    scores=primary(rows)
    best=min(scores,key=scores.get)
    save(output/'summary.json',dict(arm=best,mse=scores[best],arms=scores,updates=0,
        exposure=0,validation_windows=len(rows)//len(scores),validation_accesses=1))
    print('val_mse',scores[best],best)
if __name__=='__main__':
    out=Path(os.environ['RUN_DIR'])
    arm=os.environ['ARM']
    if arm=='baseline':
        baseline(out)
    else:
        from models.routing import fit,forecast
        from time import perf_counter
        start=perf_counter()
        model=fit(batches('fit'),arm)
        torch.save(model,out/'model.pt')
        train_seconds=perf_counter()-start
        rows=[]
        for z,_ in batches('validation'):
            rows+=point(z['rows'],arm,forecast(z,model),z['y'].cuda())
        pd.DataFrame(rows).to_csv(out/'point.csv.gz',index=False)
        score=primary(rows)[arm]
        save(out/'summary.json',dict(mse=score,arm=arm,validation_accesses=1,
            updates=1,exposure=model['exposure'],train_seconds=train_seconds,
            validation_windows=len(rows),vram_mib=torch.cuda.max_memory_allocated()/2**20))
        print('val_mse',score,arm)
