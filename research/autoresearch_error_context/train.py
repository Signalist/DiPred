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
    baseline(Path(os.environ['RUN_DIR']))
