import argparse
import pandas as pd
import torch
import train
from modal import modal_features,NAMES
from fit_state import device
from pathlib import Path
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--arms',nargs='+',default=['backtest','no_backtest']);ap.add_argument('--steps',type=int,default=1500);ap.add_argument('--seeds',nargs='+',type=int,default=[42]);ap.add_argument('--tag',default='_modal')
    a=ap.parse_args();device();train.features=modal_features;train.EXPERTS=NAMES
    tr=train.source('fit');va=train.source('source_selection')
    tr=(*tr,train.prepare(tr[0]));va=(*va,train.prepare(va[0]))
    tab=pd.DataFrame(train.probe('source_selection',*va));tab.to_csv(train.ROOT/'modal_probes.csv',index=False)
    print(tab.groupby(['file','arm'])['mean'].mean().groupby('arm').mean().to_string(),flush=True)
    for seed in a.seeds:
        for arm in a.arms:train.fit(arm,seed,a.steps,tr,va,a.tag)
