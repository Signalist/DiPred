"""File-level paired statistics; target-selected oracles are diagnostics only."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from combine_data import ROOT,NAMES
from combine_score import PHASES


def compare(v,b,rng):
    gain=(b-v);samples=rng.integers(0,len(b),(5000,len(b)))
    rate=100*gain.mean()/b.mean()
    boots=100*gain[samples].mean(1)/b[samples].mean(1).clip(min=1e-30)
    return dict(files=len(b),absolute_mse=v.mean(),base_mse=b.mean(),rate=rate,low=np.quantile(boots,.025),high=np.quantile(boots,.975),wins=int((v<b).sum()))

def audit(track='original'):
    origins=[];win=[]
    pref='combo' if track=='original' else 'extended_'+track
    for phase in PHASES:
        p=ROOT/f'{pref}_{phase}_windows.csv.gz'
        if not p.is_file():continue
        df=pd.read_csv(p)
        origins.append(df)
    scores=pd.concat(origins,ignore_index=True)
    files=scores.groupby(['phase','split','file','unique','arm'])[['mse','dynamic','lag1','lag4','dot_b','energy_b','dot_H','energy_H','first','early','late']].mean().reset_index()
    metrics=('mse','dynamic','lag1','lag4','first','early','late')
    regs=[];pairs=[];orcs=[];rng=np.random.default_rng(88183)
    for filtering,sel in [('registered',files),('unique',files[files.unique])]:
        for (phase,dom),df in sel.groupby(['phase','split']):
            for metric in metrics:
                table=df.pivot(index='file',columns='arm',values=metric)
                if metric=='mse' and track=='original':
                    for k in (6,11):
                        e=table[[*NAMES[:k]]];mins=e.min(1)
                        for f,v in mins.items():orcs.append(dict(filter=filtering,phase=phase,split=dom,file=f,k=k,best=e.loc[f].idxmin(),mse=v))
                for arm in table:
                    for base in ('H','empirical','BIV','spectral_history','fforma11','stack11'):
                        if base not in table or arm==base:continue
                        pairs.append(dict(filter=filtering,phase=phase,split=dom,arm=arm,base=base,metric=metric,
                            **compare(table[arm].values,table[base].values,rng)))
            regs.append(dict(filter=filtering,phase=phase,split=dom,files=df.file.nunique()))
    pd.DataFrame(pairs).to_csv(ROOT/f'{pref}_paired.csv.gz',index=False)
    pd.DataFrame(regs).to_csv(ROOT/f'{pref}_counts.csv',index=False)
    if orcs:pd.DataFrame(orcs).to_csv(ROOT/'combo_oracle_files.csv.gz',index=False)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('track',nargs='?',default='original');audit(ap.parse_args().track)
