"""Descriptive physical-condition contrasts. Seeds and windows never count as new conditions."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from .data import ROOT


def summarize(df):
    parts=[]
    for lo,hi in [(0,20),(0,200),(160,200),(0,400),(360,400),(0,800),(760,800),(0,1200),(1160,1200)]:
        subset=df[(df.t>=lo)&(df.t<hi)]
        if subset.empty or subset.t.max()+20<hi:continue
        keys=['domain','role','arm','condition','file','seed','origin']
        values=['mse','dc','truth_ac','pred_ac','cross_ac']
        z=subset.groupby(keys)[values].mean()
        z=z.groupby(level=keys[:-1]).mean().groupby(level=keys[:-2]).mean().groupby(level=keys[:-3]).mean()
        z=z.reset_index();z['lo']=lo+1;z['hi']=hi;parts.append(z)
    return pd.concat(parts,ignore_index=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('inputs',nargs='+',type=Path);args=ap.parse_args()
    data=pd.concat([pd.read_csv(f) for f in args.inputs],ignore_index=True)
    scores=summarize(data);print(scores.groupby(['domain','lo','hi','arm']).mse.mean().unstack().round(7).to_string())
