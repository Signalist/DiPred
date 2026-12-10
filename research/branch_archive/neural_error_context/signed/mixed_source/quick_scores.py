"""Physical source-side values for source-selected completed arms, for independent replay."""
import argparse,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from io_mixed import HERE

def report(tag):
    f=HERE/(tag+'_source.csv');tab=pd.read_csv(f);g=tab.groupby(['role','domain','file']).mean(numeric_only=True).groupby(level=[0,1]).mean().groupby(level=0).mean();return dict(tag=tag,source=1e6*g.loc['source_selection','mse'],simulation=1e6*g.loc['sim_validation','mse'],q_real=g.loc['source_selection','q_weight'],q_sim=g.loc['sim_validation','q_weight'],sha256=hashlib.sha256((HERE/(tag+'.pt')).read_bytes()).hexdigest())
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('tags',nargs='*');args=a.parse_args();tags=args.tags or [p.name[:-11] for p in HERE.glob('mixed*_source.csv')];print(pd.DataFrame([report(t) for t in tags if (HERE/(t+'_source.csv')).exists()]).to_string(index=False))
