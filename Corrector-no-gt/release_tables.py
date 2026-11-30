"""Aggregate frame files at the actual issuance stride for each arm."""
import json
import pandas as pd
from flow import RESULTS


def run():
    for split in ('development','test'):
        parts=[]
        for p in sorted((RESULTS/split).glob('*_frames.csv')):
            meta=json.loads(p.with_name(p.name[:-11]+'.json').read_text())
            df=pd.read_csv(p)
            stride=meta['stride']
            df['release']=1+(df.lead-1)//stride
            w=df.groupby(['file','group','start','release'],as_index=False)[['mse','u','v']].mean()
            w['first']=(w.release-1)*stride+1
            w['last']=w.release*stride
            w['arm'],w['stride'],w['seed']=meta['arm'],stride,meta['seed']
            parts.append(w)
        pd.concat(parts,ignore_index=True).to_csv(RESULTS/(split+'_release_windows.csv'),index=False)


if __name__=='__main__':
    run()
