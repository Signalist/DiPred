"""Compare output directions estimated on disjoint trajectory groups and across backbones."""
import itertools
import numpy as np
import pandas as pd
import torch
from .common import PRIMARY,OUT,WEIGHTS,Bank,configure,folds,previous
from .matched import stats
from .innovation import auxiliary,block_moments,transfer

def main():
    configure();directions={};scores=[];rows=[]
    for b in PRIMARY:
        groups,_=stats(b);total=sum(groups);bank=Bank("fit",b);ck=previous(b)
        full=torch.load(WEIGHTS/f"{b}-innovation1.pt")
        directions[b]=full["right"][0].clone()
        ids=folds()
        for j in range(5):
            ix=np.asarray([i for i in bank.warm if ids[bank.meta[i][0]]==j])
            aux=auxiliary(total-groups[j],ck["scale"])
            # One group only: dividing into bins is unnecessary for this marginal statistic.
            bounds=torch.tensor([-1.,-1.],device="cuda")
            gram=block_moments(bank,ix,aux,ck["mu"].cuda(),ck["scale"],bounds)[0].sum(0)
            w,s=transfer(gram,.001,1)
            v=torch.linalg.svd(w[1:],full_matrices=False)[2][0].cpu().float()
            directions[f"{b}/{j}"]=v
            scores.append(dict(back=b,fold=j,windows=len(ix),fraction=float(s[0]**2/s.square().sum()),
                               folded_vs_final=abs(float(v@directions[b]))))
    for a,b in itertools.combinations(directions,2):
        rows.append(dict(first=a,second=b,absolute_cosine=abs(float(directions[a]@directions[b]))))
    pd.DataFrame(rows).to_csv(OUT/"direction-stability.csv",index=False)
    pd.DataFrame(scores).to_csv(OUT/"fold-directions.csv",index=False)
if __name__=="__main__":main()
