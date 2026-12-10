"""Diagnostic eight-member physical second moments and DCT energy, per real window."""
import pandas as pd
import torch
from law import Law,ROOT,SHIFTS,paired_slices
from scales import basis,partition,BANDS
from fit_state import device
from common import load

@torch.inference_mode()
def main():
    device()
    rows=[]
    by,bx=[basis(n,'cuda').float() for n in (32,64)]
    bins=partition(32,64,'cuda')
    for split in ['source_selection','development','historical']:
        d=load(split)
        for arm in ['joint','separable','independent','truth']:
            law=Law('independent' if arm=='truth' else arm)
            for j in range(0,len(d['rows']),4):
                z=d['z'][j:j+4].cuda()
                draws=d['e'][j:j+4].cuda()[None] if arm=='truth' else law.sample(law.scale(z),8,torch.Generator(device='cuda').manual_seed(1205+j))
                coef=by@draws@bx.T
                v={}
                for idx,key in enumerate(BANDS):
                    v[key]=coef[...,bins==idx].square().sum(-1).mean((0,2,3))/2048
                for key,delta in SHIFTS.items():
                    i,k=paired_slices(delta)
                    a,b=draws[(...,)+i],draws[(...,)+k]
                    dims=(0,2,3,4,5)
                    v[key]=(a*b).mean(dims)/(a.square().mean(dims)*b.square().mean(dims)).sqrt().clamp_min(1e-12)
                for i,r in enumerate(d['rows'][j:j+4]):
                    rows.append(dict(split=split,arm=arm,**r,**{key:val[i].item() for key,val in v.items()}))
    pd.DataFrame(rows).to_csv(ROOT/'structure_windows.csv.gz',index=False)
if __name__=='__main__':main()
