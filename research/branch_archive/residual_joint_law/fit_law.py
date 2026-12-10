import numpy as np
import pandas as pd
import torch
from common import load
from fit_state import device
from context_net import saved,predict
from law import ROOT,matrix,corr,patch

@torch.inference_mode()
def main():
    device()
    data=load('fit')
    head=saved('risk','Lwide',42)
    z,e=data['z'].cuda(),data['e'].cuda()
    s=torch.cat([predict(head,b,'risk').clamp_min(.0002) for b in z.split(12)])
    rows=pd.DataFrame(data['rows'])
    logs=[]
    # Three refits each omit a different third of the original files.
    names=sorted(rows.file.unique())
    rng=np.random.default_rng(2026)
    folds=dict(zip(rng.permutation(names),np.arange(len(names))%3))
    for tag in ['all','omit0','omit1','omit2']:
        ids=np.arange(len(rows)) if tag=='all' else np.flatnonzero(rows.file.map(folds).values!=int(tag[-1]))
        groups=rows.iloc[ids].groupby('file')
        def filemean(value):
            return torch.stack([value[g.index].mean(0) for _,g in groups]).mean(0)
        cal=filemean((e/s).square().mean((-1,-2))).sqrt()[None,:,:,None,None]
        a=e/(s*cal)
        sd=patch(s*cal).square().mean((1,2,3)).sqrt()
        target=patch(e).mean((1,2,3))
        regional=filemean((target/sd).square()).sqrt()
        stats={}
        for name,g in groups:
            b=a[g.index]
            coords={'cy':matrix(b),'tx':matrix(b).transpose(1,2)}
            for i,key in enumerate('ctyx'):
                coords[key]=b.movedim(i+1,1).reshape(len(b),b.shape[i+1],-1)
            for key,v in coords.items():
                val=(v@v.transpose(1,2)).mean(0)/v.size(-1)
                stats[key]=stats.get(key,0)+val/len(groups)
        out={k:corr(v).cpu() for k,v in stats.items()}
        out.update(cal=cal.cpu(),regional=regional.cpu(),files=sorted(groups.groups))
        torch.save(out,ROOT/f'law_{tag}.pt')
        logs.append(dict(refit=tag,windows=len(ids),files=len(groups),regional_factor=regional.item(),cal_min=cal.min().item(),cal_max=cal.max().item()))
    pd.DataFrame(logs).to_csv(ROOT/'law_fit.csv',index=False)
if __name__=='__main__':main()
