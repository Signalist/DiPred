"""Does changing the predictor change the location/direction of its realized error?"""
import itertools
import sys
import h5py
import numpy as np
import pandas as pd
import torch
from .data import ARMS,CACHE,OUT,RAW,configure,field,layout,rows,tape_file

def main(role):
    result=[]
    for row in rows(role):
        f=row["file"];start,n=layout(role,row)
        if role in ("fit","val"):
            tape=torch.load(tape_file(role,f));y=tape["w"][1:].cuda()
            raw={k:tape["b"][k].cuda() for k in ARMS}
        else:
            with h5py.File(RAW/f) as src:y=torch.stack([field(src,start+20*(j+1)) for j in range(n)]).cuda()
            raw={k:torch.from_numpy(np.load(CACHE/"issued"/role/k/(f+".npy"),mmap_mode="r")[:,0].copy()).cuda() for k in ARMS}
        for a,b in itertools.combinations(ARMS,2):
            x=(y[1:]-raw[a][1:]).double();z=(y[1:]-raw[b][1:]).double()
            mean=lambda v:v.mean((0,-1,-2)).cpu().numpy().flatten()
            q=pd.DataFrame(dict(dot=mean(x*z),a_power=mean(x.square()),b_power=mean(z.square()),disagree=mean((x-z).square()),
                               lead=np.tile(np.arange(1,21),2),channel=np.repeat(["u","v"],20)))
            result.append(q.assign(back_a=a,back_b=b,file=f,re=row["re"],role=role))
    pd.concat(result).to_csv(OUT/f"shared-error-{role}.csv.gz",index=False)
if __name__=="__main__":
    configure()
    for role in sys.argv[1:]:main(role)
