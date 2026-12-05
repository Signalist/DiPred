"""Decompose the cost of changing only the conditional sign classifier."""
import numpy as np
import pandas as pd
import torch
from common import ROOT,ROLES,load,threshold
from sign_check import Sign
from train_error import restored
from score_error import push
from fit_state import device

@torch.inference_mode()
def main():
    device()
    tau=threshold()
    gate=restored('state_only',42)
    out=[]
    for seed in (42,7,109):
        sign=Sign().cuda().eval()
        sign.load_state_dict(torch.load(ROOT/f'sign_{seed}.pt')['state'])
        mag=restored('mix_cond',seed)
        for role in ROLES[1:]:
            raw=load(role)
            for i in range(0,len(raw['rows']),8):
                ix=slice(i,i+8)
                z,e=[raw[k][ix].cuda() for k in ('z','e')]
                p=gate(z,tau)[1].softmax(3)
                amp=mag(z,tau)[2]
                initial=(p*amp).sum(3)
                alarm=p[:,:,:,0]+p[:,:,:,2]
                prob=sign(z).sigmoid()
                focused=torch.stack((alarm*(1-prob),1-alarm,alarm*prob),3)
                delta=((focused-p)*amp).sum(3)
                error=e-initial
                def avg(a):return a.mean((1,3,4))
                push(out,dict(base=avg(error.square()),alignment=avg(2*error*delta),
                    power=avg(delta.square()),net=avg((2*error-delta)*delta)),raw['rows'][ix],dict(split=role,seed=seed),True)
    df=pd.DataFrame(out)
    df.to_csv(ROOT/'sign_change.csv.gz',index=False)
    files=df.groupby(['split','file'])[['base','alignment','power','net']].mean()
    files.to_csv(ROOT/'sign_change_files.csv')
    files.groupby('split').mean().to_csv(ROOT/'sign_change_means.csv')
    c=pd.read_csv(ROOT/'complement_files.csv')
    c['re_group']=c.file.str.split('_').str[0]
    c.groupby(['split','arm','re_group'])[['mse_v','mse_w','alignment','power','net','calibrated_mse']].mean().to_csv(ROOT/'complement_regimes.csv')
if __name__=='__main__':
    main()
