"""Last diagnostic: fit sign on significant training errors only, evaluate the full field."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from fit_state import device,probability
from common import ROOT,ROLES,load,threshold,states
from error_model import Encoder
from train_error import restored
from score_error import push

class Sign(nn.Sequential):
    def __init__(self):
        super().__init__(Encoder(122),nn.Conv2d(32,40,1))
    def forward(self,z):
        return super().forward(z).reshape(len(z),2,20,32,64)

def main():
    device()
    tau=threshold()
    tr,va=(load(r) for r in ROLES[:2])
    model_data=[]
    for data in (tr,va):
        z,e=(data[k].cuda() for k in ('z','e'))
        model_data.append((z,states(e,tau),probability(data['rows'])))
    z,k,p=model_data[0]
    vz,vk,vp=model_data[1]
    del tr,va
    gate=restored('state_only',42)
    raw=[]
    for seed in (42,7,109):
        torch.manual_seed(seed)
        net=Sign().cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
        order=np.random.default_rng(seed).choice(len(z),(1800,8),p=p)
        logs=[]
        best=float('inf')
        ck=ROOT/f'sign_{seed}.pt'
        for j in range(1801):
            row=dict(step=j)
            def losses(a,b):
                mask=b!=1
                loss=F.binary_cross_entropy_with_logits(net(a),(b==2).float(),reduction='none')
                return (loss*mask).sum((1,2,3,4)),mask.sum((1,2,3,4))
            if j%75==0:
                with torch.no_grad():
                    vals=[losses(vz[i:i+8],vk[i:i+8]) for i in range(0,len(vz),8)]
                    num,den=[torch.cat(parts).cpu().numpy() for parts in zip(*vals)]
                    val=(vp@num)/(vp@den)
                    row['val_sign_nll']=val
                    if val<best:
                        best=val
                        torch.save(dict(state=net.state_dict(),step=j),ck)
            if j<1800:
                ix=order[j]
                n,d=losses(z[ix],k[ix])
                loss=n.sum()/d.sum().clamp_min(1)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                row['train_sign_nll']=loss.item()
            logs.append(row)
        pd.DataFrame(logs).to_csv(ROOT/f'sign_{seed}_train.csv.gz',index=False)
        net.load_state_dict(torch.load(ck)['state'])
        mag=restored('mix_cond',seed)
        with torch.no_grad():
            for role in ROLES[1:]:
                data=load(role)
                for i in range(0,len(data['rows']),8):
                    ix=slice(i,i+8)
                    zz,e=(data[key][ix].cuda() for key in ('z','e'))
                    c=states(e,tau)
                    original=gate(zz,tau)[1].softmax(3)
                    alarm=original[:,:,:,0]+original[:,:,:,2]
                    new=net(zz).sigmoid()
                    for arm,sgn in [('original',original[:,:,:,2]/alarm.clamp_min(1e-12)),('focused',new)]:
                        prob=torch.stack((alarm*(1-sgn),1-alarm,alarm*sgn),3)
                        signed=(prob*mag(zz,tau)[2]).sum(3)
                        mask=c!=1
                        signloss=F.binary_cross_entropy(sgn,(c==2).float(),reduction='none')
                        def field(t):return t.mean((1,3,4))
                        push(raw,dict(mse=field((e-signed).square()),base=field(e.square()),outer=field(mask.float()),
                            sign_nll_sum=field(signloss*mask),correct_energy=field(e.square()*mask*((sgn>.5)==(c==2))),
                            outer_energy=field(e.square()*mask)),data['rows'][ix],dict(split=role,arm=arm,seed=seed),True)
        print(seed,best,flush=True)
    d=pd.DataFrame(raw)
    d.to_csv(ROOT/'sign_focus.csv.gz',index=False)
    cols=['mse','base','outer','sign_nll_sum','correct_energy','outer_energy']
    m=d.groupby(['split','arm','file'])[cols].mean().groupby(['split','arm']).mean()
    m['conditional_nll']=m.sign_nll_sum/m.outer
    m['gain']=100*(1-m.mse/m.base)
    m['sign_hit']=m.correct_energy/m.outer_energy
    m.to_csv(ROOT/'sign_focus_means.csv')
if __name__=='__main__':
    main()
