"""Check a possibly missed brief likelihood warm-up before the first original 300-step look."""
import csv
import numpy as np
import torch
from coupled_model import ROOT,MixedPrior,CoupledGenerator
from coupled_fit import validate
from fit_state import device,probability
from fit_transport import prepare
from queries import ROOT as OLD


def main():
    device()
    p=MixedPrior()
    z,s,x,rows=prepare('fit',p.law)
    val=prepare('source_selection',p.law)
    unit=torch.load(OLD/'audit_scalar.pt',map_location='cuda')['query_unit']
    ids=np.random.default_rng(42).choice(len(z),(300,8),p=probability(rows))
    with (ROOT/'coupled_early_curve.csv').open('w',newline='') as file:
        log=csv.writer(file)
        log.writerow(['arm','step','source_Q1','source_Q2','source_Q3','source_Q123','source_nll'])
        for arm in ['haar','pixels']:
            torch.manual_seed(42)
            net=CoupledGenerator(arm).cuda()
            opt=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.0001)
            for i in range(301):
                if i in [0,1,5,10,25,50,100,150,200,250,300]:
                    q,nll=validate(net,p,val,unit)
                    log.writerow([arm,i,*q,np.mean(q),nll])
                    file.flush()
                if i<300:
                    ix=ids[i]
                    loss=net.nll(z[ix],s[ix],x[ix],p).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),2)
                    opt.step()


if __name__=='__main__':main()
