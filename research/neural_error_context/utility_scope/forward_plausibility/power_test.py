"""A source-trained temporal power-only scalar ranker and a deliberately power-invariant test."""
import json
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import expit
from plaus_data import HERE,TRAIN,VAL,device,data,batch
from plaus_net import stats,matched_power


def powers(p,m,s):
    z=((p-m)/s).float()
    spec=torch.fft.rfft(z,dim=2).abs().square().clamp_min(1e-14)
    bands=[spec[:,:,a:b].mean((2,3,4)).clamp_min(1e-12).log() for a,b in ((0,1),(1,4),(4,7),(7,11))]
    return torch.cat(bands,1)


@torch.no_grad()
def main():
    device();d=data();values=[];weights=[];held=[];names=('center','issued_band','exact_power','matched_time','rolled_time')
    for mode,rs in [('direction',TRAIN),('validation',VAL)]:
        for r in rs:
            a=d[mode][r]
            for i in range(0,len(a['rows']),8):
                sl=slice(i,i+8);x,bank,c,y,sc,wrong=batch(a,sl);m,s=stats(x)
                true=powers(y,m,s);fake=[c,bank[:,:,5],matched_power(y,c),wrong,y.roll(7,2)]
                diffs=torch.stack([true-powers(z,m,s) for z in fake],1).cpu().double().numpy()
                if mode=='direction':
                    values.append(diffs.reshape(-1,8));weights.append(np.repeat(a['prob'][sl]/(3*5),5))
                else:
                    for meta,vec in zip(a['rows'][sl],diffs):held.append((dict(**meta,role=r),vec))
    mat=np.concatenate(values);mass=np.concatenate(weights)
    def objective(q):
        v=mat@q;cost=(mass*np.logaddexp(0,-v)).sum()+.001*(q@q)
        grad=-(mat.T@(mass*expit(-v)))+.002*q
        return cost,grad
    fit=minimize(objective,np.zeros(8),jac=True,method='L-BFGS-B')
    assert fit.success
    rows=[]
    for row,vec in held:
        gap=vec@fit.x
        # Differences smaller than the float32 FFT round-off in matched-power controls are ties.
        score=np.where(gap>1e-5,1.,np.where(gap<-1e-5,0.,.5))
        rows.append(dict(**row,**dict(zip(names,score)),power_gap=gap[2]))
    pd.DataFrame(rows).to_csv(HERE/'power_only.csv.gz',index=False)
    (HERE/'power_only_fit.json').write_text(json.dumps(dict(weights=fit.x.tolist(),objective=fit.fun,iterations=fit.nit),indent=2)+'\n')


if __name__=='__main__':main()
