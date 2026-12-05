"""Does the proxy's signed observed error predict its future error beyond raw history?"""
import json
import numpy as np
import pandas as pd
from paths import HERE
from coherent import CoherentOperator
from operator_net import scale,torch
from data_src import prepare
from fit_state import device,probability

@torch.inference_mode()
def main():
    device();maps=CoherentOperator('proxy_signed').cuda().eval();tr=prepare('fit');va=prepare('source_selection');arms=['raw','signed','square','mispair'];grams={};rhs={};rows=[];dims=29
    def design(x,q,h):
        m,s=scale(x);proxy,e,raw=maps.observed(x,m,s)
        # Map all components to predictors of each target component. A future-lead fit is separate.
        # A clock/scale estimate, signed persistence and cross-component slopes are always available.
        d=(x[:,:,-1:]-m)/s;slope=(x[:,:,-3:].mean(2,keepdim=True)-x[:,:,-6:-3].mean(2,keepdim=True))/s
        vol=(x.diff(dim=2)/s).square().mean(2,keepdim=True).clamp_min(1e-10).log().clamp(-12,12)
        base=torch.cat([d,slope,vol],1).asinh();x0=torch.cat([base,torch.ones_like(base[:,:1])],1)
        # 7 static + 4 issue-time channels + 18 support → 29.
        aux={key:a.flatten(1,3).asinh() for key,a in {'signed':e,'raw':raw,'square':e.square(),'mispair':e.flip((1,3)).roll((7,11),(-2,-1))}.items()}
        return x0,((q-proxy)/s).asinh(),((h-proxy)/s).asinh(),aux,proxy,s
    def gather(x,q,h,sub):
        x0,q0,h0,aux,p,s=design(x,q,h);out={}
        for arm in arms:
            static=torch.cat([x0,aux[arm][:,:,None]],1).expand(-1,-1,20,-1,-1)
            phi=torch.cat([static,q0,h0],1)[:,:,:,sub[0]::sub[2],sub[1]::sub[2]]
            out[arm]=phi.permute(0,2,3,4,1).flatten(2,3).double()
        return out,p,s
    weights=torch.as_tensor(probability(tr['rows']),device='cuda',dtype=torch.double)
    for kind,arr in tr['views'].items():
        for i in range(0,len(weights),6):
            sl=slice(i,i+6);x,q,y,h=[a[sl].cuda() for a in arr];offset=(i//6)%16;sub=(offset//4,offset%4,4)
            matrices,p,s=gather(x,q,h,sub);target=(y-p)[:,:,:,sub[0]::4,sub[1]::4].permute(0,2,3,4,1).flatten(2,3).double();wt=weights[sl,None,None,None]*(.5 if kind=='nominal' else .25)
            for arm,features in matrices.items():
                if arm not in grams:
                    grams[arm]=torch.zeros(2,20,dims,dims,device='cuda',dtype=torch.double);rhs[arm]=torch.zeros(2,20,dims,device='cuda',dtype=torch.double)
                for c in range(2):
                    A=features*s[:,c,0,sub[0]::4,sub[1]::4].flatten(1)[:,None,:,None];weighted=A*wt
                    grams[arm][c]+=torch.einsum('ntpk,ntpj->tkj',weighted,A);rhs[arm][c]+=torch.einsum('ntpk,ntp->tk',weighted,target[:,:,:,c])
    coef={}
    for a,g in grams.items():
        ridge=(g.diagonal(dim1=-2,dim2=-1).mean(-1)*.001).clamp_min(1e-10);coef[a]=torch.linalg.solve(g+ridge[:,:,None,None]*torch.eye(dims,device='cuda'),rhs[a].unsqueeze(-1)).squeeze(-1)
    for kind,arr in va['views'].items():
        for i in range(0,len(va['rows']),5):
            sl=slice(i,i+5);x,q,y,h=[a[sl].cuda() for a in arr];mats,p,s=gather(x,q,h,(0,0,1));preds={'proxy':p,'history':h,'biv':q}
            for arm,f in mats.items():
                increment=torch.einsum('ntpd,ctd->nctp',f,coef[arm]).reshape_as(p).float()*s
                preds[arm]=p+increment
            for arm,pred in preds.items():
                per=(pred-y).square().mean((1,3,4)).cpu().tolist()
                for meta,leads in zip(va['rows'][sl],per):
                    rows.extend(dict(**meta,arm=arm,view=kind,lead=t+1,mse=v) for t,v in enumerate(leads))
    table=pd.DataFrame(rows);table.to_csv(HERE/'source_signed_probe_leads.csv.gz',index=False)
    tab=table.groupby(['view','arm','file']).mse.mean().groupby(level=[0,1]).mean();tab.to_csv(HERE/'source_signed_probe.csv');print((tab.unstack()*1e6).round(2),flush=True)
    torch.save({k:v.cpu() for k,v in coef.items()},HERE/'source_signed_probe_coeff.pt')
if __name__=='__main__':main()
