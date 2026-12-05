"""Fit-only linear dynamics and persistence sign counterfactuals for issued-wide defect utility."""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from issue_basis import ROOT,UNIT
from utility_fit import device,preload,equal
from dynamics import raw,context,restore_evolution,defects
from global_utility import constants,apply
from utility_eval import metrics


def channels(x):
    return torch.cat((x[:,:,-1]/.1,((x[:,:,1:]-x[:,:,:-1])/UNIT).flatten(1,2)),1)


@torch.inference_mode()
def fit_linear(tr,destination=None):
    z,w,s,e,rows=tr
    x,v=raw(z)
    arr=torch.cat((x,v+e),2).transpose(1,2)
    rng=np.random.default_rng(6592)
    ns=4096
    ix=rng.choice(len(z),ns,p=equal(rows))
    st=rng.integers(0,36,ns)
    pix=rng.integers(0,32*64,(ns,128))
    g=z.new_zeros(393,393,dtype=torch.float64);b=z.new_zeros(393,2,dtype=torch.float64)
    for j in range(0,ns,16):
        sl=slice(j,j+16)
        win=torch.as_tensor(ix[sl],device=z.device);start=torch.as_tensor(st[sl],device=z.device)
        h=arr[win[:,None],start[:,None]+torch.arange(4,device=z.device)].transpose(1,2)
        y=(arr[win,start+4]-h[:,:,-1]-(h[:,:,-1]-h[:,:,-2]))/UNIT
        feat=F.unfold(channels(h),7,padding=3)
        ind=torch.as_tensor(pix[sl],device=z.device)
        ft=feat.gather(2,ind[:,None].expand(-1,392,-1)).transpose(1,2).reshape(-1,392)
        ft=F.pad(ft,(0,1),value=1).double()
        tg=y.flatten(2).gather(2,ind[:,None].expand(-1,2,-1)).transpose(1,2).reshape(-1,2).double()
        g+=ft.T@ft;b+=ft.T@tg
    beta=torch.linalg.solve(g+1e-5*g.diag().mean()*torch.eye(393,device=z.device),b)
    ck=dict(kernel=beta[:-1].T.contiguous().reshape(2,8,7,7).float(),bias=beta[-1].float(),fit_draws=ns*128)
    torch.save(ck,ROOT/'utility_linear_transition.pt' if destination is None else destination)
    return ck


def alternatives(net,ck,z,w):
    x,v=raw(z);p=v+w
    seq=torch.cat((x[:,:,-4:],p),2)
    hh=context(seq[:,:,:-1])
    delta=(seq[:,:,4:]-seq[:,:,3:-1]).transpose(1,2).flatten(0,1)
    step=hh[:,:,-1]-hh[:,:,-2]
    pred=step+UNIT*F.conv2d(channels(hh),ck['kernel'],ck['bias'],padding=3)
    asfield=lambda v:v.unflatten(0,(len(z),20)).transpose(1,2)
    linear=asfield(pred-delta);persistence=asfield(-delta)
    learned,_=defects(net,z,w)
    return dict(linear=linear,persistence=persistence,evolution=learned,magnitude_only=learned.abs()*persistence.sign(),
                sign_only=persistence.abs()*learned.sign())


@torch.inference_mode()
def main():
    device();tr=preload('fit');va=preload('source_selection')
    linear=fit_linear(tr);op=restore_evolution(42)
    row=[];params={}
    # Split field generation by role to bound simultaneous device memory.
    for role,data in [('fit',tr),('source_selection',va)]:
        z,w,s,e,rows=data
        pieces=[alternatives(op,linear,z[j:j+3],w[j:j+3]) for j in range(0,len(z),3)]
        for method in pieces[0]:
            ds=torch.cat([p[method] for p in pieces])
            if role=='fit': params[method]=constants(z,w,ds,e,rows)
            for j in range(0,len(z),6):
                sl=slice(j,j+6)
                out=apply(z[sl],w[sl],ds[sl],params[method])
                m=metrics(e[sl],out,w[sl])
                values=torch.stack(list(m.values()),1).tolist()
                row.extend(dict(role=role,method=method,**meta,**dict(zip(m,arr))) for meta,arr in zip(rows[sl],values))
        del pieces
        print(role,flush=True)
    import json
    (ROOT/'utility_rebuttal_coefficients.json').write_text(json.dumps({k:p.tolist() for k,p in params.items()},indent=2))
    p=pd.DataFrame(row);p.to_csv(ROOT/'utility_rebuttal_windows.csv.gz',index=False)
    cols=['mse','dynamic','mean','lag1','lag4','negative_cost','positive_gain','harmful_window']
    f=p.groupby(['role','method','re','file'])[cols].mean()
    f.groupby(['role','method','re']).mean().groupby(['role','method']).mean().to_csv(ROOT/'utility_rebuttal_scores.csv')


if __name__=='__main__':main()
