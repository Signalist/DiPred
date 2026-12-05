"""Fuse a single issued reference with learned history using pre-issue whole-field residual geometry."""
import argparse
import numpy as np
import pandas as pd
import torch
from torch import nn
from direction_coordinates import ROOT
from forecast_pool import recorded_view
from history import features,experts,risk_logits
from history_bridge import restore_parts
from prefix_reliability import batch
from fit_state import device,probability

# Eight candidates. Historical H and six cheap predictors are each hindcast at two cutpoints.
N=8
def fields(model,x):
    hv=features(x)
    h=model.from_features(hv)
    _,s,m,c,r=hv
    p=m[:,:,None]+s[:,:,None,None]*c
    empirical=m+s[:,:,None]*(risk_logits(r).softmax(2)*c).sum(2)
    return torch.cat([h[:,:,None],p],2),empirical

def moment(a,b):
    return (a*b).mean((-1,-2))

def inputs(model,x,q):
    hist,emp=fields(model,x)
    issued=torch.cat([q[:,:,None],hist],2)
    center=x.mean(2,keepdim=True)
    var=(x-center).square().mean((2,3,4)).clamp_min(1e-10)
    activity=x.diff(dim=2).square().mean((2,3,4))/var
    scale=var[:,:,None,None]
    sq=lambda p:moment(p,p)
    direction=issued-center[:,:,None]
    gap=sq(issued-hist[:,:,:1])/scale
    size=sq(direction)/scale
    angle=moment(direction,direction[:,:,:1])/(sq(direction)*sq(direction[:,:,:1])+1e-22).sqrt()
    # Outcomes inside X at each retrospective origin. Recompute the full learned history at that cut.
    measured=[]
    for cut in (10,12):
        short=x[:,:,:cut]
        prefix=torch.cat([short[:,:,:1].expand(-1,-1,20-cut,-1,-1),short],2)
        values,_=fields(model,prefix)
        err=values[:,:,:,:8]-x[:,:,None,cut:cut+8]
        measured.append(torch.stack([sq(err[:,:,:,a:b]).mean(3) for a,b in ((0,2),(2,5),(5,8))],3))
    measured=torch.stack(measured).mean(0)
    leadgroup=torch.tensor([0]*2+[1]*3+[2]*15,device=x.device)
    risk=measured.index_select(3,leadgroup)/scale
    log=lambda v:(v+1e-8).log().clamp(-20,20)
    shared=torch.stack((log(var),log(activity)),2)[:,:,:,None].expand(-1,-1,-1,20)
    X=torch.cat((log(gap),log(size),angle,shared,log(risk),
                 torch.linspace(0,1,20,device=x.device)[None,None,None].expand(len(x),2,-1,-1)),2).permute(0,1,3,2)
    return X,issued,emp


class GlobalRisk(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.net=nn.Sequential(nn.Linear(34,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,N))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self,f):
        if self.arm=='no_risk':
            f=f.clone();f[...,26:33]=0
        if self.arm=='x_only':
            f=f.clone();f[...,0]=0;f[...,8]=0;f[...,16:24]=0
        logits=self.net(f)
        if self.arm in ('history_only','x_only'):
            logits=torch.cat([torch.full_like(logits[...,:1],-1e4),logits[...,1:]],-1)
        return logits.softmax(-1)

    def issue(self,f,p):
        return (self(f).permute(0,1,3,2)[...,None,None]*p).sum(2)


@torch.no_grad()
def prepare(role,kinds):
    x,q,y,meta=batch(role)
    net=restore_parts('learned_risk',42)
    out={}
    for i,k in enumerate(kinds):
        batches=[]
        for j in range(0,len(x),5):
            rg=torch.Generator(device=x.device).manual_seed(789010+173*i+j)
            xx,qq,yy=recorded_view(x[j:j+5],q[j:j+5],y[j:j+5],k.split('_')[0],rg)
            if k.startswith('train'):
                center=xx.mean(2,keepdim=True)
                amp=(torch.rand((len(xx),1,1,1,1),device=x.device,generator=rg)*4-1).exp()
                qq=center+amp*(qq-center)
            f,p,emp=inputs(net,xx,qq)
            errs=(p-yy[:,:,None]).permute(0,1,3,2,4,5).flatten(-2)
            gram=(errs@errs.transpose(-1,-2))/errs.shape[-1]
            unit=(xx-xx.mean(2,keepdim=True)).square().flatten(1).mean(1)+.000004
            batches.append((f,gram,unit))
        out[k]=tuple(torch.cat(items) for items in zip(*batches))
    return out,meta


def errors(net,data,ids):
    f,g,u=[z[ids] for z in data]
    w=net(f)
    return ((w[...,None,:]@g@w[...,None]).flatten(1).mean(1)),u

@torch.no_grad()
def eval_holdout(net,valid,meta):
    result=[]
    for kind,items in valid.items():
        l,_=errors(net,items,slice(None))
        diag=items[1].diagonal(dim1=-2,dim2=-1).mean((1,2))
        d=pd.DataFrame(meta).join(pd.DataFrame(diag.cpu().numpy())).assign(mse=l.cpu().numpy()).groupby(['re','file']).mean(numeric_only=True).groupby('re').mean()
        result.append(float((d.mse/(d[0] if kind=='nominal' else d[[0,2,3]].min(1))).mean()))
    return result


def train(arms):
    device()
    tr,meta=prepare('fit',['nominal','train_a','train_b'])
    va,vm=prepare('source_selection',['nominal','slow','noise'])
    for seed in (42,43,44):
        rng=np.random.default_rng(seed)
        ids=rng.choice(len(meta),(2400,12),p=probability(meta))
        modes=rng.choice(list(tr),len(ids),p=[.5,.25,.25])
        for arm in arms:
            torch.manual_seed(seed)
            net=GlobalRisk(arm).cuda()
            opt=torch.optim.AdamW(net.parameters(),lr=.0015)
            best=np.inf
            records=[]
            for step in range(2401):
                scores=None
                if step%150==0:
                    scores=eval_holdout(net,va,vm)
                    criterion=np.log(scores)@np.array([.5,.25,.25])
                    if criterion<best:
                        torch.save(dict(weights=net.state_dict(),source=scores,step=step),ROOT/f'issue_risk_{arm}_{seed}.pt')
                        best=criterion
                if step==2400:
                    records.append(dict(step=step,source_nominal=scores[0],slow=scores[1],noise=scores[2]))
                    break
                mse,unit=errors(net,tr[modes[step]],ids[step])
                loss=(mse/unit).mean()
                opt.param_groups[0]['lr']=.0015 if step<1600 else .0004
                opt.zero_grad(set_to_none=True);loss.backward()
                grad=nn.utils.clip_grad_norm_(net.parameters(),2)
                opt.step()
                records.append(dict(step=step,loss=float(loss),grad=float(grad),source_nominal=scores[0] if scores else None,slow=scores[1] if scores else None,noise=scores[2] if scores else None))
            pd.DataFrame(records).to_csv(ROOT/f'issue_risk_{arm}_{seed}.csv',index=False)
            print(arm,seed,best,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--arms',nargs='+',default=['full','no_risk','history_only','x_only'])
    train(parser.parse_args().arms)
