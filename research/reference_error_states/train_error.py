import argparse
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from common import ROOT,states,first_positive,load,UNIT,threshold
from error_model import Residual,Readout,FirstEntry,representation
from fit_state import device,probability

def restored(arm,seed):
    ck=torch.load(ROOT/f'{arm}_{seed}.pt',map_location='cuda')
    net=architecture(arm).cuda().eval()
    net.load_state_dict(ck['state'])
    return net

def architecture(arm):
    if arm=='clock':
        return FirstEntry()
    return Readout(arm.startswith('rep_plus_')) if arm.startswith('rep_') else Residual(arm)

def train(arm,seed,steps,train,valid):
    tau=threshold()
    def tensors(raw):
        z,e=raw['z'].cuda(),raw['e'].cuda()
        if arm.startswith('rep_'):
            name=arm.split('_')[-1]
            extra=None
            if name=='clock':
                with torch.no_grad():
                    clock=restored('clock',42)
                    extra=torch.cat([clock(c).softmax(2).flatten(1,2) for c in z.split(12)])
            elif name!='history':
                extra=raw[name].cuda()
            z=representation(z,extra,arm[4:])
        label=states(e,tau)
        if arm=='clock':
            label=first_positive(label)
        return z,e,label,probability(raw['rows'])
    z,e,c,p=tensors(train)
    zv,ev,cv,pv=tensors(valid)
    vw=torch.tensor(pv,dtype=torch.float32,device='cuda')
    torch.manual_seed(seed)
    net=architecture(arm).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    order=np.random.default_rng(seed).choice(len(z),(steps,8),p=p)
    weight=.1 if arm in ('mt','mix_ce','mix_cond') else 0.
    def losses(x,y,label):
        if arm=='clock':
            ce=F.cross_entropy(net(x).transpose(1,2),label,reduction='none').mean((1,2,3))
            return ce,None,None
        if arm.startswith('rep_'):
            d=net(x)
            ce=None
        else:
            d,logits,amps=net(x,tau)
            ce=F.cross_entropy(logits.movedim(3,1),label,reduction='none').mean((1,2,3,4))
        if arm=='state_only':
            return ce,None,None
        mse=(d-y).square().mean((1,2,3,4))
        loss=mse/UNIT**2
        if arm=='mix_cond':
            # Labels supervise the conditional moments only in this auxiliary loss.
            chosen=amps.gather(3,label.unsqueeze(3)).squeeze(3)
            loss=loss+.25*((chosen-y)/UNIT).square().mean((1,2,3,4))
        return loss+ce*weight if weight else loss,mse,ce
    best=float('inf')
    logs=[]
    for j in range(steps+1):
        row=dict(step=j)
        if j%75==0 or j==steps:
            with torch.no_grad():
                vals=[]
                for i in range(0,len(zv),8):
                    loss,mse,ce=losses(zv[i:i+8],ev[i:i+8],cv[i:i+8])
                    vals.append(loss if mse is None else mse)
                val=(vw@torch.cat(vals)).item()
                row['val']=val
                if val<best:
                    best=val
                    torch.save(dict(step=j,state=net.state_dict(),seed=seed,arm=arm),ROOT/f'{arm}_{seed}.pt')
        if j<steps:
            ix=order[j]
            loss,mse,ce=losses(z[ix],e[ix],c[ix])
            opt.zero_grad(set_to_none=True)
            if weight and j%75==0:
                params=tuple(net.encoder.parameters())
                g1=torch.cat([g.flatten() for g in torch.autograd.grad(mse.mean()/UNIT**2,params,retain_graph=True)])
                g2=torch.cat([g.flatten() for g in torch.autograd.grad(weight*ce.mean(),params,retain_graph=True)])
                row.update(primary_encoder_grad=g1.norm().item(),weighted_ce_encoder_grad=g2.norm().item(),
                           grad_cosine=F.cosine_similarity(g1,g2,dim=0).item(),weighted_ce=(weight*ce.mean()).item())
            loss.mean().backward()
            row.update(loss=loss.mean().item(),grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),2)))
            if mse is not None: row['physical_mse']=mse.mean().item()
            if ce is not None: row['ce']=ce.mean().item()
            opt.step()
        logs.append(row)
    pd.DataFrame(logs).to_csv(ROOT/f'{arm}_{seed}_train.csv.gz',index=False)
    print(arm,seed,steps,best,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arms',nargs='+')
    p.add_argument('--seeds',nargs='+',type=int,default=[42])
    p.add_argument('--steps',type=int,default=900)
    args=p.parse_args()
    device()
    torch.backends.cudnn.allow_tf32=True
    tr,va=[load(k) for k in ('fit','source_selection')]
    for seed in args.seeds:
        for arm in args.arms:
            train(arm,seed,args.steps,tr,va)
