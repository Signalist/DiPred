import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from fit_state import device,probability
from common import load,UNIT
from signed_point import ROOT,SignedPoint


def signed_targets(e):
    b = len(e)
    p = F.pixel_unshuffle(e.transpose(1,2).reshape(-1,2,32,64),4)
    p = p.reshape(b,20,2,16,8,16)
    p = (p-p.mean(3,keepdim=True)).flatten(2,3).permute(0,1,3,4,2).contiguous()
    scale = p.square().mean(-1).sqrt().clamp_min(1e-10)
    return F.normalize(p,dim=-1,eps=1e-10),scale

class Pairs:
    def __init__(self,e,rows):
        self.pos,scale = signed_targets(e)
        self.neg = torch.empty_like(self.pos)
        self.ratio = torch.empty_like(scale)
        self.starts = torch.empty_like(scale,dtype=torch.long)
        t,h,w = torch.meshgrid(*(torch.arange(n,device=e.device) for n in (20,8,16)),indexing='ij')
        for _,group in pd.DataFrame(rows).groupby('file'):
            ix = torch.as_tensor(group.index.to_numpy(),device=e.device)
            origin = torch.as_tensor(group.origin.to_numpy(),device=e.device)
            legal = (origin[:,None]-origin[None,:]).abs()>=40
            if not legal.any(1).all(): raise RuntimeError('No disjoint negative')
            log = scale[ix].log()
            distance = (log[:,None]-log[None,:]).abs().masked_fill(~legal[:,:,None,None,None],float('inf'))
            best,other = distance.min(1)
            self.neg[ix] = self.pos[ix[other],t,h,w]
            self.ratio[ix] = best.exp()
            self.starts[ix] = origin[other]
        self.valid = self.ratio<=1.5
        self.sim = (self.pos*self.neg).sum(-1)
        self.weight = self.valid*((1-self.sim).clamp(0,2)/2)

    def stats(self,q,ids,bywindow=False,reverse=False):
        # Preserve axes until the chosen aggregation, especially physical lead.
        token = F.normalize(q.permute(0,1,3,4,2),dim=-1,eps=1e-8)
        neg = self.neg[ids]
        if reverse: neg=neg.flip(1)
        margin = (token*(self.pos[ids]-neg)).sum(-1)
        w = self.weight[ids]
        keep = self.valid[ids]
        axes = (1,2,3) if bywindow else (0,1,2,3)
        count = keep.sum(axes).clamp_min(1)
        return ((F.softplus(-margin/.2)*w).sum(axes)/w.sum(axes).clamp_min(1e-6),
                (((margin>0).float()+.5*(margin==0))*keep).sum(axes)/count)

def microcheck(tr):
    torch.manual_seed(42)
    z = tr['z'][[0,-1]].cuda()
    e = tr['e'][[0,-1]].cuda()
    net = SignedPoint().cuda()
    initial = net(z)
    assert initial.count_nonzero()==0
    opt = torch.optim.AdamW(net.parameters(),lr=.001)
    history=[]
    for step in range(201):
        loss = ((net(z)-e)/UNIT).square().mean()
        history.append(loss.item())
        if step<200:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad = net.encoder[0].weight.grad.norm().item()
            if step==1: assert grad>0
            opt.step()
    assert history[-1]<history[0]
    return dict(initial_max=initial.abs().max().item(),initial_loss=history[0]*UNIT**2,
                final_loss=history[-1]*UNIT**2,encoder_gradient_last=grad,steps=200)

def run(seed):
    device()
    tr,va = load('fit'),load('source_selection')
    micro = microcheck(tr)
    z,e = tr['z'].cuda(),tr['e'].cuda()
    xv,ev = va['z'].cuda(),va['e'].cuda()
    train = Pairs(e,tr['rows'])
    val = Pairs(ev,va['rows'])
    p = torch.as_tensor(probability(va['rows']),device='cuda',dtype=z.dtype)
    order = np.random.default_rng(seed).choice(len(z),(3600,8),p=probability(tr['rows']))
    logs = []
    optstates = {}
    def stage(arm,start,end):
        torch.manual_seed(seed)
        net = SignedPoint().cuda()
        opt = torch.optim.AdamW(net.parameters(),lr=.001)
        best = float('inf')
        best_step = -1
        if start:
            weights,ostate,best,best_step = optstates[arm]
            net.load_state_dict(weights)
            opt.load_state_dict(ostate)
        clock = time.perf_counter()
        for step in range(start,end+1):
            row = dict(arm=arm,seed=seed,step=step,seconds=time.perf_counter()-clock)
            if step%100==0:
                with torch.no_grad():
                    q=torch.cat([net.encode(part) for part in xv.split(8)])
                    d=torch.cat([net.decode(part) for part in q.split(8)])
                    curve=p@(d-ev).square().mean((1,3,4))
                    score=curve.mean().item()
                    _,hit=val.stats(q,slice(None),True)
                    row.update(val=score,early=curve[:5].mean().item(),
                               late=curve[-5:].mean().item(),match=(p@hit).item())
                    if score<best:
                        best,best_step=score,step
                        torch.save(dict(weights=net.state_dict(),step=step,val=score,seed=seed),
                                   ROOT/f'signed_{arm}_{seed}.pt')
            if step<end:
                if step==1500:
                    for g in opt.param_groups:g['lr']=.0003
                ix=order[step]
                q=net.encode(z[ix])
                mse=((net.decode(q)-e[ix])/UNIT).square().mean()
                aux,hit=train.stats(q,ix)
                loss=mse+(.05*aux if arm=='contrast' else 0)
                opt.zero_grad(set_to_none=True)
                if step in (0,1,100,1500):
                    g1=torch.autograd.grad(mse,net.encoder[0].weight,retain_graph=True)[0]
                    g2=torch.autograd.grad(aux,net.encoder[0].weight,retain_graph=True)[0]
                    row.update(mse_encoder_grad=g1.norm().item(),contrast_encoder_grad=g2.norm().item())
                    assert g2.norm()>0
                loss.backward()
                row.update(train=mse.item()*UNIT**2,aux=aux.item(),match_train=hit.item(),
                           grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),2)))
                opt.step()
            logs.append(row)
        optstates[arm]=net.state_dict(),opt.state_dict(),best,best_step
        print(arm,end,best_step,best,flush=True)
    for arm in ('plain','contrast'):stage(arm,0,2400)
    if all(v[3]>=2100 for v in optstates.values()):
        for arm in ('plain','contrast'):stage(arm,2400,3600)
    pd.DataFrame(logs).to_csv(ROOT/f'signed_training_{seed}.csv.gz',index=False)
    meta=dict(seed=seed,micro=micro,fit_pair_retention=train.valid.float().mean().item(),
              val_pair_retention=val.valid.float().mean().item(),
              fit_ambiguous_positive_cosine_gt_08=(train.sim[train.valid]>.8).float().mean().item(),
              min_origin_gap=(train.starts-torch.tensor([r['origin'] for r in tr['rows']],device='cuda')[:,None,None,None]).abs().min().item(),
              params=sum(p.numel() for p in SignedPoint().parameters()))
    (ROOT/f'signed_checks_{seed}.json').write_text(json.dumps(meta,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=42)
    run(p.parse_args().seed)
