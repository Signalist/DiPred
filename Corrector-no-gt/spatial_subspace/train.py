"""Five losses, shared architecture, paired random samples, shared supervised warm start."""
import argparse
import copy
import math
import numpy as np
import pandas as pd
import torch

from flow import Native,fields
from .common import Background,HeadWithBackground,OUT,WEIGHTS,SCALE,batches,issue
from .patches import K,proj,decompose

WARM=200
PER_PHASE=350
BATCH=12


def make_bank(native,bg,data,policy):
    buf=[[] for _ in range(6)]
    with torch.no_grad():
        for i,(x,mu,y) in enumerate(data):
            for t,h,b,base,c in issue(native,bg,x,mu,200,policy):
                n=len(x)
                for dest,z in zip(buf,(h,b,base,y[:,:,t:t+20]-b,
                    torch.arange(n,device='cuda')+i*6,torch.full((n,),t,device='cuda',dtype=torch.long))):
                    dest.append(z)
    return tuple(torch.cat(z) for z in buf)


def fixed_basis():
    summed=sum(torch.load(WEIGHTS/f'gram_{policy}.pt')['raw'] for policy in ['native','analogsplit'])
    values,vec=decompose(summed)
    q=vec[:,-K:].float().cuda()
    return q@q.T


def scramble(seed):
    rng=np.random.default_rng(seed)
    while True:
        order=rng.permutation(20)
        if (abs(np.diff(order))>1).all():
            return list(order)


def auxiliary(c,arm,fixed,step):
    if arm=='B':
        loss=(c.diff(dim=2)/SCALE).square().mean()
        return loss,{}
    p,ok,gap,rank=proj(c)
    if arm=='E':
        valid=ok
        loss=1-(p*fixed).sum((-2,-1))/K
    else:
        if arm=='D':
            order=scramble(step)
            p,ok=p[:,order],ok[:,order]
        valid=ok[:,1:] & ok[:,:-1]
        loss=1-(p[:,1:]*p[:,:-1]).sum((-2,-1))/K
    value=(loss*valid).sum()/valid.sum().clamp_min(1)
    return value,dict(valid=valid.float().mean().item(),gap05=gap.quantile(.05).item(),
                      effective_rank=rank.mean().item(),rms=c.detach().square().mean().sqrt().item())


def grad_norm(loss,model):
    grads=torch.autograd.grad(loss,model.parameters(),retain_graph=True)
    return torch.stack([v.square().sum() for v in grads]).sum().sqrt().item()


def draw(bank,ids,initial,mem,net):
    h,b,c,r,ix,t=[value[ids] for value in bank]
    return net(initial[ix],h,b,t,mem[ix],c),r


def update(loss,net,opt,step):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
    if not torch.isfinite(norm):
        raise ArithmeticError('Non-finite optimizer gradient')
    opt.step()
    for group in opt.param_groups:
        group['lr']=.0001+.0009*(1+math.cos(math.pi*(step+1)/(WARM+2*PER_PHASE)))/2


def train(arms,seeds,*, penalty=auxiliary, gradient_fractions=None, weights=WEIGHTS, out=OUT):
    native,bg=Native(),Background()
    data=[]
    for rows,x in batches('train',[20,240],200):
        data.append((x,bg.memory(x,[r['group'] for r in rows]),fields(rows,20,200)))
    initial=torch.cat([v[0] for v in data])
    mem=torch.cat([v[1] for v in data])
    plain=make_bank(native,bg,data,lambda i,h,b,t,m,c:torch.zeros_like(b))
    strong=make_bank(native,bg,data,lambda i,h,b,t,m,c:c)
    fixed=fixed_basis()
    for seed in seeds:
        torch.manual_seed(seed)
        warm=HeadWithBackground().cuda()
        opt=torch.optim.AdamW(warm.parameters(),lr=.001,weight_decay=.0001)
        gen=torch.Generator(device='cuda').manual_seed(seed+8100)
        n=len(plain[0])
        batchlist=torch.randint(n,(WARM+2*PER_PHASE+6,BATCH),generator=gen,device='cuda')
        for step in range(WARM):
            c,r=draw(strong if step%2 else plain,batchlist[step],initial,mem,warm)
            update(((c-r)/SCALE).square().mean(),warm,opt,step)
        torch.save(warm.state_dict(),weights/f'warm_{seed}.pt')
        initial_opt=copy.deepcopy(opt.state_dict())
        warm_cache=make_bank(native,bg,data,warm)
        for arm in arms:
            net=copy.deepcopy(warm)
            opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
            opt.load_state_dict(copy.deepcopy(initial_opt))
            ratios=[]
            if arm!='A':
                for j,ids in enumerate(batchlist[-6:]):
                    c,r=draw(warm_cache,ids,initial,mem,net)
                    sup=((c-r)/SCALE).square().mean()
                    aux,_=penalty(c,arm,fixed,seed+j)
                    ratios.append(grad_norm(sup,net)/max(grad_norm(aux,net),1e-12))
            strength=(gradient_fractions or {}).get(arm,.1)*np.median(ratios) if ratios else 0.
            log=[]
            for phase in range(2):
                own=warm_cache if phase==0 else make_bank(native,bg,data,net)
                for j in range(PER_PHASE):
                    step=WARM+phase*PER_PHASE+j
                    # Half own trajectory, with native and frozen strong trajectories in equal shares.
                    bank=own if j%2==0 else (plain if j%4==1 else strong)
                    c,r=draw(bank,batchlist[step],initial,mem,net)
                    sup=((c-r)/SCALE).square().mean()
                    term,stats=(penalty(c,arm,fixed,seed*2000+step) if arm!='A' else (c.new_tensor(0.),{}))
                    if j%50==0 and arm!='A':
                        stats['gradient_ratio']=strength*grad_norm(term,net)/max(grad_norm(sup,net),1e-12)
                    update(sup+strength*term,net,opt,step)
                    log.append(dict(step=step,phase=phase,mse=float(sup.detach()),aux=float(term.detach()),
                               strength=strength,**stats))
                del own
            torch.save(net.state_dict(),weights/f'{arm}_{seed}.pt')
            pd.DataFrame(log).to_csv(out/f'training_{arm}_{seed}.csv',index=False)
            print(arm,seed,'lambda',strength,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--arms',nargs='+',default=list('ABCDE'))
    ap.add_argument('--seeds',type=int,nargs='+',default=[42,109])
    args=ap.parse_args()
    train(args.arms,args.seeds)
