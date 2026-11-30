"""Offline comparisons on actual native and analogsplit histories. No oracle enters the rollout."""
import numpy as np
import pandas as pd
import torch
from flow import fields,Native
from .common import OUT,WEIGHTS,Background,batches,issue
from .patches import patches,spectral,diagnostics,overlap


def run(split,policy):
    native,bg=Native(),Background()
    starts,horizon=([200],200) if split=='train' else ([400,40],400)
    store={}
    covs={}
    meta=[]
    for rows,x in batches(split,starts,horizon):
        mu=bg.memory(x,[r['group'] for r in rows] if split=='train' else None)
        action=lambda i,h,b,t,m,c: torch.zeros_like(b) if policy=='native' else c
        # All fields are released first.
        path=list(issue(native,bg,x,mu,horizon,action))
        y=fields(rows,20,horizon)
        meta.extend(rows)
        for obj in ['raw','centered','remaining']:
            left,right,eigen=[],[],[]
            for t,h,b,base_c,c in path:
                r=y[:,:,t:t+20]-b
                if obj=='centered':r=r-r.mean(2,keepdim=True)
                if obj=='remaining':r=r-base_c
                m=patches(r)
                g=m@m.transpose(-1,-2)
                if split=='train':
                    normed=g/g.diagonal(dim1=-2,dim2=-1).sum(-1)[...,None,None].clamp_min(1e-24)
                    covs[obj]=covs.get(obj,0)+normed.double().sum((0,1)).cpu()
                vals,q=spectral(m)
                q=q[...,-8:]
                v=m.transpose(-1,-2)@q/(vals[...,None,-8:]*m.size(-1)).clamp_min(1e-24).sqrt()
                left.append(q.cpu())
                right.append(v.cpu())
                eigen.append(vals.cpu())
            item=store.setdefault(obj,[[],[],[]])
            for dest,z in zip(item,[left,right,eigen]):
                dest.append(torch.stack(z,1))
    if split=='train':
        torch.save(covs,WEIGHTS/f'gram_{policy}.pt')
    out=[]
    nwin=horizon//20
    order={}
    for i,r in enumerate(meta):order.setdefault((r['start'],r['group']),[]).append(i)
    peer=[None]*len(meta)
    for members in order.values():
        for i,j in zip(members,members[1:]+members[:1]):
            peer[i]=j
    assert all(i!=j for i,j in enumerate(peer))
    for obj,(left,right,eigen) in store.items():
        vals=torch.cat(eigen).cuda()
        for axis,allq in [('patch_coordinates',left),('patch_locations',right)]:
            allq=torch.cat(allq).cuda()
            for k in [2,4,8]:
                q=allq[...,-k:]
                valid,gap,rank=diagnostics(vals,k)
                energy=vals[...,-k:].sum(-1)/vals.sum(-1).clamp_min(1e-24)
                def avg(z,mask):
                    return (z*mask).sum(-1)/mask.sum(-1).clamp_min(1)
                sample=q[:,:,:-1]
                usable=valid[:,:,:-1]
                # Identical anchor frames. The random derangement stays inside the same block.
                rng=np.random.default_rng(314)
                idx=np.arange(20)
                while True:
                    perm=rng.permutation(20)
                    if (perm!=idx).all():break
                far=(np.arange(19)+10)%20
                targets={'adj':(q[:,:,1:],valid[:,:,1:]),'lag10':(q[:,:,far],valid[:,:,far]),
                         'shuffle':(q[:,:,perm[:19]],valid[:,:,perm[:19]]),
                         'other_window':(sample.roll(nwin//2,1),usable.roll(nwin//2,1)),
                         'same_re_other_file':(sample[peer],usable[peer])}
                stats=dict(energy=avg(energy,valid),gap=gap.mean(-1),effective_rank=rank.mean(-1),
                           valid_frame=valid.float().mean(-1))
                for name,(v,ok) in targets.items():
                    mask=usable&ok
                    stats[name]=avg(overlap(sample,v),mask)
                    stats['valid_'+name]=mask.float().mean(-1)
                values=torch.stack(list(stats.values()),-1).cpu().numpy()
                for i,r in enumerate(meta):
                    for j in range(nwin):
                        out.append(dict(split=split,policy=policy,object=obj,axis=axis,k=k,file=r['file'],
                                   group=r['group'],start=r['start'],first=1+20*j,**dict(zip(stats,values[i,j]))))
    pd.DataFrame(out).to_csv(OUT/f'relations_{split}_{policy}.csv',index=False)
    print(split,policy,len(out),flush=True)


if __name__=='__main__':
    with torch.no_grad():
        for s in ['train','development']:
            for p in ['native','analogsplit']:run(s,p)
