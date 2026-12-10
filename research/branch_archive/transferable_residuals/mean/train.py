import argparse
import csv
import json
import math
import time
import numpy as np
import pandas as pd
from mean_model import HERE,LocationShape,checkpoint,torch
from fit_transport import prepare
from fit_state import device,probability
from law import Law
from transport import draw

def validation(m,data):
    z,s,a,meta=data
    vals=[]
    with torch.no_grad():
        for start in range(0,len(z),8):
            sl=slice(start,start+8)
            e=s[sl]*a[sl]
            loc=m.location(z[sl],s[sl])
            mse=(loc-e).square().mean((1,2,3,4))
            base=e.square().mean((1,2,3,4))
            vals.append(torch.stack([mse,base,loc.square().mean((1,2,3,4))],1))
    tab=pd.DataFrame(meta).join(pd.DataFrame(torch.cat(vals).cpu().numpy(),columns=['mse','base','power']))
    by=tab.groupby(['re','file']).mean(numeric_only=True).groupby('re').mean()
    return float((by.mse/by.base).mean()),float(by.mse.mean()),{str(int(re)):float(v) for re,v in (by.mse/by.base).items()}

def train(arm,seed,fit,val,law,steps,out=HERE,cross_weights=None):
    z,s,a,meta=fit
    torch.manual_seed(seed)
    net=LocationShape(arm).cuda()
    if arm in ('weight_site','weight_sitewindow'):
        pri=torch.as_tensor(probability(meta),device=z.device,dtype=z.dtype)
        spatial=s.new_zeros(1,*s.shape[1:])
        for j in range(0,len(s),16):
            sl=slice(j,j+16)
            spatial+=(pri[sl,None,None,None,None]/s[sl].square()).sum(0,keepdim=True)
    opt=None
    best=1e9
    if arm in ('weight_file','weight_condition'):
        group_name='file' if arm=='weight_file' else 're'
        labels=[r[group_name] for r in meta]
        codes,inds=np.unique(labels,return_inverse=True)
        grouped=torch.stack([s[np.flatnonzero(inds==i)].square().reciprocal().mean(0) for i in range(len(codes))])
    if arm=='weight_shuffled':
        candidates=[np.array([j for j,v in enumerate(meta) if v['file']==r['file'] and abs(v['origin']-r['origin'])>=20]) for r in meta]
        assert all(len(c) for c in candidates)
        shuffle_rng=np.random.default_rng(9929+seed)
    rows=[]
    clock=time.perf_counter()
    for step in range(steps+1):
        if step%2400==0 and step<steps:
            phase=step//2400
            rng=torch.Generator(device='cuda').manual_seed([15942,42800,42703,27942][phase]+seed-42)
            order=np.random.default_rng([42,424800,427200,429600][phase]+seed-42).choice(len(z),(2400,8),p=probability(meta))
            opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
        lr=.001 if step<1600 else (.00025 if step<7200 else .0001)
        row=dict(step=step,lr=lr)
        if step%150==0:
            sc,mse,cond=validation(net,val)
            row.update(source_ratio=sc,source_physical=mse,**{'ratio_'+k:v for k,v in cond.items()})
            ck=dict(weights=net.state_dict(),arm=arm,seed=seed,step=step,source_ratio=sc)
            if sc<best:
                best=sc
                torch.save(ck,out/f'{arm}_{seed}_selected.pt')
            if step in (1200,2250,2400,4800,7200,9600):
                torch.save(ck,out/f'{arm}_{seed}_{step}.pt')
            if step%600==0:
                print(arm,seed,step,sc,mse,flush=True)
        if step<steps:
            for g in opt.param_groups: g['lr']=lr
            ix=order[step%2400]
            zz,ss,aa=z[ix],s[ix],a[ix]
            e=ss*aa
            context=net.encode(zz,ss)
            loc=net.location(zz,ss,context)
            error=loc-e
            phys=(error/.02).square().mean()
            pct=(error/ss).square().mean()
            loss=pct if arm in ('standard','standard_noscale','joint_std','sout_std','endpoint_std','endpoint_fm_std') else phys
            if arm.startswith('weight_'):
                precision=ss.square().reciprocal().mean((1,2,3,4),keepdim=True)
                if arm in ('weight_file','weight_condition'):
                    weight=grouped[inds[ix]]
                elif arm=='weight_shuffled':
                    perm=[shuffle_rng.choice(candidates[i]) for i in ix]
                    weight=s[perm].square().reciprocal()
                elif arm=='weight_site':
                    weight=spatial
                elif arm=='weight_sitewindow':
                    weight=spatial*(precision/spatial.mean())
                else:
                    weight=precision
                loss=(weight*error.square()).mean()
            if arm.startswith('cf_'):
                weight=cross_weights[ix]
                loss=(weight*(error/.02).square()).mean()/weight.mean()
            if arm in ('biv','biv_noscale'):
                weight=((ss/.02).square()+.01).reciprocal()
                loss=(weight*(error/.02).square()).mean()/weight.mean()
            if arm.startswith('joint') or arm.startswith('endpoint_fm'):
                start=law.sample(ss,1,rng)[0]/ss
                t=torch.rand(len(ix),device='cuda',generator=rng)
                end=aa-loc.detach()/ss if arm.startswith('joint') else aa
                xt=torch.lerp(start,end,t[:,None,None,None,None])
                path=(net(xt,t,context)-(end-start)).square().mean()
                loss=loss+path
                row['path_loss']=path.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),2)
            row.update(loss=loss.item(),mse=phys.item()*.02**2,standardized=pct.item(),grad=norm.item(),
                condition_grad=net.condition[0].weight.grad.norm().item(),power=loc.square().mean().item())
            opt.step()
        row['seconds']=time.perf_counter()-clock
        rows.append(row)
        if step%600==0 or step==steps:
            pd.DataFrame(rows).to_csv(out/f'{arm}_{seed}_train.csv',index=False)
    ck=torch.load(out/f'{arm}_{seed}_selected.pt',map_location='cpu')
    with (out/'fit_receipts.jsonl').open('a') as out:
        out.write(json.dumps(dict(arm=arm,seed=seed,updates=steps,selected_step=ck['step'],source_ratio=best,
             parameters=sum(p.numel() for p in net.parameters()),seconds=time.perf_counter()-clock,batch=8))+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',default=['physical','standard','joint'])
    p.add_argument('--seeds',nargs='+',type=int,default=[42])
    p.add_argument('--steps',type=int,default=4800)
    p.add_argument('--fit-holdout',action='store_true')
    g=p.parse_args()
    device();prior=Law('separable')
    fit,val=prepare('fit',prior),prepare('source_selection',prior)
    assert set(r['re'] for r in fit[-1]).isdisjoint(r['re'] for r in val[-1])
    out=HERE
    if g.fit_holdout:
        use=np.array([r['re'] not in (11420.,24204.) for r in fit[-1]])
        subset=lambda keep:tuple(item[keep] for item in fit[:3])+([r for r,k in zip(fit[-1],keep) if k],)
        val,fit=subset(~use),subset(use)
        out=HERE/'fit_holdout';out.mkdir(exist_ok=True)
    for seed in g.seeds:
        for arm in g.arms:train(arm,seed,fit,val,prior,g.steps,out)
