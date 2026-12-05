"""Paired source-only training with full-field validation and unbiased Fourier sampling."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from dataset_v5 import ROOT,LOCAL,iterdata,Reference,file_hash
from fit_state import device,probability
from spectral_state import terms,prior_fields,Transfer,restore_parts,spectrum

def flat(z):
    # [N,C,T,H,W,*] -> [N,H*W,C,T,*]
    return z.flatten(3,4).movedim(3,1).contiguous()

@torch.no_grad()
def prepare(role,no_q):
    folder=LOCAL/'spectra';folder.mkdir(parents=True,exist_ok=True)
    path=folder/f"{role}{'_x' if no_q else ''}.pt"
    # Version feature caches when the implementation or frozen history/reference weights change.
    identity=[file_hash(ROOT/'spectral_state.py'),file_hash(ROOT/'dataset_v5.py')]
    if path.is_file():
        obj=torch.load(path,map_location='cpu')
        if obj['identity']==identity:return obj['data'],obj['meta']
    hist=restore_parts('learned_risk',42);ref=Reference();all_data=[];meta=[]
    for raw,ids in iterdata(role):
        x,b,v,y=[raw[k].cuda() for k in ['x','b','v','y']]
        h,e=prior_fields(hist,x);issued=ref(x,b,v);q=e if no_q else issued
        base,f,p,r=terms(x,q,h,e)
        # Train with physical Parseval loss; normalized sample weight depends only on X.
        err=spectrum(y)-base
        act=(x-x.mean(2,keepdim=True)).square().flatten(1).mean(1).clamp_min(4e-6)
        scores=torch.stack([(k-y).square().flatten(1).mean(1) for k in (issued,e,h)],1)
        all_data.append((flat(f).half().cpu(),torch.view_as_real(flat(p)).half().cpu(),
                         flat(r).cpu(),torch.view_as_real(flat(err)).float().cpu(),act.cpu(),scores.cpu()))
        meta+=ids
    data=tuple(torch.cat(s) for s in zip(*all_data))
    tmp=path.with_suffix('.tmp');torch.save(dict(identity=identity,data=data,meta=meta),tmp);tmp.replace(path)
    return data,meta

def getvals(net,items,ids,modes):
    def take(z):
        if modes is None:return z[ids].cuda()
        return z[ids[:,None],modes].cuda()
    f,pre,r,err=[take(z).float() for z in items[:4]]
    p=torch.view_as_complex(pre.contiguous());target=torch.view_as_complex(err.contiguous())
    if net.arm=='mismatch':
        # Fixed deterministic offset in spectral index retains the empirical marginal of signed support.
        if modes is None:other=(torch.arange(f.shape[1])-7*33)%(32*33);f=f.clone();f[...,14:]=f[:,other,...,14:];p=p.clone();p[...,5:7]=p[:,other,...,5:7]
        else:
            other=(modes-7*33)%(32*33)
            f[...,14:]=items[0][ids[:,None],other][...,14:].cuda().float()
            p[...,5:7]=torch.view_as_complex(items[1][ids[:,None],other][...,5:7,:].cuda().float().contiguous())
    return net(f,p)*r,target

@torch.no_grad()
def val(net,sets):
    scores=[]
    for role,(items,meta) in sets.items():
        result=[]
        for ix in np.array_split(np.arange(len(meta)),max(1,(len(meta)+3)//4)):
            corr,target=getvals(net,items,torch.tensor(ix),None)
            err=(corr-target).permute(0,2,3,1).reshape(len(ix),2,20,32,33)
            per=torch.fft.irfft2(err,s=(32,64),norm='ortho').square().flatten(1).mean(1)
            result+=per.cpu().tolist()
        d=pd.DataFrame(meta).assign(loss=result,q=items[5][:,0].numpy(),e=items[5][:,1].numpy(),h=items[5][:,2].numpy())
        g=d.groupby(['domain','group','file'])[['loss','q','e','h']].mean().groupby(['domain','group']).mean().groupby('domain').mean()
        scores.append(float((g.loss/g[['q','e','h']].min(1)).mean()))
    return scores

def train(args):
    device();roles=['fit']+(['sim_fit'] if args.tag=='multi' else [])
    hold=['source_selection']+(['sim_validation'] if args.tag=='multi' else [])
    for arm in args.arms:
        tr={r:prepare(r,arm=='x_only') for r in roles};va={r:prepare(r,arm=='x_only') for r in hold}
        for seed in args.seeds:
            rng=np.random.default_rng(seed);torch.manual_seed(seed);net=Transfer(arm).cuda();op=torch.optim.AdamW(net.parameters(),lr=.0015)
            best=np.inf;records=[]
            for step in range(args.steps+1):
                test=None
                if step%150==0 or step==args.steps:
                    test=val(net,va);criterion=np.mean(np.log(test))
                    if criterion<best:
                        best=criterion;torch.save(dict(weights=net.state_dict(),steps=step,source=test,budget=args.steps,seed=seed),ROOT/f'spec_{arm}_{args.tag}_{seed}.pt')
                if step==args.steps:records.append(dict(step=step,validation=json.dumps(test)));break
                role=roles[step%len(roles)];data,meta=tr[role]
                # Draw files uniformly within source geometry, and both half-spectrum frequency multiplicities.
                if step<len(roles):
                    frame=pd.DataFrame(meta);fr=frame.groupby(['domain','file']).file.transform('count')
                    nf=frame.groupby('domain').file.transform('nunique')
                    data_weight=1/(nf*fr);data_weight=data_weight/data_weight.sum()
                    tr[role]=(data+(torch.tensor(data_weight.to_numpy()),),meta);data=tr[role][0]
                ii=torch.tensor(rng.choice(len(meta),8,p=data[-1].numpy()))
                # Mixture importance sampling emphasizes energetic long spatial scales without discarding high frequencies.
                fx=np.fft.rfftfreq(64);fy=np.fft.fftfreq(32)
                g=(1/(.005+fy[:,None]**2+fx[None,:]**2)).ravel();g=.5*g/g.sum()+.5/len(g)
                modes=torch.tensor(rng.choice(len(g),(8,80),p=g))
                corr,target=getvals(net,data,ii,modes);mult=np.where((modes.numpy()%33==0)|(modes.numpy()%33==32),1.,2.)
                imp=torch.tensor(mult/(2048*g[modes.numpy()]),device='cuda',dtype=torch.float32)
                loss=(((corr-target).abs().square().mean((2,3))*imp).mean(1)/data[4][ii].cuda()).mean()
                op.param_groups[0]['lr']=.0015 if step<args.steps*2/3 else .0004
                op.zero_grad(set_to_none=True);loss.backward();grad=torch.nn.utils.clip_grad_norm_(net.parameters(),2.);op.step()
                records.append(dict(step=step,train=role,loss=loss.item(),grad=float(grad),validation=json.dumps(test) if test else None))
            pd.DataFrame(records).to_csv(ROOT/f'spec_{arm}_{args.tag}_{seed}.csv',index=False)
            print(args.tag,arm,seed,best,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',choices=['orig','multi'],default='orig');p.add_argument('--steps',type=int,default=1500);p.add_argument('--arms',nargs='+',default=['signed','square','x_only']);p.add_argument('--seeds',type=int,nargs='+',default=[42]);train(p.parse_args())
