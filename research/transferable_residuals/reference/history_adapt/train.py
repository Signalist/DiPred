"""Train on original source fit files only; select on original source validation files."""
import argparse
import csv
import json
import time
import numpy as np
import pandas as pd
import torch
from fit_state import device,load_split,probability
from history import ROOT,ARMS,EXPERTS,HistoryForecast,features,risk_logits,experts


def source(role):
    raw=load_split(role)
    return raw['x'].cuda(),raw['y'].cuda(),raw['rows']


@torch.no_grad()
def prepare(x):
    results=list(zip(*(features(a) for a in x.split(5))))
    return [torch.cat(parts).to(torch.float16 if j in (0,3,4) else torch.float32) for j,parts in enumerate(results)]


def batch(cache,idx):
    return [a[idx].float() for a in cache]


def micro(x,y):
    m=HistoryForecast('backtest').cuda()
    xx=x[[0,-1]];yy=y[[0,-1]]
    fields=features(xx)
    constant=xx[:,:,:1].expand_as(xx)
    constant_error=float((m(constant)-constant).abs().max())
    altered=xx.clone();altered[:,:,12:]+=.17
    rollback_error=float((experts(xx[:,:,:12],8)-experts(altered[:,:,:12],8)).abs().max())
    equiv=(experts(xx*1.5+.2)-experts(xx)*1.5-.2).abs()
    opt=torch.optim.AdamW(m.parameters(),lr=.003)
    rec=[]
    for j in range(101):
        pred=m.from_features(fields);loss=((pred-yy)/.02).square().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        rec.append(dict(step=j,mse=float(loss)*.02**2,head_grad=float(m.head.weight.grad.norm()),encoder_grad=float(m.encoder[0].weight.grad.norm())))
        if j<100:opt.step()
    pd.DataFrame(rec).to_csv(ROOT/'micro.csv',index=False)
    doc=dict(constant_max=constant_error,cut_suffix_changed=rollback_error,affine_mean=float(equiv.mean()),affine_max=float(equiv.max()),first=rec[0],end=rec[-1])
    (ROOT/'micro.json').write_text(json.dumps(doc,indent=2)+'\n')
    assert constant_error<1e-5 and rollback_error==0 and equiv.mean()<1e-5
    assert rec[1]['encoder_grad']>0 and rec[-1]['mse']<rec[0]['mse'] and np.isfinite(rec[-1]['mse'])


def fit(arm,seed,steps,tr,va,tag):
    rng=np.random.default_rng(seed);torch.manual_seed(seed)
    xt,yt,rt,ft=tr;xv,yv,rv,fv=va
    ids=rng.choice(len(xt),(steps,8),p=probability(rt))
    valw=torch.tensor(probability(rv),device='cuda',dtype=torch.float32)
    net=HistoryForecast(arm).cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    start=time.perf_counter();best=float('inf')
    fin=ROOT/f'{arm}_{seed}{tag}.pt'
    with fin.with_suffix('.csv').open('w') as fh:
        log=csv.writer(fh);log.writerow(['step','train_mse','train_first','train_late','grad','val_mse','val_first','val_late','s'])
        for j in range(steps+1):
            val=[None]*3
            if j%125==0 or j==steps:
                with torch.no_grad():
                    pred=torch.cat([net.from_features(batch(fv,slice(i,i+8))) for i in range(0,len(xv),8)])
                    l=valw@(pred-yv).square().mean((1,3,4))
                    val=[float(l.mean()),float(l[0]),float(l[-5:].mean())]
                    if val[0]<best:
                        best=val[0];tmp=fin.with_suffix('.tmp')
                        torch.save(dict(weights=net.state_dict(),seed=seed,arm=arm,step=j,best=best,budget=steps),tmp);tmp.replace(fin)
            if j==steps:
                log.writerow([j,None,None,None,None,*val,time.perf_counter()-start]);break
            f=batch(ft,ids[j]);target=yt[ids[j]]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=net.from_features(f);mse=(pred-target).square().mean((0,1,3,4));loss=mse.mean()/.02**2
            opt.zero_grad(set_to_none=True);loss.backward();grad=torch.nn.utils.clip_grad_norm_(net.parameters(),3)
            opt.param_groups[0]['lr']=.001 if j<steps*2/3 else .0003
            opt.step()
            log.writerow([j,float(mse.mean()),float(mse[0]),float(mse[-5:].mean()),float(grad),*val,time.perf_counter()-start])
            if j%125==0:fh.flush()
    print('fit',arm,seed,best,time.perf_counter()-start,flush=True)


def fit_global(x,y,rows):
    # Per-component, source-wide 20->20 linear lags jointly fitted over all pixels and weighted files.
    g=torch.zeros(2,20,20,dtype=torch.double,device=x.device);r=torch.zeros_like(g)
    weights=torch.as_tensor(probability(rows),dtype=torch.double,device=x.device)
    for a,b,ww in zip(x.split(4),y.split(4),weights.split(4)):
        m=a.mean(2,keepdim=True);a=(a-m).flatten(3).double();b=(b-m).flatten(3).double()
        g+=((a@a.transpose(-1,-2))*ww[:,None,None,None]).sum(0)
        r+=((a@b.transpose(-1,-2))*ww[:,None,None,None]).sum(0)
    lam=g.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1e-10)*1e-4
    ww=torch.linalg.solve(g+lam[:,None,None]*torch.eye(20,device=x.device),r).float()
    torch.save(ww.cpu(),ROOT/'global_lag.pt')


@torch.no_grad()
def probe(role,x,y,rows,fields):
    output=[]
    for i in range(0,len(x),8):
        v,s,m,arr,risk=batch(fields,slice(i,i+8))
        probes={nm:m+s[:,:,None]*arr[:,:,k] for k,nm in enumerate(EXPERTS)}
        probes['prequential']=m+s[:,:,None]*(risk_logits(risk).softmax(2)*arr).sum(2)
        for name,f in probes.items():
            l=(f-y[i:i+8]).square().mean((1,3,4))
            output += [dict(role=role,file=rr['file'],arm=name,mean=float(ll.mean()),early=float(ll[:5].mean()),late=float(ll[-5:].mean())) for ll,rr in zip(l,rows[i:i+8])]
    return output

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--arms',nargs='+',default=list(ARMS));ap.add_argument('--seeds',nargs='+',type=int,default=[42]);ap.add_argument('--steps',type=int,default=1500);ap.add_argument('--tag',default='');ap.add_argument('--micro',action='store_true')
    a=ap.parse_args();device()
    tr=source('fit');va=source('source_selection')
    if a.micro:micro(*[z[:2] for z in tr[:2]]);fit_global(*tr)
    print('prepare',len(tr[0]),len(va[0]),flush=True)
    tr=(*tr,prepare(tr[0]));va=(*va,prepare(va[0]))
    if a.micro:
        tab=pd.DataFrame(probe('source_selection',*va))
        tab.to_csv(ROOT/'raw_probes.csv',index=False)
        print(tab.groupby(['file','arm'])['mean'].mean().groupby('arm').mean().to_string(),flush=True)
    for seed in a.seeds:
        for arm in a.arms:fit(arm,seed,a.steps,tr,va,a.tag)
