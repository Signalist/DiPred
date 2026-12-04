"""Full-epoch fits, independent validation, and a pre-assessment manifest."""
import sys,time,hashlib
import numpy as np
import pandas as pd
import torch
from .data import CFG,OUT,HERE,DEVICE,get,digest,read_json,save_json,setup,sync
from .model import Head


def delta(net,h,b,*feedback):
    with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
        return net(h,b,*feedback).float()


def constants(kind,l):
    return min(32,max(2,(96 if kind=='old' else 160)//(l//20)))


def forward(net,data,idx,m,mode):
    (h,b,y),cases,prev=data
    history=h[idx];base=b[idx]
    args=()
    if mode=='M1':
        p=prev[idx]
        safe=p.clamp_min(0)
        args=(b[safe],y[safe]-b[safe],(p>=0).float())
    return delta(net,history,base,*args),y[idx]-base


@torch.no_grad()
def errors(net,data,mode):
    v=[]
    for ids in torch.arange(len(data[1]),device=DEVICE).split(constants(net.kind,net.l)):
        d,r=forward(net,data,ids,None,mode)
        v.extend((d-r).square().mean((1,2,3,4,5)).cpu().tolist())
    f=[row[0] for row in data[1]]
    return pd.Series(v).groupby(f).mean().mean()


def fit(kind,w,lr,seed,l,train,val,folder,mode='A',quick=False):
    folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    net=Head(kind,w,l,memory=mode!='A').to(DEVICE)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.0001)
    n=len(train[1]);batch=constants(kind,l)
    rng=np.random.default_rng(seed)
    curve=[]; hashes=[];updates=0;elapsed=0
    torch.cuda.reset_peak_memory_stats()
    def record(epoch):
        value=errors(net,val,mode)
        curve.append(dict(epoch=epoch,validation=float(value)))
        return value
    best=record(0);selected=0
    torch.save(net.state_dict(),folder/'best.pt')
    torch.save(net.state_dict(),folder/'short.pt')
    stop='screen' if quick else 'validation plateau'
    cap=5 if quick else 100
    for e in range(1,cap+1):
        ix=rng.permutation(n)
        assert len(np.unique(ix))==n
        hashes.append(hashlib.sha256(ix.tobytes()).hexdigest())
        loss_sum=torch.zeros((),device=DEVICE)
        sync();t=time.perf_counter()
        for ids in torch.as_tensor(ix,device=DEVICE).split(batch):
            d,r=forward(net,train,ids,None,mode)
            loss=((d-r)/CFG['unit']).square().mean()
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2)
            opt.step();updates+=1
            loss_sum+=loss.detach()*len(ids)
        sync();elapsed+=time.perf_counter()-t
        score=record(e)
        curve[-1]['train_online_mse']=float(loss_sum)*CFG['unit']**2/n
        if score<best:
            selected,best=e,score
            torch.save(net.state_dict(),folder/'best.pt')
            if e<=2:torch.save(net.state_dict(),folder/'short.pt')
        if not quick and e in (20,50):
            split=e-e//4
            early=min(r['validation'] for r in curve if r['epoch']<=split)
            if best>=early*(1-.0025):break
            opt.param_groups[0]['lr']*=.4
        if not quick and e==100:stop='budget cap'
    rec=dict(arm=kind,width=w,L=l,seed=seed,lr=lr,mode=mode,n=n,files=len(set(v[0] for v in train[1])),
             coverage=1.,epochs=e,exposures=n*e,updates=updates,orders=hashes,curve=curve,selected=selected,
             mse=best,native=curve[0]['validation'] if kind in ('direct','old') else None,
             seconds=elapsed,peak_memory=torch.cuda.max_memory_allocated(),parameters=sum(p.numel() for p in net.parameters()),
             best=digest(folder/'best.pt'),short=digest(folder/'short.pt'),stop=stop)
    save_json(folder/'fit.json',rec)
    print(mode,l,kind,w,seed,e,selected,best,round(elapsed,1),flush=True)
    return rec


def screen():
    rows=[]
    for l in (20,200):
        tr=get('fit',l,limit=12);va=get('selection',l)
        for w in [0]+CFG['widths']:
            for lr in CFG['lrs']:
                rec=fit('direct' if w else 'old',w,lr,42,l,tr,va,OUT/'screen'/f'{l}-{w}-{lr}',quick=True)
                rows.append(dict(L=l,w=w,lr=lr,ratio=rec['mse']/rec['native']))
    t=pd.DataFrame(rows);t.to_csv(OUT/'screen.csv',index=False)
    scores=t.groupby(['w','lr']).ratio.mean()
    w,lr=scores[scores.index.get_level_values(0)>0].idxmin()
    save_json(OUT/'architecture.json',dict(w=int(w),lr=lr,old_lr=scores.loc[0].idxmin()))


def formal():
    c=read_json(OUT/'architecture.json');dec={}
    for l in CFG['lengths']:
        tr=get('fit',l);va=get('selection',l);values=[]
        for kind in ('old','direct'):
            for seed in CFG['seeds']:
                rec=fit(kind,0 if kind=='old' else c['w'],c['old_lr'] if kind=='old' else c['lr'],seed,l,tr,va,
                        OUT/'A'/str(l)/kind/str(seed))
                if kind=='direct':values.append(1-rec['mse']/rec['native'])
        dec[l]=np.mean(values)
    mid=max((40,100),key=lambda l:dec[l])
    save_json(OUT/'A-choice.json',dict(gains=dec,C_lengths=[20,mid,200],architecture=c,
        weights={str(p.relative_to(OUT)):digest(p) for p in (OUT/'A').rglob('best.pt')}))


if __name__=='__main__':
    setup()
    if sys.argv[1]=='screen':screen()
    else:formal()
