"""Fit heads independently in their encoder's coordinates. No diffusion calls."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from evaluate import metrics
from experiment import ROOT,ROLES,init,folds
from design import designs
from fit_state import load_split,restored,probability
from spatial_state import network
from state_data import pack,unpack,UNIT

PENALTIES=(.001,.03,1.)
def models(fold,seed,prefix=False):
    arms=['fir','k1']+(['k4'] if seed==42 and not prefix else [])
    if fold<0:
        return {a:restored(a,seed) for a in arms}
    result={}
    for a in arms:
        from prefix_model import PrefixIncrement
        net=(PrefixIncrement(a) if prefix else network(a)).cuda().eval()
        directory=ROOT/(('prefix_' if prefix else '')+f'fold{fold}')
        net.load_state_dict(torch.load(directory/'weights'/f'{a}_{seed}_best.pt')['model'])
        result[a]=net
    return result

def legal(raw,b,base,common,local,nets,full=False):
    x=(raw-common['mean'])/common['scale']
    d,_,a=base(x)
    v=b+UNIT*unpack(d)
    state_input=(raw-local['mean'])/local['scale']
    states={k:m(state_input) for k,m in nets.items()}
    return v,designs(a,v,x,states,full)

def apply(v,design,weight):
    late=unpack(design@weight)*UNIT
    return v+torch.cat((torch.zeros_like(v[:,:,:1]),late),2)

def batches(corpus,role,files,env):
    data=corpus[role]
    ids=[i for i,r in enumerate(data['rows']) if files is None or r['file'] in files]
    ids=np.array(ids)
    rows=[data['rows'][i] for i in ids]
    probs=probability(rows)
    for i in range(0,len(ids),12):
        ids1=ids[i:i+12]
        v,ds=legal(data['f'][ids1].cuda(),data['b'][ids1].cuda(),*env)
        truth=data['y'][ids1].cuda()
        target=pack((truth-v)/UNIT)[:,1:]
        yield rows[i:i+12],probs[i:i+12],v,truth,target,ds

def moments(it):
    gs,cs={},{}
    yy=0.
    for _,p,_,_,e,ds in it:
        w=torch.as_tensor(p,device='cuda')[:,None,None,None,None]/np.prod(e.shape[1:4])
        y=e.flatten(0,3).double()
        yy+=((e.double().square()*w).sum()/32).item()
        for k,x in ds.items():
            wx=(x*w).flatten(0,3)
            gs[k]=gs.get(k,0)+wx.T@x.flatten(0,3).double()
            cs[k]=cs.get(k,0)+wx.T@y
    return gs,cs,yy

def solve(g,c,reg):
    scale=g.diag().clamp_min(1e-10).sqrt()
    penalty=torch.eye(len(scale),device=g.device,dtype=g.dtype)*reg
    penalty[0,0]=0.
    return torch.linalg.solve(g/(scale[:,None]*scale[None])+penalty,c/scale[:,None])/scale[:,None]

@torch.no_grad()
def run(corpus,fold,seed,prefix=False,random_control=False):
    base,common=init()
    directory=ROOT/(('prefix_' if prefix else '')+f'fold{fold}')
    local=common if fold<0 else torch.load(directory/'stats.pt')
    env=(base,common,local,models(fold,seed,prefix))
    if random_control:
        random_nets={}
        for arm in ('fir','k1'):
            torch.manual_seed(seed)
            random_nets[arm]=network(arm).cuda().eval()
        env=(base,common,local,random_nets)
    groups=folds(corpus['fit']['rows'])
    held=moments(batches(corpus,'source_selection',None,env))
    modes={'published':None} if fold<0 else {'cross':groups[fold],'seen':groups[(fold+1)%3]}
    if prefix:
        modes={'prefix':groups[fold]}
    if random_control:
        modes={'random':groups[fold]}
    for mode,files in modes.items():
        folder=ROOT/'scores'/f'{mode}_{fold}_{seed}'
        folder.mkdir(parents=True,exist_ok=True)
        g,c,train_y=moments(batches(corpus,'fit',files,env))
        weights,selection={},[]
        for k in g:
            pool=[]
            for reg in PENALTIES:
                w=solve(g[k],c[k],reg)
                align=2*(w*held[1][k]).sum().item()/32
                energy=(w*(held[0][k]@w)).sum().item()/32
                loss=held[2]-align+energy
                fit_loss=train_y+((w*(g[k]@w-2*c[k])).sum()/32).item()
                beta=float(np.clip(align/(2*max(energy,1e-20)),0,2))
                pool.append((loss,w,reg))
                selection.append(dict(arm=k,ridge=reg,source_mse=loss*UNIT**2,train_mse=fit_loss*UNIT**2,beta=beta))
            loss,w,reg=min(pool,key=lambda v:v[0])
            weights[k]=w.float()
            for r in selection:
                if r['arm']==k:r['selected']=r['ridge']==reg
        pd.DataFrame(selection).to_csv(folder/'selection.csv',index=False)
        torch.save({k:v.cpu() for k,v in weights.items()},folder/'heads.pt')
        windows,frames=[],[]
        for role in ROLES[1:]:
            for rows,_,v,y,target,ds in batches(corpus,role,None,env):
                for k,w in weights.items():
                    pred=apply(v,ds[k],w)
                    met,leads=metrics(pred,y,v)
                    delta=pred-v
                    al=(2*delta*(y-v)).mean((1,3,4))
                    en=delta.square().mean((1,3,4))
                    ft=torch.stack((leads,al,en),-1).cpu().numpy()
                    vals=torch.stack(list(met.values()),-1).cpu().numpy()
                    for j,row in enumerate(rows):
                        meta=dict(**row,split=role,arm=k)
                        windows.append(dict(**meta,mse2_20=ft[j,1:,0].mean(),**dict(zip(met,vals[j]))))
                        frames.extend((row['file'],row['origin'],row['re'],role,k,t+1,*each) for t,each in enumerate(ft[j]))
        pd.DataFrame(windows).to_csv(folder/'windows.csv.gz',index=False)
        pd.DataFrame(frames,columns=['file','origin','re','split','arm','lead','mse','alignment','energy']).to_csv(folder/'frames.csv.gz',index=False)
        print(mode,fold,seed,len(frames),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folds',nargs='+',type=int,default=[-1,0,1,2])
    p.add_argument('--prefix',action='store_true')
    p.add_argument('--random-control',action='store_true')
    args=p.parse_args()
    corpus={r:load_split(r) for r in ROLES}
    for n in args.folds:
        for seed in [42,7]:
            run(corpus,n,seed,args.prefix,args.random_control)
