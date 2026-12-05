"""Physical error training with the affine base held fixed for every update."""
import argparse,hashlib,json,os
import numpy as np
import pandas as pd
import torch
from torch import nn
from spatial_cycle import SpatialRepair,residual_image,center_net
from train_repair import load_reverse
from issued import HERE,CACHE,bundle
from fit_reverse import rates
from ordinary import makeunits
from fit_state import device
from state_data import file_hash
TRAIN=('fit','sim_fit','train')
VAL=('source_selection','sim_validation','valid')
@torch.no_grad()
def data(role,arm,pack):
    mode=arm if arm in ('drift','history') else 'signed'
    center='hist_affine' if arm=='history' else 'affine'
    ids=[file_hash(HERE/(role+'_identity.json')),file_hash(HERE/'spatial_cycle.py'),file_hash(HERE/'reverse_expanded.pt'),file_hash(HERE/f'expanded_{center}_42_1200.pt')]
    folder=CACHE/'spatial';folder.mkdir(exist_ok=True)
    key=hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16];path=folder/f'{role}_{mode}_{key}.pt'
    if path.is_file():return torch.load(path,map_location='cpu')
    xs,zs,_=pack['data'];rev=load_reverse('expanded');base=center_net(arm);aux=[];centers=[]
    for i in range(0,len(xs),6):
        x=xs[i:i+6].cuda();z=zs[i:i+6].cuda()
        aux.append(residual_image(x,z,rev,mode).cpu());centers.append(base(x,z).cpu())
    v=(torch.cat(aux),torch.cat(centers));tmp=path.with_suffix('.'+str(os.getpid())+'.part');torch.save(v,tmp);tmp.replace(path)
    return v
def batch(ds,idx):
    x,z,y,aux,c=(q[idx].cuda() for q in ds)
    return x,z,y,aux,c
@torch.no_grad()
def assess(n,d,meta):
    rows=[]
    for r in VAL:
        for i in range(0,len(meta[r]),6):
            sl=slice(i,i+6);x,z,y,a,c=batch(d[r],sl);p=n(x,z,a,c)
            err=(p-y).square();base=(c-y).square();ff=(z[:,:,0]-y).square()
            vec=torch.stack([v.flatten(1).mean(1) for v in (err,base,ff,err[:,:,:5],err[:,:,-5:])],1).tolist()
            for rec,vs in zip(meta[r][sl],vec):rows.append(dict(**rec,role=r,**dict(zip(('mse','center','base','first5','last5'),vs))))
    t=pd.DataFrame(rows);by=t.groupby(['role','domain','file'])[['mse','base']].mean().groupby(['role','domain']).mean()
    return float(np.log((by.mse/by.base).groupby('role').mean()).mean()),t
def run(arms,seeds,steps):
    device();ds={r:bundle(r) for r in TRAIN+VAL};meta={r:v['rows'] for r,v in ds.items()}
    pr={r:rates(meta[r]) for r in TRAIN}
    units={r:torch.tensor(pd.DataFrame(meta[r]).domain.map(makeunits(ds[r])).to_numpy(),device='cuda') for r in TRAIN}
    for mode in sorted(set(a if a in ('drift','history') else 'signed' for a in arms)):
        d={r:[*ds[r]['data'],*data(r,mode,v)] for r,v in ds.items()}
        for arm in arms:
            if (arm if arm in ('drift','history') else 'signed')!=mode:continue
            for s in seeds:
                rng=np.random.default_rng(s);torch.manual_seed(s);n=SpatialRepair(arm).cuda();opt=torch.optim.AdamW(n.parameters(),lr=.0008);best=np.inf;logs=[];tag=f'spatial_{arm}_{s}_{steps}'
                for step in range(steps+1):
                    rec=dict(step=step)
                    if step%150==0 or step==steps:
                        c,t=assess(n,d,meta);rec['criterion']=c
                        if step==0:assert np.array_equal(t.mse.to_numpy(),t.center.to_numpy())
                        if c<best:
                            best=c;torch.save(dict(weights=n.state_dict(),arm=arm,seed=s,selected=step,budget=steps,criterion=c),HERE/(tag+'.pt'))
                            t.to_csv(HERE/(tag+'_windows.csv.gz'),index=False)
                    if step<steps:
                        vals=[];los=[]
                        for r in TRAIN:
                            ix=rng.choice(len(pr[r]),4,p=pr[r])
                            x,z,y,a,c=batch(d[r],ix);p=n(x,z,a,c)
                            err=(p-y).square();los.append((err.flatten(1).mean(1)/units[r][ix]).mean())
                            vals.append(torch.stack([v.mean() for v in (err,err[:,:,:5],err[:,:,-5:],(p-c).square(),(p-c)*(y-c))]))
                        loss=torch.stack(los).mean();opt.zero_grad();loss.backward()
                        rec['grad_encoder']=float(n.hist[0].weight.grad.norm())
                        if step==1:assert rec['grad_encoder']>0
                        rec['grad']=float(nn.utils.clip_grad_norm_(n.parameters(),3));rec['objective']=float(loss)
                        rec.update(zip(('mse','first5','last5','energy','dot'),torch.stack(vals).mean(0).tolist()))
                        opt.param_groups[0]['lr']=.0008 if step<steps*2/3 else .0002;opt.step()
                    logs.append(rec)
                pd.DataFrame(logs).to_csv(HERE/(tag+'_curve.csv'),index=False);print(tag,best,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arms',nargs='+',default=['signed','absolute','none','mismatch','drift','history']);p.add_argument('--seeds',nargs='+',type=int,default=[42]);p.add_argument('--steps',type=int,default=1200);a=p.parse_args();run(a.arms,a.seeds,a.steps)
