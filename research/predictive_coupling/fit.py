"""Fit all short-window mechanisms solely on the disjoint fit trajectories."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
import torch
from research.physical_state.data import common_tape,read_cases,rows_for,tape_path
from research.ordered_feedback.register import SEEDS
from reliability.backbone import configure
from .model import Projection,UNIT,inputs,pixels

HERE=Path(__file__).parent
OUT=HERE/'results'
ARMS=('coupled','direct','mean')

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def tapes(role,proto):
    uv,rows=read_cases(role)
    path=tape_path(rows,proto)
    if not path.exists():
        from research.physical_state.data import Bases
        pair=common_tape(Bases(),role,proto,uv,rows)
    else:
        pair=torch.load(path,map_location='cpu')
    return uv,rows,pair

def verify_split():
    owners={}
    for role in ('fit','selection','locked12','historical22','cylinder7'):
        for row in rows_for(role):
            key=row.get('full_velocity_sha',row['file'])
            if key in owners and owners[key]!=role:raise ValueError('trajectory leakage')
            owners[key]=role

def pack(role,proto):
    uv,rows,tape=tapes(role,proto)
    xs=[];rs=[];ys=[]
    for i in range(0,len(rows),4):
        seq=uv[i:i+4].cuda()
        h=seq[:,:,:20]
        r=torch.zeros_like(h)
        for j in range(9):
            b,p=tape[i:i+4,j].cuda().unbind(1)
            c,obs=inputs(h,b,p,r,j)
            target=seq[:,:,20*(j+1):20*(j+2)]
            xs.append(c);rs.append(obs);ys.append(pixels(target-p)/UNIT)
            h=target if proto=='B' else p
            r=h-b
    return tuple(torch.cat(a) for a in (xs,rs,ys))

def blocks(c,r,y,model):
    records=[]
    with torch.no_grad():
        for a,b,target in zip(c.split(2048),r.split(2048),y.split(2048)):
            target=target.reshape(-1,2,20)
            target=(target-target.mean(2,keepdim=True)).flatten(1)
            pred,bias,d,g,z=model(a,b,return_state=True)
            gh=-(d.transpose(1,2)@b.unsqueeze(-1)).squeeze(-1)
            gf=(g.transpose(1,2)@(bias-target).unsqueeze(-1)).squeeze(-1)
            dot=(gh*gf).sum(1)
            cosine=dot/(gh.norm(dim=1)*gf.norm(dim=1)).clamp_min(1e-12)
            hr0=b.square().mean(1)
            hr1=((d@z).squeeze(-1)-b).square().mean(1)
            vals=torch.stack([target.square().mean(1),(target-pred).square().mean(1),
                (target-bias).square().mean(1),hr0,hr1,cosine,(dot>0).float(),
                ((target-pred).square().mean(1)<(target-bias).square().mean(1)).float()],1)
            records.append(vals.double().sum(0).cpu())
    return (torch.stack(records).sum(0)/len(c)).tolist()

def train(proto,seeds):
    configure();verify_split()
    c,r,y=pack('fit',proto); vc,vr,vy=pack('selection',proto)
    for seed in seeds:
        for arm in ARMS:
            torch.manual_seed(seed)
            model=Projection(arm).cuda()
            rng=torch.Generator(device='cuda').manual_seed(seed+232)
            opt=torch.optim.AdamW(model.parameters(),lr=.001)
            log=[]
            for step in range(400):
                idx=torch.randint(len(c),(1536,),generator=rng,device='cuda')
                target=y[idx].reshape(-1,2,20)
                target=(target-target.mean(-1,keepdim=True)).flatten(1)
                pred=model(c[idx],r[idx])
                loss=(pred-target).square().mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                opt.step();log.append(float(loss.detach()))
            model.eval().requires_grad_(False)
            vals=blocks(vc,vr,vy,model)
            row=dict(zip(['anchor_dynamic','model_dynamic','no_update_dynamic','history_before','history_after',
                          'latent_cos','latent_positive','pixel_improved'],vals))
            for k in ('anchor_dynamic','model_dynamic','no_update_dynamic','history_before','history_after'):
                row[k]*=UNIT**2
            row.update(protocol=proto,arm=arm,seed=seed,parameters=sum(p.numel() for p in model.parameters()),steps=400)
            prefix=OUT/f'{proto}-{arm}-{seed}'
            torch.save(model.cpu().state_dict(),str(prefix)+'.pt')
            row['sha256']=digest(Path(str(prefix)+'.pt'))
            Path(str(prefix)+'.json').write_text(json.dumps(row,indent=2)+'\n')
            pd.DataFrame({'step':range(1,401),'loss':log}).to_csv(str(prefix)+'-fit.csv',index=False)
            print(proto,arm,seed,row['model_dynamic'],row['latent_cos'],flush=True)

def load(proto,arm,seed):
    prefix=OUT/f'{proto}-{arm}-{seed}'
    source=Path(str(prefix)+'.pt')
    assert json.loads(Path(str(prefix)+'.json').read_text())['sha256']==digest(source)
    model=Projection(arm).cuda()
    model.load_state_dict(torch.load(source,map_location='cuda'))
    return model.eval().requires_grad_(False)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    args=ap.parse_args()
    for proto in 'AB':train(proto,args.seeds)
