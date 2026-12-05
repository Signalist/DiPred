"""Matched fit on sufficient statistics of the actual squared physical field error."""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from dataset_v5 import LOCAL,iterdata,file_hash
from seven_bank import prepare as seven,identity as seven_identity,SevenBank
from fit_state import device
from network import representation,DefectNet,joint
HERE=Path(__file__).resolve().parent
SOURCES=('fit','sim_fit','source_selection','sim_validation')
NAMES=('A','X','T','B','G','S','Q')
def prob(rows):
    t=pd.DataFrame(rows);p=1/(t.groupby(['domain','file']).origin.transform('size')*t.groupby('domain').file.transform('nunique'))
    return (p/p.sum()).to_numpy()
def batches(role):
    if role in SOURCES:
        v=seven(role)
        for i in range(0,len(v['rows']),6):
            sl=slice(i,i+6);yield v['x'][sl],v['bank'][sl],v['y'][sl],v['rows'][sl]
    else:
        net=SevenBank()
        for raw,rows in iterdata(role):
            x,b,v,y=[raw[k].cuda() for k in ('x','b','v','y')]
            yield x,net(x,b,v),y,rows
@torch.inference_mode()
def data(role,mode):
    folder=LOCAL/'law-utility-v6';folder.mkdir(parents=True,exist_ok=True)
    import hashlib
    src=seven_identity(role) if role in SOURCES else {'cached':file_hash(HERE.parents[1]/f'{role}_cache.json'),'model':seven_identity('fit')}
    keys=[src,*[file_hash(HERE/f) for f in ('train.py','local_law.py','network.py')]]
    key=hashlib.sha256(json.dumps(keys,sort_keys=True).encode()).hexdigest()[:16];path=folder/f'{role}_{mode}_{key}.pt'
    if path.exists():return torch.load(path,map_location='cpu')
    vals=[];meta=[]
    for x,bk,y,rows in batches(role):
        x,bk,y=[v.cuda() for v in (x,bk,y)]
        f,p,t=representation(x,bk,mode)
        target=joint(y-t);g=p@p.transpose(-1,-2)/128;d=(p*target[...,None,:]).mean(-1)
        refs=(bk-y[:,:,None]).square().mean((1,3,4,5))
        vals.append([v.cpu() for v in (f,g,d,target.square().mean(-1),refs)])
        meta+=rows
    obj=dict(data=[torch.cat(col) for col in zip(*vals)],meta=meta,identity=keys)
    tmp=path.with_suffix('.tmp');torch.save(obj,tmp);tmp.replace(path)
    print('cached',role,mode,len(meta),flush=True);return obj
def risk(net,rows,ix):
    f,g,d,y=[v[ix].cuda() for v in rows[:4]]
    c=net(f);dot=(c*d).sum(-1);en=(c[...,None,:]@g@c[...,None])[...,0,0]
    return y-2*dot+en,dot,en,c
def domain_baseline(ds):
    t=pd.DataFrame(ds['meta']);t[list(NAMES)]=ds['data'][4].numpy()
    return t.groupby(['domain','file'])[list(NAMES)].mean().groupby('domain').mean().min(1)
@torch.no_grad()
def evalnet(net,groups):
    pieces=[];cri=[]
    for role,ds in groups.items():
        coords=[]
        for ix in np.array_split(np.arange(len(ds['meta'])),max(1,len(ds['meta'])//10)):
            er,do,en,c=risk(net,ds['data'],ix)
            cols=[er,er[:,:1],er[:,:5],er[:,-5:],do,en,c[...,[0,3,4,6]].sum(-1),c[...,7:].square().sum(-1)]
            coords+=torch.stack([z.flatten(1).mean(1) for z in cols],1).cpu().tolist()
        t=pd.DataFrame(ds['meta']);t[list(NAMES)]=ds['data'][4].numpy()
        t[['mse','first','early','late','dot','energy','native_weight','direction_weight_power']]=coords;t['role']=role;pieces.append(t)
        pr=t.groupby(['domain','file']).mse.mean().groupby('domain').mean();cri.append(float((pr/domain_baseline(ds)).mean()))
    return float(np.log(cri).mean()),pd.concat(pieces)
def train(arms,seeds,steps):
    device();tr=SOURCES[:2];va=SOURCES[2:]
    for mode in sorted({a if a in ('history','raw_action') else 'full' for a in arms}):
        ds={r:data(r,mode) for r in SOURCES}
        scale={r:torch.tensor(pd.DataFrame(ds[r]['meta']).domain.map(domain_baseline(ds[r])).to_numpy(),device='cuda') for r in tr}
        probabilities={r:prob(ds[r]['meta']) for r in tr}
        for arm in arms:
            if (arm if arm in ('raw_action','history') else 'full')!=mode:continue
            for seed in seeds:
                torch.manual_seed(seed);rng=np.random.default_rng(seed);n=DefectNet(arm).cuda();opt=torch.optim.AdamW(n.parameters(),lr=.0015);best=np.inf;logs=[];start=time.monotonic()
                tag=f'{arm}_{seed}_{steps}'
                for step in range(steps+1):
                    line=dict(step=step)
                    if step%150==0 or step==steps:
                        v,tab=evalnet(n,{r:ds[r] for r in va});line['validation']=v
                        if v<best:
                            best=v
                            torch.save(dict(weights=n.state_dict(),selected=step,budget=steps,seed=seed,criterion=v,arm=arm),HERE/(tag+'.pt'));tab.to_csv(HERE/(tag+'_windows.csv'),index=False)
                    if step<steps:
                        losses=[];ener=[];dots=[];lead=[]
                        for r in tr:
                            ix=rng.choice(len(probabilities[r]),6,p=probabilities[r])
                            e,d,g,c=risk(n,ds[r]['data'],ix)
                            losses.append((e.flatten(1).mean(1)/scale[r][ix]).mean());ener.append(g.mean());dots.append(d.mean());lead.append(e.mean((0,2,3)))
                        loss=torch.stack(losses).mean();opt.zero_grad();loss.backward();grad=torch.nn.utils.clip_grad_norm_(n.parameters(),3)
                        opt.param_groups[0]['lr']=.0015 if step<steps*2/3 else .0004;opt.step()
                        er=torch.stack(lead).mean(0);line.update(loss=float(loss),grad=float(grad),first=float(er[0]),early=float(er[:5].mean()),late=float(er[-5:].mean()),dot=float(torch.stack(dots).mean()),energy=float(torch.stack(ener).mean()))
                    logs.append(line)
                pd.DataFrame(logs).to_csv(HERE/(tag+'_curve.csv'),index=False);print(tag,best,time.monotonic()-start,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--arms',nargs='+',default=['field','power','blend','activity','history','raw_action']);ap.add_argument('--seeds',type=int,nargs='+',default=[42]);ap.add_argument('--steps',type=int,default=1200);a=ap.parse_args();train(a.arms,a.seeds,a.steps)
