"""Twelve-expert dense convex control using the anchored operator's normalized objective."""
import argparse,csv,json,os,time
import numpy as np
import pandas as pd
import torch
from torch import nn
from bank_twelve import AugmentedLibrary
from dense_combine import context,loader,weights,PACK,gpu_slice,Dense
from combine_data import ROOT,device,file_hash

class DenseTwelve(Dense):
    def __init__(self):
        super().__init__()
        self.enc[0]=nn.Conv2d(200,48,3,padding=1)
        self.read=nn.Conv2d(48,480,1)
        nn.init.zeros_(self.read.weight);nn.init.zeros_(self.read.bias)

@torch.inference_mode()
def prepare(role):
    if role not in ('fit','source_selection','sim_fit','sim_validation'):raise ValueError(role)
    header=file_hash(ROOT/'bank_twelve.py')[:12]+file_hash(ROOT.parent/'spec_x_only_orig_42.pt')[:12]
    if role.startswith('sim'):
        header+=file_hash(ROOT.parent/f'{role}_cache.json')[:12]+file_hash(ROOT.parent/f'{role}_lineage.json')[:12]
    path=PACK/f'twelve_{role}_{header}.pt'
    if path.is_file():return torch.load(path,map_location='cpu')
    a=[];rows=[];lib=AugmentedLibrary()
    for sample,ids in loader(role):
        x,b,v,y=[sample[k].cuda() for k in ('x','b','v','y')]
        arr,fields,_=lib(x,b,v);ctx=context(arr,fields)
        assert ctx.shape[1]==200 and torch.isfinite(ctx).all()
        unit=(x-x.mean(2,keepdim=True)).square().flatten(1).mean(1).clamp_min(4e-6)
        a.append([ctx.half().cpu(),arr.cpu(),y.cpu(),unit.cpu()]);rows.extend(ids)
    obj={k:torch.cat(z) for k,z in zip(('ctx','arr','y','unit'),zip(*a))};obj['rows']=rows
    tmp=path.with_suffix('.'+str(os.getpid())+'.tmp');torch.save(obj,tmp);tmp.replace(path);return obj

@torch.inference_mode()
def validation(net,data):
    rates=[];mets={}
    for name,d in data.items():
        stat=[]
        for i in range(0,len(d['rows']),6):
            c,a,y=gpu_slice(d,slice(i,i+6))
            out=net(c.float(),a)
            stat.extend(torch.stack([(p-y).square().flatten(1).mean(1) for p in (out,a[:,:,11],a[:,:,9],a[:,:,8],a[:,:,10])],1).cpu().tolist())
        df=pd.DataFrame(d['rows']).join(pd.DataFrame(stat,columns=['p','s','e','h','q']))
        avg=df.groupby(['domain','file'])[['p','s','e','h','q']].mean().groupby('domain').mean()
        r=avg.p/avg[['s','e','h','q']].min(1)
        rates.append(r.mean())
        for dom in avg.index:mets[name+'/'+dom]=dict(mse=avg.p[dom],relative=r[dom])
    return float(np.log(rates).mean()),mets

def train(tag,seed,steps):
    device();rng=np.random.default_rng(seed);torch.manual_seed(seed)
    roles=['fit']+(['sim_fit'] if tag=='multi' else [])
    hold=['source_selection']+(['sim_validation'] if tag=='multi' else [])
    tr={r:prepare(r) for r in roles};va={r:prepare(r) for r in hold}
    probs={r:weights(d['rows']) for r,d in tr.items()}
    net=DenseTwelve().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0015);best=np.inf;start=time.perf_counter()
    dest=ROOT/f'weighted12_{tag}_{seed}'
    with dest.with_suffix('.csv').open('w') as f:
        log=csv.writer(f);log.writerow(['step','role','train_loss','mse','early','late','grad','criterion','source_domains','seconds'])
        for j in range(steps+1):
            criterion=None;met=None
            if j%150==0 or j==steps:
                criterion,met=validation(net,va)
                if criterion<best:
                    best=criterion;torch.save(dict(weights=net.state_dict(),step=j,seed=seed,track=tag,budget=steps,validation=met,criterion=best),dest.with_suffix('.pt'))
            if j==steps:log.writerow([j,None,None,None,None,None,None,criterion,json.dumps(met),time.perf_counter()-start]);break
            r=roles[j%len(roles)];d=tr[r];ix=rng.choice(len(d['rows']),12,p=probs[r])
            c,a,y=gpu_slice(d,ix)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=net(c.float(),a)
                err=(out-y).square().mean((1,3,4));loss=(err.mean(1)/d['unit'][ix].cuda()).mean()
            opt.zero_grad(set_to_none=True);loss.backward();g=nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.param_groups[0]['lr']=.0015 if j<2*steps/3 else .0004;opt.step()
            log.writerow([j,r,float(loss),float(err.mean()),float(err[:,:5].mean()),float(err[:,-5:].mean()),float(g),criterion,json.dumps(met) if met else None,time.perf_counter()-start])
            if j%150==0:f.flush()
    print(tag,seed,best,time.perf_counter()-start,flush=True)

class WeightedTwelve:
    def __init__(self,track='multi',seed=42):
        self.lib=AugmentedLibrary();self.net=DenseTwelve().cuda().eval()
        self.net.load_state_dict(torch.load(ROOT/f'weighted12_{track}_{seed}.pt',map_location='cuda')['weights'])
    @torch.inference_mode()
    def __call__(self,x,b,v):
        arr,f,_=self.lib(x,b,v);return self.net(context(arr,f),arr)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('tag',choices=['matched','multi']);ap.add_argument('--steps',type=int,default=1800);ap.add_argument('--seeds',nargs='+',type=int,default=[42]);a=ap.parse_args()
    for seed in a.seeds:train(a.tag,seed,a.steps)
