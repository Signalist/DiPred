"""Dense convex stacking on the common eleven fixed legal forecasts."""
import argparse,csv,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from combine_data import ROOT,Library,device,source,file_hash

PACK=Path(os.getenv('DIPRED_COMBINATION_DENSE_CACHE','/tmp/dipred-combination-dense-v5'))
sys.path.insert(0,str(ROOT.parent))
sys.path.insert(0,str(ROOT.parent/'adapt'))
from adapt_train import shifted

def context(arr,fields):
    h,s,m,_,risk=fields
    n,c,k,t,hh,ww=arr.shape
    dev=(arr-m[:,:,None])/s[:,:,None,None]
    sumt=dev.reshape(n,c,k,4,5,hh,ww).mean(4).flatten(1,3)
    out=torch.cat((h.flatten(1,2).asinh(),(s/.02).log().clamp(-16,16),
        (m[:,:,0]/.1).asinh(),risk.flatten(1,3),sumt.asinh(),
        dev.square().mean(3).sqrt().asinh().flatten(1,2)),1)
    return out

class Dense(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Conv2d(190,48,3,padding=1),nn.SiLU(),nn.Conv2d(48,48,3,padding=1),nn.SiLU(),nn.Conv2d(48,48,1),nn.SiLU())
        self.read=nn.Conv2d(48,440,1)
        nn.init.zeros_(self.read.weight);nn.init.zeros_(self.read.bias)

    def forward(self,ctx,arr):
        n,c,k,t,h,w=arr.shape
        z=self.enc(ctx.contiguous(memory_format=torch.channels_last))
        g=self.read(z).float().reshape(n,c,k,t,h,w)
        return (arr.float()*g.softmax(2)).sum(2)

class DenseCombination:
    def __init__(self,track='orig',seed=42):
        self.lib=Library();self.head=Dense().cuda().eval()
        self.head.load_state_dict(torch.load(ROOT/f'dense_{track}_{seed}.pt',map_location='cuda')['weights'])
    @torch.inference_mode()
    def __call__(self,x,b,v):
        arr,fields,_=self.lib(x,b,v)
        return self.head(context(arr,fields),arr)

def realiter(role):
    x,b,v,y,rows=source(role)
    for i in range(0,len(x),5):
        sl=slice(i,i+5)
        yield {k:q[sl] for k,q in [('x',x),('b',b),('v',v),('y',y)]},[dict(group=str(r['re']),file=r['file'],origin=r['origin'],domain='original') for r in rows[sl]]

def loader(role):
    if role in ('fit','source_selection'):return realiter(role)
    if role not in ('sim_fit','sim_validation'):raise ValueError(role)
    from dataset_v5 import iterdata
    return iterdata(role)

@torch.inference_mode()
def pack(role,stress):
    PACK.mkdir(exist_ok=True)
    identity=('_'+file_hash(ROOT.parent/f'{role}_cache.json')[:16]+'_'+file_hash(ROOT.parent/f'{role}_lineage.json')[:16]) if role.startswith('sim_') else ''
    path=PACK/f'{role}_{int(stress)}{identity}.pt'
    if path.exists():return torch.load(path,map_location='cpu')
    lib=Library();cs=[];rs=[];ys=[];carry=[];index=0
    for sample,rows in loader(role):
        x,b,v,y=[sample[k].cuda() for k in ('x','b','v','y')]
        if stress:b,v=shifted(x,b,v,role,index)
        arr,fields,_=lib(x,b,v)
        ctx=context(arr,fields)
        assert ctx.shape[1]==190 and torch.isfinite(ctx).all()
        # Keep the physical candidate and target fields FP32 in the training cache.
        cs.append(ctx.half().cpu());rs.append(arr.cpu());ys.append(y.cpu())
        carry.extend(rows);index+=len(x)
    obj=dict(rows=carry,ctx=torch.cat(cs),arr=torch.cat(rs),y=torch.cat(ys))
    tmp=path.with_suffix('.part');torch.save(obj,tmp);tmp.replace(path)
    return obj

def weights(rows,half=False):
    # File weights within domains. Source/simulation half probabilities are applied outside.
    groups={}
    for i,r in enumerate(rows):
        groups.setdefault(r['domain'],{}).setdefault(r['file'],[]).append(i)
    w=np.zeros(len(rows))
    for files in groups.values():
        for idx in files.values():w[idx]=1/(len(groups)*len(files)*len(idx))
    return w

def gpu_slice(d,ix):
    return [d[key][ix].to('cuda',non_blocking=True) for key in ('ctx','arr','y')]

@torch.inference_mode()
def evaluate(head,tables):
    mets={};ratios=[]
    for role,d in tables.items():
        vals=[];bs=[]
        for i in range(0,len(d['rows']),5):
            c,a,y=gpu_slice(d,slice(i,i+5))
            out=head(c.float(),a)
            vals.extend((out-y).square().flatten(1).mean(1).tolist())
            bs.extend((a[:,:,10]-y).square().flatten(1).mean(1).tolist())
        w=weights(d['rows']);vs=np.asarray(vals);ref=np.asarray(bs)
        total=0
        for domain in sorted(set(r['domain'] for r in d['rows'])):
            keep=np.array([r['domain']==domain for r in d['rows']])
            mass=w[keep].sum()
            mse=float(w[keep]@vs[keep]/mass);base=float(w[keep]@ref[keep]/mass)
            mets[role+'/'+domain]=mse;total+=mass*mse/base
        ratios.append(total)
    return mets,ratios

def train(track,seed,steps):
    device();start=time.perf_counter();rng=np.random.default_rng(seed);torch.manual_seed(seed)
    train={'fit':pack('fit',False)};val={'source':pack('source_selection',False)}
    if track=='stress':
        train['stress']=pack('fit',True);val['stress']=pack('source_selection',True)
    if track=='multi':
        train['sim']=pack('sim_fit',False);val['sim']=pack('sim_validation',False)
    sample_prob={k:weights(d['rows']) for k,d in train.items()}
    net=Dense().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    best=float('inf');beststep=None
    dest=ROOT/f'dense_{track}_{seed}'
    with dest.with_suffix('.csv').open('w') as f:
        log=csv.writer(f);log.writerow(['step','train_source','mse','grad','early','late','validation','criterion','seconds'])
        for step in range(steps+1):
            met=None;criterion=None
            if step%150==0 or step==steps:
                met,rat=evaluate(net,val)
                if track=='multi':criterion=sum(rat)/2
                elif track=='stress':criterion=.8*np.log(met['source/original'])+.2*np.log(met['stress/original'])
                else:criterion=met['source/original']
                if criterion<best:
                    best=float(criterion);beststep=step
                    torch.save(dict(weights=net.state_dict(),seed=seed,track=track,step=step,budget=steps,values=met,criterion=criterion),dest.with_suffix('.pt'))
            if step==steps:
                log.writerow([step,None,None,None,None,None,met,criterion,time.perf_counter()-start]);break
            key='stress' if track=='stress' and rng.random()<.35 else ('sim' if track=='multi' and rng.random()<.5 else 'fit')
            d=train[key];ix=rng.choice(len(d['rows']),6,p=sample_prob[key])
            c,a,y=gpu_slice(d,ix)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=net(c.float(),a);leads=(pred-y).square().mean((0,1,3,4))
            loss=leads.mean()/.02**2
            opt.zero_grad(set_to_none=True);loss.backward()
            grad=nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.param_groups[0]['lr']=.001 if step<steps*2/3 else .0003
            opt.step()
            log.writerow([step,key,float(leads.mean()),float(grad),float(leads[:5].mean()),float(leads[-5:].mean()),met,criterion,time.perf_counter()-start])
            if step%150==0:f.flush()
    print(track,seed,beststep,best,time.perf_counter()-start,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('track',choices=['orig','stress','multi'],nargs='+');p.add_argument('--seeds',nargs='+',type=int,default=[42]);p.add_argument('--steps',type=int,default=1800)
    args=p.parse_args()
    for track in args.track:
        for seed in args.seeds:train(track,seed,args.steps)
