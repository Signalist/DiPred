import argparse
import gzip
import csv
import json
import time
import numpy as np
import torch
from torch.nn import functional as F
from common import load
from fit_state import device,load_split,probability
from fine_point import FinePoint, ROOT, UNIT, fields, local_part

@torch.no_grad()
def dataset(role,subtract=False,absolute=False):
    data,raw=load(role),load_split(role)
    assert data['rows']==raw['rows']
    torch.testing.assert_close(data['e'],raw['y']-data['base'],atol=0,rtol=0)
    if subtract:
        from point import Local,ROOT as JOINT
        prior=Local('difference').cuda().eval()
        prior.load_state_dict(torch.load(JOINT/'difference.pt',map_location='cuda')['weights'])
        delta=torch.cat([prior(z.cuda()).cpu() for z in data['z'].split(4)])
        data['e']=data['e']-delta
    n=len(data['rows'])
    p_store,s_store=(torch.empty(n,20,c,32,64,device='cuda',dtype=torch.float16) for c in (25 if absolute else 15,12))
    for j in range(0,n,6):
        sl=slice(j,j+6)
        p,s=fields(data['z'][sl].cuda(),raw['f'][sl].cuda(),absolute)
        # Verify packed pixel ordering against each two-component parent field.
        if j==0:
            from state_data import unpack
            test=torch.cat([unpack(raw['f'][sl,...,i:i+32].cuda()) for i in range(128,320,32)],1)
            torch.testing.assert_close(test.transpose(1,2).reshape_as(s),s,rtol=0,atol=0)
        p_store[sl]=p.reshape(-1,20,25 if absolute else 15,32,64)
        s_store[sl]=s.reshape(-1,20,12,32,64)
    return dict(p=p_store,s=s_store,e=data['e'].cuda().transpose(1,2).contiguous(),rows=data['rows'])

def normalization(tr):
    # Equal-window RMS for fitting the normalizer only; all training evaluation uses file weights.
    sums=sqs=None
    for s in tr['s'].split(8):
        x=s.float()
        batch=x.sum((0,1,3,4),dtype=torch.float64)
        batch2=x.square().sum((0,1,3,4),dtype=torch.float64)
        sums=batch if sums is None else sums+batch
        sqs=batch2 if sqs is None else sqs+batch2
    count=len(tr['s'])*20*32*64
    m=sums/count
    std=(sqs/count-m.square()).clamp_min(1e-12).sqrt()
    return m.float()[None,:,None,None],std.float()[None,:,None,None]

class PairBank:
    @torch.no_grad()
    def __init__(self,d):
        e=d['e']
        n=len(e)
        hp=local_part((e/UNIT).flatten(0,1)).reshape_as(e)
        rms=F.avg_pool2d(F.pad(hp.square().mean(2).reshape(-1,1,32,64),(1,1,1,1),mode='replicate'),3,1).reshape(n,20,32,64).clamp_min(1e-12).sqrt().log()
        unit=F.normalize(hp,dim=2,eps=1e-6)
        self.delta=torch.empty_like(e,dtype=torch.float16)
        self.weight=torch.empty_like(rms,dtype=torch.float16)
        self.coverage=[]
        groups={}
        for j,r in enumerate(d['rows']):
            groups.setdefault(r['file'],[]).append(j)
        t,h,w=torch.meshgrid(*(torch.arange(i,device=e.device) for i in (20,32,64)),indexing='ij')
        for ids in groups.values():
            for j in ids:
                legal=[i for i in ids if abs(d['rows'][j]['origin']-d['rows'][i]['origin'])>=40]
                if not legal: raise ValueError('no disjoint same-file pair')
                ix=torch.tensor(legal,device=e.device)
                dist,ki=(rms[ix]-rms[j]).abs().min(0)
                negative=unit.permute(0,1,3,4,2)[ix[ki],t,h,w].permute(0,3,1,2)
                self.delta[j]=unit[j]-negative
                good=dist < np.log(1.5)
                self.weight[j]=good*((1-(negative*unit[j]).sum(1)).clamp(0,2)*.5)
                self.coverage.append(good.float().mean())
        self.coverage=float(torch.stack(self.coverage).mean())

    def compute(self,out,ix):
        # A physical two-component direction at each original grid cell.
        q=F.normalize(out/UNIT,dim=1,eps=.02)
        margin=(q*self.delta[ix].flatten(0,1).float()).sum(1)
        w=self.weight[ix].flatten(0,1).float()
        den=w.sum().clamp_min(1e-9)
        return (F.softplus(-margin/.25)*w).sum()/den,(((margin>0).float()+.5*(margin==0))*w).sum()/den

def batch(m,d,ix):
    p=d['p'][ix].flatten(0,1).float()
    s=d['s'][ix].flatten(0,1).float()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        out,h=m.from_fields(p,s)
    return out,h

@torch.no_grad()
def evaluate(m,d,p,bank=None):
    mses=[]
    hit=[]
    for j in range(0,len(d['e']),4):
        ix=slice(j,j+4)
        pred,_=batch(m,d,ix)
        if bank is not None: hit.append(float(bank.compute(pred,ix)[1]))
        mses.append((pred.reshape_as(d['e'][ix])-d['e'][ix]).square().mean((2,3,4)))
    curve=p@torch.cat(mses)
    return dict(val=float(curve.mean()),first=float(curve[0]),early=float(curve[:5].mean()),late=float(curve[-5:].mean()),match=np.mean(hit) if hit else None)

def main(a):
    device()
    clock_flags={arm.endswith('_time') for arm in a.arms}
    assert len(clock_flags)==1,'use separate calls for different frozen baselines'
    clock=clock_flags.pop()
    flags={arm.startswith('aware_') for arm in a.arms}
    assert len(flags)==1
    absolute=flags.pop()
    tr,va=dataset('fit',clock,absolute),dataset('source_selection',clock,absolute)
    mean,scale=normalization(tr)
    print('loaded',len(tr['e']),len(va['e']),'stats',mean.flatten().tolist(),scale.flatten().tolist(),flush=True)
    valid_weight=torch.tensor(probability(va['rows']),device='cuda',dtype=torch.float32)
    trpair=vapair=None
    for seed in a.seeds:
        order=np.random.default_rng(seed).choice(len(tr['e']),(a.steps,4),p=probability(tr['rows']))
        for arm in a.arms:
            if (arm=='contrast' or arm.startswith('probe_')) and trpair is None:
                trpair,vapair=PairBank(tr),PairBank(va)
                print('pair bank ok',trpair.coverage,vapair.coverage,flush=True)
            torch.manual_seed(seed)
            m=FinePoint(arm).cuda().to(memory_format=torch.channels_last)
            m.mean.copy_(mean)
            m.scale.copy_(scale)
            opt=torch.optim.AdamW(m.parameters(),lr=.001)
            best=float('inf')
            log=[]
            clock=time.perf_counter()
            path=ROOT/f'fine_{arm}_{seed}{a.tag}.pt'
            for j in range(a.steps+1):
                row=dict(seed=seed,arm=arm,step=j,elapsed=time.perf_counter()-clock)
                if j%100==0 or j==a.steps:
                    row.update(evaluate(m,va,valid_weight,vapair if arm=='contrast' or arm.startswith('probe_') else None))
                    if row['val']<best:
                        best=row['val']
                        temp=path.with_suffix('.pt.tmp')
                        torch.save(dict(arm=arm,seed=seed,weights=m.state_dict(),step=j,val=best,
                            updates=a.steps,fit_windows=len(tr['e']),fit_files=len({r['file'] for r in tr['rows']})),temp)
                        temp.replace(path)
                if j<a.steps:
                    if j==800:
                        for g in opt.param_groups:g['lr']=.0003
                    ix=order[j]
                    out,h=batch(m,tr,ix)
                    pred=out.reshape_as(tr['e'][ix])
                    frame=(pred-tr['e'][ix]).square().mean((0,2,3,4))
                    mse=frame.mean()/UNIT**2
                    loss=mse
                    if arm=='contrast' or arm.startswith('probe_'):
                        pred_dir=out
                        if arm.startswith('probe_'):
                            shared=h.detach() if arm=='probe_detached' else h
                            with torch.autocast('cuda',dtype=torch.bfloat16):
                                pred_dir=UNIT*m.probe(shared).float()
                        aux,hit=trpair.compute(pred_dir,ix)
                        if j>0: loss=mse+.006*aux
                        row.update(aux=float(aux),aux_weight=.006 if j>0 else 0.,hit=float(hit))
                        if arm!='probe_detached' and j in (1,100,800):
                            g1=torch.autograd.grad(mse,m.encoder[0].weight,retain_graph=True)[0].float().flatten()
                            g2=torch.autograd.grad(.006*aux,m.encoder[0].weight,retain_graph=True)[0].float().flatten()
                            row.update(aux_grad_ratio=float(g2.norm()/g1.norm().clamp_min(1.e-15)),grad_cos=float(F.cosine_similarity(g1,g2,dim=0)))
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    row.update(loss=float(frame.mean()),first_train=float(frame[0]),early_train=float(frame[:5].mean()),late_train=float(frame[-5:].mean()),
                        d_power=float(pred.detach().square().mean()),hidden_var=float(h.detach().float().var()),
                        encoder_grad=float(m.encoder[0].weight.grad.norm()),grad=float(torch.nn.utils.clip_grad_norm_(m.parameters(),2)))
                    if j==0: assert out.count_nonzero()==0
                    if j==1: assert row['encoder_grad']>0
                    opt.step()
                log.append(row)
                if j%100==0 or j==a.steps:
                    keys=list(dict.fromkeys(k for r in log for k in r))
                    path_log=ROOT/f'fine_{arm}_{seed}{a.tag}_steps.csv.gz'
                    temp=path_log.with_suffix('.gz.tmp')
                    with gzip.open(temp,'wt',newline='') as f:
                        wr=csv.DictWriter(f,keys); wr.writeheader(); wr.writerows(log)
                    temp.replace(path_log)
            print(arm,seed,a.steps,'best',best,'s',round(time.perf_counter()-clock,1),flush=True)
    if trpair is not None:
        (ROOT/'fine_pair_coverage.json').write_text(json.dumps(dict(fit=trpair.coverage,source=vapair.coverage))+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='')
    p.add_argument('--steps',type=int,default=1200)
    p.add_argument('--seeds',nargs='+',type=int,default=[42])
    p.add_argument('--arms',nargs='+',default=['physical','fine','coarse','unsigned','amplitude','contrast','magnitude'])
    main(p.parse_args())
