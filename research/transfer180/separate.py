"""Physically bounded publication/feedback heads, tested only after a local conflict."""
import json,sys,time
import numpy as np
import pandas as pd
import torch
from research.protocol180.session import Session
from research.protocol180.eval_protocol.engine import means
from .score import *

class PhysicalHeads:
    def __init__(self,seed,spec,checkpoint=None):
        self.parent=Closed(seed);self.mode=spec['mode']
        heads=2 if self.mode=='dual' else 1
        width=4 if self.mode=='equal' else 2
        self.coef=torch.nn.Parameter(torch.zeros(heads,2,4,width,device='cuda'))
        if checkpoint:
            with torch.no_grad():self.coef.copy_(torch.load(checkpoint,map_location='cuda')['coef'])

    def reset(self):pass
    def fields(self,h,b,a,st,k):
        c=self.parent.delta(h,b,a,st,k);q=(k-4)/4
        basis=[1.,q] if self.mode!='equal' else [1.,q,q*q,q*q*q]
        gain=1+.5*(self.coef@c.new_tensor(basis)).tanh()
        gain=gain.repeat_interleave(5,-1)[:,:,:,None,None]
        return b+c*gain[0],b+c*gain[-1]

class PhysicalSession(Session):
    @torch.no_grad()
    def predict_block(self):
        if self.task!='A' or self.h is None or self.k>=9:raise RuntimeError('A session requires a fresh stream')
        b=self.native(self.h)
        issued,state=self.model.fields(self.h,b,self.anchor,self.state,self.k)
        if not torch.isfinite(issued).all() or not torch.isfinite(state).all():raise ValueError('Nonfinite physical field')
        self.h=state.detach().clone();self.state=(state-b).detach().clone();self.k+=1
        return b.detach().clone(),issued.detach().clone()

def fit_heads(seed,spec,folder):
    setup(seed);tic=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    model=PhysicalHeads(seed,spec);native=Native();opt=torch.optim.Adam([model.coef],lr=.015)
    panels={s:data(s) for s in ('train','inner')};best=float('inf');curve=[]
    counts={'train':0,'inner':0,'exposures':0,'updates':0}
    def simulate(stage):
        train=stage=='train';rows,x,y=panels[stage]
        scales=training_scales('A',stage);w=x.new_tensor([1/scales[r['domain']] for r in rows])
        total=0.;opt.zero_grad(set_to_none=True)
        for idx in np.array_split(np.arange(len(x)),(len(x)+5)//6):
            h=a=x[idx];st=torch.zeros_like(h);loss=0.
            for k in range(9):
                b=differentiable(native,h) if train and spec['cross'] and k%3 else native(h)
                z,state=model.fields(h,b,a,st,k)
                v=((z-y[idx,k]).square().mean((1,2,3,4))*w[idx]).sum()/(len(x)*9)
                loss=loss+v;total+=v.item()
                h=state if spec['cross'] else state.detach();st=h-b
                if k%3==2:
                    if train:loss.backward()
                    h=h.detach();st=st.detach();loss=0.
                counts[stage]+=len(idx)
            if train:counts['exposures']+=9*len(idx)
        if train:opt.step();counts['updates']+=1
        return total
    folder.mkdir(parents=True,exist_ok=True)
    for epoch in range(25):
        tr=simulate('train') if epoch else None
        with torch.no_grad():val=simulate('inner')
        curve.append(dict(epoch=epoch,train=tr,inner=val))
        if val<best:
            best=val;torch.save(dict(coef=model.coef.detach().cpu()),folder/'model.pt')
    torch.cuda.synchronize()
    save(folder/'fit.json',dict(seed=seed,spec=spec,curve=curve,counts=counts,batch_native_calls=native.calls,
         seconds=time.perf_counter()-tic,peak_mib=torch.cuda.max_memory_allocated()/2**20,
         trainable=model.coef.numel(),weight=digest(folder/'model.pt')))

def evaluate_heads(stage,name,spec,seed,folder,checkpoint):
    setup(seed);m=PhysicalHeads(seed,spec,checkpoint);nat=Native()
    s=PhysicalSession('A',nat,m);torch.cuda.reset_peak_memory_stats()
    tic=time.perf_counter();publish=0.;recs=[];metrics=[];rows=[];state_scores=[]
    folder.mkdir(parents=True,exist_ok=True)
    pf=folder/'fields.f32';sf=folder/'states.f32'
    shape=(2,20,32,64);unit=4*int(np.prod(shape))
    mask=np.zeros(shape[-2:],bool);mask[[0,-1],:]=True;mask[:,[0,-1]]=True
    with pf.open('wb') as pred,sf.open('wb') as history:
        for i,r in enumerate(episodes(stage)):
            obs=Observations(r);s.reset(obs.h,r['dt'],r['issue_time']-19*r['dt'])
            last=r['initial']
            for k in range(9):
                condition=sha(host(s.h).tobytes());assert condition==last
                torch.cuda.synchronize();t=time.perf_counter();b,z=s.predict_block();torch.cuda.synchronize()
                publish+=time.perf_counter()-t
                b,z,state=[host(v)[0] for v in (b,z,s.h)]
                offset=pred.tell();pred.write(np.stack([b,z]).tobytes());pred.flush()
                history.write(state.tobytes());history.flush()
                last=sha(state.tobytes())
                recs.append(dict(task='A',arm=name,seed=seed,domain=r['domain'],file=r['file'],start=r['start'],
                     k=k,h=condition,b=sha(b.tobytes()),z=sha(z.tobytes()),next_state=last,offset=offset,
                     issue_frame=20+20*k,issue_time=r['issue_time']+20*k*r['dt'],revealed=0))
            assert s.k==9 and s.pending is None
            # The scorer first opens episode truth after all nine issued and feedback blocks are on disk.
            last=r['initial']
            for k in range(9):
                pos=9*i+k;rc=recs[pos]
                bb,zz=np.memmap(pf,'f4','r',offset=pos*2*unit,shape=(2,*shape))
                ss=np.memmap(sf,'f4','r',offset=pos*unit,shape=shape)
                assert rc['h']==last and rc['offset']==pos*2*unit
                assert rc['b']==sha(bb.tobytes()) and rc['z']==sha(zz.tobytes()) and rc['next_state']==sha(ss.tobytes())
                last=rc['next_state'];b,z,state=[v.astype('d') for v in (bb,zz,ss)];y=host(obs.label(k))[0].astype('d')
                residual=y-b;c=z-b
                e=np.stack([v.mean((-1,-2)) for v in (residual**2,(y-z)**2,2*residual*c,c**2)],axis=-1)
                np.testing.assert_allclose(e[:,:,0]-e[:,:,1],e[:,:,2]-e[:,:,3],rtol=1e-8,atol=1e-15)
                assert np.isfinite(e).all() and np.isfinite(state).all()
                metrics.append(e);keys=dict(domain=r['domain'],file=r['file'],start=r['start'],k=k)
                rows.append(dict(**keys,mse=e[:,:,1].mean(),instant_base=e[:,:,0].mean()))
                state_scores.append(dict(**keys,state_mse=((state-y)**2).mean(),issued_mse=e[:,:,1].mean(),
                    state_rms=np.sqrt((state**2).mean()),truth_rms=np.sqrt((y**2).mean()),state_max=np.abs(state).max(),
                    truth_max=np.abs(y).max(),perimeter_mse=((state-y)[...,mask]**2).mean(),
                    issued_perimeter_mse=((z-y)[...,mask]**2).mean(),state_issued_rms=np.sqrt(((state-z)**2).mean())))
    assert pf.stat().st_size==nat.calls*2*unit and sf.stat().st_size==nat.calls*unit and nat.calls==len(episodes(stage))*9
    df=pd.DataFrame(rows);df.to_csv(folder/'windows.csv.gz',index=False)
    pd.DataFrame(recs).to_csv(folder/'receipts.csv.gz',index=False);pd.DataFrame(state_scores).to_csv(folder/'state.csv.gz',index=False)
    np.savez_compressed(folder/'leads.npz',metrics=metrics)
    cost=dict(seconds=time.perf_counter()-tic,predict_seconds=publish,reveal_seconds=0.,backbone_calls=nat.calls,
              denoisers=4*nat.calls,param_updates=0)
    result=dict(seed=seed,domain=means(df).to_dict(),tail=means(df[df.k==8]).to_dict(),
                peak_mib=torch.cuda.max_memory_allocated()/2**20,receipt=digest(folder/'receipts.csv.gz'),
                metrics=digest(folder/'leads.npz'),cost=cost)
    save(folder/'cost.json',cost);save(folder/'score.json',result)
    return result

def main(action):
    check_frozen()
    for n,h in load(HERE/'protocol/separate-lock.json').items():assert digest(HERE/n)==h
    if action=='guard':return guard('A')
    node=load(HERE/'candidates/A/node.json')
    if node.get('reference'):return measure('A')
    spec=node['spec'];name=node['name'];folder=CACHE/'trials/A'/git('rev-parse','HEAD');scores=[]
    for seed in SEEDS:
        sub=folder/str(seed);fit_heads(seed,spec,sub)
        scores.append(evaluate_heads('dev',name,spec,seed,sub/'dev',sub/'model.pt'))
    ref=load(HERE/'protocol/references.json')['A']
    out=dict(task='A',name=name,head=git('rev-parse','HEAD'),node=node,seeds=scores,reference=ref['reference'],
             **compare('A',summarize(scores),ref['dev']))
    save(folder/'measurement.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main(sys.argv[1])
