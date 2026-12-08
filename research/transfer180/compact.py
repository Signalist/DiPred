"""Projected single-head update on two learned feature banks; same physical deployment matrix."""
import json,sys,time
import numpy as np
import torch
from research.protocol180.models import unpack
from .score import *

def fit_compact(seed,spec,folder):
    setup(seed);t0=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    native=Native();model=Closed(seed);dec=model.readout;w=dec.weights.detach()
    # 278 direct and 144 spatial columns of the sealed decoder. Each group has
    # one relative gain per velocity component and five-frame lead band.
    assert w.shape==(422,40)
    bank=torch.cat([torch.zeros(278),torch.ones(144)]).long().cuda()
    gains=torch.nn.Parameter(torch.zeros(2,2,4,device='cuda'))
    opt=torch.optim.Adam([gains],lr=.015)
    stages={s:data(s) for s in ('train','inner')}
    counts=dict(train=0,inner=0,exposures=0,updates=0);curve=[];best=float('inf')
    def weights():
        scales=(1+.5*gains.tanh()).repeat_interleave(5,-1).reshape(2,40)
        return w*scales[bank]
    def run(stage):
        istrain=stage=='train';rows,x,y=stages[stage]
        panel=x.new_tensor([1/training_scales('A',stage)[r['domain']] for r in rows])
        total=0.
        if istrain:opt.zero_grad(set_to_none=True)
        for idx in np.array_split(np.arange(len(x)),(len(x)+5)//6):
            h=a=x[idx];st=torch.zeros_like(h);loss=0.
            for k in range(9):
                use_grad=istrain and spec['cross'] and k%spec['span']!=0
                b=differentiable(native,h) if use_grad else native(h)
                z=b+.02*unpack(dec.features(h,b,a,st,k)@weights())
                batch_loss=((z-y[idx,k]).square().mean((1,2,3,4))*panel[idx]).sum()/(9*len(x))
                loss=loss+batch_loss;total+=batch_loss.item()
                h=b.detach() if istrain and spec.get('behavior')=='native' else (z if spec['cross'] else z.detach())
                st=z-b
                if (k+1)%spec['span']==0 or k==8:
                    if istrain:loss.backward()
                    h=h.detach();st=st.detach();loss=0.
                counts[stage]+=len(idx)
            if istrain:counts['exposures']+=9*len(idx)
        if istrain:opt.step();counts['updates']+=1
        return total
    folder.mkdir(parents=True,exist_ok=True)
    for epoch in range(25):
        tr=run('train') if epoch else None
        with torch.no_grad():val=run('inner')
        curve.append(dict(epoch=epoch,train=tr,inner=val,gains=gains.detach().cpu().tolist()))
        if val<best:
            best=val;torch.save(dict(weights=weights().detach().cpu()),folder/'model.pt')
    torch.save(dict(weights=weights().detach().cpu()),folder/'terminal.pt')
    torch.cuda.synchronize()
    save(folder/'fit.json',dict(spec=spec,seed=seed,counts=counts,curve=curve,batch_native_calls=native.calls,
         trainable=16,seconds=time.perf_counter()-t0,peak_mib=torch.cuda.max_memory_allocated()/2**20,
         weight=digest(folder/'model.pt'),terminal=digest(folder/'terminal.pt')))

def invoke(action):
    check_frozen()
    for k,v in load(HERE/'protocol/compact-lock.json').items():assert digest(HERE/k)==v
    if action=='guard':return guard('A')
    node=load(HERE/'candidates/A/node.json')
    if node.get('reference'):return measure('A')
    spec=node['spec'];name=node['name'];folder=CACHE/'trials/A'/git('rev-parse','HEAD')
    scores=[]
    for seed in SEEDS:
        sub=folder/str(seed);fit_compact(seed,spec,sub)
        scores.append(evaluate_one('A','dev',name,spec,seed,sub/'dev',sub/'model.pt'))
    ref=load(HERE/'protocol/references.json')['A']
    out=dict(task='A',name=name,head=git('rev-parse','HEAD'),node=node,seeds=scores,reference=ref['reference'],
             **compare('A',summarize(scores),ref['dev']))
    save(folder/'measurement.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':invoke(sys.argv[1])

