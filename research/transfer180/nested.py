"""An exactly nested cumulative learner: only two physical-channel step sizes can change."""
import json,sys,time
import torch
from .online import Online, records, evolve, expand, objective
from .score import *

def fit_rates(seed,spec,folder):
    setup(seed);t0=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    head=Online(seed,'cum');a=torch.nn.Parameter(torch.zeros(2,1,1,device='cuda'))
    opt=torch.optim.Adam([a],lr=.04)
    cache={s:records(seed,s) for s in ('train','inner')}
    def losses(stage,idx,rate,mode,all_blocks=False):
        g,r,v=[z[idx] for z in cache[stage]];theta=head.base;history=[]
        errs=[objective(g[:,0],r[:,0],v[:,0],theta)] if all_blocks else []
        for k in range(8):
            history.append((g[:,k],r[:,k]));theta=evolve(history,'cum',head.base,theta,head.prior,rate,1.)
            j=k if mode=='support' else k+1
            errs.append(objective(g[:,j],r[:,j],v[:,j],theta))
        return torch.stack(errs,1).mean((1,2,3))
    denominators={}
    for stage in cache:
        ids=episodes(stage);errors=losses(stage,slice(None),.5,'next',True)
        mean={d:errors[[i for i,x in enumerate(ids) if x['domain']==d]].mean().item() for d in DOMAINS}
        denominators[stage]=errors.new_tensor([mean[x['domain']] for x in ids])
    curve=[];best=float('inf');folder.mkdir(parents=True,exist_ok=True)
    for epoch in range(61):
        if epoch:
            for idx in torch.randperm(len(denominators['train']),device='cuda').split(9):
                risk=(losses('train',idx,expand(a),spec['objective'])/denominators['train'][idx]).mean()
                opt.zero_grad(set_to_none=True);risk.backward();opt.step()
        if epoch%5==0:
            with torch.no_grad():
                val=(losses('inner',slice(None),expand(a),'next',True)/denominators['inner']).mean().item()
                curve.append(dict(epoch=epoch,inner_J=val,rate=a.sigmoid().flatten().tolist()))
                if epoch==0:assert abs(val-1)<1e-5
                if val<best:
                    best=val
                    # float32 sigmoid(40) equals one, reproducing cumulative retention exactly.
                    torch.save(dict(lr=a.detach().cpu(),retention=torch.full((1,1,1),40.)),folder/'model.pt')
    torch.cuda.synchronize()
    save(folder/'fit.json',dict(spec=spec,curve=curve,seed=seed,seconds=time.perf_counter()-t0,
         peak_mib=torch.cuda.max_memory_allocated()/2**20,updates=240,query_blocks=60*36*8,
         extra_native_calls=0,shared_projection_calls=486,trainable=2,weight=digest(folder/'model.pt')))

def main(action):
    check_frozen()
    for n,h in load(HERE/'protocol/nested-lock.json').items():assert digest(HERE/n)==h
    if action=='guard':return guard('B')
    node=load(HERE/'candidates/B/node.json')
    if node.get('reference'):return measure('B')
    spec=node['spec'];name=node['name'];folder=CACHE/'trials/B'/git('rev-parse','HEAD');scores=[]
    for seed in SEEDS:
        sub=folder/str(seed);fit_rates(seed,spec,sub)
        scores.append(evaluate_one('B','dev',name,spec,seed,sub/'dev',sub/'model.pt'))
    ref=load(HERE/'protocol/references.json')['B']
    out=dict(task='B',name=name,head=git('rev-parse','HEAD'),node=node,seeds=scores,reference=ref['reference'],
             **compare('B',summarize(scores),ref['dev']))
    save(folder/'measurement.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main(sys.argv[1])
