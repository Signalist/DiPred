import argparse
import csv
import gzip
import hashlib
import json
import time
import numpy as np
import pandas as pd
import torch
from common import load
from state_data import UNIT,unpack
from fit_state import device,load_split,probability,restored,WEIGHTS
from ref_model import ReferenceNet,ROOT,ARMS,make_reference
FAMILIES=['direct','native','delay','persist','amplitude','simple','linear']
TRAIN=['direct','native','delay','persist']
SELECT=['direct','simple','amplitude']

def dataset(role):
    raw,base=load_split(role),load(role)
    assert raw['rows']==base['rows']
    x,b,y,v=tuple(t.cuda() for t in (raw['x'],raw['b'],raw['y'],base['base']))
    torch.testing.assert_close(y-v,base['e'].cuda(),atol=0,rtol=0)
    r=dict(direct=v,native=b,delay=torch.cat((x[:,:,-2:],b[:,:,:-2]),2),persist=x[:,:,-1:].expand_as(x))
    if role!='fit':
        simple=restored('simple_fit',42)
        stat=torch.load(WEIGHTS/'normalization.pt',map_location='cuda')
        with torch.no_grad():
            r['simple']=b+UNIT*torch.cat([unpack(simple((f.cuda()-stat['mean'])/stat['scale'])[0]) for f in raw['f'].split(8)])
        r.update(amplitude=x.mean(2,keepdim=True)+1.35*(b-x.mean(2,keepdim=True)),linear=raw['linear'].cuda())
    return dict(x=x,y=y,refs=r,rows=base['rows'])

def choose(data,ix,kind):
    vals=data['refs']
    if isinstance(kind,str):return vals[kind][ix]
    q=vals['direct'][ix].clone()
    for k,name in enumerate(TRAIN[1:],1):
        s=np.where(kind==k)[0]
        if len(s):q[s]=vals[name][ix[s]]
    return q

def fit_budget(seed,d,arm,steps,tag='',schedule='mixed'):
    tr,va=d
    rng=np.random.default_rng(seed)
    order=rng.choice(len(tr['x']),(steps,8),p=probability(tr['rows']))
    kind=np.random.default_rng(54331+seed).choice(4,(steps,8),p=[.40,.30,.15,.15])
    prob=torch.tensor(probability(va['rows']),device='cuda',dtype=torch.float)
    torch.manual_seed(seed); m=make_reference(arm,True).cuda().to(memory_format=torch.channels_last)
    if hasattr(m,'condition'):
        for data in (tr,va):
            if 'proxy_cache' not in data:
                fs=[m.condition(x) for x in data['x'].split(8)]
                data['proxy_cache']=[torch.cat(a) for a in zip(*fs)]
    def predict(data,ix,q):
        if hasattr(m,'from_cache'):
            return m.from_cache(data['x'][ix],q,[v[ix] for v in data['proxy_cache']])
        return m(data['x'][ix],q)
    def enc_grad():
        return next(m.hist.parameters()).grad.norm()
    opt=torch.optim.AdamW(m.parameters(),lr=.001)
    best=float('inf'); start=time.perf_counter(); log=[]
    path=ROOT/f'ref_{arm}_{seed}{tag}.pt'
    for j in range(steps+1):
        rec=dict(arm=arm,seed=seed,update=j,elapsed=time.perf_counter()-start)
        if j%100==0 or j==steps:
            with torch.no_grad():
                for k in SELECT:
                    pred=torch.cat([predict(va,slice(p,p+8),va['refs'][k][p:p+8]) for p in range(0,len(va['x']),8)])
                    leads=prob@(pred-va['y']).square().mean((1,3,4))
                    rec[k]=float(leads.mean());rec[k+'_first']=float(leads[0]);rec[k+'_late']=float(leads[-5:].mean())
                score=sum(rec[k] for k in SELECT)/len(SELECT)
                rec['source']=score
            if score<best:
                best=score
                temp=path.with_suffix('.tmp')
                torch.save(dict(weights=m.state_dict(),seed=seed,arm=arm,step=j,best=best,budget=steps,schedule=schedule),temp)
                temp.replace(path)
        if j<steps:
            if j==1600:
                for g in opt.param_groups:g['lr']=.0003
            ix=order[j];q=choose(tr,ix,'direct' if arm=='residual' or schedule=='direct' else kind[j])
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=predict(tr,ix,q)
                diff=((pred-tr['y'][ix])/UNIT).square()
                loss=diff.mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            grad=float(torch.nn.utils.clip_grad_norm_(m.parameters(),4))
            if j==1: assert enc_grad()>0
            rec.update(train=float(loss)*UNIT**2,grad=grad,grad_history=float(enc_grad()),
                       power=float((pred-q).detach().square().mean()),first=float(diff[:,:,0].detach().mean())*UNIT**2,
                       late=float(diff[:,:,-5:].detach().mean())*UNIT**2)
            opt.step()
        log.append(rec)
        if j%100==0 or j==steps:
            tmp=path.with_suffix('.csv.gz.tmp')
            with gzip.open(tmp,'wt',newline='') as f:
                writer=csv.DictWriter(f,list(dict.fromkeys(k for row in log for k in row)));writer.writeheader();writer.writerows(log)
            tmp.replace(path.with_suffix('.csv.gz'))
    print(arm,seed,best,'end',steps,'s',round(time.perf_counter()-start,1),flush=True)

def micro(tr):
    x=tr['x'][[0,-1]];q=tr['refs']['direct'][[0,-1]];y=tr['y'][[0,-1]]
    torch.manual_seed(42)
    m=ReferenceNet('response').cuda()
    init=float((m(x,q)-q).abs().max());assert init==0
    opt=torch.optim.AdamW(m.parameters(),lr=.001)
    rows=[]
    for j in range(121):
        loss=((m(x,q)-y)/UNIT).square().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        rows.append(dict(step=j,mse=float(loss)*UNIT**2,grad_hist=float(m.hist.weight.grad.norm()),grad_ref=float(m.q.weight.grad.norm())))
        if j<120:opt.step()
    qa=tr['refs']['native'][[0,-1]]
    with torch.no_grad():
        fm=m(x,(q+qa)/2);mid=(m(x,q)+m(x,qa))/2
        delta=float((fm-mid).abs().max())
        assert delta<2e-6 and rows[1]['grad_hist']>0 and rows[-1]['mse']<rows[0]['mse']
    pd.DataFrame(rows).to_csv(ROOT/'ref_micro.csv',index=False)
    (ROOT/'ref_micro.json').write_text(json.dumps(dict(initial_error=init,midpoint_max_error=delta))+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',default=['aug','response','residual','direct_y','history_y'])
    p.add_argument('--seeds',nargs='+',type=int,default=[42])
    p.add_argument('--steps',type=int,default=2400)
    p.add_argument('--tag',default='')
    p.add_argument('--micro',action='store_true')
    p.add_argument('--schedule',choices=('mixed','direct'),default='mixed')
    a=p.parse_args();device()
    tr,va=dataset('fit'),dataset('source_selection')
    print('loaded',len(tr['x']),len(va['x']),flush=True)
    if a.micro:micro(tr)
    for seed in a.seeds:
        for arm in a.arms:fit_budget(seed,(tr,va),arm,a.steps,a.tag,a.schedule)
