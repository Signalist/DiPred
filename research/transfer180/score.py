"""Every trial issues complete, causal blocks and independently verifies their physical scores."""
import json,sys,time
import numpy as np
import pandas as pd
from research.protocol180.eval_protocol.engine import evaluate
from research.protocol180.eval_protocol.search import verify_archive
from .registry import *

def evaluate_one(task,stage,name,spec,seed,folder,checkpoint=None,skip=None):
    setup(seed)
    net,route=build(task,spec,seed,checkpoint)
    torch.cuda.reset_peak_memory_stats()
    estimate=evaluate(task,stage,name,seed,net,folder,writeback=route,skip=skip)
    peak=torch.cuda.max_memory_allocated()/2**20
    checked=verify_archive(task,stage,folder,route,skip)
    np.testing.assert_allclose(estimate.sort_index(),checked.sort_index(),rtol=1e-10)
    df=pd.read_csv(folder/'windows.csv.gz')
    tail=df[df.k==8].groupby(['domain','file','start']).mse.mean().groupby(['domain','file']).mean().groupby('domain').mean()
    assert np.isfinite(checked).all() and np.isfinite(tail).all()
    row=dict(seed=seed,domain=checked.to_dict(),tail=tail.to_dict(),peak_mib=peak,
             receipt=digest(folder/'receipts.csv.gz'),metrics=digest(folder/'leads.npz'),cost=load(folder/'cost.json'))
    save(folder/'score.json',row)
    return row

def summarize(seeds):
    return {key:pd.DataFrame([r[key] for r in seeds]).mean().to_dict() for key in ['domain','tail']}

def compare(task,values,reference):
    ratios={d:values['domain'][d]/reference['domain'][d] for d in DOMAINS}
    mse=np.mean([values['domain'][d] for d in DOMAINS])
    absolute=mse/np.mean([reference['domain'][d] for d in DOMAINS])
    tail=np.mean([values['tail'][d] for d in DOMAINS])/np.mean([reference['tail'][d] for d in DOMAINS])
    j=float(np.mean(list(ratios.values())))
    gate=dict(finite=bool(np.isfinite([j,absolute,tail,*ratios.values()]).all()),
              domain=max(ratios.values())<=1.02,absolute=bool(absolute<=1.+1e-12),
              tail=bool(task=='B' or tail<=1.02),target=j<=.95)
    return dict(J=j,values=values,ratios=ratios,worst=max(ratios.values()),physical_mse=float(mse),
                absolute_ratio=float(absolute),tail_ratio=float(tail),gate=gate)

def baseline():
    from .online import calibrate
    for seed in SEEDS:
        if not (RESULTS/'baseline/B/calibrated'/str(seed)/'fit.json').exists():calibrate(seed)
    locks={}
    for task in 'AB':
        candidates=references(task);inner={};detail={}
        for name,spec in candidates.items():
            seeds=[]
            for seed in SEEDS:
                folder=CACHE/'baselines'/task/name/str(seed)/'inner'
                row=(load(folder/'score.json') if (folder/'score.json').exists() else
                     evaluate_one(task,'inner',name,spec,seed,folder))
                seeds.append(row)
            inner[name]=summarize(seeds);detail[name]=seeds
            print(task,name,inner[name]['domain'],flush=True)
        ranked={n:compare(task,v,inner['native'])['J'] for n,v in inner.items()}
        ref=min(ranked,key=ranked.get);seeds=[]
        for seed in SEEDS:
            folder=CACHE/'baselines'/task/ref/str(seed)/'dev'
            seeds.append(evaluate_one(task,'dev',ref,candidates[ref],seed,folder))
        locks[task]=dict(reference=ref,spec=candidates[ref],dev=summarize(seeds),inner=inner,rank=ranked)
        save(RESULTS/'baselines'/f'{task}.json',detail)
    save(HERE/'protocol/references.json',locks)

def check_frozen():
    for key,val in load(HERE/'protocol/freeze.json').items():
        if digest(ROOT/key)!=val:raise RuntimeError('Frozen contract differs: '+key)

def measure(task):
    check_frozen();lock=load(HERE/'protocol/references.json')[task]
    node=load(HERE/'candidates'/task/'node.json')
    base=node.get('reference') is True
    spec=lock['spec'] if base else node['spec']
    name=lock['reference'] if base else node['name']
    folder=CACHE/'trials'/task/git('rev-parse','HEAD')
    results=[]
    for seed in SEEDS:
        slot=folder/str(seed)
        if not base:train(task,spec,seed,slot)
        results.append(evaluate_one(task,'dev',name,spec,seed,slot/'dev',None if base else slot/'model.pt'))
    output=dict(task=task,name=name,head=git('rev-parse','HEAD'),node=node,seeds=results,
                reference=lock['reference'],**compare(task,summarize(results),lock['dev']))
    save(folder/'measurement.json',output)
    print(json.dumps(output),flush=True)

def guard(task):
    check_frozen();f=CACHE/'trials'/task/git('rev-parse','HEAD')
    r=load(f/'measurement.json');gate=r['gate']
    if r['node'].get('reference'):
        assert abs(r['J']-1)<1e-10 and max(r['ratios'].values())<1+1e-10
    else:assert all(gate.values()),gate
    print(json.dumps(dict(J=r['J'],gate=gate,passed=True)))

if __name__=='__main__':
    if sys.argv[1]=='baselines':baseline()
    else:(measure if sys.argv[1]=='measure' else guard)(sys.argv[2])
