"""Twelve-expert neural convex control with the mixed-source signed field's exact training protocol."""
import argparse,csv,json,time
import numpy as np
import pandas as pd
import torch
from torch import nn
from weighted_twelve import prepare,DenseTwelve
from dense_combine import weights,gpu_slice,context
from combine_data import ROOT,device,file_hash
from bank_twelve import AugmentedLibrary

@torch.inference_mode()
def assess(net,tables):
    parts={};allrows=[]
    for role,d in tables.items():
        vals=[]
        for j in range(0,len(d['rows']),6):
            f,a,y=gpu_slice(d,slice(j,j+6));p=net(f.float(),a)
            vals.extend((p-y).square().flatten(1).mean(1).tolist())
        parts[role]=float(weights(d['rows'])@np.asarray(vals))
        allrows.extend(dict(**r,role=role,mse=e) for r,e in zip(d['rows'],vals))
    return np.mean(list(parts.values())),parts,allrows

def train(seed,steps=1500):
    device();roles=['fit','sim_fit']
    tr={r:prepare(r) for r in roles};va={r:prepare(r) for r in ('source_selection','sim_validation')}
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    ids={r:rng.choice(len(tr[r]['rows']),(steps,4),p=weights(tr[r]['rows'])) for r in roles}
    net=DenseTwelve().cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.0001);best=float('inf')
    dest=ROOT/f'exact12_multi_{seed}';start=time.perf_counter();selected=None
    with dest.with_suffix('.csv').open('w') as f:
        log=csv.writer(f);log.writerow(['update','mse','early','late','grad','source_selection','sim_validation','criterion','seconds'])
        for k in range(steps+1):
            vals={};crit=None
            if k%150==0 or k==steps:
                crit,vals,recs=assess(net,va)
                if crit<best:
                    best=crit;selected=k
                    tmp=dest.with_suffix('.tmp');torch.save(dict(weights=net.state_dict(),step=k,budget=steps,source=vals,criterion=crit,seed=seed),tmp);tmp.replace(dest.with_suffix('.pt'))
                    pd.DataFrame(recs).to_csv(str(dest)+'_source.csv.gz',index=False)
            if k==steps:
                log.writerow([k,None,None,None,None,vals['source_selection'],vals['sim_validation'],crit,time.perf_counter()-start]);break
            chunks=[gpu_slice(tr[r],ids[r][k]) for r in roles]
            ctx,arr,y=(torch.cat(z) for z in zip(*chunks))
            with torch.autocast('cuda',dtype=torch.bfloat16):
                p=net(ctx.float(),arr)
            errors=(p-y).square().mean((0,1,3,4));loss=errors.mean()/.02**2
            opt.zero_grad(set_to_none=True);loss.backward();gn=nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.param_groups[0]['lr']=.0008 if k<steps*2/3 else .0002;opt.step()
            log.writerow([k,float(errors.mean()),float(errors[:5].mean()),float(errors[-5:].mean()),float(gn),vals.get('source_selection'),vals.get('sim_validation'),crit,time.perf_counter()-start])
            if k%150==0:f.flush()
    path=dest.with_suffix('.pt')
    receipt=dict(seed=seed,budget=steps,selected=selected,score=best,data_per_step={'fit':4,'sim_fit':4},sha256=file_hash(path),seconds=time.perf_counter()-start,
                 source_weights='each domain/file/window equal, same .5/.5 across real original and simulation',
                 original_data=json.loads((ROOT/'combination_cache.json').read_text()),
                 simulation={r+'_'+f:file_hash(ROOT.parent/f'{r}_{f}.json') for r in ('sim_fit','sim_validation') for f in ('cache','lineage')},
                 source_implementation=file_hash(ROOT.parent/'signed/mixed_source/fit_mixed.py'),code=file_hash(ROOT/'exact_budget.py'))
    (ROOT/f'exact12_multi_{seed}_lock.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(seed,selected,best,receipt['sha256'],flush=True)

class ExactTwelve:
    def __init__(self,seed=42):
        self.lib=AugmentedLibrary();self.net=DenseTwelve().cuda().eval()
        self.net.load_state_dict(torch.load(ROOT/f'exact12_multi_{seed}.pt',map_location='cuda')['weights'])
    @torch.inference_mode()
    def __call__(self,x,b,v):
        arr,f,_=self.lib(x,b,v);return self.net(context(arr,f),arr)

class ExactFast:
    """Same single shared panel as FastCombination, with one additional dense loss-matched head."""
    def __new__(cls,seeds=(42,),extra_seeds=(42,)):
        from fast_issue import FastCombination
        base=FastCombination('multi',seeds=seeds)
        for seed in extra_seeds:
            n=DenseTwelve().cuda().eval()
            n.load_state_dict(torch.load(ROOT/f'exact12_multi_{seed}.pt',map_location='cuda')['weights'])
            k='exact12_'+str(seed);base.wide[k]=n;base.arms=(*base.arms,k)
        return base

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',type=int,nargs='+',default=[42]);a=ap.parse_args()
    for seed in a.seeds:train(seed)
