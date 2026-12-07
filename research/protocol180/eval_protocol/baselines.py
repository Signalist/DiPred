"""Build fair references before either independent controller run."""
import sys
import numpy as np
import pandas as pd
import torch
from ..train import *
from .engine import evaluate

def baseline_configs(task):
    cases={'native':config('native'),'legacy_patch':config('patch',transfer=True),
           'legacy_simple':config('simple',transfer=True),'simple':config('simple'),
           'direct':config('reg',memory=True),'patch':config('patch')}
    if task=='A':
        cases.update(simple_open=config('simple',False),direct_open=config('reg',False,memory=True))
    else:
        cases.update(no_memory=config('reg',memory=False),prefix_direct=config('reg',prefix=True))
    return cases

def run(task):
    setup(42);native=Native();normalizers={}
    for stage in ('train','inner'):
        normalizers[stage]=domain_errors(sample(task,stage,Zero(),native,True))
    refroot=CACHE/'baselines'/task
    save(refroot/'normalizers.json',normalizers)
    cases=baseline_configs(task)
    if task=='B':
        cases.update(simple_online=config('simple',lr_online=.0001),simple_slow=config('simple',lr_online=.00001))
    scores=[];seed_results=[]
    for name,cfg in cases.items():
        for seed in SEEDS:
            f=refroot/name/str(seed);path=f/'model.pt'
            if (f/'fit.json').exists():
                assert digest(path)==load(f/'fit.json')['checkpoint']
                net=restore(task,cfg,seed,path)
            elif cfg.get('lr_online'):
                parent=refroot/'simple'/str(seed)
                f.mkdir(parents=True,exist_ok=True)
                import shutil
                shutil.copyfile(parent/'model.pt',path)
                save(f/'fit.json',dict(parent=str(parent),checkpoint=digest(path),seed=seed,config=cfg,
                                       online='AdamW one gradient step per useful reveal'))
                net=restore(task,cfg,seed,path)
            else:
                net=fit(task,cfg,seed,f,normalizers)
            if not (f/'inner/cost.json').exists():
                evaluate(task,'inner',name,seed,net,f/'inner',writeback=cfg['writeback'])
            per=pd.read_csv(f/'inner/windows.csv.gz').groupby(['domain','file','start']).mse.mean().groupby('domain').mean()
            scores.append(dict(arm=name,seed=seed,**per.to_dict()))
            print(task,name,seed,per.to_dict(),flush=True)
    table=pd.DataFrame(scores)
    mean=table.groupby('arm')[list(DOMAINS)].mean()
    j=mean.div(mean.loc['native']).mean(1)
    lock=dict(task=task,reference=j.idxmin(),ranking=j.to_dict(),configs=cases,normalizers=normalizers,
              seeds=SEEDS,weights={f'{n}/{s}':digest(refroot/n/str(s)/'model.pt') for n in cases for s in SEEDS},
              source_commit='123d7fac5b19255ead0336127d5b8aa0683a6c93',episodes=digest(PROTOCOL/'episodes.json'))
    save(PROTOCOL/(task+'-reference.json'),lock)
    table.to_csv(PROTOCOL/(task+'-selection.csv'),index=False)
if __name__=='__main__':run(sys.argv[1])
