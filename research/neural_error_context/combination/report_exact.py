"""Synchronized source and five opened-cohort evaluation of the strictly matched neural heads."""
import argparse
import json
import sys
import torch
import pandas as pd
from bank_twelve import AugmentedLibrary
from weighted_twelve import DenseTwelve
from dense_combine import context
from combine_data import ROOT,device,file_hash
from combine_score import PHASES,batches,metrics
from extended_score import selection_batches

def heads(seeds):
    nets={}
    for s in seeds:
        for name,pat in [('exact12',f'exact12_multi_{s}.pt'),('normalized12',f'weighted12_multi_{s}.pt')]:
            p=ROOT/pat
            if p.is_file():
                n=DenseTwelve().cuda().eval();n.load_state_dict(torch.load(p,map_location='cuda')['weights']);nets[f'{name}_{s}']=n
    return nets

@torch.inference_mode()
def score(roles,seeds,tag):
    lib=AugmentedLibrary();nets=heads(seeds)
    paths=ROOT.parent/'signed'/'mixed_source'
    sys.path.insert(0,str(paths));sys.path.insert(1,str(paths.parent))
    from field import MixedField
    cand={};artifacts={}
    for s0 in seeds:
        for family in ['exact12','weighted12']:
            p=ROOT/f'{family}_multi_{s0}.pt'
            if p.exists():artifacts[str(p.relative_to(ROOT.parent))]=file_hash(p)
    for arm in ('signed','blend','raw','generic','xonly','square'):
        for seed in seeds:
            p=paths/f'mixed_{arm}_{seed}_1500.pt'
            log=p.with_name(p.stem+'_curve.csv')
            if p.is_file() and log.is_file() and pd.read_csv(log,usecols=['update'])['update'].max()==1500:
                artifacts[str(p.relative_to(ROOT.parent))]=file_hash(p)
                n=MixedField(arm).cuda().eval();n.load_state_dict(torch.load(p,map_location='cuda')['weights']);cand[f'A_{arm}_{seed}']=n
    (ROOT/f'exact_{tag}_scored.json').write_text(json.dumps(dict(weights=artifacts,all_foreign_runs_completed=True),indent=2)+'\n')
    for role in roles:
        points=[];frames=[]
        for x,b,v,y,rows,_ in (selection_batches() if role=='sim_validation' else batches(role)):
            x,b,v,y=(q.cuda() for q in (x,b,v,y))
            arr,f,_=lib(x,b,v);inp=context(arr,f);h,e,q,s=(arr[:,:,i] for i in (8,9,10,11))
            pred={'BIV':q,'S':s,'H':h,'empirical':e,'native':b}
            pred.update({key:m(inp,arr) for key,m in nets.items()})
            pred.update({key:m(x,q,h,e,s) for key,m in cand.items()})
            for name,p in pred.items():
                a,metrics_names,l=metrics(p,y,b,h)
                for row,z,lead in zip(rows,a,l):
                    points.append(dict(**row,arm=name,**dict(zip(metrics_names,z.tolist()))))
                    frames.append(dict(**row,arm=name,**{f'f{k+1:02d}':value for k,value in enumerate(lead.tolist())}))
        prefix=ROOT/f'exact_{tag}_{role}'
        df=pd.DataFrame(points);df.to_csv(f'{prefix}_windows.csv.gz',index=False);pd.DataFrame(frames).to_csv(f'{prefix}_leads.csv.gz',index=False)
        summary=df[df.unique].groupby(['split','file','arm'])[list(metrics_names)].mean().groupby(['split','arm']).mean().reset_index()
        summary.to_csv(f'{prefix}_unique.csv',index=False);print(role,len(points),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('roles',nargs='+',choices=[*PHASES,'sim_validation']);p.add_argument('--seeds',nargs='+',type=int,default=[42]);a=p.parse_args();device();score(a.roles,a.seeds,a.tag)
