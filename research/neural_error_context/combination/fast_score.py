"""Complete matched fixed-combination results for source-validation and old data only."""
import argparse,gzip,json
import numpy as np
import pandas as pd
import torch
from combine_data import ROOT,NAMES,device,file_hash
from combine_score import batches,PHASES,metrics
from fast_issue import FastCombination
from extended_score import selection_batches

def freeze(tag,seeds):
    files=[ROOT/name for name in ('fast_issue.py','bank_twelve.py','combine_model.py','combine_data.py','combine_fit.py','dense_combine.py','weighted_twelve.py','scalar_counter.py','online_calibration.py','multi_combine.py')]
    files.extend([ROOT/tag/'online12.json',ROOT/f'scalar_{tag}.json',ROOT.parent/'spec_x_only_orig_42.pt'])
    if tag=='matched':files.extend([ROOT/f'dense_{kind}_42.pt' for kind in ('orig','stress')])
    else:files.append(ROOT/'dense_multi_42.pt')
    files.extend([ROOT/f'weighted12_{tag}_{s}.pt' for s in seeds])
    files.extend([ROOT.parent.parent/'transferable_residuals/reference/history_adapt/no_backtest_42.pt',ROOT.parent.parent/'transferable_residuals/reference/history_adapt/learned_risk_42.pt',ROOT/'combination_checks.json',ROOT/'combination_freeze.json'])
    for k in (6,11,12):
        parent=ROOT if tag=='matched' and k<12 else ROOT/tag
        files.extend([parent/f'combine_{n}{k}.json' for n in ('fforma','stack')])
    files.append((ROOT if tag=='matched' else ROOT/tag)/'combine_constants.json')
    if tag=='multi':
        files.extend([ROOT.parent/f'{role}_{typ}.json' for role in ('sim_fit','sim_validation') for typ in ('cache','lineage')])
    path=ROOT/('fast_'+tag+'_seeds'+'_'.join(map(str,seeds))+'_lock.json')
    result={str(p.relative_to(ROOT.parent.parent)):file_hash(p) for p in files}
    if path.exists():
        assert json.loads(path.read_text())['sha256']==result
    else:path.write_text(json.dumps(dict(sha256=result,seeds=seeds,scope='Uses source labels only; five old cohorts are recorded separately as development.'),indent=2)+'\n')
    return file_hash(path)

@torch.inference_mode()
def run(phase,model,tag):
    points=[];frames=[];itr=selection_batches() if phase=='sim_validation' else batches(phase)
    for x,b,v,y,rows,_ in itr:
        x,b,v,y=(q.cuda() for q in (x,b,v,y));pp=model(x,b,v)
        s,q=pp['spectral_history'],pp['BIV'];d=q-s
        alpha=((y-s)*d).flatten(1).sum(1)/d.square().flatten(1).sum(1).clamp_min(1e-25)
        pp['oracle_s_q_convex']=s+d*alpha.clamp(0,1)[:,None,None,None,None]
        bank=torch.stack([pp[k] for k in (*NAMES,'spectral_history')],2)
        minim=(bank-y[:,:,None]).square().mean((1,3,4,5)).argmin(1)
        pp['oracle12_window']=bank[torch.arange(len(bank),device=x.device),:,minim]
        for name,p in pp.items():
            a,labels,l=metrics(p,y,b,pp['H'])
            for row,z,lz in zip(rows,a,l):
                points.append(dict(**row,arm=name,**dict(zip(labels,z.tolist()))))
                frames.append(dict(**row,arm=name,**{f'f{i+1:02d}':v for i,v in enumerate(lz.tolist())}))
    prefix=ROOT/f'fast_{tag}_{phase}'
    df=pd.DataFrame(points);df.to_csv(f'{prefix}_windows.csv.gz',index=False)
    pd.DataFrame(frames).to_csv(f'{prefix}_leads.csv.gz',index=False)
    for filt,tab in [('unique',df[df.unique]),('registered',df)]:
        means=tab.groupby(['split','file','arm'])[list(labels)].mean().groupby(['split','arm']).mean().reset_index()
        means.to_csv(f'{prefix}_{filt}.csv',index=False)
    print(phase,len(points),'rows',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('tag',choices=['matched','multi']);ap.add_argument('roles',nargs='*');ap.add_argument('--seeds',type=int,nargs='+',default=[42]);arg=ap.parse_args()
    assert all(role in [*PHASES,'sim_validation'] for role in arg.roles)
    device();print('freeze',freeze(arg.tag,arg.seeds),flush=True)
    if arg.roles:
        model=FastCombination(arg.tag,arg.seeds)
        for role in arg.roles:run(role,model,arg.tag)
