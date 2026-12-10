"""Equal-original-file evaluation on the source split and five already-open cohorts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from combine_data import ROOT,TR,NAMES,device,file_hash,source
from combine_model import CombinationSuite,METHODS

PHASES=('source_selection','confirm','reserve','foil','settings','paired')


def batches(phase):
    if phase=='source_selection':
        x,b,v,y,ids=source(phase)
        for i in range(0,len(x),4):
            s=slice(i,i+4)
            rows=[dict(phase=phase,split='source_selection',file=a['file'],group=str(a['re']),origin=int(a['origin']),unique=True) for a in ids[s]]
            yield x[s],b[s],v[s],y[s],rows,{}
        return
    base=Path(os.environ.get('DIPRED_NEW_PANEL_CACHE','/tmp/dipred-transferable-residuals'))
    records=json.loads((TR/f'{phase}_cache.json').read_text())['records']
    line=pd.read_csv(TR/'field_file_lineage.csv').set_index(['phase','split','file']).unique_content_in_sequence
    for r in records:
        path=base/phase/r['cache']
        assert file_hash(path)==r['sha256']
        d=torch.load(path,map_location='cpu');raw=r['origins']
        keep=bool(line.loc[(phase,r['domain'],r['file'])])
        rows=[dict(phase=phase,split=r['domain'],file=r['file'],group=r['group'],origin=int(o),unique=keep) for o in raw]
        other={k:d[k] for k in ('simple','linear','fno') if k in d}
        yield d['x'],d['b'],d['v'],d['y'],rows,other


def metrics(p,y,b,h):
    dims=(1,2,3,4)
    err=p-y;leads=err.square().mean((1,3,4));mean=err.mean(2,keepdim=True)
    pc=p-p.mean(2,keepdim=True);yc=y-y.mean(2,keepdim=True)
    energy_p=pc.square().mean(dims);energy_y=yc.square().mean(dims)
    out=dict(mse=leads.mean(1),first=leads[:,0],early=leads[:,:5].mean(1),late=leads[:,-5:].mean(1),
             window_mean=mean.square().mean(dims),dynamic=(err-mean).square().mean(dims),
             lag1=err.diff(dim=2).square().mean(dims),lag4=(err[:,:,4:]-err[:,:,:-4]).square().mean(dims),
             fluct_energy=energy_p,fluct_corr=(pc*yc).mean(dims)/((energy_y*energy_p).sqrt()+1e-25))
    for name,base in [('b',b),('H',h)]:
        d=p-base
        out[f'dot_{name}']=(d*(y-base)).mean(dims)
        out[f'energy_{name}']=d.square().mean(dims)
    return torch.stack(list(out.values()),1).cpu().numpy(),tuple(out),leads.cpu().numpy()


def freeze():
    paths=list(ROOT.glob('combine_*[0-9].json'))+[ROOT/f for f in ('combine_constants.json','combine_model.py','combine_data.py','combine_fit.py','combination_cache.json','COMBINATION_PROTOCOL.md')]
    rec={'scope':'Source fitting and validation, before evaluating five previously used cohorts',
         'candidates':NAMES,'artifacts':{str(p.relative_to(ROOT)):file_hash(p) for p in paths},
         'frozen_dependencies':{}}
    for p in [TR/'reference/history_adapt/history.py',TR/'reference/history_adapt/readout_parts.py',TR/'reference/history_adapt/learned_risk_42.pt',TR/'mean/mean_model.py',*sorted((TR/'mean').glob('*biv_42*2250*'))]:
        rec['frozen_dependencies'][str(p.relative_to(TR))]=file_hash(p)
    path=ROOT/'combination_freeze.json'
    if path.is_file():
        assert json.loads(path.read_text())==json.loads(json.dumps(rec))
    else:path.write_text(json.dumps(rec,indent=2)+'\n')
    print('manifest',file_hash(path),flush=True)


@torch.inference_mode()
def run(phase):
    s=CombinationSuite();scores=[];leads=[];oracles=[]
    for x,b,v,y,rows,other in batches(phase):
        x,b,v,y=(z.cuda() for z in (x,b,v,y))
        preds=s.predict(x,b,v)
        preds.update({k:z.cuda() for k,z in other.items()})
        panel=torch.stack([preds[k] for k in NAMES],2)
        errs=(panel-y[:,:,None]).square().mean((1,3,4,5))
        for k in (6,11):
            best=errs[:,:k].argmin(1)
            preds[f'oracle{k}_window']=panel[torch.arange(len(x),device=x.device),:,best]
            for row,idx in zip(rows,best.tolist()):oracles.append(dict(**row,pool=k,chosen=NAMES[idx]))
        diff=preds['BIV']-preds['H'];dims=(1,2,3,4)
        beta=((y-preds['H'])*diff).sum(dims)/diff.square().sum(dims).clamp_min(1e-22)
        preds['oracle_H_BIV_convex']=preds['H']+diff*beta.clamp(0,1)[:,None,None,None,None]
        for arm,pred in preds.items():
            mat,names,l=metrics(pred,y,b,preds['H'])
            scores.extend({**r,'arm':arm,**dict(zip(names,vals.tolist()))} for r,vals in zip(rows,mat))
            leads.extend({**r,'arm':arm,**{f'f{ix+1:02d}':val for ix,val in enumerate(vals.tolist())}} for r,vals in zip(rows,l))
    prefix=ROOT/f'combo_{phase}'
    frame=pd.DataFrame(scores);frame.to_csv(f'{prefix}_windows.csv.gz',index=False)
    pd.DataFrame(leads).to_csv(f'{prefix}_leads.csv.gz',index=False)
    pd.DataFrame(oracles).to_csv(f'{prefix}_oracle.csv.gz',index=False)
    means=frame.groupby(['split','file','arm','unique'],sort=False)[list(names)].mean().reset_index()
    for key in ['registered','unique']:
        a=means if key=='registered' else means[means.unique]
        vals=a.groupby(['split','arm'],sort=False)[list(names)].mean().reset_index()
        count=a.groupby('split').file.nunique()
        vals['files']=vals.split.map(count)
        vals.to_csv(f'{prefix}_{key}.csv',index=False)
    print(phase,len(frame),len(means),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phases',nargs='*',default=list(PHASES),choices=PHASES)
    a=ap.parse_args();device();freeze()
    for phase in a.phases:run(phase)
