"""Independent direct physical-field replay using only named source validation roles."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from mix import HERE, REV, ReverseMix, dirs
from issued import bundle, LABELS
from issue_reverse import ARMS, ORDINARY, read
from ordinary import net as ordinary_net
ORDINARY=tuple(sorted(set(ORDINARY)|{'hist_affine'}))
ARMS=tuple(sorted(set(ARMS)|{'hist_affine'}))
from train_repair import kind, load_reverse
from observer_field import prepared, output, untile
from fit_state import device

ALLOWED = ('source_selection', 'sim_validation', 'valid')
INFO = ['role','domain','file','origin','rate','member']
METRICS = ('mse','mean_error','dynamic','delta1','delta4','first','early5','late5','true_wave','prediction_wave','cross_wave','correction_energy','alignment')

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for a in iter(lambda:f.read(4<<20),b''): h.update(a)
    return h.hexdigest()

def metrics(pred,y,ff):
    err=pred-y
    avg=lambda a:a.flatten(1).mean(1)
    de=err-err.mean(2,True)
    yt=y-y.mean(2,True)
    yp=pred-pred.mean(2,True)
    corr=pred-ff
    scores=[avg(err.square()),avg(err.mean(2).square()),avg(de.square()),avg((err[:,:,1:]-err[:,:,:-1]).square()),
            avg((err[:,:,4:]-err[:,:,:-4]).square()),avg(err[:,:,0].square()),avg(err[:,:,:5].square()),
            avg(err[:,:,-5:].square()),avg(yt.square()),avg(yp.square()),avg(yp*yt),avg(corr.square()),avg(corr*(y-ff))]
    per=err.square().mean((1,3,4))
    return torch.stack(scores,1).cpu().numpy(),per.cpu().numpy()

@torch.no_grad()
def run(track,old=False):
    device();torch.set_num_threads(1);rev=load_reverse(track)
    models={}; manifest={}; logs=[]; points=[]; api_checks=[]
    for arm in ARMS:
        for seed in (42,7,109):
            name=f'{track}_{arm}_{seed}_1200'
            curve=REV/(name+'_curve.csv')
            if not curve.exists():continue
            log=pd.read_csv(curve);step='update' if 'update' in log else 'step'
            if len(log)!=1201 or int(log[step].max())!=1200:continue
            pack=torch.load(REV/(name+'.pt'),map_location='cpu')
            vcol='criterion' if 'criterion' in log else 'validation'
            assert int(log.loc[log[vcol].idxmin(),step])==pack['selected']
            if arm=='hist_affine':
                model=ordinary_net(arm).cuda().eval();model.load_state_dict(pack['weights']);models[arm,seed]=model.requires_grad_(False)
            else:models[arm,seed]=read(track,arm,seed)
            manifest[f'{arm}/{seed}']={'weight':sha(REV/(name+'.pt')),'step':pack['selected'],'budget':1200,
                                         'criterion':float(log[vcol].min()),'parameters':sum(p.numel() for p in models[arm,seed].parameters())}
    mixes={k:ReverseMix(track,k) for k in ('global','logit','ridge')}
    for k,m in mixes.items():manifest[k]={'weight':sha(HERE/f'{track}_{k}.pt'),'criterion':float(m.pack['criterion'])}
    manifest['reverse_observer']={'weight':sha(REV/f'reverse_{track}.pt'),'parameters':sum(p.numel() for p in rev.parameters())}
    roles=('well_confirmation','well_replication','convection','seoul') if old else ALLOWED
    for role in roles:
        pack=bundle(role);xx,zz,yy=pack['data']
        for i in range(0,len(xx),4):
            sl=slice(i,i+4)
            x,z,y=(t[sl].cuda() for t in (xx,zz,yy))
            ff=z[:,:,0];pred={}
            for k,label in enumerate(LABELS):pred[label,0]=z[:,:,k]
            for mode in sorted(set(kind(a) for a,s in models if a not in ORDINARY)|{'signed'}):
                f,p,b=prepared(x,z,rev,mode)
                for (a,s),model in models.items():
                    if a not in ORDINARY and kind(a)==mode:pred[a,s]=output(model,f,p,b)
                if mode=='signed':
                    d=dirs(z)
                    for m,net in mixes.items():
                        val=ff+untile((net.coeff(f)[...,None]*d).sum(-2))
                        if i==0:
                            api=net.from_fields(x,z)
                            diff=(api-val).flatten(1)
                            rel=diff.square().mean(1).sqrt()/val.flatten(1).square().mean(1).sqrt().clamp_min(1e-10)
                            assert float(rel.max())<2e-6,(role,m,float(rel.max()))
                            api_checks.append(dict(role=role,method=m,max_abs=float(diff.abs().max()),max_relative_rms=float(rel.max())))
                        pred[m,42]=val
            for (arm,s),model in models.items():
                if arm in ORDINARY:pred[arm,s]=model(x,z)
            vals=[];lead=[]
            for k,u in pred.items():
                vec,per=metrics(u,y,ff);vals.append(vec);lead.append(per)
            meta=pd.DataFrame(pack['rows'][sl]).assign(role=role)
            for j,(arm,s) in enumerate(pred):
                pre=meta.assign(arm=arm,seed=s,track=track)
                logs.append(pd.concat([pre.reset_index(drop=True),pd.DataFrame(vals[j],columns=METRICS)],axis=1))
                points.append(pd.concat([pre.reset_index(drop=True),pd.DataFrame(lead[j],columns=[f'lead_{i+1:02}' for i in range(20)])],axis=1))
        print(track,role,len(xx),len(pred),flush=True)
    if old:
        pd.concat(logs,ignore_index=True).to_csv(HERE/f'{track}_development_windows.csv.gz',index=False)
        pd.concat(points,ignore_index=True).to_csv(HERE/f'{track}_development_leads.csv.gz',index=False)
        return
    pd.DataFrame(api_checks).to_csv(HERE/f'{track}_api_checks.csv',index=False)
    tab=pd.concat(logs,ignore_index=True);lead=pd.concat(points,ignore_index=True)
    tab.to_csv(HERE/f'{track}_replay_windows.csv.gz',index=False)
    lead.to_csv(HERE/f'{track}_replay_leads.csv.gz',index=False)
    rows=[]
    for (a,s),group in tab.groupby(['arm','seed']):
        if (a,s) in models:rec=REV/f'{track}_{a}_{s}_1200_windows.csv.gz'
        elif a in mixes:rec=HERE/f'{track}_{a}_windows.csv.gz'
        else:continue
        src=pd.read_csv(rec);case=group[group.role.isin(src.role)]
        for d in (case,src):
            if 'member' not in d:d['member']=-1
        left=case[INFO+['mse']].copy();right=src[INFO+['mse']].copy()
        for d in (left,right):d['member']=d.member.fillna(-1)
        compare=left.merge(right,on=INFO,suffixes=('_replay','_reported'),validate='one_to_one')
        assert len(compare)==len(left)==len(right)
        abs_err=(compare.mse_replay-compare.mse_reported).abs()
        rel=abs_err/compare.mse_reported.clip(lower=1e-12)
        rows.append(dict(arm=a,seed=s,windows=len(compare),max_abs=abs_err.max(),max_rel=rel.max(),mean_rel=rel.mean()))
        # The environment forces TF32 matmul. These deploy-batch discrepancies are recorded,
        # while receipt.py checks arithmetic in the training validation batch shapes.
    pd.DataFrame(rows).to_csv(HERE/f'{track}_receipt_check.csv',index=False)
    (HERE/f'{track}_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('track',choices=('wake','expanded'));ap.add_argument('--old',action='store_true');cfg=ap.parse_args();t=time.monotonic();run(cfg.track,cfg.old);print('seconds',time.monotonic()-t)
