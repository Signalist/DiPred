"""Evaluate first crossing time, including false alarms and right-censored events."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from fit_state import device
from fit_wave import data
from wave_model import ROOT,restore
from driven import SPEEDS,coherence,move
from records import records

def bounds(x,floor):
    mean=x.mean(2,keepdim=True)
    spread=(x-mean).square().mean(2,keepdim=True).sqrt()
    return mean,torch.maximum(.25*spread,floor)

def first_cross(field,sign,band):
    hit=field*sign < -band
    leads=torch.arange(1,field.size(2)+1,device=field.device).view(1,1,-1,1,1)
    return torch.where(hit,leads,field.size(2)+1).min(2).values

def counts(time,true,valid,t):
    # Missing events use t+1. Two missing events cannot be a timely hit.
    detected=time<=t
    exists=true<=t
    eligible=valid.squeeze(2)
    def count(mask):
        return (mask & eligible).sum((1,2,3))
    both=detected&exists
    return dict(eligible=count(torch.ones_like(both)),true_events=count(exists),
                alarms=count(detected),timely=count(both&((time-true).abs()<=1)),
                both=count(both),exact=count(both&(time==true)),
                time_abs=((time-true).abs()*both*eligible).sum((1,2,3)),
                censored_time_abs=((time-true).abs()*eligible).sum((1,2,3)))

def conditional_clock(x,y,floor):
    mean,band=bounds(x,floor)
    anchor=x[:,:,-1:]-mean
    true=first_cross(y-mean,anchor.sign(),band)
    # Training-only constant crossing time by component, anchor sign and local strength.
    levels=(anchor.abs()/band).clamp(max=5).long().squeeze(2)
    valid=(anchor.abs()>=band).squeeze(2)
    table=torch.zeros(2,2,6,device=x.device,dtype=torch.long)
    for c in range(2):
        for sign in (0,1):
            for k in range(6):
                mask=valid[:,c] & ((anchor[:,c,0]>0)==bool(sign)) & (levels[:,c]==k)
                vals=true[:,c][mask]
                if len(vals):
                    hist=torch.bincount(vals,minlength=y.size(2)+2)
                    # Pick the best +/-1 hit time, or do not announce an event if most are censored.
                    mass=torch.nn.functional.conv1d(hist[1:-1].float()[None,None],torch.ones(1,1,3,device=x.device),padding=1).flatten()
                    table[c,sign,k]=mass.argmax()+1 if hist[-1]<len(vals)/2 else y.size(2)+1
    return table

def summarize(task,windows):
    keys=['split','arm','file','seed']
    columns=['mse','first','early','late','dynamic','eligible','true_events','alarms','timely','both','exact','time_abs','censored_time_abs']
    file=windows.groupby(keys)[columns].mean().groupby(keys[:-1]).mean()
    def ratios(df):
        return df.assign(f1=2*df.timely/(df.true_events+df.alarms).clip(lower=1),
            recall=df.timely/df.true_events.clip(lower=1),precision=df.timely/df.alarms.clip(lower=1),
            exact_recall=df.exact/df.true_events.clip(lower=1),frequency=df.true_events/df.eligible,
            conditional_mae=df.time_abs/df.both.replace(0,np.nan),
            censored_mae=df.censored_time_abs/df.eligible)
    file=ratios(file)
    file.to_csv(ROOT/f'{task}_trajectories.csv')
    mean=file.groupby(['split','arm']).mean()
    mean.to_csv(ROOT/f'{task}_means.csv')
    pairs=[]
    for role,part in file.groupby(level='split'):
        pivot=part.droplevel('split').unstack('arm').sort_index()
        rng=np.random.default_rng(281)
        draw=rng.integers(len(pivot),size=(5000,len(pivot)))
        for ref in ('fixed','global','envelope','direct','native','simple','parent_moving','clock'):
            if ref not in pivot.columns.get_level_values('arm'): continue
            for metric in ('mse','f1','censored_mae'):
                a,b=(pivot[metric][s].to_numpy() for s in ('local',ref))
                if not np.isfinite(b).all(): continue
                def compare(a,b):
                    return 100*(1-a/b) if metric=='mse' else (100 if metric=='f1' else 1)*(a-b)
                samples=compare(a[draw].mean(1),b[draw].mean(1))
                pairs.append(dict(split=role,reference=ref,metric=metric,estimate=compare(a.mean(),b.mean()),
                           low=np.percentile(samples,2.5),high=np.percentile(samples,97.5),n=len(a)))
    pd.DataFrame(pairs).to_csv(ROOT/f'{task}_pairs.csv',index=False)

@torch.inference_mode()
def evaluate(task,seeds):
    device()
    train,y,_=data('fit',task)
    x=train[0]
    fluct=(x-x.mean(2,keepdim=True))[:,:,::2,::2,::2].abs()
    floor=torch.stack([fluct[:,c].median() for c in range(2)])[None,:,None,None,None]*.25
    clock=conditional_clock(x,y,floor) if task=='prefix' else None
    (ROOT/f'{task}_band.json').write_text(json.dumps(floor.flatten().tolist())+'\n')
    del train,x,y,fluct
    models={(a,s):restore(task,a,s) for s in seeds for a in ('local','global','fixed','envelope')}
    windows,frames=[],[]
    for role in ('source_selection','development','historical'):
        inp,y,rows=data(role,task)
        if task=='future':
            from signed_model import features,load_net
            cache=records(role)
            old=[load_net('moving_phase',seed) for seed in seeds]
        for start in range(0,len(y),8):
            ix=slice(start,start+8)
            batch=[v[ix] for v in inp]
            x=batch[0]
            target=y[ix]
            t=target.size(2)
            mean,band=bounds(x,floor)
            reference=mean if task=='prefix' else batch[-1]
            anchor=x[:,:,-1:]-reference[:,:,:1]
            sign=anchor.sign()
            valid=anchor.abs()>=band
            true=first_cross(target-reference,sign,band)
            preds={(arm,seed):net(*batch) for (arm,seed),net in models.items()}
            preds['local_reset',42]=models['local',42](*batch,intervention='fixed')
            preds['local_uniform',42]=models['local',42](*batch,intervention='global')
            if task=='prefix':
                h=x-mean
                speed=x.new_tensor(SPEEDS)[coherence(h).argmax(1)]
                delta=speed[:,None]*torch.arange(1,t+1,device=x.device)[None]
                preds.update({('persistence',0):x[:,:,-1:].expand_as(target),
                              ('rigid',0):mean+move(h[:,:,-1:].expand_as(target),delta)})
            else:
                preds.update({('native',0):batch[1],('direct',0):batch[2],('simple',42):cache['simple'][ix].cuda()})
                feat=features(cache['pixel_features'][ix].cuda(),batch[1],batch[2],'moving_phase')
                for seed,(net,scale) in zip(seeds,old):
                    preds['parent_moving',seed]=batch[2]+net(feat/scale)
            for (arm,seed),pred in preds.items():
                err=pred-target
                mse=err.square().mean((1,3,4))
                predtime=first_cross(pred-reference,sign,band)
                scores=counts(predtime,true,valid,t)
                scores.update(mse=mse.mean(1),first=mse[:,0],early=mse[:,:5].mean(1),late=mse[:,-5:].mean(1),
                              dynamic=(err-err.mean(2,keepdim=True)).square().mean((1,2,3,4)))
                if role=='source_selection' and start==0 and arm=='local' and seed==42:
                    # Choose an interior streamwise cell by observed variance only.
                    r,c=np.unravel_index(x[0,0,:,4:-4,4:-4].var(0).argmax().item(),(24,56))
                    r,c=r+4,c+4
                    ref=reference.expand_as(target)
                    pd.DataFrame(dict(lead=range(1,t+1),file=rows[0]['file'],origin=rows[0]['origin'],y=r,x=c,
                        reference=ref[0,0,:,r,c].cpu(),truth=target[0,0,:,r,c].cpu(),
                        predicted=pred[0,0,:,r,c].cpu(),band=band[0,0,0,r,c].item(),anchor=anchor[0,0,0,r,c].item())).to_csv(ROOT/f'{task}_case.csv',index=False)
                vals=torch.stack(list(scores.values()),1).cpu().numpy()
                for row,seq,v in zip(rows[ix],mse.cpu().numpy(),vals):
                    meta=dict(split=role,**row,arm=arm,seed=seed)
                    windows.append(dict(**meta,**dict(zip(scores,v))))
                    frames.extend(dict(**meta,lead=j+1,mse=m) for j,m in enumerate(seq))
            if clock is not None:
                c=torch.arange(2,device=x.device)[None,:,None,None]
                times=clock[c,(anchor.squeeze(2)>0).long(),(anchor.abs()/band).long().squeeze(2).clamp(max=5)]
                stats=counts(times,true,valid,t)
                for row,v in zip(rows[ix],torch.stack(list(stats.values()),1).cpu().numpy()):
                    windows.append(dict(split=role,**row,arm='clock',seed=0,**dict(zip(stats,v))))
    w=pd.DataFrame(windows)
    w.to_csv(ROOT/f'{task}_windows.csv.gz',index=False)
    pd.DataFrame(frames).to_csv(ROOT/f'{task}_frames.csv.gz',index=False)
    summarize(task,w)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['prefix','future'])
    p.add_argument('--seeds',type=int,nargs='+',default=[42,7,109])
    a=p.parse_args()
    evaluate(a.task,a.seeds)
