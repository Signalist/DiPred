"""Privileged reference labels and signed-error diagnostics, separate from inference."""
import json
import numpy as np
import pandas as pd
import torch
from fit_state import device,probability
from evaluate import metrics
from evaluate_source import selection
from source_model import AGES,coefficients,transported,speeds
from driven import move,motion_context,SPEEDS
from state_data import UNIT
from signed_model import ROOT,features,load_net
from records import records

ROLES=['source_selection','development','historical','cal5025','cal19050']
DIMS=(1,3,4)
def sign_control(e,w):
    # Separate component, lead and streamwise half. Maximize true-energy-weighted hit.
    a=e.reshape(len(e),2,20,32,2,32)
    return ((a.sign()*a.square()).mean((3,5))*w[:,None,None,None]).sum(0).sign()[None,:,:,None,:,None].expand(1,2,20,32,2,32).reshape(1,2,20,32,64)

def ref_roll(q,speed):
    states=[]
    for t in range(20):
        cur=q[:,:,t:t+1]
        for age,w in zip(AGES,coefficients_cached):
            if age<=t:
                cur=cur+w*move(states[t-age],speed[:,None]*age)
        states.append(cur)
    return torch.cat(states,2)

def covariates(px):
    h=px[:,:,0,:].reshape(-1,2,32,64,20).permute(0,1,4,2,3)
    scores=motion_context(px)[:,:len(SPEEDS)]
    var=h.square().mean((1,2,3))
    cors=torch.stack([(h[...,:-k]*h[...,k:]).mean((1,2,3,4))/(h[...,:-k].square().mean((1,2,3,4))*h[...,k:].square().mean((1,2,3,4))).clamp_min(1e-20).sqrt() for k in range(1,17)],1)
    lag=torch.arange(1,17,device=h.device)[None].expand_as(cors)
    scale=torch.where(cors<np.exp(-1),lag,torch.full_like(lag,17)).min(1).values
    return torch.stack((speeds(px),scores.max(1).values,scale,var[:,[0,1,2,3,60,61,62,63]].sum(1)/var.sum(1)),1)

def field_measures(d,e,hist,baseline,threshold):
    power=e.square().mean(DIMS)
    energy=d.square().mean(DIMS)
    alignment=2*(d*e).mean(DIMS)
    def signrate(a,b):
        hit=(a*b>0).float()+.5*(a*b==0).float()
        weight=b.square()*(b.abs()>threshold)
        return (hit*weight).sum(DIMS)/weight.sum(DIMS).clamp_min(1e-20)
    hot=selection(e.square().sum(1))
    chosen=selection(d.square().sum(1))
    past=selection(hist.square().mean(2).sum(1))[:,None]
    data=dict(error_power=power,energy=energy,alignment=alignment,net=alignment-energy,
              mse=(e-d).square().mean(DIMS),cos=alignment/2/(power*energy).clamp_min(1e-30).sqrt(),
              sign=signrate(d,e),prior_sign=signrate(baseline,e),hot=(hot*chosen).sum(-1)/hot.sum(-1),
              variance_hot=(hot*past).sum(-1)/hot.sum(-1),
              top_energy=(hot*e.square().sum(1).flatten(-2)).sum(-1)/e.square().sum(1).flatten(-2).sum(-1))
    # Score both endpoints of a four-lead sign change at the same physical grid cell.
    old,now=e[:,:,:-4],e[:,:,4:]
    eligible=(old.abs()>threshold)&(now.abs()>threshold)
    flip=eligible&(old*now<0)
    event_weight=torch.minimum(old.square(),now.square())*flip
    def pair_score(a):
        return (((a[:,:,:-4]*old>0)&(a[:,:,4:]*now>0))*event_weight).mean(DIMS)
    for name,num in [('flip_weight',event_weight.mean(DIMS)),('flip_correct',pair_score(d)),
                     ('flip_prior',pair_score(baseline.expand_as(e))),('flip_fraction',flip.float().mean(DIMS))]:
        data[name]=torch.cat((torch.zeros_like(power[:,:4]),num),1)
    for name,ix in [('up',slice(0,32)),('down',slice(32,64))]:
        a,b=d[...,ix],e[...,ix]
        data[name+'_net']=((2*b-a)*a).mean(DIMS)
        data[name+'_mse0']=b.square().mean(DIMS)
        data[name+'_sign']=signrate(a,b)
    return data

def rows_for(series,rows,meta):
    arr=torch.stack(list(series.values()),-1).cpu().numpy()
    return [dict(**meta,**r,lead=i+1,**dict(zip(series,vals))) for r,seq in zip(rows,arr) for i,vals in enumerate(seq)]

@torch.inference_mode()
def main():
    global coefficients_cached
    device()
    coefficients_cached=coefficients()
    fit=records('fit')
    w=torch.tensor(probability(fit['rows']),device='cuda',dtype=torch.float32)
    dirs,thresholds={},{}
    cov=[]
    def append_cov(px,rows,role):
        arr=covariates(px).cpu().numpy()
        cov.extend(dict(split=role,**r,**dict(zip(['speed','coherence','corr_length','edge_share'],v))) for r,v in zip(rows,arr))
    for target in ['raw','e','q']:
        blocks=[]
        for k in range(0,len(w),12):
            ix=slice(k,k+12)
            e=(fit['truth'][ix]-fit['native' if target=='raw' else 'direct'][ix]).cuda()
            px=fit['pixel_features'][ix].cuda()
            if target=='q':
                e=e-transported(e,speeds(px),coefficients_cached)
                append_cov(px,fit['rows'][ix],'fit')
            blocks.append(e)
        e=torch.cat(blocks)
        dirs[target]=sign_control(e,w)
        # Deterministic 1-in-8 time-space subsample, training data only.
        thresholds[target]=torch.stack([e[:,c,::2,::2,::2].abs().flatten().median() for c in (0,1)])[None,:,None,None,None]
    del fit,e,blocks
    nets={}
    for path in sorted(ROOT.glob('*_*.pt')):
        arm,seed=path.stem.rsplit('_',1)
        nets[arm,int(seed)]=load_net(arm,int(seed))
    frames,windows,oracle,cases=[],[],[],[]
    for role in ROLES:
        data=records(role)
        case_idx=min(range(len(data['rows'])),key=lambda i:(data['rows'][i]['file'],data['rows'][i]['origin']))
        for i in range(0,len(data['rows']),6):
            ix=slice(i,i+6)
            px,b,v,y,sim=[data[k][ix].cuda() for k in ('pixel_features','native','direct','truth','simple')]
            rows=data['rows'][ix]
            append_cov(px,rows,role)
            h=features(px,b,v)[:,:,:20]
            motion=speeds(px)
            e=y-v
            q=e-transported(e,motion,coefficients_cached)
            assert (ref_roll(q,motion)-e).abs().max()<3e-7
            oracle.extend(rows_for(dict(e_mse=e.square().mean(DIMS),q_mse=q.square().mean(DIMS),raw_mse=(y-b).square().mean(DIMS)),rows,dict(split=role)))
            predictions={('direct',0):(v,'e'),('native',0):(b,'raw'),('simple',42):(sim,'raw')}
            for (arm,seed),(net,scale) in nets.items():
                z=features(px,b,b if arm=='raw' else v,arm)/scale
                d=net(z)
                if arm in ('remainder','phase_q'):
                    frames.extend(rows_for(field_measures(d,q,h,dirs['q'],thresholds['q']),rows,dict(split=role,arm=arm+'_label',seed=seed,target='q')))
                    d=ref_roll(d,motion)
                if arm in ('driven','phase_driven'):
                    predictions[arm+'_source_only',seed]=(v+net(z,source_only=True),'e')
                predictions[arm,seed]=((b if arm=='raw' else v)+d,'raw' if arm=='raw' else 'e')
            for (arm,seed),(pred,target) in predictions.items():
                base=b if target=='raw' else v
                meta=dict(split=role,arm=arm,seed=seed,target=target)
                scores=field_measures(pred-base,y-base,h,dirs[target],thresholds[target])
                frames.extend(rows_for(scores,rows,meta))
                met,_=metrics(pred,y,base)
                arr=torch.stack(list(met.values()),1).cpu().numpy()
                windows.extend(dict(**meta,**r,**dict(zip(met,vals))) for r,vals in zip(rows,arr))
                if role=='source_selection' and i<=case_idx<i+len(px) and seed in (0,42):
                    j=case_idx-i
                    yy,xx=np.unravel_index(h[j,0,:,4:-4,4:-4].var(0).argmax().item(),(24,56))
                    yy,xx=yy+4,xx+4
                    for t in range(20):
                        cases.append(dict(**meta,**rows[j],lead=t+1,y=yy,x=xx,truth=y[j,0,t,yy,xx].item(),
                          direct=v[j,0,t,yy,xx].item(),estimate=(pred-v)[j,0,t,yy,xx].item(),
                          error=e[j,0,t,yy,xx].item(),history_last=(h[j,0,-1,yy,xx]*UNIT+features(px,b,v)[j,0,80,yy,xx]).item()))
        print(role,len(data['rows']),flush=True)
    for name,items in [('frames',frames),('windows',windows),('oracle_targets',oracle),('history_covariates',cov),('case',cases)]:
        pd.DataFrame(items).to_csv(ROOT/(name+'.csv.gz'),index=False)
    (ROOT/'sign_thresholds.json').write_text(json.dumps({k:v.flatten().tolist() for k,v in thresholds.items()},indent=2)+'\n')
if __name__=='__main__':
    main()
