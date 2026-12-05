import numpy as np
import pandas as pd
import torch
from fit_state import device,load_split
from records import records
from common import ROOT,ROLES,load,threshold,states,first_positive
from error_model import representation
from train_error import restored
from benchmark_states import codes
from evaluate import metrics

SEEDS=(42,7,109)
MAIN=('direct','wide','mt','mix_zero','mix_ce','mix_cond')
REPS=tuple('rep_'+mode+a for mode in ('','plus_') for a in ('history','fixed','local','clock'))
def push(dest,stats,rows,meta,leads=False):
    arr=torch.stack(list(stats.values()),-1).cpu().numpy()
    if leads:
        for r,seq in zip(rows,arr):
            dest.extend(dict(**meta,**r,lead=t+1,**dict(zip(stats,v))) for t,v in enumerate(seq))
    else:
        dest.extend(dict(**meta,**r,**dict(zip(stats,v))) for r,v in zip(rows,arr))

def quality(p,k,e):
    one=torch.nn.functional.one_hot(k,3).movedim(-1,3)
    truth=p.gather(3,k.unsqueeze(3)).squeeze(3)
    outer=k!=1
    right=(p[:,:,:,2]>p[:,:,:,0])==(k==2)
    # Error-energy contributions use all points; sign is assessed among significant errors.
    return dict(nll=-truth.clamp_min(1e-12).log().mean((1,3,4)),
            brier=(p-one.to(p)).square().sum(3).mean((1,3,4)),
            significant_brier=((1-p[:,:,:,1])-outer.float()).square().mean((1,3,4)),
            correct_energy=(e.square()*outer*right).mean((1,3,4)),
            outer_energy=(e.square()*outer).mean((1,3,4)),
            pred_outer=(1-p[:,:,:,1]).mean((1,3,4)),actual_outer=outer.float().mean((1,3,4)))

@torch.inference_mode()
def main():
    device()
    nets={(a,s):restored(a,s) for a in MAIN+REPS for s in SEEDS}
    from wave_model import restore as load_wave
    from signed_model import load_net,features as motion_features
    motion={s:(load_wave('future','local',s),load_net('moving_phase',s)) for s in SEEDS}
    clock=restored('clock',42)
    state_only=restored('state_only',42)
    tau=threshold()
    train=torch.load(ROOT/'train_priors.pt',map_location='cuda')
    prior=train['prior'][None,:,:,:,None,None]
    avg=train['mean'][None,:,:,:,None,None]
    tables=torch.load(ROOT/'conditional_priors.pt',map_location='cuda')
    windows,frames,prob,oracle,timing=[],[],[],[],[]
    for role in ROLES[1:]:
        raw=load(role)
        parent=records(role)
        old=load_split(role)
        assert raw['rows']==old['rows']==parent['rows']
        for i in range(0,len(raw['rows']),8):
            ix=slice(i,i+8)
            rows=raw['rows'][ix]
            z,e,v=(raw[k][ix].cuda() for k in ('z','e','base'))
            y=v+e
            k=states(e,tau)
            entry=first_positive(k)
            clockp=clock(z).softmax(2)
            for name,p in [('learned',clockp),('lead_prior',train['clock'][None,:,:,None,None].expand_as(clockp))]:
                target=p.gather(2,entry.unsqueeze(2)).squeeze(2)
                no=p[:,:,20]
                flag=entry!=20
                hit=p[:,:,:20].argmax(2)
                predict=no<.5
                push(timing,dict(nll=-target.clamp_min(1e-12).log().mean((1,2,3)),event_brier=(no-(~flag).float()).square().mean((1,2,3)),
                     observed=flag.float().mean((1,2,3)),alarm=predict.float().mean((1,2,3)),within_one=(predict&flag&((hit-entry).abs()<=1)).float().mean((1,2,3))),rows,dict(split=role,arm=name))
            ps={'lead_prior':prior.expand(len(z),-1,-1,-1,32,64)}
            ps['state_only']=state_only(z,tau)[1].softmax(3)
            for kind,table in tables.items():
                ps[kind]=table[codes(z,tau,kind)].movedim(-1,3)
            for name,p in ps.items():
                push(prob,quality(p,k,e),rows,dict(split=role,arm=name,seed=0),True)
            preds={('strong',42):v,('simple',42):parent['simple'][ix].cuda(),('native',0):parent['native'][ix].cuda(),('linear',0):old['linear'][ix].cuda()}
            x,b=old['x'][ix].cuda(),old['b'][ix].cuda()
            moving=motion_features(parent['pixel_features'][ix].cuda(),b,v,'moving_phase')
            for seed,(wave,(head,scale)) in motion.items():
                preds['local_wave',seed]=wave(x,b,v)
                preds['moving_phase',seed]=v+head(moving/scale)
            for (arm,seed),net in nets.items():
                meta=dict(split=role,arm=arm,seed=seed)
                if arm.startswith('rep_'):
                    name=arm.split('_')[-1]
                    extra=clockp.flatten(1,2) if name=='clock' else raw[name][ix].cuda() if name in ('fixed','local') else None
                    d=net(representation(z,extra,arm[4:]))
                else:
                    d,logits,amps=net(z,tau)
                    p=logits.softmax(3)
                    if arm in ('mt','mix_ce','mix_zero','mix_cond'):
                        push(prob,quality(p,k,e),rows,meta,True)
                    if arm.startswith('mix'):
                        actual=amps.gather(3,k.unsqueeze(3)).squeeze(3)
                        mean_for_true=avg.expand_as(amps).gather(3,k.unsqueeze(3)).squeeze(3)
                        tests=dict(true_state_learned_amp=actual,true_state_train_amp=mean_for_true,
                            predicted_state_train_amp=(p*avg).sum(3),prior_learned_amp=(prior*amps).sum(3))
                        if arm=='mix_cond':
                            tests['ce_only_prob_learned_amp']=(ps['state_only']*amps).sum(3)
                            tests['ce_only_prob_train_amp']=(ps['state_only']*avg).sum(3)
                        for intervention,inc in tests.items():
                            push(oracle,dict(mse=(inc-e).square().mean((1,3,4)),power=inc.square().mean((1,3,4)),
                                base=e.square().mean((1,3,4))),rows,dict(**meta,intervention=intervention),True)
                preds[arm,seed]=v+d
            for (arm,seed),pred in preds.items():
                meta=dict(split=role,arm=arm,seed=seed)
                met,curve=metrics(pred,y,v)
                inc=pred-v
                met.update(first12=curve[:,:12].mean(1),last8=curve[:,12:].mean(1))
                push(windows,met,rows,meta)
                push(frames,dict(mse=curve,base=e.square().mean((1,3,4)),alignment=(2*e*inc).mean((1,3,4)),power=inc.square().mean((1,3,4))),rows,meta,True)
        print(role,len(raw['rows']),flush=True)
    for name,items in [('windows',windows),('frames',frames),('probabilities',prob),('first_entry',timing)]:
        pd.DataFrame(items).to_csv(ROOT/(name+'.csv.gz'),index=False)
    diagnosis=pd.DataFrame(oracle)
    privileged=diagnosis.intervention.str.startswith('true_state')
    diagnosis[privileged].to_csv(ROOT/'oracle.csv.gz',index=False)
    diagnosis[~privileged].to_csv(ROOT/'legal_controls.csv.gz',index=False)
if __name__=='__main__':
    main()
