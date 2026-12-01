"""Recover exact same-window quadratic risk and quantify remaining continuous-action headroom."""
import json
import numpy as np
import pandas as pd
from conditional_rollout.policy import stage
from .data import OUT,WEIGHTS,SEEDS
from .forks import weights
from .seal import verify

def quadratic(d):
    e0=d.e20_off.to_numpy();half=d.e20_half.to_numpy()-e0;one=d.e20_takeover.to_numpy()-e0
    D=2*(one-2*half);A=(D-one)/2
    return e0,A,D

def main():
    cfg=verify()
    out=[]
    for tag,spec in cfg['cohorts'].items():
        domain=spec['reference']
        for seed in SEEDS:
            src=pd.read_csv(OUT/f'fork_{domain}_fit_{seed}.csv.gz')
            _,a,den=quadratic(src);st=np.array([stage(t) for t in src.t])
            # Equal total weight per Re; use normalized loss as in the source gate fits.
            w=weights(src.re.to_numpy())/src.unit.to_numpy()**2
            rule=np.array([np.clip((w[st==s]*a[st==s]).sum()/max((w[st==s]*den[st==s]).sum(),1e-15),0,1) for s in range(5)])
            d=pd.read_csv(OUT/f'fork_{domain}_{tag}_{seed}.csv.gz')
            off,A,D=quadratic(d)
            actual=d.g.to_numpy()
            reconstructed=off+actual*actual*D-2*actual*A
            atol=np.max(np.abs(reconstructed-d.e20_current.to_numpy())/np.maximum(off,1e-12))
            if atol>.001:raise ValueError((tag,seed,atol))
            optimal=np.clip(np.divide(A,D,out=np.zeros_like(A),where=D>1e-15),0,1)
            planned=rule[[stage(t) for t in d.t]]
            def risk(g):
                return off+g*g*D-2*g*A
            discrete=d[['e20_off','e20_half','e20_current','e20_takeover']].min(1).to_numpy()
            frame=d[['file','re','start','t','unit','g']].copy()
            frame=frame.assign(tag=tag,seed=seed,error_off=off,cross=A,disagreement_energy=D,lead=planned,oracle_g=optimal,
                               error_rule=risk(planned),error_oracle=risk(optimal),error_discrete=discrete,error_current=reconstructed,
                               quadratic_relative_check=atol)
            out.append(frame)
    allrows=pd.concat(out,ignore_index=True);allrows.to_csv(OUT/'decision_quadratic.csv.gz',index=False)
    measures=['error_rule','error_oracle','error_discrete','error_current','error_off','oracle_g','lead']
    a=allrows.groupby(['tag','re','file'])[measures].mean().groupby(level=['tag','re']).mean().groupby(level='tag').mean()
    a['oracle_over_lead']=100*(1-a.error_oracle/a.error_rule);a['oracle_over_discrete']=100*(1-a.error_oracle/a.error_discrete)
    a.to_csv(OUT/'decision_headroom.csv')
if __name__=='__main__':main()
