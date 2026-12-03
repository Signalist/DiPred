"""Validation only. Compare the same F call under deployed, teacher and zero states."""
import torch
from ..dy_residual.data import normalized
from .common import SCHEDULE, SEEDS, cache, setup, write
from .score import model_for


@torch.no_grad()
def main():
    setup()
    rows=[]
    values,cases=cache('selection')
    for method in ('A-teacher','A-self','B-each','B-final'):
        for seed in SEEDS:
            model,mean,scale,_=model_for(method,seed)
            h,b,target=normalized(values,mean,scale)
            ic,fc=model.encode(h,b)
            zero=model.zero_state(b)
            trace=model.rollout((ic,fc),zero,SCHEDULE)
            end=target[:,:,-1]
            for n,j in enumerate(SCHEDULE):
                sj=trace.states[n]
                for source,state in [('deployed',sj),('zero',zero),
                                     ('true_endpoint_oracle',model.interpolator.at(ic,end,j))]:
                    e=model.forecaster.frame(fc,state,b.new_full((len(b),),j))
                    pred=model.interpolator.trajectory(ic,e)
                    metrics=dict(endpoint_mse=((e-end)*scale[:,:,0]).square().mean((1,2,3)),
                                 trajectory_mse=((pred-target)*scale).square().mean((1,2,3,4)),
                                 endpoint_change_mse=((e-trace.endpoints[n])*scale[:,:,0]).square().mean((1,2,3)),
                                 state_change_mse=((state-sj)*scale[:,:,0]).square().mean((1,2,3)))
                    arrays={k:v.tolist() for k,v in metrics.items()}
                    for i,case in enumerate(cases):
                        rows.append(dict(method=method,seed=seed,file=case['file'],start=case['start'],
                                         round=n+1,state_source=source,**{k:v[i] for k,v in arrays.items()}))
    write('validation_state_interventions.csv',rows)


if __name__=='__main__':
    main()
