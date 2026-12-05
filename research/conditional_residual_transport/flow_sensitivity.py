"""Paired source-only sensitivity at fixed 16 members and identical initial noise."""
import numpy as np
import pandas as pd
import torch
from fit_state import device
from common import load
from fit_transport import batch_loss
from law import Law,patch
from scoring import empirical_crps
from transport import ROOT,draw,load_flow,ResidualVelocity


def flat_mean(x):
    return x.flatten(1).mean(1)


def metrics(samples,e):
    # samples are physical errors relative to the common strong direct forecast
    mu=samples.mean(0)
    sv=samples.var(0,unbiased=False)
    r=patch(samples).mean((-1,-2,-3))
    rt=patch(e).mean((-1,-2,-3))
    q05,q95=torch.quantile(r,r.new_tensor([.05,.95]),dim=0)
    return dict(marginal_crps=flat_mean(empirical_crps(samples,e)),reg_crps=empirical_crps(r,rt),
                reg_coverage=((q05<=rt)&(rt<=q95)).float(),reg_width=q95-q05,
                mean_mse=flat_mean((mu-e).square()),mean_power=flat_mean(mu.square()),
                dot=flat_mean(mu*e),member_variance=flat_mean(sv),
                truth_power=flat_mean(e.square()),reg_abs_mean=r.mean(0).abs(),
                reg_sd=r.std(0,unbiased=False))


@torch.inference_mode()
def main():
    device()
    data=load('source_selection')
    z,e=data['z'].cuda(),data['e'].cuda()
    rows=pd.DataFrame(data['rows'])
    rms=z[:,2:42].square().mean((1,2,3)).sqrt().cpu().numpy()
    names=rows.file.to_numpy()
    distance=np.abs(rms[:,None]-rms[None])
    distance[names[:,None]!=names]=np.inf
    np.fill_diagonal(distance,np.inf)
    matches=distance.argmin(1)
    assert np.isfinite(distance[np.arange(len(z)),matches]).all()
    recorded=[]
    for arm in ['white','correlated']:
        law=Law('independent' if arm=='white' else 'separable')
        s=torch.cat([law.scale(part) for part in z.split(8)])
        net=load_flow(arm)
        late=ResidualVelocity().cuda().eval()
        late.load_state_dict(torch.load(ROOT/f'flow_{arm}_extended.pt')['weights'])
        for lo in range(0,len(rows),4):
            block=slice(lo,lo+4)
            rng=torch.Generator(device='cuda').manual_seed(71701+lo)
            noise=law.sample(s[block],16,rng)
            swap=z[matches[block]]
            initial=noise[0]/s[block]
            time=z.new_tensor([.125,.375,.625,.875])[:len(initial)]
            truth=e[block]/s[block]
            for tag,model,context,steps in [('prior',None,z[block],0),
                    ('primary2',net,z[block],2),('primary4',net,z[block],4),
                    ('primary8',net,z[block],8),('phase_swap',net,swap,4),
                    ('extended4',late,z[block],4)]:
                samples=noise if model is None else draw(model,context,s[block],noise,steps)
                vals=metrics(samples,e[block])
                if model is not None:
                    vals['bridge_loss']=batch_loss(model,context,s[block],truth,initial,time)
                result=pd.DataFrame({k:v.cpu().numpy() for k,v in vals.items()})
                for i,metric in enumerate(result.to_dict('records')):
                    recorded.append(dict(arm=arm,test=tag,**rows.iloc[lo+i].to_dict(),
                        matched_origin=rows.iloc[matches[lo+i]].origin,
                        log_rms_ratio=np.log(rms[lo+i]/rms[matches[lo+i]]),**metric))
    d=pd.DataFrame(recorded)
    d.to_csv(ROOT/'flow_sensitivity_windows.csv.gz',index=False)
    d.groupby(['arm','test','file']).mean(numeric_only=True).groupby(['arm','test']).mean().to_csv(ROOT/'flow_sensitivity.csv')


if __name__=='__main__':main()
