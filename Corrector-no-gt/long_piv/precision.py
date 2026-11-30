"""Post-freeze numerical diagnosis of the two FNO centers on their original common histories."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from reliability.backbone import configure
from residual_evolution.propagate import stage
from . import backbone,correction
from .equal_energy import pair,self_test
from .io_data import ROOT,RESULTS,CACHE,SEEDS
from .evaluate import arrays
from .portable import verified
from .targets import COHORTS


@torch.no_grad()
def run(domain,source,seed):
    rows=json.loads((RESULTS/f'sources_{domain}.json').read_text())
    folder=CACHE/'confirm'/domain
    model=backbone.load(source,seed)
    policy=correction.load(source,seed)
    allrows=[]
    for i in range(0,len(rows),10):
        batch=rows[i:i+10]
        x=arrays(folder,batch,'x').cuda()
        h=x
        policy.begin(x,800)
        releases=[]
        for t in range(0,800,20):
            b=model(h.contiguous())
            p,odd,_=policy.components(b,h,t,'plus')
            raw=odd*policy.coeff[stage(t),2][None,:,None,None,None]
            f,r,e,valid=pair(p,raw)
            releases.append((f.cpu(),r.cpu(),e.cpu(),valid.all(1).cpu()))
            h=p.contiguous()
        y=arrays(folder,batch,'y')
        init=x.cpu().double()
        unit=init.square().mean((2,3,4)).clamp_min(1e-18)
        init_fluct=(init-init.mean(2,keepdim=True)).square().mean((1,2,3,4)).sqrt()
        for j,(f,r,e,valid) in enumerate(releases):
            target=y[:,:,20*j:20*j+20].double()
            axes=(1,2,3,4)
            def en(z):
                return (z-z.mean(2,keepdim=True)).square().mean((2,3,4))
            mu=(f.mean(2)-r.mean(2)).square().mean((2,3))
            mean_gap=(mu/unit).sqrt().amax(1)
            energy_gap=((en(f)-en(r)).abs()/unit).amax(1)
            matched_gap=((en(f)-en(e)).abs()/unit).amax(1)
            assert mean_gap.max()<1e-10 and energy_gap.max()<1e-10
            assert not valid.any() or matched_gap[valid].max()<1e-9
            # Post-freeze scale check: normalize the same direction to 1/4 of prefix fluctuation RMS.
            # The common history stays fixed and the target is used only for scoring and alignment.
            delta=(f-r)*.5
            mag=delta.square().mean(axes).sqrt()
            yc=target-target.mean(2,keepdim=True)
            ymagnitude=yc.square().mean(axes).sqrt()
            active=(mag>1e-10*unit.mean(1).sqrt()) & (ymagnitude>0)
            dot=(delta*yc).mean(axes)
            cosine=dot/(mag*ymagnitude).clamp_min(1e-30)
            gain=.25*init_fluct/mag.clamp_min(1e-30)
            centered_base=((f+r)*.5-target).square().mean(axes)
            # Orthogonality to the prediction and zero temporal mean make the cross term -2<d,y'>.
            fixed_pos=centered_base+(.25*init_fluct).square()-2*gain*dot
            fixed_neg=centered_base+(.25*init_fluct).square()+2*gain*dot
            yp,ym,ye=[(v-target).square().mean(axes).numpy() for v in (f,r,e)]
            for k,row in enumerate(batch):
                allrows.append(dict(file=row['file'],re=row['re'],start=row['start'],first=20*j+1,
                                    plus=yp[k],minus=ym[k],energy=ye[k] if valid[k] else np.nan,
                                    direction_rms_over_truth=(mag[k]/ymagnitude[k].clamp_min(1e-30)).item(),
                                    direction_cosine=cosine[k].item() if active[k] else np.nan,
                                    normalized_plus=fixed_pos[k].item() if active[k] else np.nan,
                                    normalized_minus=fixed_neg[k].item() if active[k] else np.nan,
                                    mean_gap=mean_gap[k].item(),energy_gap=energy_gap[k].item(),
                                    matched_gap=matched_gap[k].item() if valid[k] else np.nan))
    df=pd.DataFrame(allrows)
    df.to_csv(RESULTS/f'precision_{domain}_{source}_{seed}.csv.gz',index=False)
    print(domain,source,seed,len(df),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--domains',nargs='+',default=COHORTS)
    args=p.parse_args()
    self_test()
    verified()
    configure()
    for domain in args.domains:
        for source in ('cylinder','naca'):
            for seed in SEEDS:
                run(domain,source,seed)
