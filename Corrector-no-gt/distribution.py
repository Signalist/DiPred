"""Score complete, independently fed trajectories. Ensemble averages are supplemental outputs."""
import torch
from flow import RESULTS,Native,blocks,cases,fields,table
from motion_bank import Sampler,Path
from score import load

MEMBERS=(11,23,37,53,71,89,107,131)


def score_distribution(split,rows,starts,arms=('native','analogsplit','rescenter','resordered','resperm'),suffix=''):
    native=Native()
    sampler=Sampler()
    out=[]
    for kind in arms:
        if kind.startswith('bridge'):
            from bridge import Bridged
            actions=[Bridged(kind,k,sampler) for k in MEMBERS]
        elif kind in ('resordered','resperm'):
            actions=[Path(kind,k,sampler) for k in MEMBERS]
        else:
            actions=[load(kind,20,42)]
        for i in range(0,len(rows),6):
            batch=rows[i:i+6]
            init=fields(batch,0,20)
            paths=torch.stack([torch.cat([p for _,_,_,p in blocks(native,init,400,20,act)],2) for act in actions])
            y=fields(batch,20,400)
            for t in range(0,400,20):
                p=paths[:,:,:,t:t+20]
                obs=y[:,:,t:t+20]
                axis=(2,3,4,5)
                err=p-obs
                flat=lambda z:z.flatten(1).mean(1)
                es=(err.square().mean(axis).sqrt()).mean(0)
                crps=err.abs().mean(axis).mean(0)
                count=len(actions)
                # Exact score of the finite empirical distribution, including diagonal terms.
                for j in range(count):
                    d=p[j+1:]-p[j]
                    if len(d):
                        es-=d.square().mean(axis).sqrt().sum(0)/count**2
                        crps-=d.abs().mean(axis).sum(0)/count**2
                pp=p-p.mean(3,keepdim=True)
                yy=obs-obs.mean(2,keepdim=True)
                vals=dict(single_mse=err.square().mean(axis).mean(0),
                    ensemble_mse=flat((p.mean(0)-obs).square()),
                    pred_variance=pp.square().mean(axis).mean(0),obs_variance=flat(yy.square()),
                    alignment=((pp*yy).mean(axis)/((pp.square().mean(axis)*flat(yy.square())).sqrt().clamp_min(1e-14))).mean(0),
                    energy_score=es,crps=crps)
                for lag in [1,5,10]:
                    vp=(p[:,:,:,lag:]-p[:,:,:,:-lag]).abs()
                    vt=(obs[:,:,lag:]-obs[:,:,:-lag]).abs()
                    # Pointwise variogram score p=1 for temporal pairs at the same cell.
                    vals[f'variogram{lag}']=flat((vp.mean(0)-vt).square())
                    vals[f'increment{lag}']=vp.square().mean(axis).mean(0)
                    vals[f'observed_increment{lag}']=flat(vt.square())
                first=p[:,:,:,0]
                last=paths[:,:,:,t-1] if t else init[:,:,-1][None]
                yt=obs[:,:,0]-(y[:,:,t-1] if t else init[:,:,-1])
                vals['jump_mse']=((first-last)-yt).square().mean((2,3,4)).mean(0)
                for j,r in enumerate(batch):
                    out.append(dict(arm=kind,first=t+1,start=r['start'],file=r['file'],group=r['group'],members=count,
                                 **{k:float(v[j]) for k,v in vals.items()}))
        print(split,kind,flush=True)
    table(RESULTS/(split+'_distribution'+suffix+'.csv'),out)


if __name__=='__main__':
    with torch.no_grad():
        starts=[400,40]
        score_distribution('development',cases('development',starts,400),starts)
