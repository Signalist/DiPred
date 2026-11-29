"""Training-only comparison of residual stages and reference-stack distributions."""
import torch

from research.corrector_residual_optimization.fit import track_weights
from research.corrector_simple_baseline.fit import table


def fields(view):
    return {"R":view.true,"E0":view.true-view.historical,"E1":view.true-view.historical-view.past_i0}


def moments(a,b,w):
    """Trajectory-weighted raw moments for all history/current lead pairs."""
    device=a.device
    cross=torch.zeros((2,20,20),dtype=torch.float64,device=device)
    sa,sb,aa,bb=(torch.zeros((2,20),dtype=torch.float64,device=device) for _ in range(4))
    for ax,bx,weights in zip(a.split(16),b.split(16),w.split(16)):
        ax,bx=(x.flatten(3).double() for x in (ax,bx))
        scaled=weights[:,None,None]
        sa+=(ax.mean(-1)*scaled).sum(0)
        sb+=(bx.mean(-1)*scaled).sum(0)
        aa+=(ax.square().mean(-1)*scaled).sum(0)
        bb+=(bx.square().mean(-1)*scaled).sum(0)
        cross+=((ax@bx.mT)*scaled[...,None]).sum(0)/ax.shape[-1]
    cov=cross-sa[...,None]*sb[:,None,:]
    den=((aa-sa.square()).clamp_min(0)[...,None]*(bb-sb.square()).clamp_min(0)[:,None,:]).sqrt()
    correlation=cov/den.clamp_min(1e-30)
    assert torch.isfinite(correlation).all()
    return cross,correlation


def training_diagnostics(out, train, replay, dev, basis):
    distributions,table_rows,spatial,modes=[],[],[],[]
    for label,view in (("train_nested_oof",train),("train_full_descriptive",replay),("development",dev)):
        weight=track_weights(view.data)
        v=weight[:,None,None]
        tensors={"S3":view.s3,"I0":view.current-view.s3,"B":view.current,
                 "E0":view.target-view.s3,"E1":view.target-view.current,**{
                     "previous_"+k:val for k,val in fields(view).items()}}
        for key,value in tensors.items():
            energy=(value.square().mean((3,4))*v).sum(0)
            mode=(value.movedim(2,-1)@basis.to(value)).square().mean((2,3))
            spectral=(mode*v).sum(0)
            sample=value.square().mean((1,2,3,4)).sqrt()
            cuts=torch.quantile(sample,sample.new_tensor([.1,.5,.9])).tolist()
            for c,channel in enumerate(("u","v")):
                distributions.extend(dict(source=label,field=key,channel=channel,axis=axis,position=i,
                    mse=measurement,rms_p10=cuts[0],rms_p50=cuts[1],rms_p90=cuts[2])
                    for axis,series in (("lead",energy[c]),("mode",spectral[c]))
                    for i,measurement in enumerate(series.tolist(),1))
    target=train.target-train.current
    weights=track_weights(train.data)
    eigen=basis.to(target)
    projected_target=(target.movedim(2,-1)@eigen).movedim(-1,2)
    for kind,history in fields(train).items():
        corr,pearson=moments(history,target,weights)
        for c,channel in enumerate(("u","v")):
            for j in range(20):
                table_rows.extend(dict(history=kind,channel=channel,source_lead=i+1,lead=j+1,
                    physical_lag=20+j-i,same_lead=i==j,inner=float(corr[c,i,j]),pearson=float(pearson[c,i,j]))
                    for i in range(20))
        w=weights[:,None,None,None]
        avg=(history.mul(target).mean(2)*w).sum(0)
        left=(history.square().mean(2)*w).sum(0)
        right=(target.square().mean(2)*w).sum(0)
        cosine=avg/(left*right).sqrt().clamp_min(1e-30)
        for channel,inner,align in zip(("u","v"),avg.tolist(),cosine.tolist()):
            spatial.extend(dict(history=kind,channel=channel,y=i,x=j,inner=a,cosine=b)
                           for i,(u,v) in enumerate(zip(inner,align)) for j,(a,b) in enumerate(zip(u,v)))
        projected_history=(history.movedim(2,-1)@eigen).movedim(-1,2)
        products,correlation=moments(projected_history,projected_target,weights)
        for c,channel in enumerate(("u","v")):
            modes.extend(dict(history=kind,channel=channel,mode=i+1,
                              inner=float(products[c,i,i]),pearson=float(correlation[c,i,i])) for i in range(20))
    table(out/"reference_distribution.csv",distributions)
    table(out/"stage_matching.csv",table_rows)
    table(out/"spatial_matching.csv",spatial)
    table(out/"mode_matching.csv",modes)
