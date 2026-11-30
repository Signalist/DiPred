"""Where and when a true or forecastable subspace helps after the frozen correction."""
import torch
import pandas as pd
from flow import Native,fields
from .common import OUT,Background,batches,issue,load_head
from .patches import patches,field,overlap
from .projection import signals,truthspace,Estimated


def run():
    native,bg,net,est=Native(),Background(),load_head('A'),Estimated()
    out=[]
    for rows,i in batches('development',[400,40],400):
        mu=bg.memory(i)
        path=list(issue(native,bg,i,mu,400,net))
        y=fields(rows,20,400)
        var=i.var(2,unbiased=False).sum(1)
        wake=var>=var.flatten(1).quantile(.75,dim=1)[:,None,None]
        for t,h,b,c,a in path:
            target=y[:,:,t:t+20]-b-c
            m=patches(target)
            proposal=patches(a-c)
            f=signals(i,h,b,c,a,mu)
            _,q=truthspace(m,'coordinate')
            pred=est.subspace(f,t,'remaining','estimated')
            pstar=q@q.transpose(-1,-2)
            phat=pred@pred.transpose(-1,-2)
            delta=lambda z:z-z.mean(1,keepdim=True)
            true_change,pred_change=delta(pstar),delta(phat)
            alignment=(true_change*pred_change).flatten(1).sum(1)/(true_change.flatten(1).norm(dim=1)*pred_change.flatten(1).norm(dim=1)).clamp_min(1e-12)
            d1,p1=pstar.diff(dim=1),phat.diff(dim=1)
            lagalign=(d1*p1).flatten(1).sum(1)/(d1.flatten(1).norm(dim=1)*p1.flatten(1).norm(dim=1)).clamp_min(1e-12)
            correction=field(phat@proposal)
            truthproj=field(pstar@proposal)
            avgspace=est.subspace(f,t,'remaining','pooled')
            avgpred=field(avgspace@(avgspace.transpose(-1,-2)@proposal))
            for reg,mask in [('active_quartile',wake),('other',~wake)]:
                err=lambda zz:((zz-target).square()*mask[:,None,None]).sum((1,3,4))/(2*mask.sum((1,2))[:,None])
                metrics=[err(z) for z in [a-c,truthproj,correction,avgpred]]
                for lo in [0,5,10,15]:
                    vals=torch.stack([v[:,lo:lo+5].mean(1) for v in metrics]+[alignment,lagalign],1).cpu().numpy()
                    for j,row in enumerate(rows):
                        out.append(dict(file=row['file'],group=row['group'],start=row['start'],first=t+1,
                            lead_start=lo+1,region=reg,**dict(zip(['unprojected','oracle','estimated','pooled',
                            'projector_contrast_cos','projector_increment_cos'],vals[j]))))
    pd.DataFrame(out).to_csv(OUT/'remaining_regions_leads.csv',index=False)


if __name__=='__main__':
    with torch.no_grad():run()
