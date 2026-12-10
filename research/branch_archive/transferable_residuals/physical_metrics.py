"""Physical full-field diagnostics at all twenty native leads."""
import torch


def rows(meta,name,pred,y,v):
    err=pred-y;inc=pred-v
    time_mean=err.mean(2,keepdim=True);ms=lambda x:x.square().mean((1,2,3,4))
    fluct=pred-pred.mean(2,keepdim=True);target=y-y.mean(2,keepdim=True)
    pe,te=ms(fluct),ms(target)
    per_window=torch.stack([ms(time_mean),ms(err-time_mean),ms(err.diff(dim=2)),ms(err[:,:,4:]-err[:,:,:-4]),
                            pe,te,(fluct*target).mean((1,2,3,4))/(pe*te).clamp_min(1.e-28).sqrt(),
                            ms(inc),(inc*(y-v)).mean((1,2,3,4))],1)
    all_stats=torch.cat((per_window,err.square().mean((1,3,4))),1).cpu().numpy()
    names=['mean_field','dynamic','lag1','lag4','fluctuation','target_fluctuation','fluct_corr','energy','dot']
    out=[]
    for rec,vec in zip(meta,all_stats):
        record=dict(**rec,arm=name,**dict(zip(names,vec[:9])))
        out.extend(dict(**record,lead=i+1,mse=a) for i,a in enumerate(vec[9:]))
    return out
