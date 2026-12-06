"""Physical metrics after source-only deployment coefficients, phase and gradient counterfactuals."""
import numpy as np
import pandas as pd
import torch
from plaus_data import HERE,VAL,device,data,batch
from plaus_net import direction,stats
from calibrate import rawmodels,load_cal
from action import ARMS,arrangement,lift
from issued import stream
from physical_metrics import rows as measured


def spectrum(field):
    f=torch.fft.rfft(field,dim=2).abs().square()
    f[:,:,1:-1]*=2
    return f[:,:,5:].sum((1,2,3,4))/f.sum((1,2,3,4)).clamp_min(1e-25)


@torch.no_grad()
def main():
    device();ds=data()['validation'];models=rawmodels();heads={k:load_cal(k) for k in ARMS}
    rows=[];details=[];grads=[]
    for r in VAL:
        d=ds[r]
        chunks=list(stream(r));rawb=torch.cat([a['b'] for a,ms in chunks])
        true_rows=sum((ms for a,ms in chunks),[])
        assert d['rows']==true_rows and torch.equal(d['x'].cpu(),torch.cat([a['x'] for a,ms in chunks]))
        for i in range(0,len(d['rows']),5):
            sl=slice(i,i+5);x,b,c,y,sc,wrong=batch(d,sl);e=y-c
            meta=[dict(role=r,**q) for q in d['rows'][sl]]
            out=arrangement(x,b,c,models,ARMS)
            for k,(f,u) in out.items():
                alpha=lift(heads[k](f));p=c+alpha*u
                rows.extend(measured(meta,k,p,y,c))
                vals=[alpha.mean((1,2,3,4)),(alpha<0).float().mean((1,2,3,4)),
                     (c+alpha.clamp_min(0)*u-y).square().flatten(1).mean(1),
                     (c-alpha*u-y).square().flatten(1).mean(1)]
                for row,v in zip(meta,torch.stack(vals,1).tolist()):
                    details.append(dict(**row,arm=k,alpha_mean=v[0],coeff_negative_fraction=v[1],only_ascent=v[2],reverse=v[3]))
            for k,p in [('center',c),('fforma',b[:,:,0]),('native',rawb[sl].cuda()),('direct_plain',models['direct'](x,b,c))]:
                rows.extend(measured(meta,k,p,y,c))
            _,s=stats(x);s=s.expand_as(c)
            for k in ('mixed','raw','local'):
                g,score=direction(models[k],x,b,c)
                quiet=s<=torch.quantile(s.flatten(1),.25,dim=1)[:,None,None,None,None]
                for scaled,z in [('raw_physical',g),('variance_scaled',g*s.square())]:
                    dp=(z*e).flatten(1).mean(1);en=z.square().flatten(1).mean(1);ee=e.square().flatten(1).mean(1)
                    quietfrac=(z.square()*quiet).flatten(1).mean(1)/en.clamp_min(1e-25)
                    vec=torch.stack((dp/(en*ee).clamp_min(1e-25).sqrt(),ee-dp.square()/en.clamp_min(1e-25),
                        quietfrac,(e.square()*quiet).flatten(1).mean(1)/ee,spectrum(z),spectrum(e)),1)
                    for m,v in zip(meta,vec.tolist()):
                        grads.append(dict(**m,critic=k,metric=scaled,cosine=v[0],oracle_issue=v[1],quiet_fraction=v[2],
                                          error_quiet_fraction=v[3],highfreq_fraction=v[4],error_highfreq_fraction=v[5]))
    pd.DataFrame(rows).to_csv(HERE/'physical_leads.csv.gz',index=False)
    pd.DataFrame(details).to_csv(HERE/'coefficients.csv.gz',index=False)
    pd.DataFrame(grads).to_csv(HERE/'gradient_geometry.csv.gz',index=False)

if __name__=='__main__':main()
