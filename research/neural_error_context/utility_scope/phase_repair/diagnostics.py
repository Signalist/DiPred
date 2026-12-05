"""Source-only directional intervention, tile-level hindsight ceiling and extra direct competitor."""
import argparse
import itertools
import numpy as np
import pandas as pd
import torch
from local_data import HERE, VAL, device
from phase_net import move, scale_fields
from issue_phase import PhaseIssue
from issued import bundle, stream
from plain_comparator import PlainComparator
from physical_metrics import rows as series


def tile_risk(a):
    n,_,_,h,w=a.shape
    return a.square().reshape(n,2,5,4,h//8,8,w//8,8).mean((1,3,5,7),keepdim=True)


@torch.inference_mode()
def run():
    device()
    model=PhaseIssue()
    plain=PlainComparator()
    rec=[]
    fields=[]
    native_leads=[]
    for role in VAL:
        ds=bundle(role)
        raw=list(stream(role))
        meta_raw=[m for _,group in raw for m in group]
        keys=lambda group:[(r['file'],r['origin'],r['rate']) for r in group]
        assert keys(meta_raw)==keys(ds['rows'])
        rawx,rawb,rawv,rawy=[torch.cat([batch[k] for batch,_ in raw]) for k in ('x','b','v','y')]
        assert torch.equal(rawx,ds['data'][0]) and torch.equal(rawy,ds['data'][-1])
        for i in range(0,len(ds['rows']),6):
            sl=slice(i,i+6)
            x, bank, y=[q[sl].cuda() for q in ds['data']]
            c=model.center(x,bank)
            p,add,change,dp=model.model(x,bank,c,True)
            f=c-x.mean(2,keepdim=True)
            antag=c+add+move(f,-dp)
            miss=c+add+move(f,dp.roll((16,32),(-2,-1)))
            baseline=c+add
            risk=tile_risk(baseline-y)
            chosen=torch.zeros_like(risk)
            for dx,dy in itertools.product((-2.,-1.,0.,1.,2.),repeat=2):
                if dx==dy==0:
                    continue
                shift=torch.zeros_like(dp)
                shift[:,0].fill_(dx)
                shift[:,1].fill_(dy)
                current=tile_risk(baseline+move(f,shift)-y)
                chosen=torch.where(current<risk,torch.full_like(chosen,dx*dx+dy*dy),chosen)
                risk=torch.minimum(risk,current)
            # PlainComparator accepts v for common API; its issued field only uses x and b.
            b,v=rawb[sl].cuda(),rawv[sl].cuda()
            ordinary=plain.from_fields(x,b,v)
            meta=[dict(**r,role=role) for r in ds['rows'][sl]]
            native_leads.extend(series(meta,'native',b,y,c))
            pred={'warp':p,'warp_reversed':antag,'warp_mislocated':miss,'warp_removed':baseline,'shadow_plain':ordinary,'center':c}
            for k,field in pred.items():
                fields.extend(series(meta,k,field,y,c))
            oracle=risk.flatten(1).mean(1)
            for m,a,b in zip(meta,oracle.tolist(),chosen.flatten(1).mean(1).tolist()):
                rec.append(dict(**m,tile_oracle_mse=a,oracle_shift_pixels2=b))
    pd.DataFrame(native_leads).to_csv(HERE/'native_leads.csv.gz',index=False)
    pd.DataFrame(fields).to_csv(HERE/'mechanism_leads.csv.gz',index=False)
    pd.DataFrame(rec).to_csv(HERE/'privileged_windows.csv',index=False)

if __name__=='__main__':
    run()
