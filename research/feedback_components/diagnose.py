"""Lead-resolved attribution uses a common 200-frame mean and keeps the finite-lead cross term."""
import numpy as np
import pandas as pd
import torch
from .common import *

LEAD_PARTS=('native_center_energy','base_center_energy','delta_center_energy','center_direction','center_net',
            'mean_net','cross','total_net')


@torch.no_grad()
def leads(role):
    dest=OUT/'attribution'/role;dest.mkdir(exist_ok=True,parents=True)
    src=stream(role);(_,b,y),ids,_,_=src
    for s in SEEDS:
        chunks=[]
        for name in dict.fromkeys(r[0] for r in ids):
            ix=[i for i,r in enumerate(ids) if r[0]==name]
            data=pd.read_csv(OUT/'scores'/'A0'/role/str(s)/(name+'.csv.gz'))
            fields=np.memmap(CACHE/'issued'/'A0'/role/str(s)/(name+'.f32'),dtype='f4',mode='r').reshape(-1,10,2,20,32,64)
            for j,i in enumerate(ix):
                def field(a):
                    n=data[(data.arm==a)&(data.k==j)].iloc[0].offset
                    return w.flat(torch.from_numpy(fields[n].copy()).to(w.DEVICE)[None]).double()[0]
                base=field('C0');z=field('map');truth=w.flat(y[i:i+1]).double()[0]
                e=truth-base;d=z-base;raw=truth-w.flat(b[i:i+1]).double()[0]
                em=e.mean(1,keepdim=True);dm=d.mean(1,keepdim=True);ev=e-em;dv=d-dm
                def dot(x,y):return (x*y).mean((-1,-2))
                c=2*dot(ev,dv);de=dot(dv,dv);m=(2*dot(em,dm)-dot(dm,dm)).expand_as(c)
                cross=2*(dot(em,dv)+dot(ev,dm)-dot(dm,dv))
                total=dot(e,e)-dot(truth-z,truth-z);net=c-de
                torch.testing.assert_close(total,m+net+cross,atol=2e-13,rtol=1e-9)
                assert cross.mean(1).abs().max()<2e-13
                rv=raw-raw.mean(1,keepdim=True)
                chunks.append(torch.stack([dot(rv,rv),dot(ev,ev),de,c,net,m,cross,total],-1).cpu().numpy())
        np.savez_compressed(dest/(str(s)+'.npz'),v=np.stack(chunks),metrics=LEAD_PARTS,
                        files=np.array([r[0] for r in ids]),starts=np.array([r[2] for r in ids]))
    print(role,'lead identities',len(ids)*3,flush=True)


if __name__=='__main__':
    w.setup()
    for r in ROLES:leads(r)
