"""Offline descriptive geometry of donor and target residual maps at the matched origin."""
import numpy as np
import pandas as pd
import torch
from .common import OUT,parent
from .analyze import ROLES
from .panels import stream


def geometry(a,b):
    x=a.flatten();y=b.flatten()
    return float(torch.dot(x,y)/(x.norm()*y.norm()).clamp_min(1.e-30)),float((x-y).square().mean())


def run():
    records=[]
    for role in ROLES:
        (_,b,y),ids,_,_=stream(role)
        maps=(y-b).mean((1,3),dtype=torch.float64).cpu()
        targets=[i for i,v in enumerate(ids) if v[2]==600]
        for i in targets:
            name,grp,_,_=ids[i]
            domain=grp if role in ('expanded','long') else role
            peers=[j for j in targets if j!=i and (role not in ('expanded','long') or ids[j][1]==grp)]
            for age in (1,2,3):
                for centering in ('raw','centered'):
                    def get(j):
                        a=maps[j]
                        return a if centering=='raw' else a-a.mean((-2,-1),keepdim=True)
                    own=geometry(get(i),get(i-age))
                    cross=np.mean([geometry(get(i),get(j-age)) for j in peers],axis=0)
                    records.append(dict(role=role,cohort=domain,file=name,age=age,centering=centering,
                                        same_cos=own[0],other_cos=cross[0],same_mse=own[1],other_mse=cross[1]))
    pd.DataFrame(records).to_csv(OUT/'spatial-geometry.csv',index=False)


if __name__=='__main__':parent.setup();run()
