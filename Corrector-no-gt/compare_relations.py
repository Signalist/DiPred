"""Equal-time lags inside autonomous blocks, with independent observation of the score target."""
import torch
from flow import RESULTS,Native,blocks,cases,fields,table
from probe import cos,energy
from score import load


def compare():
    rows=cases('development',[400,40],200)
    native=Native()
    out=[]
    for stride in (5,10,20):
        for kind in ('native','analogsplit'):
            act=load(kind,stride,42)
            for i in range(0,len(rows),6):
                batch=rows[i:i+6]
                init=fields(batch,0,20)
                traj=list(blocks(native,init,200,stride,act))
                y=fields(batch,20,200)
                prev=None
                for t,h,b,p in traj:
                    r=y[:,:,t:t+stride]-b
                    m=r.mean(2,keepdim=True)
                    centered=r-m
                    vals=dict(common_fraction=energy(m)/energy(r),
                        lag1=cos(r[:,:,1:],r[:,:,:-1]),lag4=cos(r[:,:,4:],r[:,:,:-4]),
                        centered_lag1=cos(centered[:,:,1:],centered[:,:,:-1]),
                        centered_lag4=cos(centered[:,:,4:],centered[:,:,:-4]),
                        prior_residual_cos=cos(r[:,:,0],prev) if prev is not None else r.new_full((len(r),),float('nan')))
                    for j,case in enumerate(batch):
                        out.append(dict(file=case['file'],start=case['start'],first=t+1,arm=kind,stride=stride,
                                     **{k:float(v[j]) for k,v in vals.items()}))
                    prev=r[:,:,-1]
    table(RESULTS/'stride_relations.csv',out)


if __name__=='__main__':
    with torch.no_grad():
        compare()
