"""On untouched source files, distinguish local sign classification from full-field effects."""
import numpy as np
import pandas as pd
import torch
from plaus_data import HERE,VAL,device,data,batch
from plaus_net import deltas,matched_power
from local_energy import LocalEnergy
from fit_direction import restore
from action import tile,lift,rms


@torch.no_grad()
def run():
    device();ds=data()['validation'];m=LocalEnergy().cuda().eval()
    m.load_state_dict(restore('local').state_dict())
    rows=[];rng=np.random.default_rng(773)
    for r in VAL:
        d=ds[r]
        for i in range(0,len(d['rows']),4):
            sl=slice(i,i+4);x,b,c,y,scale,wrong=batch(d,sl);ctx,mean,sd=m.context(x,b);n=len(x)
            dest=y-c
            for arm,raw in [('target_direction',dest),('band_direction',b[:,:,5]-c),('time_difference',deltas(c,x,1)),('wrong_time',wrong-c)]:
                normalized=raw*lift(rms(sd.expand_as(c)).clamp_min(1e-7)/rms(raw).clamp_min(1e-7))
                plus=m.map_value(ctx,mean,sd,x,c+.12*normalized);minus=m.map_value(ctx,mean,sd,x,c-.12*normalized)
                target=tile(normalized*dest);margin=tile(plus-minus)
                correct=(target*margin>0).float()
                valid=target!=0
                accuracy=(correct*valid).flatten(1).sum(1)/valid.flatten(1).sum(1).clamp_min(1)
                w=target.abs().flatten(1);weighted=(w*correct.flatten(1)).sum(1)/w.sum(1).clamp_min(1e-20)
                for rec,(a,bv) in zip(d['rows'][sl],torch.stack((accuracy,weighted),1).tolist()):
                    rows.append(dict(**rec,role=r,probe=arm,accuracy=a,weighted_accuracy=bv))
    pd.DataFrame(rows).to_csv(HERE/'local_sign_test.csv.gz',index=False)


if __name__=='__main__':run()
