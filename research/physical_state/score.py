"""Score saved forecasts only after issue, per file and physical lead."""
import argparse
import hashlib
import json
import pandas as pd
import torch
from .data import Bases,HERE,OUT,ROLES,read_cases,common_tape,common_windows
from .fit import load_weights
from .model import ARMS,correct
from .stream import Forecast
from .diagnostics import spatial_band


class Scores:
    def __init__(self,rows):
        self.rows=rows
        self.frames=[]
        self.blocks=[]

    def add(self,i,j,arm,p,y,initial):
        e=(p-y).double()
        leads=e.square().mean((-1,-2))
        mean=e.mean(2,keepdim=True)
        spec,high=spatial_band(e)
        temp=torch.fft.rfft(e,dim=2,norm='ortho')
        # For real signals negative temporal frequencies have matching energy.
        high_t=(2*temp[:,:,4:-1].abs().square().sum(2)+temp[:,:,-1].abs().square()).mean((-1,-2))/20
        values=dict(mse=leads.mean(2),mean=mean.square().mean((2,3,4)),dynamic=(e-mean).square().mean((2,3,4)),
                    high_k=(spec*high).abs().square().mean((2,3,4)),high_t=high_t,
                    peak=p.abs().amax((2,3,4)),failed=(~p.isfinite()).flatten(2).any(2) |
                    (p.abs().amax((2,3,4)) > 100*initial.abs().amax((1,2,3,4))[:,None]))
        vals=torch.stack(list(values.values()),-1).cpu().numpy()
        l=leads.cpu().numpy()
        for n in range(len(y)):
            r=self.rows[i+n]
            for c in range(2):
                meta=(arm,r['file'],r['start'],r['re'],r['aoa'],j+1,'uv'[c])
                self.blocks.append((*meta,*vals[n,c]))
                self.frames.extend((*meta,20*j+k+1,v) for k,v in enumerate(l[n,c]))
        self.keys=list(values)

    def save(self,prefix):
        keys=['arm','file','start','re','aoa','block','channel']
        pd.DataFrame(self.blocks,columns=keys+self.keys).to_csv(OUT/(prefix+'-blocks.csv.gz'),index=False,float_format='%.10g')
        pd.DataFrame(self.frames,columns=keys+['frame','mse']).to_csv(OUT/(prefix+'-frames.csv.gz'),index=False,float_format='%.10g')


@torch.no_grad()
def run(base,role,proto,mode):
    uv,rows=read_cases(role)
    pair=common_tape(base,role,proto,uv,rows)
    ops,heads=load_weights(proto)
    scores=Scores(rows)
    if mode=='short' or proto=='B':
        for i,j,h,r,b,p,y in common_windows(uv,pair,proto):
            ref=b if mode=='short' else p
            x=uv[i:i+len(h),:,:20].cuda()
            scores.add(i,j,'reference',ref,y,x)
            for arm in ARMS:
                pred=correct(arm,h,r,b,ref,ops,heads['native' if mode=='short' else 'strong',arm])
                scores.add(i,j,arm,pred,y,x)
    else:
        for i in range(0,len(uv),5):
            seq=uv[i:i+5].cuda()
            x=seq[:,:,:20]
            for arm in ('reference',*ARMS):
                stream=Forecast(x,proto,arm,base,(ops,heads))
                for j in range(9):
                    p=stream.issue()
                    y=seq[:,:,20*j+20:20*j+40]
                    scores.add(i,j,arm,p,y,x)
    scores.save(f'{mode}-{role}-{proto}')
    print(mode,role,proto,flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['short','long'])
    ap.add_argument('roles',nargs='+',choices=ROLES)
    opts=ap.parse_args()
    lock=json.loads((OUT/'fit-lock.json').read_text())
    assert all(hashlib.sha256((HERE/p).read_bytes()).hexdigest()==v for p,v in lock.items())
    base=Bases()
    for role in opts.roles:
        for proto in ('A','B'):
            run(base,role,proto,opts.mode)

if __name__=='__main__':
    main()

