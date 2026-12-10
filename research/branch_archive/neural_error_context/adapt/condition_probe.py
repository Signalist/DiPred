"""Does an observed support update improve the next actual local-law prediction? No future inputs."""
import argparse
import numpy as np
import pandas as pd
import torch
from adapt_model import ROOT,all_moves,tile,untile,unit,design
from motion import restore_motion
from adapt_score import data,PHASES
from fit_state import device

def coefficients(a,y):
    a=tile(a);y=tile(y[:,:,None])
    g=a.transpose(-1,-2)@a/a.shape[-2];r=a.transpose(-1,-2)@y/a.shape[-2]
    lam=.05*g.diagonal(dim1=-2,dim2=-1).mean(-1,keepdim=True)+.01
    w=torch.linalg.solve(g+lam[...,None]*torch.eye(4,device=a.device),r).squeeze(-1)
    bias=untile(y.mean((-2,-1)))[:,:,None]
    return untile(2*(w/2).tanh()).permute(0,1,4,2,3)[:,:,:,None],bias

@torch.inference_mode()
def run(phases):
    device();law=restore_motion();out=[]
    for ph in phases:
        for metadata,packet in data(ph):
            x,y=packet['x'],packet['y'];_,s=unit(x);s=s[:,:,None];moves=all_moves(law,x)
            for kind in ('within','boundary'):
                # The held observations in the within case never contribute to scale or fitting.
                if kind=='within': _,sfit=unit(x[:,:,:12]);sfit=sfit[:,:,None]
                else:sfit=s
                for lag in (1,4):
                    maxcut=8 if kind=='within' else 16
                    old,phi=design(moves[:,:,:,2:maxcut-2],x[:,:,4:maxcut]-x[:,:,3:maxcut-1],sfit,lag)
                    err=(x[:,:,4+lag:maxcut+lag]-x[:,:,4:maxcut]-old)/sfit
                    w,bias=coefficients(phi,err)
                    if kind=='within':
                        state=x[:,:,12:16];target=x[:,:,12+lag:16+lag]
                        d,f=design(moves[:,:,:,10:14],state-x[:,:,11:15],sfit,lag)
                    else:
                        state=x[:,:,-1:];target=y[:,:,lag-1:lag]
                        d,f=design(moves[:,:,:,-1:],state-x[:,:,-2:-1],sfit,lag)
                    raw=state+d;adjust=sfit*(f*w).sum(2)
                    ms=lambda a:a.square().mean((1,2,3,4))
                    velocity=x[:,:,12:16]-x[:,:,11:15] if kind=='within' else x[:,:,-1:]-x[:,:,-2:-1]
                    vals=dict(raw=ms(raw-target),adapt=ms(raw+adjust-target),bias=ms(raw+sfit*bias-target),
                        persistence=ms(state-target),linear=ms(state+lag*velocity-target),energy=ms(adjust),
                        dot=((target-raw)*adjust).mean((1,2,3,4)))
                    vv=torch.stack(list(vals.values()),1).cpu().numpy()
                    out.extend(dict(**r,kind=kind,lag=lag,**dict(zip(vals,row))) for r,row in zip(metadata,vv))
    d=pd.DataFrame(out);tag='_source' if tuple(phases)==('source_selection',) else ''
    d.to_csv(ROOT/f'realized_local{tag}.csv.gz',index=False)
    tab=d[d.unique].groupby(['phase','split','file','kind','lag'])[list(vals)].mean().groupby(['phase','split','kind','lag']).mean()
    tab.to_csv(ROOT/f'realized_summary{tag}.csv');print((tab*1e6).round(2).to_string())
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--phases',nargs='+',default=['source_selection',*PHASES]);run(ap.parse_args().phases)
