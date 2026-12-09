"""Analytic travelling-wave positive control, excluded from physical PDE scores."""
import pandas as pd
import torch
from .model import Closure
from .common import job,OUT

def waves(n,rng):
    phase=torch.rand(n,1,1,1,generator=rng)*6.283185
    amp=.005+.02*torch.rand(n,1,1,1,generator=rng)
    x=torch.arange(64)[None,None,None,:]*2*torch.pi/64
    y=torch.arange(32)[None,None,:,None]*2*torch.pi/32
    t=torch.arange(20)[None,:,None,None]*torch.pi/2
    field=amp[:,None]*torch.stack([torch.sin(t+x+y+phase),torch.cos(t+x+y+phase)],1)
    # Construct exact zero-mean four-frame groups even in finite precision.
    first=field[:,:,:2];return torch.cat([first,-first],2).repeat(1,1,5,1,1).cuda()

def trial(net,h):
    z=anchor=scale=None;zero=torch.zeros_like(h);loss=[]
    for j in range(3):
        q,z,anchor,scale,_=net.correct(h if j==0 else zero,zero,zero,z,anchor,scale)
        target=h*(.8**(j+1));loss.append((q-target).square().mean()/target.square().mean())
    return torch.stack(loss)

def main():
    rows=[]
    for k in ("POOL","FULL","CARRY"):
        with job("K-"+k,"program","controls",dict(seed=337,updates=650,geometry="analytic periodic wave")) as stat:
            torch.manual_seed(337);net=Closure(k,32).cuda();rng=torch.Generator().manual_seed(4641)
            val=waves(24,torch.Generator().manual_seed(1154))
            opt=torch.optim.AdamW(net.parameters(),lr=.001)
            for i in range(651):
                if i in (0,100,300,650):
                    with torch.no_grad():v=trial(net,val).tolist()
                    rows.append([k,i,*v])
                if i==650:break
                score=trial(net,waves(4,rng));opt.zero_grad();score.mean().backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
            stat.update(result="controls/waves.csv",final_nmse=v)
            pd.DataFrame(rows,columns=["kind","steps","window1","window2","window3"]).to_csv(OUT/"controls/waves.csv",index=False)
if __name__=="__main__":main()

