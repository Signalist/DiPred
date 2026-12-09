"""Offline finite-amplitude tests in temporal-phase and downstream-loss-sensitive directions."""
import pandas as pd
import torch
from .core import Endpoints,OUT,cases,step
from .diagnostics import load,rms

def main():
    ep=Endpoints();m,_=load('A-corr-direct-full-s42-n48-h2')
    seq,rows=cases('selection');out=[]
    for i,row in enumerate(rows):
        uv=seq[i:i+1].cuda()
        x=uv[:,:,:20].contiguous()
        with torch.no_grad():h,b,_=step(ep,m,'corr',x,x,torch.zeros_like(x),0)
        u=h.detach().requires_grad_()
        a=u;r=u-b
        for j in (1,2,3):
            q,bb,_=step(ep,m,'corr',x,a,r,j)
            a,r=q,q-bb
        # Uses a future label exclusively to select an offline stress direction.
        grad=torch.autograd.grad((a-uv[:,:,80:100]).square().mean(),u)[0].detach()
        phase=torch.cat([h[:,:,1:]-h[:,:,:-1],h[:,:,-1:]-h[:,:,-2:-1]],2)
        bias=h-uv[:,:,20:40]
        for name,v in [('phase',phase),('historical_error',bias),('loss_at_three',grad)]:
            v=v/rms(v).to(v).reshape(-1,1,1,1,1).clamp_min(1e-20)
            for eps in (1e-5,1e-4):
                with torch.no_grad():
                    a1,a2=h+eps*v,h-eps*v;r1,r2=a1-b,a2-b
                    scale=(rms(a1-a2).square()+rms(r1-r2).square()).sqrt()
                    for j in range(1,9):
                        p1,b1,_=step(ep,m,'corr',x,a1,r1,j);p2,b2,_=step(ep,m,'corr',x,a2,r2,j)
                        a1,r1=p1,p1-b1;a2,r2=p2,p2-b2
                        val=(rms(a1-a2).square()+rms(r1-r2).square()).sqrt()/scale
                        out.append([row['file'],row['start'],name,eps,j,float(val)])
    pd.DataFrame(out,columns=['file','start','direction','epsilon','lead','state_gain']).to_csv(OUT/'coherent-pulses.csv.gz',index=False)

if __name__=='__main__':main()
