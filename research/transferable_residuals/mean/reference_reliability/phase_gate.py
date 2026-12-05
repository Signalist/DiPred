"""Discriminate equal-RMS phase errors by boundary continuity and local alignment."""
from risk_net import torch,nn,F,EPS,pool,up,ratio,features
from trend_net import TrendMix,basis
from risk_net import HERE

class PhaseGate(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.hist=TrendMix('hist_clean').eval().requires_grad_(False)
        self.hist.load_state_dict(torch.load(HERE/'hist_clean_42.pt',map_location='cpu')['weights'])
        self.gate=nn.Sequential(nn.Conv2d(25,24,1),nn.SiLU(),nn.Conv2d(24,24,1),nn.SiLU(),nn.Conv2d(24,1,1))
        nn.init.zeros_(self.gate[-1].weight);nn.init.zeros_(self.gate[-1].bias)
    def forward(self,x,q,details=False):
        with torch.no_grad():
            hist,_,alpha,history,beta=self.hist(x,q,True)
            base,_,_=features(x,q)
            m,d,s=basis(x);r=q-m
            def corr(a,b):return (pool(a*b)/(pool(a.square())*pool(b.square())+EPS**2).sqrt()).clamp(-1,1)
            last=x[:,:,-1:];xv=x[:,:,-1:]-x[:,:,-2:-1];qv=q[:,:,:1]-last
            slope=(q[:,:,3:4]-q[:,:,:1])/3
            h5=x[:,:,-5:].mean(2,keepdim=True)-m
            gq=q[:,:,1:]-q[:,:,:-1]
            def diff(q):return torch.cat([q[...,1:]-q[...,:-1],torch.zeros_like(q[...,:1])],-1)
            def spread(a):return a.expand(-1,-1,20,-1,-1)
            measured=[corr(r,d),corr(r,s),corr(r,h5),corr(diff(r),diff(d)),corr(diff(r),diff(s)),
                      spread(corr(qv,xv)),spread(corr(slope,s)),spread(corr(q[:,:,:2].mean(2,keepdim=True)-m,d)),
                      spread(ratio(pool(gq[:,:,:4].square().mean(2,keepdim=True)),pool(x.diff(dim=2)[:,:,-4:].square().mean(2,keepdim=True)))),
                      spread(ratio(pool(qv.square()),pool(xv.square())))]
            phase=torch.stack(measured,3)
            if self.arm=='phase_blind':phase=torch.zeros_like(phase)
            f=torch.cat([base,phase],3)
        n,c,t,_,h,w=f.shape
        odds=self.gate(f.flatten(0,2)).reshape(n,c,t,h,w)
        trust=up(odds.sigmoid(),x.shape[-2:]);field=torch.lerp(hist,q,trust)
        return (field,trust,alpha,history,beta) if details else field
