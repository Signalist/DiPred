"""Learn local q utility around a separately trained, X-only frozen history estimator."""
import hashlib
from risk_net import HERE,torch,nn,F,EPS,pool,up,features
from trend_net import TrendMix,gram_cv

class AnchoredRisk(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        self.hist=TrendMix('hist_clean').eval().requires_grad_(False)
        ck=torch.load(HERE/'hist_clean_42.pt',map_location='cpu')
        self.hist.load_state_dict(ck['weights'])
        self.gate=nn.Sequential(nn.Conv2d(15,24,1),nn.SiLU(),nn.Conv2d(24,24,1),nn.SiLU(),nn.Conv2d(24,3,1))
        nn.init.zeros_(self.gate[-1].weight);nn.init.zeros_(self.gate[-1].bias)
    def forward(self,x,q,details=False):
        with torch.no_grad():
            hist,_,alpha,_,beta=self.hist(x,q,True)
            g1,g2=gram_cv(x)
            lead=torch.arange(1,21,device=x.device,dtype=x.dtype)[None,None,:,None,None]
            mixing=lead/(lead+4)
            m2,a,b,ab,dt,ds=[(1-mixing)*pa[:,:,None]+mixing*pb[:,:,None] for pa,pb in zip(g1.unbind(2),g2.unbind(2))]
            al,be=pool(alpha),pool(beta)
            hist_risk=(m2-2*al*dt-2*be*ds+al.square()*a+be.square()*b+2*al*be*ab).clamp_min(EPS)
            f,_,_=features(x,q)
            n,c,t,k,height,width=f.shape
        coef=self.gate(f.flatten(0,2)).reshape(n,c,t,3,height,width)
        offset,power,penalty=coef.unbind(3)
        diff=(q-hist).square()
        if self.arm=='anchor_local':
            ne=F.avg_pool2d(diff.flatten(0,2)[:,None],3,stride=1,padding=1,count_include_pad=False).reshape_as(diff)
            discrepancy=(diff+ne)/2
            r=up(hist_risk,x.shape[-2:])
            offset,power,penalty=[up(item,x.shape[-2:]) for item in (offset,power,penalty)]
        else:
            discrepancy=pool(diff);r=hist_risk
        log_ratio=((r+EPS)/(discrepancy+EPS)).clamp(1e-8,1e8).log()
        surprise=(-.5*log_ratio).exp().clamp_max(25)-1
        logits=offset+(.5+F.softplus(power))*log_ratio-F.softplus(penalty-2)*surprise.relu()
        trust=logits.sigmoid()
        if self.arm!='anchor_local':trust=up(trust,x.shape[-2:])
        out=torch.lerp(hist,q,trust)
        return (out,trust,alpha,hist-x.mean(2,keepdim=True),beta) if details else out
