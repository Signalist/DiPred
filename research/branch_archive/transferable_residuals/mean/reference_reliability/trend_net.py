"""Measured two-reference local covariance and shrinkage for linear historical continuation."""
from risk_net import torch,nn,F,EPS,pool,up,ratio,features

def basis(h):
    mean=h.mean(2,keepdim=True)
    return mean,h[:,:,-1:]-mean,h[:,:,-4:].mean(2,keepdim=True)-h[:,:,-8:-4].mean(2,keepdim=True)
def gram_cv(x):
    blocks=[]
    for leads in ((1,2,3),(4,6,8)):
        rows=[]
        for j in (8,10,12):
            m,d,s=basis(x[:,:,:j]);t=x[:,:,torch.tensor([j-1+l for l in leads],device=x.device)]-m
            tv=t.mean(2,keepdim=True)
            rows.append(torch.cat([t.square().mean(2,keepdim=True),d.square(),s.square(),d*s,tv*d,tv*s],2))
        blocks.append(pool(torch.stack(rows).mean(0)))
    return blocks
class TrendMix(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        self.gate=nn.Sequential(nn.Conv2d(21,24,1),nn.SiLU(),nn.Conv2d(24,24,1),nn.SiLU(),nn.Conv2d(24,6,1))
        nn.init.zeros_(self.gate[-1].weight);nn.init.zeros_(self.gate[-1].bias)
    def forward(self,x,q,details=False):
        if self.arm in ('hist_clean','trend_hist_direct'):
            q=x.mean(2,keepdim=True).expand_as(x)
        feat,_,_=features(x,q);m,d,s=basis(x);n,c,t,_,h,w=feat.shape
        g1,g2=gram_cv(x)
        broad=lambda a:a[:,:,None].expand(-1,-1,t,-1,-1)
        r=q-m
        extra=[]
        for g in [g1,g2]:
            y2,a,b,cov,yt,ys=g.unbind(2)
            extra.extend([broad(cov/(a*b+EPS**2).sqrt().clamp_min(EPS)),broad(ys/(y2*b+EPS**2).sqrt().clamp_min(EPS))])
        rx=pool(r.square())
        for delta in (d,s):
            extra.append(pool(r*delta)/(rx*pool(delta.square())+EPS**2).sqrt())
        feat=torch.cat([feat,torch.stack(extra,3).clamp(-1,1)],3)
        gs=self.gate(feat.flatten(0,2)).reshape(n,c,t,6,h,w)
        g,hreg,g0,g1out,trust_offset,exponent=gs.unbind(3)
        gs=g.sigmoid()
        m2,a,b,ab,u,v=[gs*broad(p)+(1-gs)*broad(qs) for p,qs in zip(g1.unbind(2),g2.unbind(2))]
        if self.arm in ('trend_free','trend_hist_direct'):
            alpha=2*g0.sigmoid()-.5
            beta=2*g1out.tanh()
            trust=trust_offset.sigmoid()
        else:
            # The prior and ridge are learned; the diagonal floor preserves stability
            # even on exactly stationary sites and collinear regressors.
            lam=.02+F.softplus(hreg-2)
            da=lam*(a+.05*m2+EPS)
            db=lam*(b+.05*m2+EPS)
            det=((a+da)*(b+db)-ab.square()).clamp_min(EPS**2)
            ar=u+da*g0.sigmoid()
            br=v+db*g1out.tanh()
            alpha=(((b+db)*ar-ab*br)/det).clamp(-1,2)
            beta=(((a+da)*br-ab*ar)/det).clamp(-2,2)
            pred_risk=(m2-2*(alpha*u+beta*v)+alpha.square()*a+2*alpha*beta*ab+beta.square()*b).clamp_min(EPS)
            hist=up(alpha,x.shape[-2:])*d+up(beta,x.shape[-2:])*s
            gap=pool((r-hist).square())
            trust=(trust_offset+(.5+F.softplus(exponent))*(pred_risk/(gap+EPS)).clamp_min(1e-9).log()).sigmoid()
        hist=up(alpha,x.shape[-2:])*d+up(beta,x.shape[-2:])*s
        tq=torch.zeros_like(hist) if self.arm in ('hist_clean','trend_hist_direct') else up(trust,x.shape[-2:]);pred=m+torch.lerp(hist,r,tq)
        # Return historical increment instead of treating extrapolation as last-frame weight.
        return (pred,tq,up(alpha,x.shape[-2:]),hist,up(beta,x.shape[-2:])) if details else pred
