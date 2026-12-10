"""Cross-validation of one local neural motion update inside a single observed prefix."""
import torch
from torch import nn
from torch.nn import functional as F
from adapt_model import Context,ROOT,support,unit,all_moves,design,tile,untile
from condition_probe import coefficients
from process import Process

@torch.inference_mode()
def local_credit(law,x):
    _,scale=unit(x[:,:,:12]);scale=scale[:,:,None];mv=all_moves(law,x);outs=[]
    for lag in (1,4):
        pre=x[:,:,4:8];inn,df=design(mv[:,:,:,2:6],pre-x[:,:,3:7],scale,lag)
        err=(x[:,:,4+lag:8+lag]-pre-inn)/scale
        w,_=coefficients(df,err)
        val=x[:,:,12:16];baseline,design2=design(mv[:,:,:,10:14],val-x[:,:,11:15],scale,lag)
        target=(x[:,:,12+lag:16+lag]-val-baseline)/scale
        dz=(design2*w).sum(2)
        signals=torch.stack((dz*target,dz.square(),target.square()),2)
        local=tile(signals).mean(-2)
        # A shared estimate uses exactly the same late targets. Compare local to shared credit.
        outs.append(local.permute(0,1,4,2,3))
    return torch.stack(outs,2).contiguous()

class Credited(nn.Module):
    def __init__(self,arm='credit'):
        super().__init__();self.arm=arm
        self.motion=Process('process')
        self.prior=nn.Sequential(nn.Conv2d(12,16,1),nn.SiLU(),nn.Conv2d(16,8,1))
        nn.init.zeros_(self.prior[-1].weight);nn.init.zeros_(self.prior[-1].bias)
    def step(self,p):
        credit=p[-1]
        if self.arm=='credit_shared':
            credit=credit.mean((-2,-1),keepdim=True).expand_as(credit)
        if self.arm=='credit_source':
            credit=torch.zeros_like(credit)
        C,E,R=credit.unbind(3)
        n,c,l,gx,gy=C.shape
        pooled=credit.mean((-2,-1),keepdim=True)
        cp,ep,rp=pooled.unbind(3)
        z=torch.cat(((C/(E*R+1e-9).sqrt()).flatten(1,2),(E+1e-8).log().clamp(-14,12).flatten(1,2),(R+1e-8).log().clamp(-14,12).flatten(1,2)),1)
        logits=self.prior(z).float().reshape(n,c,l,2,gx,gy)
        centre=logits[:,:,:,0].tanh()
        prec=(.002+F.softplus(logits[:,:,:,1]))*(ep+.05*rp+.01)
        local=(C+prec*centre)/(E+prec+1e-8)
        return (2*(local/2).tanh()).repeat_interleave(4,3).repeat_interleave(8,4)[:,:,:,None]
    def forward(self,p):
        step=self.step(p);m,s,d,h,emp,eh,ev,v,b=p[:9]
        def corrected(a):
            return torch.stack((a[:,:,0],step[:,:,0]*a[:,:,1],a[:,:,2],step[:,:,1]*a[:,:,3]),2)
        return self.motion([m,s,d,h,emp,corrected(eh),corrected(ev),v,b])

class CreditIssue:
    def __init__(self,arm='credit',seed=42,tag='',device='cuda'):
        self.ctx=Context(device);self.model=Credited(arm).to(device).eval();self.tag=tag
        if 'biv' in tag:
            from adapt_score import Biv
            self.reference=Biv()
        self.model.load_state_dict(torch.load(ROOT/f'a_{arm}_{seed}{tag}.pt',map_location=device)['weights'])
    @torch.inference_mode()
    def __call__(self,x,b,v):
        q=self.reference(x,b,v) if 'biv' in self.tag else v
        return self.model([*self.ctx.packed(x,b,q),local_credit(self.ctx.motion,x)])[0]
