"""Bound signed reference influence using the within-X residual scale and its directional credit."""
import torch
from torch import nn
from torch.nn import functional as F
from process import blk,unblk
from adapt_model import Context,ROOT
from anchor_probe import discrepancy

class RadiusUpdate(nn.Module):
    def __init__(self,arm='radius'):
        super().__init__();self.arm=arm
        self.local=nn.Sequential(nn.Conv2d(20,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,8,1))
        self.response=nn.Sequential(nn.Conv2d(25,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,32,1),nn.SiLU(),nn.Conv2d(32,14,1))
        for block in (self.local,self.response):
            nn.init.zeros_(block[-1].weight);nn.init.zeros_(block[-1].bias)
    def forward(self,p):
        m,s,d,h,emp,eh,ev,v,b=p[:9];state=p[-1]
        n,c,t,ht,w=v.shape;_,_,_,_,gx,gy=state.shape
        s2=F.avg_pool2d(s.square(),(4,8))[:,:,None]
        C,E,R=state.unbind(2)
        if self.arm=='radius_blind':
            C=torch.zeros_like(C);E=s2.expand_as(E);R=s2.expand_as(R)
        numer=C/(E*R+1e-18).sqrt()
        z=torch.cat((numer.flatten(1,2),(E/s2+1e-8).log().clamp(-16,16).flatten(1,2),(R/s2+1e-8).log().clamp(-16,16).flatten(1,2),s2[:,:,0].log().clamp(-20,4)),1)
        u=self.local(z).float().reshape(n,c,4,gx,gy)
        gamma=(.02+F.softplus(u[:,:,0]))[:,:,None]
        prior=u[:,:,1,None].tanh()
        coefficient=1.5*((C+gamma*R*prior)/(E+gamma*R+1e-14)/1.5).tanh()
        if self.arm in ('radius_noadapt','radius_blind'):coefficient=prior.expand_as(coefficient)
        idx=torch.tensor([0]*2+[1]*3+[2]*15,device=h.device)
        a=coefficient.index_select(2,idx).permute(0,1,3,4,2)[...,None]
        ehist=blk(emp-h)
        h0=blk(h)+a*ehist
        # Measured residual of this locally updated history in actual squared velocity units.
        pred_risk=(R-2*coefficient*C+coefficient.square()*E).clamp_min(1e-14)
        rr=pred_risk.index_select(2,idx).permute(0,1,3,4,2)[...,None]
        delta=blk(v)-h0
        if self.arm=='radius_h':delta=torch.zeros_like(delta)
        point=delta.square().mean(-1,keepdim=True)
        base=(rr+.02*s2.permute(0,1,3,4,2)[...,None]).clamp_min(1e-13)
        ratio=(point/base).clamp_min(1e-10).log().clamp(-18,18)
        def mat(z):return z.permute(0,1,4,2,3)
        norms=[]
        for zz in (eh[:,:,0],eh[:,:,2],ev[:,:,0],ev[:,:,2],(v-b)/s[:,:,None],(emp-h)/s[:,:,None]):
            norms.append(mat((blk(zz).square().mean(-1)+1e-8).log().clamp(-14,14)))
        lead=torch.linspace(0,1,t,device=h.device)[None,None,:,None,None].expand(n,1,-1,gx,gy)
        inp=torch.cat((mat(ratio[...,0]),mat((base[...,0]+1e-12).log().clamp(-22,4)),mat(a[...,0]),*norms,
                       F.avg_pool2d(d.flatten(1,2),(4,8))[:,:,None].expand(-1,-1,t,-1,-1)[:,:6].clamp(-14,14),lead),1)
        o=self.response(inp.transpose(1,2).reshape(n*t,-1,gx,gy).contiguous(memory_format=torch.channels_last)).float()
        o=o.reshape(n,t,c,7,gx,gy).permute(0,2,4,5,1,3)
        # Heavy-tailed likelihood has bounded redescending influence for exponent above 1/2 of squared discrepancy.
        radius=3*o[...,0:1].tanh()+2.0
        power=.60+F.softplus(o[...,1:2])
        gate=torch.sigmoid(power*(radius-ratio))
        def motion_err(e):
            return blk((e[:,:,0]+e[:,:,1])*s[:,:,None])
        qlaw=motion_err(ev);hlaw=motion_err(eh)
        # Cross-component and local law edits share the same reliability cap.
        adjust=base.sqrt()*(o[...,2:3].tanh()+o[...,3:4].tanh()*(qlaw/base.sqrt()).clamp(-4,4)+
                        o[...,4:5].tanh()*(hlaw/base.sqrt()).clamp(-4,4)+o[...,5:6].tanh()*(delta.flip(1)/base.sqrt()).clamp(-4,4))
        signed=gate*adjust
        if self.arm=='radius_h':gate=gate*0;signed=signed*0
        z=h0+gate*delta+signed
        return unblk(z),unblk(gate.expand_as(delta)),unblk(signed)
class RadiusIssue:
    def __init__(self,arm='radius',seed=42,tag='_biv',device='cuda'):
        self.ctx=Context(device);self.net=RadiusUpdate(arm).to(device).eval();self.tag=tag
        if 'biv' in tag:
            from adapt_score import Biv
            self.ref=Biv()
        self.net.load_state_dict(torch.load(ROOT/f'a_{arm}_{seed}{tag}.pt',map_location=device)['weights'])
    @torch.inference_mode()
    def __call__(self,x,b,v):
        q=self.ref(x,b,v) if 'biv' in self.tag else v
        return self.net([*self.ctx.packed(x,b,q),discrepancy(self.ctx,x)])[0]
