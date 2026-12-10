"""Quadratic reconstruction on physical time with sample-fitted, signed neural motion constraints."""
import torch
from torch import nn
from torch.nn import functional as F
from adapt_model import ROOT,Context

def blk(x):
    b,c,t,h,w=x.shape
    return x.reshape(b,c,t,h//4,4,w//8,8).permute(0,1,3,5,2,4,6).reshape(b,c,h//4,w//8,t,32)
def unblk(x):
    b,c,gh,gw,t,_=x.shape
    return x.reshape(b,c,gh,gw,t,4,8).permute(0,1,4,2,5,3,6).reshape(b,c,t,gh*4,gw*8)
def pooled(x):
    return blk(x).mean(-1).permute(0,1,4,2,3)
def diffmat(t,lag,d):
    kk=torch.eye(t,device=d)
    kk[lag:,:-lag]-=torch.eye(t-lag,device=d)
    return kk

class Process(nn.Module):
    def __init__(self,arm='process'):
        super().__init__();self.arm=arm
        self.enc=nn.Sequential(nn.Conv2d(31,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,32,1),nn.SiLU(),nn.Conv2d(32,24,1))
        nn.init.zeros_(self.enc[-1].weight);nn.init.zeros_(self.enc[-1].bias)

    def forward(self,p):
        m,s,diag,h,emp,eh,ev,v,b=p
        if self.arm=='process_h':v=b=h;ev=eh
        if self.arm=='process_q':h=emp=v;eh=ev
        n,c,t,ht,wd=v.shape;sc=s[:,:,None];gap=(v-h)/sc
        ph=(h-m)/sc;pv=(v-m)/sc;em=(emp-h)/sc
        raw=[gap,pv,ph,em,(v-b)/sc]
        stat=[pooled(z.square()).clamp_min(1e-8).log().clamp(-14,14) for z in raw]
        e0=[pooled(z[:,:,0].square()).clamp_min(1e-8).log().clamp(-14,14) for z in (eh,ev)]
        change=[pooled(z[:,:,1].square()).clamp_min(1e-8).log().clamp(-14,14) for z in (eh,ev)]
        gx,gy=stat[0].shape[-2:];tt=v.new_tensor(range(t))[None,None,:,None,None].expand(n,1,-1,gx,gy)/(t-1)
        obs=F.avg_pool2d(diag.flatten(1,2), (4,8)).clamp(-14,14)[:,:,None].expand(-1,-1,t,-1,-1)
        level=F.avg_pool2d(m[:,:,0],(4,8)).div(.1).asinh()[:,:,None].expand(-1,-1,t,-1,-1)
        scales=F.avg_pool2d(s.log(),(4,8)).clamp(-16,3)[:,:,None].expand(-1,-1,t,-1,-1)
        if self.arm=='process_noadapt':
            change=[torch.zeros_like(z) for z in change]
        info=torch.cat([*stat,*e0,*change,obs,level,scales,tt],1)
        u=self.enc(info.transpose(1,2).reshape(n*t,-1,gx,gy).contiguous(memory_format=torch.channels_last)).float()
        u=u.reshape(n,t,c,12,gx,gy).permute(0,2,4,5,1,3)
        # Source-learned robustness: penalise a very discrepant reference by its local discrepancy in observed units.
        dist=stat[0].permute(0,1,3,4,2)
        gate=torch.sigmoid(2+u[...,:3]-F.softplus(u[...,3:4])*F.softplus(dist[...,None]))
        al=2*torch.sigmoid(u[...,4]);al=al[...,None]
        if self.arm=='process_noadapt':al=al*0
        if self.arm=='process_fixed':al=al*0+1
        dd=blk(gap);ee=blk(em)
        r0=gate[...,0,None]*dd+(1-gate[...,0,None])*u[...,5,None].tanh()*ee
        eye=torch.eye(t,device=v.device)
        lhs=eye.expand(n,c,gx,gy,t,t)
        rhs=r0
        for j,lag in enumerate((1,4)):
            D=diffmat(t,lag,v.device)
            g=gate[...,j+1,None]
            hdef=blk(eh[:,:,2*j])+al*blk(eh[:,:,2*j+1])
            vdef=blk(ev[:,:,2*j])+al*blk(ev[:,:,2*j+1])
            ds=g*(D@dd)+(1-g)*torch.sigmoid(u[...,6+j,None])*hdef+g*torch.sigmoid(u[...,8+j,None])*vdef
            lam=F.softplus(u[...,10+j]).clamp(max=50)
            if self.arm=='process_level':lam=lam*0
            with torch.autocast('cuda',enabled=False):
                lhs=lhs+D.T@(lam[...,None]*D)
                rhs=rhs+D.T@(lam[...,None]*ds)
        with torch.autocast('cuda',enabled=False):
            solved=torch.linalg.solve(lhs.float(),rhs.float())
        z=h+sc*unblk(solved)
        gateout=unblk(gate[...,0,None].expand_as(dd))
        return z,gateout,z-h-gateout*(v-h)

class ProcessIssue:
    def __init__(self,arm='process',seed=42,tag='',device='cuda'):
        self.context=Context(device);self.model=Process(arm).to(device).eval();self.tag=tag
        if 'biv' in tag:
            from adapt_score import Biv
            self.ref=Biv()
        self.model.load_state_dict(torch.load(ROOT/f'a_{arm}_{seed}{tag}.pt',map_location=device)['weights'])
    @torch.inference_mode()
    def __call__(self,x,b,v):
        q=self.ref(x,b,v) if 'biv' in self.tag else v
        model_b=q if self.tag.endswith(("_hide","_natural")) else b
        return self.model(self.context.packed(x,model_b,q))[0]
