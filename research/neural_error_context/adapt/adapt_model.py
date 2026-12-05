"""Per-issue ridge calibration on observed auxiliary forecast errors, then signed correction of v."""
import torch
from torch import nn
from torch.nn import functional as F
from history import features,risk_logits
from readout_parts import restore_parts
from motion import ROOT,restore_motion,pool

def unit(x):
    m=x.mean(2,keepdim=True);p=(x-m).square().mean(2)
    s=(pool(p)+.03*p.mean((-2,-1),keepdim=True)+1e-10).sqrt()
    return m,s

def tile(z):
    # B,C,P,T,H,W -> B,C,8,8,T*4*8,P (one independent spatial support per component)
    b,c,p,t,h,w=z.shape
    return z.reshape(b,c,p,t,h//4,4,w//8,8).permute(0,1,4,6,3,5,7,2).reshape(b,c,h//4,w//8,t*32,p)

def untile(z):
    return z.repeat_interleave(4,2).repeat_interleave(8,3)

def all_moves(law,series):
    b,c,t,h,w=series.shape
    seq=[series[:,:,j:t-2+j].transpose(1,2).reshape(-1,c,h,w) for j in range(3)]
    pred=law(*seq).reshape(b,t-2,c,3,h,w).permute(0,2,3,1,4,5)
    return pred-series[:,:,None,2:]

def design(move,last,magnitude,offset):
    # Two genuinely learned directions, previous physical velocity and local signed bias.
    j=0 if offset==1 else 2
    base=move[:,:,j]
    return base,torch.stack((base/magnitude,offset*last/magnitude,
        offset*(move[:,:,2]*.25-move[:,:,0])/magnitude,torch.ones_like(base)),2)

def support(law,x):
    m,s=unit(x);s3=s[:,:,None];moves=all_moves(law,x)
    coeff=[];diagn=[]
    for off in (1,4):
        sl=slice(2,14)
        dx=x[:,:,4:16]-x[:,:,3:15]
        base,phi=design(moves[:,:,:,sl],dx,s3,off)
        error=(x[:,:,4+off:16+off]-x[:,:,4:16]-base)/s3
        a=tile(phi);y=tile(error[:,:,None])
        g=a.transpose(-1,-2)@a/a.shape[-2];rhs=a.transpose(-1,-2)@y/a.shape[-2]
        lam=(.05*g.diagonal(dim1=-2,dim2=-1).mean(-1,keepdim=True)+.01)
        z=torch.linalg.solve(g+lam[...,None]*torch.eye(4,device=x.device),rhs).squeeze(-1)
        z=2*torch.tanh(z/2)
        resid=y-a@z[...,None]
        coeff.append(untile(z).permute(0,1,4,2,3)[:,:,:,None])
        for v in (y,resid):
            loss=v.square().mean((-2,-1))
            diagn.append(untile(loss).clamp_min(1e-7).log())
    diag=torch.stack(diagn,2)
    return m,s,coeff,diag

def path(law,x,q,s,coef):
    prefix=torch.cat((x[:,:,-6:],q),2);moves=all_moves(law,prefix);out=[]
    for j,off in enumerate((1,4)):
        i=6-off
        start=prefix[:,:,i:i+20];last=start-prefix[:,:,i-1:i+19]
        base,phi=design(moves[:,:,:,i-2:i+18],last,s[:,:,None],off)
        delta=(phi*coef[j]).sum(2)
        out.extend(((start+base-q)/s[:,:,None],delta))
    return torch.stack(out,2).clamp(-160,160)

class Context:
    def __init__(self,device='cuda'):
        self.motion=restore_motion(device);self.history=restore_parts('learned_risk',42,device)
    @torch.no_grad()
    def prepare(self,x):
        m,s,co,diag=support(self.motion,x)
        fs=features(x);h=self.history.from_features(fs)
        emp=fs[2]+fs[1][:,:,None]*(risk_logits(fs[-1]).softmax(2)*fs[3]).sum(2)
        return m,s,co,diag,h,emp,path(self.motion,x,h,s,co)
    @torch.no_grad()
    def packed(self,x,b,v,prepared=None):
        m,s,co,diag,h,emp,eh=self.prepare(x) if prepared is None else prepared
        ev=path(self.motion,x,v,s,co)
        return [m,s,diag,h,emp,eh,ev,v,b]

class Calibrator(nn.Module):
    def __init__(self,arm='adapt'):
        super().__init__();self.arm=arm
        self.steps=nn.Sequential(nn.Conv2d(12,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,4,1))
        self.decoder=nn.Sequential(nn.Conv2d(37,32,1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,12,1))
        nn.init.zeros_(self.steps[-1].weight);nn.init.zeros_(self.steps[-1].bias)
        nn.init.zeros_(self.decoder[-1].weight);nn.init.zeros_(self.decoder[-1].bias)
    def forward(self,packed):
        m,s,diag,h,emp,eh,ev,v,b=packed
        if self.arm=='h_only':v=b=h;ev=eh
        if self.arm=='q_only':h=emp=v;eh=ev
        if self.arm=='no_support':diag=torch.zeros_like(diag)
        n,c,t,hh,w=h.shape;sc=s[:,:,None]
        z=torch.cat((diag.flatten(1,2).clamp(-14,12),s.log().clamp(-16,3),(m[:,:,0]/.1).asinh()),1)
        alpha=2*self.steps(z).sigmoid().reshape(n,c,2,1,hh,w)
        if self.arm in ('no_adapt','no_support'):alpha=torch.zeros_like(alpha)
        if self.arm=='fixed':alpha=torch.ones_like(alpha)
        eh0=eh[:,:,(0,2)];ev0=ev[:,:,(0,2)]
        sh=alpha*eh[:,:,(1,3)];sv=alpha*ev[:,:,(1,3)]
        dh=eh0+sh;dv=ev0+sv
        phys=[(h-m)/sc,(v-m)/sc,(h-emp)/sc,(v-b)/sc,(v-h)/sc]
        errs=[a.flatten(1,2) for a in (dh,dv,sh,sv)]
        tt=torch.linspace(0,1,20,device=h.device)[None,None,:,None,None].expand(n,1,-1,hh,w)
        inp=torch.cat([*(a.asinh() for a in phys),*(a.asinh() for a in errs),diag.flatten(1,2)[:,:,None].expand(-1,-1,t,-1,-1).clamp(-14,12),s.log()[:,:,None].expand(-1,-1,t,-1,-1).clamp(-16,3),tt],1)
        small=F.avg_pool2d(inp.transpose(1,2).flatten(0,1),2)
        zz=F.interpolate(self.decoder(small.contiguous(memory_format=torch.channels_last)).float(),size=(hh,w),mode="bilinear",align_corners=False)
        out=zz.float().reshape(n,t,6,2,hh,w).permute(0,3,2,1,4,5)
        gate=out[:,:,0].sigmoid()
        if self.arm=='direct_y':base=m
        else:base=h+gate*(v-h)
        if self.arm=='convex':return base,gate,torch.zeros_like(h)
        signed=sc*(2*out[:,:,1].tanh()+(out[:,:,2:4].tanh()*dh.clamp(-7,7)).sum(2)+(out[:,:,4:6].tanh()*dv.clamp(-7,7)).sum(2))
        return base+signed,gate,signed

class AdaptIssue:
    """Receives already issued strong direct v and native b. No new native sampling."""
    def __init__(self,arm='adapt',seed=42,tag='',device='cuda'):
        self.encoder=Context(device);self.model=Calibrator(arm).to(device).eval()
        ck=torch.load(ROOT/f'a_{arm}_{seed}{tag}.pt',map_location=device);self.model.load_state_dict(ck['weights'])
    @torch.inference_mode()
    def __call__(self,x,b,v):
        return self.model(self.encoder.packed(x,b,v))[0]

def simple(p):
    m,s,d,h,emp,eh,ev,v,b=p
    hh=eh[:,:,(0,2)]+eh[:,:,(1,3)];qq=ev[:,:,(0,2)]+ev[:,:,(1,3)]
    # Same X-only local ridge. Use fitted auxiliary law's consistency at each issued path.
    rh=pool(hh.square().mean(2));rq=pool(qq.square().mean(2))
    a=(rh+.01)/(rh+rq+.02)
    return h+a*(v-h),a
