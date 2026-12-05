"""One frozen issue, local backcast discrepancies and learned signed physical corrections."""
import torch
from torch import nn
from reverse_net import discrepancy

def tile(seq):
    n=len(seq)
    return seq.reshape(n,2,5,4,4,8,8,8).permute(0,2,4,6,1,3,5,7).reshape(n,5,4,8,512)
def untile(v):
    n=len(v)
    return v.reshape(n,5,4,8,2,4,8,8).permute(0,4,1,5,2,6,3,7).reshape(n,2,20,32,64)
def rms(v):return v.square().mean(-1).clamp_min(1e-16).sqrt()
def angle(a,b):return ((a*b).mean(-1)/(rms(a)*rms(b))).clamp(-1,1)
def extend(v):return v.expand(-1,-1,20,-1,-1)
def constant_block(v):
    return tile(v.unsqueeze(3).expand(-1,-1,-1,4,-1,-1).transpose(1,2).reshape(len(v),2,20,32,64))
def prepared(x,fields,observer,method):
    if method=='history':
        fields=fields.clone()
        for dest,src in ((4,3),(5,2),(6,1)):fields[:,:,dest]=fields[:,:,src]
    members=fields.unbind(2);base=members[0];n=len(x)
    z=[tile(p-base) for p in members[1:]]
    mean=x.mean(2,keepdim=True);dx=x[:,:,1:]-x[:,:,:-1]
    ref=tile(x-mean)
    s=ref.square().mean((1,4),keepdim=True).clamp_min(1e-12).sqrt().expand_as(ref[...,:1])
    s=s.squeeze(-1)
    feat=[s.log(),torch.linspace(.1,.9,5,device=x.device)[None,:,None,None].expand_as(s)]
    logpower=lambda a:(rms(a)/s).clamp_min(1e-8).log().clamp(-18,18)
    boundary=tile(extend(x[:,:,-1:]-mean))
    trend=tile(extend(dx[:,:,-4:].mean(2,keepdim=True)))
    feat += [logpower(boundary),logpower(trend)]
    for d in z:feat += [logpower(d),angle(d,boundary),angle(d,trend)]
    ids=(0,5,6)
    chosen=[members[i] for i in ids]
    for p in chosen:
        lag=tile(p-torch.cat((x[:,:,-4:],p[:,:,:-4]),2))
        feat += [logpower(lag),angle(lag,trend)]
    if method=='raw':
        acts=[]
        for p in chosen:
            prior=torch.cat((x[:,:,-1:],p[:,:,:-1]),2)
            prev4=torch.cat((x[:,:,-4:],p[:,:,:-4]),2)
            acts.extend([tile(prior-p),tile(prev4-p)])
        powers=[torch.zeros_like(s) for _ in range(12)]
        signed=[torch.zeros_like(s) for _ in range(21)]
    else:
        q=torch.cat(chosen);a,l,res=discrepancy(observer,x.repeat(3,1,1,1,1),q,method)
        with torch.no_grad():
            support=(x[:,:,:16]-observer(x[:,:,16:])) if method!='persistence' else (x[:,:,:16]-x[:,:,16:17])
            bias=tile(extend(support.mean(2,keepdim=True)))
            mask=(torch.arange(16,device=x.device)[None,:]+4*torch.arange(5,device=x.device)[:,None])<16
            mask=mask[None,:,None,:,None,None]
            residual=lambda r,m:(r*m).sum(3)/m.sum(3).clamp_min(1)
            acts=[];powers=[];signed=[]
            for i,(ga,gl,r) in enumerate(zip(a.split(n),l.split(n),res.split(n))):
                ga,gl=tile(ga),tile(gl)
                known=constant_block(residual(r,mask));selferr=constant_block(residual(r,~mask))
                kr=constant_block(residual(r.square(),mask).sqrt());sr=constant_block(residual(r.square(),~mask).sqrt())
                acts.extend([ga,gl])
                powers.extend([logpower(ga),logpower(gl),logpower(kr),logpower(sr)])
                signed.extend([angle(known,bias),angle(selferr,bias),angle(ga,trend),angle(gl,trend),angle(ga,z[4]),angle(gl,z[4]),angle(ga,gl)])
    directions=torch.stack(z+acts,-2)
    a_scale=rms(directions)
    # Equal target-free local units for actual and counterfactual action banks.
    directions=directions*(s[...,None]/(a_scale.square()+(.15*s[...,None]).square()).sqrt())[...,None]
    f=torch.stack(feat+powers+signed,-1)
    assert f.shape[-1]==61 and directions.shape[-2]==12
    return f,directions,base

class Repair(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        self.mlp=nn.Sequential(nn.Linear(122,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,12))
        nn.init.zeros_(self.mlp[-1].weight);nn.init.zeros_(self.mlp[-1].bias)
    def forward(self,f):
        if self.arm=='power':
            f=f.clone();f[...,40:]=0
        if self.arm=='mismatch':
            f=f.clone();f[...,40:]=f[...,40:].roll((2,3),(2,3))
        g=f.mean((1,2,3),keepdim=True).expand_as(f)
        coef=self.mlp(torch.cat((f,g),-1)).tanh()
        if self.arm=='library':coef=torch.cat((coef[...,:6],torch.zeros_like(coef[...,6:])),dim=-1)
        return coef

def output(net,f,p,base):
    return base+untile((net(f)[...,None]*p).sum(-2))
