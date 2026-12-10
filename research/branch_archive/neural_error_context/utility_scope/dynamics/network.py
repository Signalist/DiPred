"""Residual correction using the signed failure of an issued path under measured dynamics."""
import torch
from torch import nn
from local_law import cells,flat,energy,angle,fit,evaluate,support,vector
from transport_stencil import derivative

def joint(z):
    return flat(z)

def physical(a):
    return vector(a.reshape(*a.shape[:-1],64,2))

def lag_difference(x,p,k):
    return p-torch.cat((x[:,:,-k:],p[:,:,:-k]),2)

def representation(x,bank,mode):
    if mode=='history':
        bank=bank.clone()
        # Each replacement is a genuinely native-free forecast, including the base T.
        for j,sub in ((0,1),(3,2),(4,1),(6,5)):bank[:,:,j]=bank[:,:,sub]
    members=bank.unbind(2);base=members[2]
    dirs=[joint(p-base) for p in members]
    obs=support(x);laws=[fit(x,i) for i in (1,4)]
    signal=energy(joint(x-x.mean(2,keepdim=True))).mean(1,keepdim=True).clamp_min(1e-10)
    motion=energy(joint(x[:,:,1:]-x[:,:,:-1])).mean(1,keepdim=True)
    shape=dirs[0].shape[:-1]
    def expand(t):return t.expand(shape)
    def logr(terms):return (terms/signal).clamp_min(1e-12).log().clamp(-22,22)
    f=[expand(signal.log()),expand(logr(motion)),expand(logr(energy(joint(x[:,:,-1:]-x.mean(2,keepdim=True))))),
       torch.linspace(0,1,20,device=x.device)[None,:,None,None].expand(shape)]
    f.extend([logr(energy(a)) for a in dirs])
    for i in (0,1,2,3,4,5,6):
        f.extend([logr(energy(joint(lag_difference(x,members[i],k)))) for k in (1,4)])
    observed=[];aligned=[];outputs=[]
    for which,(lag,law,(r,co,bias)) in enumerate(zip((1,4),laws,obs)):
        f.append(expand(logr(r.square())))
        observed.append(expand(co))
        for i in (0,1,2,3,4,5,6):
            if mode=='raw_action':
                # Zero-increment surrogate for the same forecast origin; no measured transition coefficients.
                z=-lag_difference(x,members[i],lag)
            else:z=evaluate(law,x,members[i],lag)
            zz=joint(z)
            f.append(logr(energy(zz)))
            aligned.extend([angle(zz,dirs[3]),angle(zz,bias)])
            if i in (2,3):
                outputs.append(zz)
                if lag==1:outputs.append(joint(torch.stack((-z[:,1],z[:,0]),1)))
                else:outputs.append(joint(z-torch.cat((z[:,:,:1],z[:,:,:-1]),2)))
    f.extend(observed+aligned)
    feats=torch.stack(f,-1);p=torch.stack(dirs+outputs,-2)
    # The first 41 coordinates use activity, disagreement and measured energies. The last 30 are signed.
    assert feats.shape[-1]==71 and p.shape[-2]==15,(feats.shape,p.shape)
    return feats,p,base

class DefectNet(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        self.net=nn.Sequential(nn.Linear(142,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,15))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,f):
        if self.arm=='power':
            f=f.clone();f[...,41:]=0.
        elif self.arm=='activity':
            f=f.clone();f[...,4:]=0.
        context=f.mean((1,2,3),keepdim=True).expand_as(f)
        out=self.net(torch.cat((f,context),-1))
        weights=out[...,:7].softmax(-1)
        gain=.8*out[...,7:].tanh()
        if self.arm in ('blend','activity'):gain=gain*0
        return torch.cat((weights,gain),-1)

def issue(net,f,p,base):
    return base+physical((net(f)[...,None]*p).sum(-2))
