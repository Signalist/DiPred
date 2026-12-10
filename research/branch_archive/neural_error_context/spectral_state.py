"""Issue a complex-valued residual filter conditioned on observed transfer errors."""
import torch
from torch import nn
from torch.nn import functional as F
from dataset_v5 import ROOT,Reference
from score_pool import features,risk_logits
from readout_parts import restore_parts

def spectrum(p):return torch.fft.rfft2(p.float(),norm='ortho')

def nearby(x):
    shape=x.shape
    y=F.avg_pool2d(F.pad(x.reshape(-1,1,*shape[-2:]),(1,1,1,1),mode='replicate'),3,1)
    return y.reshape(shape)

def power(x):return nearby(x.abs().square())

def prior_fields(model,x):
    hx=features(x);_,s,m,c,r=hx
    return model.from_features(hx),m+s[:,:,None]*(risk_logits(r).softmax(2)*c).sum(2)

def observe(x):
    """Signed out-of-prefix errors of a locally estimated complex propagation coefficient."""
    sx=spectrum(x)
    rows=[]
    for cut in (10,12):
        prev=sx[:,:,:cut]
        mean=prev.mean(2,keepdim=True)
        motion=prev-mean
        cross=(motion[:,:,1:]*motion[:,:,:-1].conj()).mean(2,keepdim=True)
        base=motion[:,:,:-1].abs().square().mean(2,keepdim=True).clamp_min(1e-10)
        pole=cross/(base*1.02);pole=pole/pole.abs().clamp_min(1.)
        lead=torch.arange(1,9,device=x.device).reshape(1,1,8,1,1)
        issued=mean+motion[:,:,-1:]*pole**lead
        err=sx[:,:,cut:cut+8]-issued
        future=issued-mean
        last=motion[:,:,-1:]
        delta=prev[:,:,-1:]-prev[:,:,-2:-1]
        bands=[]
        for a,b in ((0,2),(2,5),(5,8)):
            e=err[:,:,a:b]
            near=lambda z:torch.complex(nearby(z.real),nearby(z.imag))
            def coef(ref):
                den=(power(e).mean(2)*power(ref).mean(2)).clamp_min(1e-20).sqrt()
                return near((e*ref.conj()).mean(2))/den
            bands.append((power(e).mean(2),coef(future[:,:,a:b]),coef(last),coef(delta),e.mean(2)))
        rows.append(bands)
    parts=[]
    assignment=torch.tensor([0]*2+[1]*3+[2]*15,device=x.device)
    for i in range(5):
        d=torch.stack([.5*(rows[0][j][i]+rows[1][j][i]) for j in range(3)],2)
        parts.append(d.index_select(2,assignment))
    return parts

def terms(x,q,h,e,no_q=False):
    xs=spectrum(x);base=spectrum(e)
    if no_q:q=e
    qs=spectrum(q)
    delta=xs-xs.mean(2,keepdim=True)
    var=power(delta).mean(2,keepdim=True).clamp_min(1e-9)
    rms=var.sqrt()
    old=delta[:,:,-1:]
    speed=xs[:,:,-1:]-xs[:,:,-3:-2]
    qdiff=qs-base
    hd=spectrum(h)-base
    first=torch.cat([xs[:,:,-1:],qs[:,:,:-1]],2)
    qjump=qs-first
    pe,c1,c2,c3,signed=observe(x)
    # Unit directions have only bounded magnitudes even when the issued path disagrees sharply with X.
    def bound(z):return z/(1+z.abs()/8)
    def normalize(z):
        return bound(z/(power(z).mean(2,keepdim=True).clamp_min(1e-9).sqrt()))
    paths=[normalize(qdiff),normalize(qjump),normalize(hd),normalize(old),normalize(speed),
           normalize(signed),normalize(signed.flip(1)),normalize(qdiff.flip(1))]
    paths=torch.stack([z.expand_as(base) for z in paths],-1)
    X,Y=torch.meshgrid(torch.fft.fftfreq(x.shape[-2],device=x.device),torch.fft.rfftfreq(x.shape[-1],device=x.device),indexing='ij')
    t=torch.linspace(0,1,20,device=x.device)[None,None,:,None,None]
    log=lambda z:z.clamp_min(1e-9).log().clamp(-18,18)
    def coherence(a,b):
        ab=a*b.conj()
        return torch.complex(nearby(ab.real),nearby(ab.imag))/(power(a)*power(b)).clamp_min(1e-18).sqrt()
    co=coherence(qdiff,old);cq=coherence(qjump,speed)
    f=[log(var),log(power(qdiff)/var),log(power(qjump)/var),log(power(hd)/var),
       log(power(old)/var),log(power(speed)/var),co.real,co.imag,cq.real,cq.imag,t,X,Y,
       log(pe/var),c1.real,c1.imag,c2.real,c2.imag,c3.real,c3.imag]
    f=torch.stack([a.expand_as(base.real) for a in f],-1)
    # q-independent X descriptors belong to all arms. The offset e is shared, with identical expert library.
    return base,f,paths,rms.expand_as(base.real)

class Transfer(nn.Module):
    def __init__(self,arm='signed'):
        super().__init__();self.arm=arm
        self.net=nn.Sequential(nn.Linear(20,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,16))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self,f,p):
        if self.arm in ('square','raw'):
            f=f.clone();f[...,14:]=0.
            if self.arm=='raw':f[...,13]=0.
            p=p.clone();p[...,5:7]=0.
        if self.arm=='real':
            c=self.net(f)[...,:8];return (p*c).sum(-1)
        v=self.net(f)
        c=torch.complex(v[...,:8],v[...,8:])
        return (c*p).sum(-1)

class SpectralIssue:
    def __init__(self,arm,seed,tag):
        self.ref=Reference();self.hist=restore_parts('learned_risk',42)
        self.net=Transfer(arm).cuda().eval();self.arm=arm
        self.net.load_state_dict(torch.load(ROOT/f'spec_{arm}_{tag}_{seed}.pt')['weights'])

    @torch.no_grad()
    def __call__(self,x,b,v):
        h,e=prior_fields(self.hist,x)
        q=e if self.arm=='x_only' else self.ref(x,b,v)
        base,f,p,rms=terms(x,q,h,e)
        if self.arm=='mismatch':
            f=f.clone();f[...,14:]=f[...,14:].roll(7,-3);p=p.clone();p[...,5:7]=p[...,5:7].roll(7,-3)
        out=self.net(f,p)*rms
        return e+torch.fft.irfft2(out,s=x.shape[-2:],norm='ortho')
