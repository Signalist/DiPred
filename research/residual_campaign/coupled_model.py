"""Single-pass triangular conditional density on the physical residual of v."""
from pathlib import Path
import math
import torch
from torch import nn
import torch.nn.functional as F
from law import Law, matrix

ROOT = Path(__file__).resolve().parent


class MixedPrior:
    """Covariance (I+K_sep)/2 with scale fixed by the original risk model."""
    def __init__(self):
        self.law = Law('separable')
        pairs = [torch.linalg.eigh(self.law.params[key].double()) for key in ('c','y','t','x')]
        (c, uc), (y, uy), (t, ut), (x, ux) = pairs
        self.left = torch.kron(uc.contiguous(), uy.contiguous()).float()
        self.right = torch.kron(ut.contiguous(), ux.contiguous()).float()
        self.lam = (.5 + .5 * torch.kron(c,y)[:,None] * torch.kron(t,x)[None,:]).float()
        self.half_logdet = .5*self.lam.log().mean()

    def sample(self, s, n, generator):
        a = self.law.sample(s, n, generator)
        b = torch.randn(a.shape, device=s.device, generator=generator) * s
        return (a + b) / math.sqrt(2)

    def quadratic(self,x):
        white = self.left.T @ matrix(x) @ self.right
        return (white.square()/self.lam).mean((-1,-2))


def transform_coefficients(x, haar):
    if not haar:
        return x
    a,b,c,d = x.unbind(1)
    return .5*torch.stack((a+b+c+d,a-b+c-d,a+b-c-d,a-b-c+d),1)


def pack(x, haar):
    n, _, _, h, w = x.shape
    pixel = F.pixel_unshuffle(x.reshape(n,40,h,w),2).reshape(n,40,4,h//2,w//2).transpose(1,2)
    return transform_coefficients(pixel, haar)


def unpack(x, haar):
    n, _, _, h, w = x.shape
    raw = transform_coefficients(x, haar).transpose(1,2).reshape(n,160,h,w)
    return F.pixel_shuffle(raw,2).reshape(n,2,20,2*h,2*w)


def monotone(x, parameters, inverse):
    """Signed tail slopes and continuous threshold at base coordinate +/-1."""
    bias, center, lower, upper = parameters.unbind(2)
    bias = 2*torch.tanh(.5*bias)
    center, lower, upper = (1.5*torch.tanh(v) for v in (center,lower,upper))
    a, b, c = center.exp(), lower.exp(), upper.exp()
    if inverse:
        y = x-bias
        lo, hi = y < -a, y > a
        result = torch.where(lo, (y+a)/b-1, torch.where(hi, (y-a)/c+1, y/a))
    else:
        lo, hi = x < -1, x > 1
        result = bias+torch.where(lo, (x+1)*b-a, torch.where(hi, (x-1)*c+a, x*a))
    logdet = torch.where(lo, lower, torch.where(hi, upper, center))
    return result, logdet


class CoupledGenerator(nn.Module):
    def __init__(self, arm='haar', width=32):
        super().__init__()
        self.haar = arm.startswith('haar')
        self.static = arm.endswith('static')
        self.risk_only = arm.endswith('risk')
        self.decoupled = arm.endswith('uncoupled')
        self.encoder = nn.Sequential(nn.Conv2d(162,width,2,stride=2),nn.SiLU(),
                                     nn.Conv2d(width,width,3,padding=1),nn.SiLU())
        self.first = nn.Conv2d(width,160,1)
        self.condition = nn.Conv2d(40,width,3,padding=1)
        self.mix = nn.Sequential(nn.Conv2d(width,width,3,padding=1),nn.SiLU())
        self.detail = nn.Conv2d(width,480,1)
        for head in (self.first, self.detail):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def context(self,z,s):
        log_scale=s.clamp_min(1e-7).log()
        if self.risk_only:
            t=log_scale-log_scale.mean(2,keepdim=True)
            dx=F.pad(log_scale[...,1:]-log_scale[...,:-1],(1,0))
            dy=F.pad(log_scale[...,1:,:]-log_scale[...,:-1,:],(0,0,1,0))
            z=torch.cat((log_scale.mean(2),t.flatten(1,2),dx.flatten(1,2),dy.flatten(1,2)),1)
        return self.encoder(torch.cat((z,log_scale.flatten(1,2)),1))

    def apply_transform(self,x,ctx,inverse):
        n, _, h, w = ctx.shape
        coeff = pack(x,self.haar)
        first, lj1 = monotone(coeff[:,:1], self.first(ctx).reshape(n,1,4,40,h,w), inverse)
        observed = coeff[:,0] if inverse else first[:,0]
        if self.static:
            # Same 40-channel, fully trainable projection, driven only by current legal context.
            observed = torch.cat((ctx,torch.tanh(ctx[:,:8])),1)
        cond = ctx + self.condition(torch.zeros_like(observed) if self.decoupled else observed)
        rest, lj3 = monotone(coeff[:,1:], self.detail(self.mix(cond)).reshape(n,3,4,40,h,w), inverse)
        return unpack(torch.cat((first,rest),1),self.haar), (lj1.mean((1,2,3,4))+3*lj3.mean((1,2,3,4)))/4

    def sample(self,z,s,e0):
        k,n = e0.shape[:2]
        ctx = self.context(z,s)
        arg = (e0/s).flatten(0,1)
        def forward_part(x,c):
            return self.apply_transform(x,c,False)[0]
        # Keep full-field multi-member inference bounded on shared accelerators.
        out = [forward_part(a,c) for a,c in zip(arg.split(8),ctx.repeat(k,1,1,1).split(8))]
        return torch.cat(out).reshape_as(e0)*s

    def nll(self,z,s,standard_target,prior):
        recovered, lj = self.apply_transform(standard_target,self.context(z,s),True)
        return .5*prior.quadratic(recovered)+lj+prior.half_logdet+.5*math.log(2*math.pi)


def load_generator(arm, seed=42):
    state = torch.load(ROOT/f'coupled_{arm}_{seed}_best.pt',map_location='cuda')
    model = CoupledGenerator(arm).cuda()
    model.load_state_dict(state['weights'])
    return model.eval()
