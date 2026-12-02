"""Propagate signed spatial-mode observations to later airfoil residuals."""
import argparse
import math
import time

import torch

from .data import ROOT, Episodes

ASSET = ROOT / 'weights/airfoil_lagged_modes.pt'
RANK = 12
MAX_LAG = 200
STRIDE = 5


@torch.inference_mode()
def build():
    """Full matrix-valued source lag covariance; query records never enter the bank."""
    data = Episodes("dipred","fit")
    modes, kernels, lengths, fractions = [], [], [], []
    started = time.perf_counter()
    for i,r in enumerate(data.rows):
        a = torch.from_numpy(data.arrays[r["file"]]).cuda().transpose(0,1).flatten(1)
        scale = a.square().mean().sqrt().clamp_min(1e-8)
        a = (a - a.mean(0)) / scale
        torch.manual_seed(4200+i)
        _,_,u = torch.pca_lowrank(a,q=RANK+8,center=False,niter=4)
        u = u[:,:RANK].contiguous()
        z = a @ u
        fractions.append(float(z.square().sum()/a.square().sum()))
        count = len(z)
        # Averages of all sliding five-frame intervals. Their timestamps are
        # their centers. Cov[lag,i,j] predicts future mode i from earlier j.
        blocks = z.unfold(0,STRIDE,1).mean(-1)
        kernel = torch.zeros(MAX_LAG+1,RANK,RANK,device=a.device)
        for lag in range(min(MAX_LAG+1,(len(blocks)-1)//STRIDE+1)):
            shift = STRIDE*lag
            kernel[lag] = blocks[shift:].T @ blocks[:len(blocks)-shift] / len(blocks)
        modes.append(u.cpu())
        kernels.append(kernel.cpu())
        lengths.append(count)
    torch.save(dict(files=[r["file"] for r in data.rows],modes=torch.stack(modes),
                    cov=torch.stack(kernels),frames=lengths,captured=fractions,
                    stride=STRIDE,rank=RANK,seconds=time.perf_counter()-started),ASSET)
    print("lagged modes",len(modes),"captured",min(fractions),max(fractions),"seconds",time.perf_counter()-started,flush=True)


class ConditionalModes:
    def __init__(self):
        self.bank = torch.load(ASSET,map_location='cuda')

    def begin(self,x,background,match,horizon,mode):
        ids, alpha, ratios = match[:3]
        self.alpha = alpha
        self.u = self.bank['modes'][ids]
        cov = self.bank['cov'][ids]
        ranks = self.u.shape[-1]
        # The initial 20 frames form four disjoint five-frame observations.
        z = (x-background).reshape(len(x),2,4,5,32,64).mean(3).transpose(1,2).flatten(2)
        obs = torch.einsum('bts,bdsr->bdtr',z,self.u)
        times = torch.arange(4,device=x.device,dtype=x.dtype) * STRIDE + 2 - 19
        out_times = torch.arange(1,horizon+1,device=x.device,dtype=x.dtype)
        def covariance(lags):
            scaled = lags*ratios[:,:,None] / STRIDE
            idx = scaled.abs().clamp(max=MAX_LAG)
            left = idx.long()
            def get(i):
                return cov.gather(2,i[:,:,:,None,None].expand(-1,-1,-1,ranks,ranks))
            value = torch.lerp(get(left),get((left+1).clamp(max=MAX_LAG)),(idx-left)[:,:,:,None,None])
            value = torch.where((scaled<0)[:,:,:,None,None],value.transpose(-1,-2),value)
            # Compact, positive-definite triangular time taper (units of donor frames).
            taper = (1-scaled.abs()/60).clamp_min(0)
            return value*taper[:,:,:,None,None]
        cxx = covariance((times[:,None]-times[None,:]).flatten()).unflatten(2,(4,4))
        if mode=='unordered':
            # Marginalize the observation positions, with the same donor modes,
            # covariance estimates, spatial readout and fitting schedule.
            diag = cxx[:,:,0,0]
            offdiag = (cxx.sum((2,3))-4*diag)/12
            ident = torch.eye(4,device=x.device,dtype=torch.bool)[None,None,:,:,None,None]
            cxx = torch.where(ident,diag[:,:,None,None],offdiag[:,:,None,None])
        cxx = cxx.transpose(3,4).reshape(len(x),ids.size(1),4*ranks,4*ranks)
        variance = cxx.diagonal(dim1=-2,dim2=-1)
        ridge = .15*variance + .015*variance.mean(-1,keepdim=True).clamp_min(1.e-8)
        dual = torch.linalg.solve(cxx+torch.diag_embed(ridge),obs.flatten(2).unsqueeze(-1))
        estimates = []
        for t in out_times.split(80):
            cyx = covariance((t[:,None]-times[None,:]).flatten()).unflatten(2,(len(t),4))
            if mode=='unordered':
                cyx = cyx.mean(3,keepdim=True).expand_as(cyx)
            cyx = cyx.transpose(3,4).flatten(-2)
            estimates.append((cyx @ dual[:,:,None]).squeeze(-1))
        self.pred = torch.cat(estimates,dim=2)

    def fields(self,p,t):
        means = p.mean(2,keepdim=True)
        pa = (p-means).transpose(1,2).flatten(2)
        z = torch.einsum('bts,bdsr->bdtr',pa,self.u)
        # Source-mode fluctuation that the existing strong prediction already carries.
        def decode(a):
            v = torch.einsum('bd,bdtr,bdsr->bts',self.alpha,a,self.u)
            return v.reshape(len(p),20,2,32,64).transpose(1,2)
        new = decode(self.pred[:,:,t:t+20])
        block_mean = new.mean(2,keepdim=True)
        return [new-block_mean, -decode(z), block_mean.expand_as(p)]


if __name__=='__main__':
    build()
