"""Infer phase-dependent bias of a short prefix from signed temporal contrasts."""
import math
import time

import torch

from .data import Episodes, ROOT
from .modal_covariance import ASSET as MODAL_ASSET, MAX_LAG, STRIDE

ASSET = ROOT/'weights/airfoil_phase_contrasts.pt'


def contrasts(z, unordered):
    # [..., four observed physical time intervals, rank]
    if unordered:
        z = z.sort(dim=-2).values
    t = torch.arange(4,device=z.device)+.5
    k = torch.arange(1,4,device=z.device)
    dct = torch.cos(math.pi*k[:,None]*t/4)*(math.sqrt(2)/4)
    return torch.einsum('...tr,kt->...kr',z-z.mean(-2,keepdim=True),dct).flatten(-2)


@torch.inference_mode()
def build():
    start=time.perf_counter()
    data = Episodes("dipred","fit")
    basis = torch.load(MODAL_ASSET,map_location="cuda")
    ordered, unordered = [], []
    for i,r in enumerate(data.rows):
        a=torch.from_numpy(data.arrays[r["file"]]).cuda().transpose(0,1).flatten(1)
        assert basis["files"][i]==r["file"]
        z = (a-a.mean(0)) @ basis["modes"][i]
        windows = z.unfold(0,20,1).transpose(1,2).contiguous().reshape(-1,4,5,z.size(-1)).mean(2)
        for dest,sort in [(ordered,False),(unordered,True)]:
            x=contrasts(windows,sort).double()
            gram=x.T @ x
            d=gram.diag()
            rhs=[x.T @ windows.mean(1).double()]
            for step in range(MAX_LAG+1):
                limit = len(x)-STRIDE*step
                if limit>0:
                    # Target at the last observed time plus step*5 source frames.
                    rhs.append(x[:limit].T @ z[19+STRIDE*step:].double())
                else:
                    rhs.append(torch.zeros_like(rhs[0]))
            ridge=.12*d+.015*d.mean().clamp_min(1e-10)
            weights=torch.linalg.solve(gram+torch.diag(ridge),torch.stack(rhs))
            dest.append(weights.float().cpu())
    torch.save(dict(ordered=torch.stack(ordered),unordered=torch.stack(unordered),
                    files=basis["files"],seconds=time.perf_counter()-start),ASSET)
    print("phase contrast bank",len(ordered),round(time.perf_counter()-start,1),flush=True)


class ContrastModes:
    def __init__(self):
        self.basis=torch.load(MODAL_ASSET,map_location="cuda")["modes"]
        self.bank=torch.load(ASSET,map_location="cuda")

    def begin(self,x,background,match,horizon,mode):
        ids,self.alpha,ratios=match[:3]
        self.u=self.basis[ids]
        blocks=x.reshape(len(x),2,4,5,32,64).mean(3)
        blocks=(blocks-blocks.mean(2,keepdim=True)).transpose(1,2).flatten(2)
        z=torch.einsum('bts,bdsr->bdtr',blocks,self.u)
        unordered=mode=="contrast_unordered"
        feats=contrasts(z,unordered)
        weights=self.bank["unordered" if unordered else "ordered"][ids]
        curve=torch.einsum('bdi,bdlir->bdlr',feats,weights)
        self.bias=self.decode(curve[:,:,:1])
        t=torch.arange(1,horizon+1,device=x.device)
        lag=(ratios[:,:,None]*t/STRIDE).clamp(max=MAX_LAG)
        j=lag.long()
        def at(idx):
            return curve.gather(2,(idx+1)[:,:,:,None].expand(-1,-1,-1,curve.size(-1)))
        self.pred=torch.lerp(at(j),at((j+1).clamp(max=MAX_LAG)),(lag-j)[:,:,:,None])
        self.pred *= (1-lag/60).clamp_min(0).unsqueeze(-1)

    def decode(self,a):
        v=torch.einsum('bd,bdtr,bdsr->bts',self.alpha,a,self.u)
        return v.reshape(len(a),a.size(2),2,32,64).transpose(1,2)

    def fields(self,p,t):
        anomaly=self.decode(self.pred[:,:,t:t+20])
        pa=(p-p.mean(2,keepdim=True)).transpose(1,2).flatten(2)
        z=torch.einsum('bts,bdsr->bdtr',pa,self.u)
        # The first feature evolves in time, the second uses the current
        # published forecast, and the third estimates persistent sampling bias.
        return [anomaly,-self.decode(z),-self.bias.expand_as(p)]


if __name__=="__main__":
    build()
