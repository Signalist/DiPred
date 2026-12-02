"""Fit spatial response coefficients in physical or observed convective time."""
import math

import torch


def rate(x,kind):
    if kind=="lead":
        return x.new_full((len(x),), .02*.22/.215565)
    if kind=="convective":
        speed=x.square().sum(1).mean((1,2,3)).sqrt()
        return speed*.02/.215565
    if kind=="intrinsic":
        # Angular change per observed frame estimated from a four-frame lag.
        # The ratio is invariant to multiplying a complete prefix by a constant.
        fluct=x-x.mean(2,keepdim=True)
        var=fluct.square().mean((1,2,3,4)).clamp_min(1e-12)
        gap=(x[:,:,4:]-x[:,:,:-4]).square().mean((1,2,3,4))
        ang=2*torch.asin((gap/(4*var)).clamp(0,1).sqrt())/4
        return ang/(2*math.pi)
    raise ValueError(kind)


def hats(speed,t):
    nodes=speed.new_tensor([.25,.8,2.5,7.])
    age=(speed*(t+10.5)).clamp(min=nodes[0],max=nodes[-1])
    idx=torch.searchsorted(nodes,age).clamp(1,3)
    frac=(age-nodes[idx-1])/(nodes[idx]-nodes[idx-1])
    result=speed.new_zeros(len(speed),4)
    result.scatter_(1,idx[:,None],frac[:,None])
    result.scatter_(1,(idx-1)[:,None],(1-frac)[:,None])
    return result


class ClockMoments:
    def __init__(self,basis):
        self.spatial=basis.flatten(1)
        self.products=(self.spatial[:,None]*self.spatial[None,:]).flatten(0,1)
        self.xx=torch.zeros(2,3,4,8,3,4,8,device=basis.device,dtype=torch.float64)
        self.xy=torch.zeros(2,3,4,8,device=basis.device,dtype=torch.float64)

    def add(self,clock,fields,residual,inv):
        pair=(clock[:,:,None]*clock[:,None,:]).flatten(1)
        for i,fi in enumerate(fields):
            xy=((fi*residual*inv).sum(2).flatten(2)@self.spatial.T)
            self.xy[:,i]+=torch.einsum('bcg,bt->ctg',xy,clock)
            for j in range(i+1):
                ff=(fi*fields[j]*inv).sum(2).flatten(2)@self.products.T
                val=torch.einsum('bcg,bt->ctg',ff,pair).reshape(2,4,4,8,8).transpose(2,3)
                self.xx[:,i,:,:,j]+=val
                if j!=i:
                    self.xx[:,j,:,:,i]+=val.permute(0,3,4,1,2)

    def solve(self):
        matrix=self.xx.reshape(2,96,96)
        diag=matrix.diagonal(dim1=-2,dim2=-1)
        # Shrink poorly identified coefficients, with smoothness across adjacent
        # clock knots. No elapsed or observed test errors enter these penalties.
        nodes=torch.arange(4,device=matrix.device)
        adj=((nodes[:,None]-nodes[None,:]).abs()==1).double()
        graph=torch.diag(adj.sum(1))-adj
        prior=torch.kron(torch.eye(3,device=matrix.device,dtype=matrix.dtype),
                         torch.kron(graph,torch.eye(8,device=matrix.device,dtype=matrix.dtype)))
        sd=diag.clamp_min(1.e-14).sqrt()
        matrix=matrix+torch.diag_embed(.12*diag+.004*diag.mean(-1,keepdim=True)+1e-8)
        matrix=matrix+.12*prior*sd[:,:,None]*sd[:,None,:]
        w=torch.linalg.solve(matrix,self.xy.flatten(1).unsqueeze(-1)).squeeze(-1)
        return w.reshape(2,3,4,8).permute(2,0,1,3).float().clamp(-1.25,1.25)
