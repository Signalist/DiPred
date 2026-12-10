"""Orthogonal projection onto the range of a rectangular discrete gradient."""

import torch
from torch import nn


def difference(cells, step):
    matrix=torch.zeros(cells,cells,dtype=torch.float64)
    where=torch.arange(1,cells-1)
    matrix[where,where+1]=.5
    matrix[where,where-1]=-.5
    matrix[0,:2]=torch.tensor([-1.,1.],dtype=torch.float64)
    matrix[-1,-2:]=torch.tensor([-1.,1.],dtype=torch.float64)
    return matrix/step


class GradientProjector(nn.Module):
    def __init__(self,dy=1.):
        super().__init__()
        dx,dy_=(difference(n,s) for n,s in ((64,1.),(32,dy)))
        vx,ux=torch.linalg.eigh(dx.T@dx)
        vy,uy=torch.linalg.eigh(dy_.T@dy_)
        eigen=vy[:,None]+vx[None,:]
        selectable=eigen>1e-11
        assert int(selectable.sum())==32*64-1
        inv=torch.where(selectable,eigen,1.).reciprocal()*selectable
        for k,v in (("dx",dx),("dy",dy_),("ux",ux),("uy",uy),("inv",inv)):
            self.register_buffer(k,v,persistent=False)

    def forward(self,x):
        n,_,t,h,w=x.shape
        assert (h,w)==(32,64)
        a,b=x.double().unbind(1)
        adjoint=a@self.dx+self.dy.T@b
        coeff=(self.uy.T@adjoint@self.ux)*self.inv
        potential=self.uy@coeff@self.ux.T
        return torch.stack((potential@self.dx.T,self.dy@potential),dim=1).to(x.dtype)

    def split(self,x):
        g=self(x)
        return g,x-g

    def check(self,x):
        g,r=self.split(x)
        e=x.double().square().sum((1,2,3,4)).clamp_min(1e-12)
        u,w=r.double().unbind(1)
        orthogonality=(g.double()*r.double()).sum((1,2,3,4)).abs()/e
        idem=(self(g)-g).double().square().sum((1,2,3,4)).sqrt()/e.sqrt()
        div=(u@self.dx+self.dy.T@w).square().sum((1,2,3)).sqrt()/e.sqrt()
        reconstruction=(g+r-x).double().square().sum((1,2,3,4)).sqrt()/e.sqrt()
        return dict(orthogonality=float(orthogonality.max()),idempotence=float(idem.max()),
                    adjoint_divergence=float(div.max()),reconstruction=float(reconstruction.max()))
