"""Coordinate-equivariant correction of a single issued velocity forecast."""
import torch

from signed_net import Innovation

GROUP=((False,False),(False,True),(True,False),(True,True))

def scalars(x,rows,cols):
    axes=tuple(i for i,b in ((2,rows),(3,cols)) if b)
    return x.flip(axes) if axes else x

def vectors(field,rows,cols):
    axes=tuple(i for i,active in ((2,rows),(5,rows),(3,cols),(6,cols)) if active)
    if not axes:
        return field
    u=field.reshape(*field.shape[:-1],2,8,8).flip(axes)
    factors=u.new_tensor((1-2*cols,1-2*rows)).reshape(1,1,1,1,2,1,1)
    return (u*factors).reshape_as(field)

def transform(x,odd,u,scale,swap):
    return scalars(x,*swap),scalars(odd,*swap),vectors(u,*swap),scalars(scale,*swap)

class ReflectionInnovation(Innovation):
    def forward(self,base,odd,direction,scale,sign=None,details=False):
        issues=[transform(base,odd,direction,scale,swap) for swap in GROUP]
        packed=[torch.cat(parts,0) for parts in zip(*issues)]
        p=None if sign is None else torch.cat([sign for _ in GROUP])
        output=super().forward(*packed,sign=p,details=details)
        if details:
            output,latent=output
        stacked=torch.stack([vectors(a,*swap) for a,swap in zip(output.chunk(len(GROUP)),GROUP)])
        velocity=stacked.mean(0)
        if not details:
            return velocity
        matched=[scalars(r.movedim(1,-1),*swap).movedim(-1,1) for r,swap in zip(latent.chunk(len(GROUP)),GROUP)]
        return velocity,torch.stack(matched).mean(0)
