"""Orthonormal DCT-II with even extension at each spatial border, no periodic wrap."""
import math
import torch
BANDS=('DC','long','medium','short','fine')
def basis(n,device):
    j=torch.arange(n,dtype=torch.float64,device=device)
    m=(math.sqrt(2/n)*torch.cos(math.pi/n*j[:,None]*(j[None]+.5)))
    m[0]/=math.sqrt(2)
    return m

def partition(h,w,device):
    ky=torch.arange(h,device=device)[:,None]/(2*h)
    kx=torch.arange(w,device=device)[None,:]/(2*w)
    radius=(ky.square()+kx.square()).sqrt()
    idx=torch.bucketize(radius, radius.new_tensor([0.,1/16,1/8,1/4]))
    return idx

def energies(e,d):
    h,w=e.shape[-2:]
    hy,wx=basis(h,e.device),basis(w,e.device)
    idx=partition(h,w,e.device)
    a=hy@e.double()@wx.T
    b=hy@d.double()@wx.T
    terms=[]
    for k in range(5):
        x,y=a[...,idx==k],b[...,idx==k]
        terms.append(torch.stack((x.square().sum(-1),y.square().sum(-1),(x*y).sum(-1)),-1).mean(1)/(h*w))
    out=torch.stack(terms,2)
    want=torch.stack((e.double().square().mean((1,3,4)),d.double().square().mean((1,3,4)),(e.double()*d.double()).mean((1,3,4))),-1)
    torch.testing.assert_close(out.sum(2),want,rtol=1e-8,atol=1e-13)
    return out
