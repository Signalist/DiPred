"""Local-constant and locally incremental analogs with the same source library and retrieval."""
from pathlib import Path
import torch


class Analog:
    def __init__(self, path, device):
        self.path=Path(path)
        self.lib=torch.load(self.path,map_location=device)
        self.device=device
        self.starts=torch.arange(0,self.lib['codes'].shape[1]-1220+1,8,device=device)
        taps=torch.arange(20,device=device)
        h=self.lib['codes'][:,self.starts[:,None]+taps].float()
        self.desc=h.reshape(len(h),len(self.starts),4,5,24).mean(3).flatten(2)
        self.prefix=h.mean(2)

    def query(self,x,horizon,exclude=None):
        z=x.transpose(1,2).flatten(2)
        lib=self.lib
        scale=z.square().mean((1,2)).sqrt().clamp_min(1.e-8)
        q=(z/scale[:,None,None]-lib['mu']) @ lib['basis']
        q=q.reshape(len(x),4,5,24).mean(2).flatten(1)
        ds=(scale[:,None].log()-lib['scale'].log()[None]).abs()
        if exclude:
            for i,n in enumerate(exclude):
                forbidden=[j for j,key in enumerate(lib['files']) if key.split('_')[0]==n.split('_')[0]]
                ds[i,forbidden]=100
        distance=torch.cdist(q,self.desc.flatten(0,1)).square().reshape(len(x),*self.desc.shape[:2])/(4*4096)+1.8*ds[:,:,None].square()
        d,ix=distance.flatten(1).topk(24,largest=False)
        f,k=ix//len(self.starts),ix%len(self.starts)
        start=self.starts[k]
        wt=torch.softmax(-2*(d-d[:,:1])/(d[:,-1:]-d[:,:1]).clamp_min(.0001),1)
        codes=lib['codes'][f[:,:,None],start[:,:,None]+20+torch.arange(horizon,device=x.device)].float()
        future=(codes*wt[:,:,None,None]).sum(1)
        initial=(self.prefix[f,k]*wt[:,:,None]).sum(1,keepdim=True)
        def unflatten(a):
            return a.reshape(len(x),-1,2,*x.shape[-2:]).transpose(1,2)
        reference=unflatten((lib['mu']+future @ lib['basis'].T)*scale[:,None,None])
        matched=unflatten((lib['mu']+initial @ lib['basis'].T)*scale[:,None,None])
        return reference,x.mean(2,keepdim=True)-matched,d[:,0].sqrt()


def correction(query,gain,decay):
    reference,offset,_=query
    if decay:
        t=torch.arange(1,reference.shape[2]+1,device=reference.device)
        adj=gain*torch.exp(-t/float(decay))[None,None,:,None,None]
    else:
        adj=gain
    return reference+adj*offset
