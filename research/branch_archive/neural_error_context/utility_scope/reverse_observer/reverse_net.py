"""Short physical forecast to earlier velocities, learned using only observed training windows."""
import torch
from torch import nn
from torch.nn import functional as F
def smooth(x,k):
    return F.avg_pool2d(F.pad(x,[k//2]*4,mode='replicate'),k,1)
class Reverse(nn.Module):
    def __init__(self):
        super().__init__()
        self.start=nn.Conv2d(14,32,3,padding=1,padding_mode='replicate')
        self.blocks=nn.ModuleList([nn.Conv2d(32,32,3,padding=i,dilation=i,padding_mode='replicate') for i in (1,2,4)])
        self.out=nn.Conv2d(32,32,1)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def forward(self,q):
        n=len(q);ref=q[:,:,0]
        texture=ref-smooth(ref,7)
        signal=(q-ref[:,:,None]).square().mean(2)+texture.square()
        scale=(smooth(signal,7)+.02*signal.mean((-2,-1),keepdim=True)+1e-9).sqrt()
        parts=[((q-ref[:,:,None])/scale[:,:,None]).flatten(1,2),texture/scale,ref/scale,scale.log()]
        h=F.silu(self.start(torch.cat([t.asinh() for t in parts],1)))
        for layer in self.blocks:h=h+F.silu(layer(h))
        return ref[:,:,None]+scale[:,:,None]*self.out(h).reshape(n,2,16,*q.shape[-2:])

def discrepancy(net,x,p,method):
    """Backcast four-frame issues. Keep observed-anchor and self-consistency derivatives separate."""
    with torch.inference_mode(False),torch.enable_grad():
        obs=x.detach().clone();future=p.detach().clone().requires_grad_(True)
        n=len(x);tape=torch.cat((obs[:,:,-16:],future),2)
        query=future.reshape(n,2,5,4,32,64).transpose(1,2).reshape(n*5,2,4,32,64)
        if method=='persistence':inv=query[:,:,:1].expand(-1,-1,16,-1,-1)
        else:inv=net(query)
        inv=inv.reshape(n,5,2,16,32,64)
        target=torch.stack([tape[:,:,j:j+16] for j in range(0,20,4)],1)
        r=inv-target
        cut=(torch.arange(16,device=p.device)[None,:]+4*torch.arange(5,device=p.device)[:,None])<16
        mask=cut[None,:,None,:,None,None]
        obs_cost=.5*(r.square()*mask).sum()/16
        own_cost=.5*(r.square()*(~mask)).sum()/16
        anchored=-torch.autograd.grad(obs_cost,future,retain_graph=True)[0]
        linked=-torch.autograd.grad(own_cost,future)[0]
    return anchored.detach(),linked.detach(),r.detach()

def training_pair(x):
    # In every case the complete regression target precedes the four inputs.
    return x[:,:,16:20],x[:,:,:16]
