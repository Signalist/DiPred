"""Decode the signed backcast residual images directly over a fixed strong affine field."""
import torch
from torch import nn
from torch.nn import functional as F
from ordinary import net as ordinary
from train_repair import HERE,load_reverse

def hist_fields(fields):
    return fields[:,:,[0,1,2,3,3,2,1]]

def normalization(x):
    mean=x.mean(2,True);var=(x-mean).square().mean(2)
    scale=(F.avg_pool2d(var,7,1,3,count_include_pad=False)+.02*var.mean((-2,-1),True)+1e-12).sqrt().unsqueeze(2)
    return mean,scale

@torch.no_grad()
def residual_image(x,fields,reverse,mode):
    if mode=='history':fields=hist_fields(fields)
    mean,scale=normalization(x);n=len(x)
    inv=lambda q: q[:,:,:1].expand(-1,-1,16,-1,-1) if mode=='drift' else reverse(q)
    # Encode four contiguous lag ranges; the signs and spatial coordinates are retained.
    def bins(r):
        return r.reshape(n,5,2,4,4,32,64).mean(4).reshape(n,5,8,32,64)
    observed=(x[:,:,:16]-inv(x[:,:,16:]))/scale
    support=observed.reshape(n,2,4,4,32,64).mean(3).flatten(1,2)
    parts=[support[:,None].expand(-1,5,-1,-1,-1)]
    for j in (0,5,6):
        p=fields[:,:,j]
        tape=torch.cat((x[:,:,-16:],p),2)
        q=p.reshape(n,2,5,4,32,64).transpose(1,2).reshape(n*5,2,4,32,64)
        back=inv(q).reshape(n,5,2,16,32,64)
        ref=torch.stack([tape[:,:,i:i+16] for i in range(0,20,4)],1)
        parts.append(bins((ref-back)/scale[:,None]))
    return torch.cat(parts,2).asinh()

class SpatialRepair(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        self.hist=nn.Sequential(nn.Conv2d(44,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,16,3,padding=1),nn.SiLU())
        self.inv=nn.Sequential(nn.Conv2d(32,16,3,padding=1),nn.SiLU())
        self.decoder=nn.Sequential(nn.Conv2d(63,32,1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,2,1))
        nn.init.zeros_(self.decoder[-1].weight);nn.init.zeros_(self.decoder[-1].bias)
    def forward(self,x,fields,aux,center):
        if self.arm=='history':fields=hist_fields(fields)
        if self.arm=='absolute':aux=aux.abs()
        elif self.arm=='mismatch':aux=aux.roll((8,16),dims=(-2,-1))
        elif self.arm=='none':aux=torch.zeros_like(aux)
        mean,scale=normalization(x);obs=(x-mean)/scale;z=(fields-mean[:,:,None])/scale[:,:,None]
        n=len(x)
        ctx=self.hist(torch.cat((obs.asinh().flatten(1,2),(mean/scale).squeeze(2).asinh(),scale.log().squeeze(2)),1))
        spatial=self.inv(aux.flatten(0,1)).reshape(n,5,16,32,64).repeat_interleave(4,1)
        dz=z-torch.cat((obs[:,:,-1:,None].expand(-1,-1,7,1,-1,-1),z[:,:,:,:-1]),3)
        per=lambda v:v.permute(0,3,1,2,4,5).reshape(n,20,-1,32,64)
        lead=torch.linspace(0,1,20,device=x.device).view(1,20,1,1,1).expand(n,-1,-1,32,64)
        f=torch.cat((ctx[:,None].expand(-1,20,-1,-1,-1),spatial,per(z.asinh()),per(dz.asinh()),((center-mean)/scale).asinh().transpose(1,2),lead),2)
        update=self.decoder(f.flatten(0,1)).reshape(n,20,2,32,64).transpose(1,2)
        return center+scale*update

def center_net(arm):
    name='hist_affine' if arm=='history' else 'affine'
    obj=torch.load(HERE/f'expanded_{name}_42_1200.pt',map_location='cpu')
    net=ordinary(name).cuda().eval().requires_grad_(False);net.load_state_dict(obj['weights']);return net
