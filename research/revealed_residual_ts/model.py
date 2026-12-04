"""Clean joint residual prediction with an explicit origin reset and spatial convolutions."""
import hashlib
import torch
from torch import nn
from research.diffusion_ts.model import coefficients,noise_state,sample
from research.residual_mechanism.common import base_model
from research.simpleres_regression.model import delta
from .data import OUT,digest,json

def frame_codes():
    position=torch.arange(40)
    return torch.stack([(position-19)/20,(position%20)/19,(position>=20).float(),(position<20).float()],-1)

class Readout(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.register_buffer('positions',frame_codes())
        self.position=nn.Linear(4,2)
        self.mix=nn.Sequential(nn.Conv2d(201,width,1),nn.SiLU(),
                               nn.Conv2d(width,width,3,padding=1),nn.SiLU(),
                               nn.Conv2d(width,width,3,dilation=2,padding=2),nn.SiLU())
        self.future=nn.Conv2d(width,40,1)
        self.history=nn.Conv2d(width,40,1)
        for layer in (self.future,self.history):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)

    def forward(self,known,unknown,conditions,time):
        pos=self.position(self.positions).T.reshape(1,2,40,1,1)
        fields=(known+pos[:,:,:20],unknown+pos[:,:,20:],*conditions)
        t=time.reshape(-1,1,1,1).expand(-1,1,*known.shape[-2:])
        feat=self.mix(torch.cat([v.flatten(1,2) for v in fields]+[t],1))
        return self.history(feat).reshape_as(known),self.future(feat).reshape_as(known)+conditions[-1]

class Corrector(nn.Module):
    def __init__(self,kind,seed,scale,load_prior=True):
        super().__init__()
        self.kind=kind
        self.base,self.base_kind,mu,sd=base_model(seed)
        self.register_buffer('mu',mu)
        self.register_buffer('sd',sd)
        self.register_buffer('scale',torch.as_tensor(scale,device='cuda',dtype=torch.float32))
        if kind!='b1':
            if load_prior:self.base.load_state_dict(torch.load(OUT/f'b1-{seed}.pt')['model'])
            self.base.eval().requires_grad_(False)
            self.net=Readout().cuda()

    def conditions(self,h,b):
        with torch.no_grad():prior=self.base_delta(h,b)
        return (h-self.mu)/self.sd,(b-self.mu)/self.sd,prior/self.scale

    def base_delta(self,h,b):
        return delta(self.base,self.base_kind,h,b,self.mu,self.sd)

    def input(self,h,previous):
        r=(h-previous)/self.scale
        if self.kind=='equiv':return (previous-self.mu)/self.sd
        if self.kind=='mean':return r.mean(2,keepdim=True).expand_as(r)
        if self.kind=='none':return torch.zeros_like(r)
        return r

    def direct(self,h,previous,b,cond=None):
        if self.kind=='b1':return self.base_delta(h,b)
        fields=self.conditions(h,b) if cond is None else cond
        known=self.input(h,previous)
        return self.net(known,torch.zeros_like(known),fields,h.new_zeros(len(h)))[1]*self.scale

    def loss(self,h,previous,b,y,g,cond=None):
        if self.kind!='ts':
            return ((self.direct(h,previous,b,cond)-(y-b))/self.scale).square().mean()
        fields=self.conditions(h,b) if cond is None else cond
        a,z=self.input(h,previous),(y-b)/self.scale
        t=torch.rand(len(h),device=h.device,generator=g)
        t=torch.where(t>.7,torch.ones_like(t),t/.7)
        c,s=coefficients(t)
        def corrupt(v):
            return noise_state(v,torch.randn(v.shape,device=v.device,generator=g),c,s)
        ah,zh=self.net(corrupt(a),corrupt(z),fields,t)
        return .5*((ah-a).square().mean()+(zh-z).square().mean())

    def draw(self,h,previous,b,noises,steps,gain,inspect=None,known_scale=1.,conditions=None):
        known=self.input(h,previous)*known_scale
        fields=self.conditions(h,b) if conditions is None else conditions
        def denoise(known_s,unknown_s,unused,t):return self.net(known_s,unknown_s,fields,t)
        future,past=sample(denoise,known,b,*noises,steps,gain,inspect=inspect)
        return future*self.scale,past*self.scale

def generator(seed):return torch.Generator(device='cuda').manual_seed(int(seed))

def noises(shape,seed):
    g=generator(seed)
    return tuple(torch.randn(shape,device='cuda',generator=g) for _ in range(2))

def selected(kind,seed):
    path=OUT/f'{kind}-{seed}.pt'
    lock=OUT/'fixed-lock.json'
    if lock.is_file():
        bindings=json.loads(lock.read_text())['weights']
        for item in {path,OUT/f'b1-{seed}.pt'}:assert digest(item)==bindings[item.name]
    state=torch.load(path,map_location='cuda')
    m=Corrector(kind,seed,state['scale'])
    (m.base if kind=='b1' else m.net).load_state_dict(state['model'])
    return m.eval()

def noise_seed(file,window,draw,seed):
    code=int.from_bytes(hashlib.sha256(str(file).encode()).digest()[:4],'little')
    return (code+100003*seed+5003*window+97*draw)%2147483647

def draw_ensemble(model,h,previous,b,files,window,seed,count,steps,gain):
    """Keep each draw's noise stream independent when batching network forwards."""
    batch=len(h)
    random_fields=[noises((1,*h.shape[1:]),noise_seed(file,window,i,seed))
                   for i in range(count) for file in files]
    pair=tuple(torch.cat(values) for values in zip(*random_fields))
    repeat=lambda x:x.repeat(count,1,1,1,1)
    conditions=tuple(repeat(v) for v in model.conditions(h,b))
    sampled,_=model.draw(repeat(h),repeat(previous),repeat(b),pair,steps,gain,conditions=conditions)
    return sampled.reshape(count,batch,*b.shape[1:])
