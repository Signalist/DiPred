"""Use directional, local lag covariance to separate transient prefix fluctuations from a persistent field."""
import argparse
import time
import torch
import torch.nn.functional as F
from .data import ROOT,Episodes,groups
from .model import phase
from .lag_filter import FieldPath
from .metrics import record,save
from wake_audit.evaluate import configure

MAX_LAG=176
TILE=8


class Tiles:
    def __init__(self):
        dev='cuda'
        u=torch.hann_window(TILE,periodic=False,device=dev).sqrt().clamp_min(.1)
        self.window=u[:,None]*u[None]
        # Spatial half-overlap, reflection at the crop boundary. Pool periods by region, direction and wavelength.
        py,px=torch.meshgrid(torch.arange(9,device=dev),torch.arange(17,device=dev),indexing='ij')
        region=(py//5)*4+(px//4).clamp(max=3)
        ky,kx=torch.meshgrid(torch.fft.fftfreq(8,device=dev)*8,torch.arange(5,device=dev,dtype=torch.float32),indexing='ij')
        radius=ky.square()+kx.square()
        ring=(radius>3).long()+(radius>12).long()
        angle=torch.atan2(ky,kx)
        sector=((angle+torch.pi/2)/(torch.pi/3)).long().clamp(0,2)
        band=torch.where(radius==0,0,1+3*ring+sector)
        self.group=(10*region.flatten()[:,None]+band.flatten()[None]).flatten()
        self.count=torch.bincount(self.group,minlength=80).clamp_min(1)
        weights=self.window.square().flatten()[None,:,None].expand(1,-1,153)
        self.den=F.fold(weights,(40,72),8,stride=4)[:,:,4:-4,4:-4]

    def spectrum(self,x):
        # For arbitrary batch dimensions, end with a 32 by 64 physical field.
        dims=x.shape[:-2]
        a=F.pad(x.reshape(-1,1,32,64),(4,4,4,4),mode='reflect')
        tiles=a.unfold(2,8,4).unfold(3,8,4).reshape(-1,153,8,8)
        z=torch.fft.rfft2(tiles*self.window,norm='ortho')
        return z.reshape(*dims,-1)

    def field(self,z):
        dims=z.shape[:-1]
        tiles=torch.fft.irfft2(z.reshape(-1,153,8,5),s=(8,8),norm='ortho')*self.window
        image=F.fold(tiles.flatten(2).transpose(1,2).contiguous(),(40,72),8,stride=4)
        return (image[:,:,4:-4,4:-4]/self.den).reshape(*dims,32,64)


def bankfile(mode):
    return ROOT/'weights'/f'local_lags_dipred_{mode}.pt'


@torch.inference_mode()
def build():
    start=time.perf_counter();data=Episodes('dipred','fit');tiles=Tiles();modes=('ordered','permuted')
    collection={k:[] for k in modes};nyquist=512
    for row in data.rows:
        a=torch.tensor(data.arrays[row['file']].copy(),device='cuda')
        scale=a.square().mean().sqrt().clamp_min(1.e-9)
        a=(a-a.mean(1,keepdim=True))/scale
        total={mode:torch.zeros(2,MAX_LAG+1,80,device='cuda',dtype=torch.complex64) for mode in modes}
        counts=torch.zeros(MAX_LAG+1,device='cuda')
        for offset in range(5):
            length=(a.size(1)-offset)//5
            z=a[:,offset:offset+5*length].reshape(2,length,5,32,64).mean(2)
            z=tiles.spectrum(z);lim=min(MAX_LAG+1,length)
            counts[:lim]+=torch.arange(length,length-lim,-1,device='cuda')
            rnd=torch.Generator(device='cpu').manual_seed(719+offset+sum(map(ord,row['file'])))
            perm=torch.randperm(length,generator=rnd).cuda()
            for mode in modes:
                seq=z if mode=='ordered' else z[:,perm]
                power=torch.fft.fft(seq,n=nyquist,dim=1).abs().square()
                pooled=torch.zeros(2,nyquist,80,device='cuda')
                pooled.scatter_add_(2,tiles.group[None,None,:].expand_as(power),power)
                cov=torch.fft.ifft(pooled,dim=1)
                total[mode][:,:lim]+=cov[:,:lim]
        for mode in modes:
            # Shrink long-lag estimates with few observed pairs. The zero-lag diagonal is handled separately.
            reg=counts+100*(torch.arange(MAX_LAG+1,device='cuda')>0)
            cov=total[mode]/reg.clamp_min(1)[None,:,None]/tiles.count[None,None,:]
            collection[mode].append(cov.cpu())
    for mode in modes:
        torch.save(dict(cov=torch.stack(collection[mode]),files=[r['file'] for r in data.rows],lag_in_frames=5,
                        seconds=time.perf_counter()-start),bankfile(mode))
    print('local covariance source banks',round(time.perf_counter()-start,1),flush=True)


class LocalState:
    def __init__(self,mode):
        self.mode=mode;self.tiles=Tiles()
        self.state=torch.load(bankfile('permuted' if mode=='permuted' else 'ordered'),map_location='cuda')

    def prepare(self,x,ids,weights,H):
        tiles=self.tiles
        cov=(weights[:,:,None,None,None]*self.state['cov'][ids]).sum(1)
        if self.mode=='reverse':cov=cov.conj()
        if self.mode=='symmetric':cov=cov.real.to(cov.dtype)
        cov=cov/cov[:,:,0:1].real.clamp_min(1.e-9)
        cov=cov.permute(0,1,3,2)
        lag=torch.arange(4,device=x.device)
        diff=lag[:,None]-lag[None,:]
        M=cov[:,:,:,diff.abs()]
        M=torch.where(diff[None,None,None]>=0,M,M.conj())
        eye=torch.eye(4,device=x.device,dtype=M.dtype)
        # A positive diagonal term accounts for unresolved velocities and source/query mismatch.
        M=M+.20*eye
        U=torch.linalg.inv(M)
        ones=torch.ones(4,device=x.device,dtype=M.dtype)
        wt=(ones@U);wt=wt/wt.sum(-1,keepdim=True).real.clamp_min(1.e-6)
        z=tiles.spectrum(x.reshape(len(x),2,4,5,32,64).mean(3)).transpose(2,3)
        weighted=(wt[:,:,tiles.group]*z).sum(-1)
        self.bias=tiles.field(weighted-z.mean(-1))[:,:,None]
        fluct=z-weighted[:,:,:,None]
        standardized=torch.einsum('bcfij,bcfj->bcfi',U[:,:,tiles.group],fluct)
        # Predict five-frame averages at their physical centers; the old first center is at -17.
        count=(H+4)//5+1
        dt=(torch.arange(count,device=x.device)[:,None]+4-lag[None,:]).clamp(max=MAX_LAG)
        cross=cov[:,:,:,dt]
        blocks=[]
        for i in range(0,count,10):
            k=cross[:,:,:,i:i+10][:,:,tiles.group]
            zz=torch.einsum('bcfhi,bcfi->bchf',k,standardized)
            blocks.append(tiles.field(zz))
        path=torch.cat(blocks,2)
        times=((torch.arange(H,device=x.device)-2)/5).clamp_min(0)
        lo=times.floor().long();hi=(lo+1).clamp_max(count-1)
        self.transient=torch.lerp(path[:,:,lo],path[:,:,hi],(times-lo)[None,None,:,None,None])
        return self


class Corrector:
    def __init__(self,mode,base):
        self.mode=mode;self.base=base
        self.locked=mode.startswith('locked_')
        covariance='permuted' if mode=='locked_unordered' else mode.split('locked_')[-1]
        self.local=LocalState(covariance)

    def prepare(self,x,matched,H):
        ids,weights,_,self.ref,_=matched
        self.x=x;self.h=x;self.bar=x.mean(2,keepdim=True)
        prefix=x
        if self.mode=='locked_unordered':
            # Retain the per-site distribution of the four block means while erasing their order.
            means=x.reshape(len(x),2,4,5,32,64).mean(3)
            prefix=means.sort(2).values.repeat_interleave(5,dim=2)
        self.local.prepare(prefix,ids,weights,H)
        return self

    def step(self,t,w,b):
        x=self.x
        p=self.base.system.center(x,self.h,b,self.ref,t)
        p=b+self.base.flat(x,self.h,b,t,self.ref,p-b)
        pm=p.mean(2,keepdim=True)
        values=[self.ref-pm,self.bar-pm,p-pm,self.local.bias,self.local.transient[:,:,t:t+20]]
        if self.locked:
            values=values[-2:]
        if self.mode=='no_transient':values[-1]=torch.zeros_like(p)
        if self.mode=='no_bias':values[-2]=torch.zeros_like(self.bar)
        if self.mode=='simple':
            values=values[:3]
        v=p+sum(w[phase(t),:,i].reshape(1,2,1,1,1)*a for i,a in enumerate(values))
        self.h=v.contiguous()
        return self.h,p,values


def path(mode,seed):return ROOT/'weights'/f'localized_dipred_{mode}_{seed}.pt'


@torch.inference_mode()
def run(names,role,H,seed):
    begin=time.perf_counter();train=role=='fit';data=Episodes('dipred',role)
    cases=data.cases(H,role,seed);base=FieldPath('dipred')
    models=[Corrector(n,base) for n in names]
    dims=[2 if m.locked else 3 if m.mode=='simple' else 5 for m in models]
    gram=[torch.zeros(4,2,n,n,device='cuda',dtype=torch.float64) for n in dims]
    xy=[torch.zeros(4,2,n,device='cuda',dtype=torch.float64) for n in dims]
    w=[torch.zeros(4,2,n,device='cuda') if train else torch.load(path(a,seed),map_location='cuda')['w'] for a,n in zip(names,dims)]
    output=[]
    # Legal initial features are constant over all on-policy fitting rounds.
    cache=[]
    for batch in groups(cases,4):
        a=data.load(batch,H);x=a[:,:,:20].contiguous()
        exc=[r['group'] for r in batch] if train else None
        match=base.system.bg.templates.context(x,exc)
        assert base.system.bg.templates.groups==[r['group'] for r in data.rows] if train else True
        states=[]
        for m in models:
            m.prepare(x,match,H)
            states.append((m.local.bias.cpu(),m.local.transient.half().cpu()))
        cache.append((batch,match[3],states))
    for ep in range(3 if train else 1):
        for batch,ref,states in cache:
            a=data.load(batch,H);x=a[:,:,:20].contiguous()
            scale=x.square().mean((1,2,3,4),keepdim=True).clamp_min(1.e-9).sqrt()
            for m,(bias,transient) in zip(models,states):
                m.ref=ref;m.x=x;m.h=x;m.bar=x.mean(2,keepdim=True)
                m.local.bias=bias.cuda();m.local.transient=transient.cuda().float()
            for t in range(0,H,20):
                bs=base.system.base(torch.cat([m.h for m in models]).contiguous()).split(len(x))
                for i,m in enumerate(models):
                    v,p,features=m.step(t,w[i],bs[i]);truth=a[:,:,20+t:40+t]
                    if not train:record(output,'dipred',seed,role,'localized_'+names[i],batch,t,v,truth);continue
                    # Fixed two-pixel sampling in both directions, rotating offsets across release windows.
                    dy,dx=(t//20)%2,((t//20)//2+ep)%2
                    y=((truth-p)/scale)[:,:,:,dy::2,dx::2].transpose(0,1).reshape(2,-1)
                    f=torch.stack([(g.expand_as(p)/scale)[:,:,:,dy::2,dx::2] for g in features],-1).transpose(0,1).reshape(2,-1,dims[i])
                    gram[i][phase(t)]+=f.transpose(1,2)@f;xy[i][phase(t)]+=torch.einsum('cnk,cn->ck',f,y)
        if train:
            for i,n in enumerate(names):
                diag=gram[i].diagonal(dim1=-2,dim2=-1);penalty=.12*diag+.01*diag.mean(-1,keepdim=True)+1.e-8
                w[i]=torch.linalg.solve(gram[i]+torch.diag_embed(penalty),xy[i].unsqueeze(-1)).squeeze(-1).float().clamp(-1.25,1.25)
                torch.save(dict(w=w[i].cpu(),epoch=ep,mode=n,seed=seed,shared_arms=names,seconds=time.perf_counter()-begin),path(n,seed))
        print('local kriging',names,role,ep,round(time.perf_counter()-begin,1),flush=True)
    if not train:save(output,'dipred',role,H,seed)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=('bank','fit','score'));p.add_argument('--arms',nargs='+',default=['ordered','permuted','symmetric','simple'])
    p.add_argument('--seed',type=int,default=42);p.add_argument('--horizon',type=int,default=400);p.add_argument('--role',choices=('dev','test'),default='dev')
    a=p.parse_args();configure('cuda')
    if a.task=='bank':build()
    else:run(a.arms,'fit' if a.task=='fit' else a.role,a.horizon,a.seed)
