"""Known periodic transport separates clock, support, time-varying forcing and observation effects."""
import itertools
import numpy as np
import pandas as pd
import torch
from .engines import ROOT
from .local import prefix_dmd,harmonic
from .evaluate import moments
from .reclock import source_prefix


def scene(t,omega,phase,chirp):
    y,x=torch.meshgrid(2*np.pi*torch.arange(32)/32,2*np.pi*torch.arange(64)/64,indexing='ij')
    adv=omega*t + .5*chirp*t.square()
    u=.8+.15*y.cos();v=0*x
    u=u[None].expand(len(t),-1,-1).clone();v=v[None].expand_as(u).clone()
    for k,l,amp,offset in ((1,1,.3,.2),(2,-1,.16,.7),(3,2,.05,-.3)):
        a=amp*torch.cos(k*(x[None]-adv[:,None,None]+phase)+l*y+offset)
        u+=l*a;v-=k*a
    return torch.stack((u,v),0)[None]

def velocity(x):
    # The kx=1 complex phase increment from observed snapshots estimates translation per observed step.
    a=torch.fft.rfft(x.double(),dim=-1)[...,1]
    cross=(a[:,:,1:]*a[:,:,:-1].conj()).sum()
    return -float(cross.angle())

def shift(last,angles):
    freq=torch.arange(33,dtype=torch.float64)
    ph=torch.exp(-1j*angles.double()[:,None]*freq)
    init=torch.fft.rfft(last.double(),dim=-1)
    return torch.fft.irfft(init[:,:,None]*ph[None,None,:,None,:],n=64,dim=-1).float()

def run():
    torch.set_num_threads(2);rows=[];cfg=__import__('json').loads((ROOT/'results/selection.json').read_text())
    for pid,period in enumerate((64.,88.,112.,144.,176.,208.)):
        omega=2*np.pi/period;phase=.3+.41*pid
        for name,s,drift,nobs,noise in [('nominal',1,0,20,0),('cadence4',4,0,20,0),('cadence8',8,0,20,0),
                                         ('initial5',1,0,5,0),('initial_noise',1,0,20,.04),('drive',1,omega/250,20,0),
                                         ('frequency_shift',1,0,20,0),('crop',1,0,20,0)]:
            rate=1.5*omega if name=='frequency_shift' else omega
            hist=torch.arange(-19,1,dtype=torch.float64)*s
            t=torch.arange(1,201,dtype=torch.float64)*s
            x=scene(hist,rate,phase,drift).float();y=scene(t,rate,phase,drift).float()
            if name=='crop':
                def crop(z):
                    a=z[...,32:];return torch.nn.functional.interpolate(a.flatten(1,2),size=(32,64),mode='bilinear',align_corners=False).reshape_as(z)
                x,y=crop(x),crop(y)
            if noise:
                rng=torch.Generator().manual_seed(111+pid);x=x+noise*torch.randn(x.shape,generator=rng)
            if nobs<20:x=torch.cat((x[:,:,-nobs:-nobs+1].expand(-1,-1,20-nobs,-1,-1),x[:,:,-nobs:]),2)
            fitted=velocity(x);ts=torch.arange(1,201)
            models={'prefix_mean':x.mean(2,keepdim=True).expand_as(y),'identified_transport':shift(x[:,:,-1],ts*fitted),
                    'nominal_index':shift(x[:,:,-1],ts*omega),'known_nominal_clock':shift(x[:,:,-1],ts*omega*s),
                    'prefix_dmd':prefix_dmd(x,200,**cfg['dmd']),'prefix_harmonic':harmonic(x,200,**cfg['harmonic'])}
            # An equation-informed exact propagator is legal only with known speed and a full periodic spatial domain.
            if name not in ('drive','crop'):models['equation_known_speed']=shift(x[:,:,-1],ts*rate*s)
            for k,model in models.items():
                if name in ('nominal','cadence4','cadence8','frequency_shift') and k=='equation_known_speed':
                    assert float((model-y).square().mean())<1.e-9
                for label,idx in [('frame200',np.arange(200)),('tail200',np.arange(160,200)),('matched_time',np.arange(8,201,8)//s-1)]:
                    m,tr,a,d,dc,dcc=moments(x,y[:,:,idx],model[:,:,idx])[0]
                    rows.append(dict(condition=pid,baseline_period=period,phase=phase,intervention=name,arm=k,window=label,stride=s,
                        mse=m,truth=tr,change=a,cross=d,estimated_angular_step=fitted,initial_true_angular_step=rate*s,
                        after_release_truth_access=False))
    d=pd.DataFrame(rows);d.to_csv(ROOT/'results/manufactured.csv.gz',index=False)
    print('manufactured',len(d),flush=True)

if __name__=='__main__':run()
