"""Independent CPU registration, interpolation and direct-forward reconstruction."""
import numpy as np
import torch
from scipy.ndimage import uniform_filter,map_coordinates
from torch.nn import functional as F
from .data import OUT,ROOT,atomic_json,dev,previous,read_json,subject,subset
from .evaluation import output,load


def covariance_feature(x,p):
    x=x.astype('float64')
    a=x[:,:-2]-x[:,:-2].mean(1,keepdims=True)
    b=x[:,2:]-x[:,2:].mean(1,keepdims=True)
    a=a.reshape(36,32,64);b=b.reshape(36,32,64)
    one=np.ones((32,64))
    density=uniform_filter(one,size=9,mode='constant')
    pool=lambda z:uniform_filter(z,size=9,mode='constant')/density
    def shift(z,dx,dy):
        out=np.zeros_like(z)
        out[...,max(0,dy):min(32,32+dy),max(0,dx):min(64,64+dx)]=z[...,max(0,-dy):min(32,32-dy),max(0,-dx):min(64,64-dx)]
        return out
    ea=(a*a).mean(0);eb=(b*b).mean(0)
    score=[]
    for dy in range(-4,5):
        for dx in range(-6,7):
            ok=shift(one,dx,dy)
            sa=pool(shift(ea,dx,dy))
            sb=pool(eb*ok)
            cross=pool((shift(a,dx,dy)*b).mean(0))
            rho=cross/np.sqrt(np.maximum(sa*sb,1e-18))
            score.append(np.where(pool(ok)>=.65,rho-.002*(dx**2+dy**2),-3.))
    score=np.stack(score)
    loc=score.argmax(0)
    yy,xx=np.indices(loc.shape)
    peak=score[loc,yy,xx]
    def offset(ind,stride,up):
        lo=score[(loc-stride).clip(0,116),yy,xx]
        hi=score[(loc+stride).clip(0,116),yy,xx]
        f=np.clip(.5*(lo-hi)/np.minimum(lo-2*peak+hi,-1e-6),-.5,.5)
        return f*((ind>0)&(ind<up))
    ix,iy=loc%13,loc//13
    vx=((ix-6)+offset(ix,1,12))*(peak>.1)/2
    vy=((iy-4)+offset(iy,13,8))*(peak>.1)/2
    center=x.mean(1)
    value=x[:,-1]-center
    coords=np.indices((32,64),dtype=np.float64)
    frames=[]
    sample=lambda a,c,mode:map_coordinates(a,c,order=1,mode=mode,prefilter=False)
    for t in range(20):
        coords=coords-np.stack([sample(vy,coords,'nearest'),sample(vx,coords,'nearest')])
        frames.append(np.stack([sample(v,coords,'grid-constant') for v in value])+center)
    return np.stack(frames,axis=1)-p


@torch.inference_mode()
def run():
    s=subject()
    _,all_dev=dev(s)
    ids=[v[len(v)//2] for v in previous.groups(all_dev.cases).values()]
    data=subset(all_dev,ids)
    rec=read_json(OUT/'fit_Motion.json')['rows'][-1]
    weights=torch.load(ROOT/rec['path'],map_location='cpu',weights_only=True)
    reference=output('Motion',load('Motion',rec,data.p.device),s,data)
    m,std=(s.norm[k].cpu().numpy()[0] for k in ('mean','std'))
    rows=[]
    for j,c in enumerate(data.cases):
        x,p,old,y=(v[j].cpu().numpy() for v in (data.x,data.p,data.previous_p,data.y))
        feat=covariance_feature(x,p)
        norm=(x-m)/std
        signal=np.concatenate((norm,np.broadcast_to(norm[:,-1:],norm.shape),(p-m)/std,
                              (x.astype('float64')-old)/s.scale,feat/s.scale,np.zeros_like(x)),axis=0)
        z=torch.from_numpy(signal).double()[None]
        for i in (0,2,4):
            z=F.conv3d(z,weights[f'{i}.weight'].double(),weights[f'{i}.bias'].double(),padding=1)
            if i<4:
                z=z*torch.sigmoid(z)
        cpu=z[0].numpy()*s.scale
        gpu=reference[j].cpu().numpy().astype('float64')
        loss=lambda v:float(((p.astype('float64')+v-y)**2).mean())
        field_error=float(np.max(np.abs(cpu-gpu)))
        rows.append(dict(file=c['file'],start=c['start'],cpu_mse=loss(cpu),gpu_mse=loss(gpu),field_max=field_error))
        print('CPU',c['file'],field_error,abs(loss(cpu)-loss(gpu)),flush=True)
    assert max(abs(v['cpu_mse']-v['gpu_mse']) for v in rows)<1e-7
    assert max(r['field_max'] for r in rows)<5e-4
    atomic_json(OUT/'motion_cpu_replay.json',dict(checkpoint=rec['sha256'],windows=rows,
                implementation='NumPy FP64 local NCC + SciPy absolute-cell interpolation + CPU FP64 convolutions'))


if __name__=='__main__':
    run()
