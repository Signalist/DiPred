"""Synthetic sign, boundary, and independent development-forward validation."""
from time import perf_counter
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F
from research.corrector_autonomous_exploration.training import metrics
from . import polyphase,reduced
from .data import OUT,ROOT,atomic_json,dev,previous,read_json,sha,subject,subset
from .motion import pattern_velocity,transported,displace,tangents


def geometry_tests(device):
    rng=torch.Generator(device=device).manual_seed(42)
    field=torch.randn((1,2,32,256),device=device,generator=rng)
    obs=torch.stack([field[:,:,:,100-t:164-t] for t in range(20)],2)
    target=torch.stack([field[:,:,:,100-t:164-t] for t in range(20,40)],2)
    vel=pattern_velocity(obs)
    interior=vel[:,:,6:-6,8:-8]
    vx=float(interior[:,0].median());vy=float(interior[:,1].abs().median())
    assert .95<vx<1.05 and vy<.05,(vx,vy)
    right=transported(obs,vel)
    wrong=transported(obs,-vel)
    err=lambda y:float((y[:,:,:,5:-5,26:54]-target[:,:,:,5:-5,26:54]).square().mean())
    assert err(right)<err(wrong)/4
    a,b=tangents(obs)
    h=.5*a+.2*b
    line=displace(obs,h,obs)
    residual=float((line-h).square().mean()/h.square().mean())
    assert residual<.05 and displace(obs,torch.zeros_like(obs),obs).abs().max()==0
    zero=transported(obs,torch.zeros_like(vel))
    zero_error=float((zero-obs[:,:,-1:]).abs().max())
    assert zero_error<5e-5
    # Zero-border translation cannot bring the opposite boundary into view.
    q=torch.zeros(1,2,20,32,64,device=device)
    q[:,:,-1,:,-1]=1
    unit=torch.zeros_like(vel);unit[:,0]=1
    assert transported(q,unit)[:,:,:,:,0].abs().max()==0
    orig=reduced.image(reduced.tile(obs),len(obs))
    assert torch.equal(orig,obs)
    return dict(translation_vx=vx,translation_abs_vy=vy,correct_transport_mse=err(right),reverse_transport_mse=err(wrong),
                phase_known_vector_relative_mse=residual,zero_motion_max_error=zero_error,zero_edge_no_wrap=True,tile_inverse_exact=True)


def cpu_forward(x,p,prev,mean,std,scale,weights,wide):
    # Explicit time concatenation and four independent convolution groups.
    # The archived GPU implementation preassembles the input in Torch FP32.
    end=x[:,:,-1:]
    parts=[(x-end)/scale,(p-end)/scale,(x.astype('float64')-prev.astype('float64'))/scale]
    encoded=np.concatenate([v.reshape(len(x),40,32,64) for v in parts]+[((end-mean)/std)[:,:,0]],axis=1)
    a=torch.from_numpy(encoded).double()
    def conv(z,key,d=1,sl=slice(None)):
        return F.conv2d(z,weights[key+'.weight'][sl].double(),weights[key+'.bias'][sl].double(),
                        padding=2*d if key=='stencil' else 0,dilation=d)
    a=conv(a,'lift')
    a=a*torch.sigmoid(a)
    if wide:
        a=torch.cat([conv(a,'stencil',d,slice(8*j,8*j+8)) for j,d in enumerate((1,2,4,8))],1)
    else:
        a=conv(a,'stencil')
    value=conv(a*torch.sigmoid(a),'output')
    return value.reshape(len(x),2,20,32,64)*scale


@torch.inference_mode()
def run():
    from .evaluation import output,load,records
    tick=perf_counter()
    s=subject()
    _,d=dev(s)
    recs=records()
    synthetic=geometry_tests(d.p.device)
    mean,std=(s.norm[k].cpu().numpy() for k in ('mean','std'))
    checks=[]
    # Each spatial receptive-field hypothesis is evaluated with the same CPU
    # calculation on all 492 development windows. The two models share shapes.
    for arm in ('TimeChannels1','TimeChannelsWide'):
        rec=recs[arm]
        weights=torch.load(ROOT/rec['path'],map_location='cpu',weights_only=True)
        model=load(arm,rec,d.p.device)
        full=output(arm,model,s,d)
        diffs=[]
        scores=[]
        for ids in torch.arange(len(d.cases)).split(4):
            x,p,prev,y=(v[ids].cpu().numpy() for v in (d.x,d.p,d.previous_p,d.y))
            q=cpu_forward(x,p,prev,mean,std,s.scale,weights,arm.endswith('Wide')).numpy()
            diffs.append(np.max(np.abs(q-full[ids].cpu().numpy())))
            scores.extend(((p.astype('float64')+q-y.astype('float64'))**2).mean((1,3,4)))
        by=np.stack([np.stack(scores)[idx].mean(0) for idx in previous.groups(d.cases).values()]).mean(0)
        same=metrics(d,full)[0]['mse']
        assert abs(same-by.mean())<1e-9 and max(diffs)<1e-5,(arm,max(diffs),same,by.mean())
        checks.append(dict(arm=arm,windows=len(scores),cpu_mse=float(by.mean()),gpu_mse=same,lead_cpu_mse=by.tolist(),field_max=float(max(diffs))))
    atomic_json(OUT/'independent_replay.json',dict(checks=checks,synthetic=synthetic,seconds=perf_counter()-tick))
    print('INDEPENDENT',[(r['arm'],r['field_max']) for r in checks],flush=True)


if __name__=='__main__':
    run()
