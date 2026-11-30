"""Single-head full-history residual prediction in spatial polyphase coordinates."""
import argparse
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from research.corrector_residual_feedback.data import write_tensor
from research.corrector_residual_feedback.fit import seed
from research.corrector_spacetime_optimization.fit import restore,random_state
from research.corrector_autonomous_exploration.training import archive,metrics
from research.corrector_autonomous_exploration.selection import get_output
from research.corrector_window_study.data import tensor_sha
from .data import OUT,CACHE,ROOT,atomic_json,dev,quick,subject,sha,read_json


def encode(x,p,h,norm,scale,factor):
    endpoint=x[:,:,-1:]
    fields=[((x-endpoint)/scale).flatten(1,2),((p-endpoint)/scale).flatten(1,2),
            (h/scale).float().flatten(1,2),((endpoint-norm['mean'])/norm['std']).squeeze(2)]
    z=torch.cat(fields,dim=1)
    return F.pixel_unshuffle(z,factor) if factor>1 else z


class Head(nn.Module):
    def __init__(self,factor,wide=False):
        super().__init__()
        self.factor=factor
        self.wide=wide
        k=factor**2
        self.lift=nn.Conv2d(122*k,32,1)
        self.stencil=nn.Conv2d(32,32,5,padding=2)
        self.output=nn.Conv2d(32,40*k,1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,z):
        lift=F.silu(self.lift(z))
        if self.wide:
            kernel=self.stencil.weight.chunk(4,dim=0)
            bias=self.stencil.bias.chunk(4,dim=0)
            layers=[F.conv2d(lift,w,b,dilation=d,padding=2*d) for w,b,d in zip(kernel,bias,(1,2,4,8))]
            spatial=torch.cat(layers,dim=1)
        else:
            spatial=self.stencil(lift)
        frames=self.output(F.silu(spatial))
        if self.factor>1:
            frames=F.pixel_shuffle(frames,self.factor)
        return frames.reshape(len(z),2,20,*frames.shape[-2:])


@torch.inference_mode()
def predict(net,z,scale):
    return torch.cat([net(v)*scale for v in z.split(16)])


def run(factors,terminal,wide=False):
    assert not (OUT/'FROZEN.json').exists()
    s=subject()
    train=s.get('train')[0]
    _,ex=dev(s)
    valid=quick(ex)
    del ex
    y=(train.y-train.p)/s.scale
    schedule=s.schedule.to(y.device)
    controls={}
    for step in (250,500,1000,1500,2000):
        rec=archive('R-local_MSE',step)
        val=get_output('Local',rec,s,valid,s.scale,None)
        controls[step]=metrics(valid,val)
    for factor in factors:
        assert not wide or factor==1
        name='TimeChannelsWide' if wide else f'TimeChannels{factor}'
        receipt=OUT/f'fit_{name}.json'
        path=CACHE/f'{name}_state.pt'
        z,zdev=(encode(v.x,v.p,v.x.double()-v.previous_p.double(),s.norm,s.scale,factor) for v in (train,valid))
        seed()
        net=Head(factor,wide).to(y.device)
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-5)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=5999,eta_min=1e-6)
        ident=tensor_sha(z)
        start,elapsed,rows=0,0.,[]
        if path.exists():
            state=torch.load(path,map_location='cpu',weights_only=False)
            assert state['input_sha']==ident
            restore(net,opt,sched,state)
            start,elapsed,rows=state['step'],state['elapsed'],state['rows']
        assert start<=terminal
        # Three ongoing motion pilots reserve 1000 updates each, even if their
        # individual receipts have not yet reached their scheduled terminal.
        reserved=sum(max(1000,read_json(OUT/f'fit_{n}.json')['updates']) if (OUT/f'fit_{n}.json').exists() else 1000
                     for n in ('Motion','Phase','MotionPhase'))
        others=sum(read_json(p)['updates'] for p in OUT.glob('fit_TimeChannels*.json') if p!=receipt)
        assert 15000+reserved+others+terminal<=24000
        tic=perf_counter()
        values=[]
        for step in range(start+1,terminal+1):
            ix=schedule[step-1]
            opt.zero_grad(set_to_none=True)
            loss=(net(z[ix])-y[ix]).square().mean()
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            values.append(torch.stack((loss.detach(),norm)))
            if step in (250,500,1000,1500,2000):
                avg=torch.stack(values).mean(0).tolist()
                assert np.isfinite(avg).all()
                values.clear()
                cp=OUT/'checkpoints'/f'{name}_{step}.pt'
                write_tensor(cp,{k:v.detach().cpu() for k,v in net.state_dict().items()})
                m,tr=metrics(valid,predict(net,zdev,s.scale))
                c,ctr=controls[step]
                rows.append(dict(arm=name,step=step,**m,reference=c['mse'],gain_pct=100*(1-m['mse']/c['mse']),
                    tracks_won=sum(tr[f]<ctr[f] for f in tr),by_track=tr,path=str(cp.relative_to(ROOT)),sha256=sha(cp),
                    train_mse=avg[0],grad=avg[1]))
                duration=elapsed+perf_counter()-tic
                write_tensor(path,dict(model=net.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),rng=random_state(),
                                       step=step,elapsed=duration,rows=rows,input_sha=ident))
                atomic_json(receipt,dict(updates=step,elapsed=duration,input_sha=ident,schedule_sha=tensor_sha(schedule),rows=rows,
                                        seed=42,physical_scale=s.scale,parameters=sum(p.numel() for p in net.parameters())))
                print('STEP',name,step,rows[-1]['gain_pct'],rows[-1]['tracks_won'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--factors',type=int,nargs='+',choices=(1,2),default=(1,2))
    p.add_argument('--terminal',type=int,choices=(1000,1500,2000),default=1000)
    p.add_argument('--wide',action='store_true')
    a=p.parse_args()
    run(a.factors,a.terminal,a.wide)
