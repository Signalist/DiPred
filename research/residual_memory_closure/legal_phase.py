"""A learned, lawful single refresh tested on source trajectories with a fixed S-NT."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from research.temporal_residual.data import panel,simple,correction
from research.observable_dynamics.score import FRAMES,WINDOWS,measures
from research.residual_autoresearch.state import State,inputs
from research.residual_autoresearch.record import MODELS as OLD
from .common import OUT,SEEDS,SRC,job,sha

PHASE=OUT/"phase"
PREV={337:271,719:811,1301:1601}


class Update(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.net=nn.Sequential(nn.Conv2d(122,32,1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,2,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self,h,b,s,q):
        mu=h.mean(2,keepdim=True)
        x=torch.cat([((h-mu)/.02).flatten(1,2),((b-mu)/.02).flatten(1,2),((s-b)/.02).flatten(1,2),q],1)
        suggestion=self.net(x)
        a=torch.fft.fft2(q,norm="ortho")
        v=a+torch.fft.fft2(suggestion,norm="ortho")
        eps=1e-9+1e-6*a.abs().square().mean((-1,-2),keepdim=True).sqrt()
        use=(a.abs()>eps)&(v.abs()>eps)
        if self.kind=="phase":field=a.abs()*(v/v.abs().clamp_min(1e-12))
        else:field=v.abs()*(a/a.abs().clamp_min(1e-12))
        return torch.fft.ifft2(torch.where(use,field,a),norm="ortho").real


@torch.no_grad()
def prepare(role,spec,transition):
    h,b,y,meta=panel(role);contexts=[];prefix=[];bases=[]
    for off in range(0,len(h),8):
        x=h[off:off+8];v=b[off:off+8]
        s=v+correction(spec,x,v);ctx,ini=transition.prepare(inputs(x,v,s))
        path=[ini[:,0]]
        for j in range(1,5):path.append(transition.advance(ctx[:,j],path[-1]))
        contexts.append(ctx[:,5:].contiguous());prefix.append(torch.stack(path,2));bases.append(s)
    return (h,b,torch.cat(bases),torch.cat(contexts),torch.cat(prefix)),y,meta


def issue(model,transition,legal,ids):
    h,b,s,ctx,prefix=[v[ids] for v in legal]
    q=prefix[:,:,4]
    if model is not None:q=model(h,b,s,q)
    seq=[q]
    for j in range(15):
        q=transition.advance(ctx[:,j],q);seq.append(q)
    return s+.02*torch.cat([prefix[:,:,:4],torch.stack(seq,2)],2)


@torch.no_grad()
def assess(net,transition,data,dest=None):
    legal,y,meta=data;scores=[];frames=[];windows=[]
    for off in range(0,len(y),8):
        ids=slice(off,off+8);p=issue(net,transition,legal,ids);t=y[ids]
        scores.append((p[:,:,5:]-t[:,:,5:]).square().mean((1,2,3,4)))
        if dest:
            f,w=measures(p,t);frames.append(f);windows.append(w)
    if dest:
        np.savez_compressed(dest,frame=np.concatenate(frames)[:,None],window=np.concatenate(windows)[:,None],
                            files=[r["file"] for r in meta],starts=[r["start"] for r in meta],frame_keys=FRAMES,window_keys=WINDOWS)
    return float(torch.cat(scores).mean())


def fit(kind,seed,transition,train,val,cal,weight):
    ck=PHASE/f"{kind}-{seed}.pt";dest=PHASE/f"calibration-{kind}-{seed}.npz"
    if dest.exists() and ck.exists():return
    cfg=dict(kind=kind,steps=300,seed=seed,simple=SEEDS[seed],frozen_transition=weight,batch=6,lr=.0007,lead=5)
    with job("PHASE-"+kind+"-"+str(seed),"O-S-NT","legal-phase-fit",cfg) as stat:
        torch.manual_seed(seed);net=Update(kind).cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=.002)
        rng=torch.Generator().manual_seed(4502+seed);legal,y,_=train;best=float("inf");rows=[];buf=[]
        for i in range(1,301):
            ids=torch.randint(len(y),(6,),generator=rng).cuda()
            p=issue(net,transition,legal,ids);e=(p-y[ids])/.02
            loss=.25*e[:,:,4].square().mean()+.75*e[:,:,5:].square().mean()
            opt.zero_grad();loss.backward();g=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            assert torch.isfinite(g);opt.step();buf.append(float(loss))
            if i in (50,150,300):
                v=assess(net,transition,val)
                rows.append(dict(step=i,train=np.mean(buf),validation=v,grad=float(g)));buf=[]
                if v<best:
                    best=v
                    torch.save(dict(weights=net.state_dict(),config=cfg,step=i,source=sha(SRC)),ck)
        net.load_state_dict(torch.load(ck)["weights"]);score=assess(net,transition,cal,dest)
        with torch.no_grad():
            h,b,s,ctx,pre=[v[:8] for v in val[0]];old=pre[:,:,4];new=net(h,b,s,old)
            a,v=[torch.fft.fft2(f,norm="ortho") for f in (old,new)]
            if kind=="phase":error=float((a.abs()-v.abs()).abs().max()/a.abs().max())
            else:
                cross=v*a.conj();error=float(torch.maximum(cross.imag.abs(),(-cross.real).clamp_min(0)).max()/cross.abs().max())
            assert error<2e-5,(kind,error)
            stat["preserved_component_relative_error"]=error
        pd.DataFrame(rows).to_csv(PHASE/f"curve-{kind}-{seed}.csv",index=False)
        stat.update(result=str(dest.relative_to(OUT)),sha256=sha(dest),checkpoint=sha(ck),tail_mse=score)


def main():
    from reliability.backbone import configure
    configure()
    PHASE.mkdir(exist_ok=True)
    for seed,old_seed in PREV.items():
        ck=OLD/f"S-NT-{old_seed}-1000.pt";transition=State("S-NT").cuda().eval().requires_grad_(False)
        transition.load_state_dict(torch.load(ck)["model"]);spec=simple(SEEDS[seed])
        with job("PHASE-SOURCE-"+str(seed),"O-S-NT","sampling",dict(seed=seed,simple=SEEDS[seed],transition=sha(ck))) as stat:
            train,val,cal=[prepare(r,spec,transition) for r in ("fit","validation","calibration")]
            dest=PHASE/f"calibration-legal-{seed}.npz";assess(None,transition,cal,dest)
            stat.update(result=str(dest.relative_to(OUT)),sha256=sha(dest))
        for kind in ("phase","amplitude"):fit(kind,seed,transition,train,val,cal,sha(ck))
        del train,val,cal
if __name__=="__main__":main()
