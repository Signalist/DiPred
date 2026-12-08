"""Score issues in physical coordinates with file-level metadata and reconstruction receipts."""
import argparse
from functools import lru_cache
import time
import numpy as np
import torch
from research.temporal_residual.episode import Episode
from research.temporal_residual.evaluation import origins, load_block, fingerprint
from .common import Native, Forecast, OUT, CACHE, SEEDS, panel, read, write
from .operator import Operator

BASE=dict(short="tile16_phase",unobserved="episode_plain",lttta="episode_pooled_prior")
FRAMES=["mse","dynamic","spatial_high","upstream","downstream","dynamic_amplitude","dynamic_phase","pred_fluctuation","truth_fluctuation"]
WINDOWS=["mean","temporal_1_3","temporal_4_10","shift_cells","alignment_gain","valid_tiles"]


def measures(p,y):
    p,y=p.double(),y.double()
    e=p-y
    avg=lambda a:a.mean((-1,-2))
    pc=p-p.mean(2,keepdim=True)
    yc=y-y.mean(2,keepdim=True)
    k=torch.fft.fft2(e,norm="ortho")
    radius=torch.fft.fftfreq(32,device=p.device)[:,None]**2+torch.fft.fftfreq(64,device=p.device)[None,:]**2
    a,t=[torch.fft.fft2(z,norm="ortho") for z in (pc,yc)]
    amp=avg((a.abs()-t.abs()).square())
    dyn=avg((pc-yc).square())
    f=torch.stack([avg(e.square()),dyn,avg(k.abs().square()*(radius>=.125**2)),
                   avg(e[...,:32].square()),avg(e[...,32:].square()),amp,dyn-amp,
                   avg(pc.square()),avg(yc.square())],-1)
    scale=torch.fft.fft(e,dim=2,norm="ortho").abs().square().mean((-1,-2))/20
    def tiles(z):
        u=z.unfold(3,16,16).unfold(4,32,32)
        return u-u.mean((-1,-2),keepdim=True)
    # Periodic correlation within four tiles. Max over signed +/-3-cell shifts.
    # Pool over time before finding the shift; exclude zero-energy tiles.
    a,t=[torch.fft.rfft2(tiles(z)) for z in (pc,yc)]
    corr=torch.fft.irfft2((a*t.conj()).mean(2),s=(16,32))/(16*32)
    var=(tiles(pc).square().mean((2,5,6))*tiles(yc).square().mean((2,5,6))).sqrt()
    valid=var>1e-14
    corr=corr/var.clamp_min(1e-14)[...,None,None]
    patch=torch.roll(corr,(3,3),(-1,-2))[...,:7,:7].flatten(-2)
    best,idx=patch.max(-1)
    shift=((idx//7-3).square()+(idx%7-3).square()).double().sqrt()
    def pool(z): return (z*valid).sum((-1,-2))/valid.sum((-1,-2)).clamp_min(1)
    win=torch.stack([avg(e.mean(2).square()),scale[:,:,[1,2,3,17,18,19]].sum(2),
                     scale[:,:,4:17].sum(2),pool(shift),pool(best-corr[...,0,0]),valid.double().mean((-1,-2))],-1)
    return f.float().cpu().numpy(),win.float().cpu().numpy()


def net_for(name,task,seed,native):
    if name.startswith("age-"):
        from .clock_model import Age
        return Age(name,seed,native)
    if name.startswith("spectral-"):
        from .shared import Shared
        return Shared(name,seed,native)
    if name.startswith("diffusion-"):
        from .diffusion import Diffusion
        return Diffusion(name,seed,native)
    if "-" in name: return Operator(name,seed,native)
    if name.startswith("episode_"): return Episode(name,task,seed,native)
    return Forecast(name,seed,native)


def issue(net,task,h,b=None):
    from .shared import Shared
    if isinstance(net,(Operator,Shared)): return net.issue(h,task,b)
    return net.issue(h) if isinstance(net,Episode) else net.issue(h,b)


@lru_cache(maxsize=32)
def reserve_frames(file,start):
    return torch.load(CACHE/f"reserve-{file}-{start}.pt",map_location="cpu")


def reserve_block(ids,j):
    return torch.stack([reserve_frames(r["file"],r["start"])[:,20*j:20*j+20] for r in ids]).cuda()


@torch.inference_mode()
def run(role,task,name,seed,native):
    if role in ("test","cylinder","reserve","gap"):
        from .freeze import verify
        verify()
    path=OUT/f"score_{role}_{task}_{name}_{seed}.npz"
    if path.exists(): return
    net=net_for(name,task,seed,native)
    reader=reserve_block if role in ("reserve","gap") else load_block
    if role in ("reserve","gap"): meta=read(OUT/f"{role}-source.json")
    elif task=="short": hcache,bcache,ycache,meta=panel(role)
    else: meta=origins(role)
    fs=[];ws=[];receipts=[];seconds=0.; calls=native.calls
    for off in range(0,len(meta),8):
        ids=meta[off:off+8]
        cached=task=="short" and role not in ("reserve","gap")
        h=hcache[off:off+8] if cached else reader(ids,0)
        if hasattr(net,"reset"): net.reset(h)
        blocks=[];bm=[];bw=[]
        for j in range(1 if task=="short" else 9):
            torch.cuda.synchronize()
            tic=time.perf_counter()
            p,b=issue(net,task,h,bcache[off:off+8] if cached else None)
            torch.cuda.synchronize()
            seconds+=time.perf_counter()-tic
            if not torch.isfinite(p).all(): raise FloatingPointError((name,j))
            receipts.append((off,j,fingerprint(h),fingerprint(p)))
            if task=="unobserved":
                blocks.append(p)
                h=p
            else:
                y=ycache[off:off+8] if cached else reader(ids,j+1)
                frame,window=measures(p,y)
                bm.append(frame);bw.append(window)
                if task=="lttta":
                    if hasattr(net,"reveal"): net.reveal(y)
                    h=y
        for j,p in enumerate(blocks):
            frame,window=measures(p,reader(ids,j+1))
            bm.append(frame);bw.append(window)
        fs.append(np.stack(bm,1)); ws.append(np.stack(bw,1))
    np.savez_compressed(path,frame=np.concatenate(fs),window=np.concatenate(ws),
        frame_keys=FRAMES,window_keys=WINDOWS,files=[r["file"] for r in meta],starts=[r["start"] for r in meta],
        seconds=seconds,calls=native.calls-calls,cached_native=task=="short" and role not in ("reserve","gap"),
        receipts=np.array(receipts))
    print(role,task,name,seed,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("role");ap.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS))
    ap.add_argument("--tasks",nargs="+",default=list(BASE));ap.add_argument("--names",nargs="+")
    args=ap.parse_args()
    native=Native()
    for seed in args.seeds:
        for task in args.tasks:
            for name in args.names or ["raw","simple",BASE[task],"ordinary-mixed","transport-teacher","transport-mixed","transport-short"]:
                if name=="raw" and seed!=42: continue
                run(args.role,task,name,seed,native)
