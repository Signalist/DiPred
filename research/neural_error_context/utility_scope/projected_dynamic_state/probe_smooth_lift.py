"""Diagnose continuous temporal reconstruction at the same three slow degrees of freedom."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from block_data import AXES, BLOCK, BLOCKS, HERE, assemble, blocks
from fit_block_state import SEEDS
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from fit_slow_state import OUT as FIT, eval_arm
from kinematics_data import digest
from score_phase import pairs
from slow_state import SlowHead, slow_pack

OUT = HERE/"continuous_diagnostic"
ARM = "slow_signed_parallel"


def smooth_directions(d):
    T = BLOCK*BLOCKS
    t = torch.arange(T,device=d.device,dtype=torch.float64)+.5
    order = torch.arange(1,BLOCKS,device=d.device,dtype=torch.float64)
    time_basis = (torch.pi/T*t[:,None]*order).cos()*(2/T)**.5
    span = blocks(d.double())
    temporal = time_basis.reshape(BLOCKS,BLOCK,BLOCKS-1)
    candidate = torch.einsum("nbtxy,btf->nbfxy",span[:,0],temporal)
    second = torch.einsum("nbtxy,btf->nbfxy",span[:,1],temporal)
    raw = torch.stack((candidate,second),dim=2)
    n,b,c,f,h,w = raw.shape
    matrix = raw.reshape(n,b,c*f*h*w)
    gram = matrix@matrix.transpose(1,2)
    v,e = torch.linalg.eigh(gram)
    inv = torch.where(v>torch.maximum(v[:,-1:]*1e-9,torch.full_like(v[:,-1:],1e-24)),v.clamp_min(1e-24).rsqrt(),0.)
    basis = (e.transpose(1,2)*inv[:,:,None])@matrix
    return time_basis,basis.reshape(n,b,c,f,h,w)


def continuous(slow,d):
    time,span = smooth_directions(d)
    z = torch.einsum("nt, bcnxy->bctxy",time,slow.double())
    comp = torch.einsum("bnctxy,bctxy->bn",span,z)
    z = z-torch.einsum("bn,bnctxy->bctxy",comp,span)
    lifted = torch.einsum("nt,bctxy->bcnxy",time,z).to(slow.dtype)
    assert lifted.mean(2).abs().max()<1e-7
    unit = blocks(d)
    unit = unit/unit.square().mean(AXES,keepdim=True).clamp_min(1e-20).sqrt()
    assert (blocks(lifted)*unit).mean(AXES).abs().max()<2e-6
    return lifted


def risk(y,p):
    e = y-p
    def m(z):
        return z.square().mean((1,2,3,4)).numpy()
    return dict(mse=m(e),dynamic=m(e-e.mean(2,keepdim=True)),lag1=m(e.diff(dim=2)),
                lag4=m(e[:,:,4:]-e[:,:,:-4]),first=m(e[:,:,:1]),early5=m(e[:,:,:5]),late5=m(e[:,:,-5:]))


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    _,held,alpha,_,identity = assemble()
    truth = [(r,b,slow_pack(r,b,h,alpha)) for r,b,h in held]
    result = []
    files = {}
    for seed in SEEDS:
        step = FIT/str(seed)/ARM
        trusted(step,"step480.pt")
        files[seed] = digest(step/"receipt.json")
        for r,b,p in truth:
            model = SlowHead(p.high.phase.shared.shape[1]).cuda().eval()
            model.load_state_dict(torch.load(step/"step480.pt",map_location="cpu",weights_only=True))
            learned,delta,old_slow = eval_arm(model,p,ARM)
            base = p.anchor.cpu()
            signal = p.raw_difference
            v = torch.cat([continuous(x.cuda(),y).cpu() for x,y in zip(old_slow.split(24),signal.split(24))])
            points = dict(block_slow=learned,continuous_slow=learned-old_slow+v,constant_blend=base,
                          high_component=base+delta-old_slow)
            keys = ["domain","panel","file","origin","member","input_sha256"]
            for name,point in points.items():
                result.append(r[keys].assign(seed=seed,mode=name,**risk(b["y"],point)))
    raw = pd.concat(result,ignore_index=True)
    raw.to_csv(OUT/"windows.csv.gz",index=False,compression=GZIP)
    dims = ["domain","panel"]
    metrics = ["mse","dynamic","lag1","lag4","first","early5","late5"]
    p = raw.groupby([*dims,"mode","file"])[metrics].mean()
    ss = []
    rng = np.random.default_rng(85721)
    for tag,s in p.groupby(level=dims):
        w = s.droplevel(dims)
        for method in ("continuous_slow","block_slow"):
            for ref in ("constant_blend","block_slow","high_component"):
                if method==ref:
                    continue
                for m in metrics:
                    result = pairs(w.xs(method,level="mode"),w.xs(ref,level="mode"),m,rng)
                    if result:
                        ss.append(dict(zip(dims,tag),mode=method,reference=ref,metric=m,**result))
    rep = pd.DataFrame(ss)
    rep.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=digest(Path(__file__)),data=identity,fits=files,fixed_first_three_cosines=True,trained_model=False,
         development_diagnostic_only=True,new_native_denoises=0,new_confirmation_opened=0)
    print(rep.query('mode=="continuous_slow" and domain!="source" and metric in ("mse","lag1","first")')[
        ["domain","panel","reference","metric","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    setup()
    run()
