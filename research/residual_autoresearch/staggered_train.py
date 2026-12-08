"""Train paired measured-stream operators with matched shifted-backbone calls and examples."""
import argparse
import pandas as pd
import torch
from research.temporal_residual.evaluation import origins,load_block
from .data import long_fit
from .joint import loss
from .window import Foundation,DifferentiableNative
from .staggered import Staggered,shifted,spectra
from .record import OUT,MODELS,SEEDS,experiment


@torch.no_grad()
def collect(blocks,base):
    arrays=[[] for _ in range(6)]
    for i in range(0,len(blocks[0]),8):
        z=blocks[0][i:i+8].contiguous();prev=torch.zeros_like(z[:,:,:1])
        for j in range(9):
            h=blocks[j][i:i+8].contiguous()
            p,b,tile=base.issue(z,h,j,prev)
            y=blocks[j+1][i:i+8]
            if j:
                # Shared.base is tile16_phase, but the alternative issue is SimpleRes only.
                other=shifted(base.alternative,blocks[j-1][i:i+8],h)
                for v,part in zip(arrays,(*spectra(h,b,p,other),y-p)):v.append(part)
            prev=(y-tile).mean(2,keepdim=True)
    return tuple(torch.cat(v) for v in arrays)


def train(kind,seed,steps,fit,val):
    p=MODELS/f"{kind}-{seed}-{steps}.pt"
    if p.exists():return
    torch.manual_seed(seed);net=Staggered(kind).cuda()
    gen=torch.Generator().manual_seed(4700+seed)
    opt=torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.0003);rows=[]
    cfg=dict(head_seed=seed,simple_seed=SEEDS[seed],steps=steps,batch=8,width=32,shift=8,
             lr=.0012,loss="dynamic + .5 mean",long_origins=205,foundation="spectral-plain")
    with experiment(p.stem,"W-MIX" if kind=="V-FULL" else "V-FULL","Determine net value of measured residuals versus overlap from the same shifted issue",cfg) as stat:
        for i in range(1,steps+1):
            ids=torch.randint(len(fit[-1]),(8,),generator=gen)
            q=net([v[ids] for v in fit[:-1]])
            l=loss(q,fit[-1][ids]);opt.zero_grad();l.backward()
            g=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            if not torch.isfinite(g):raise FloatingPointError((i,g))
            opt.step()
            if i in (1,100,350,700,1000,steps):
                with torch.no_grad():
                    residual=torch.cat([net([v[k:k+8] for v in val[:-1]])-val[-1][k:k+8] for k in range(0,len(val[-1]),8)])
                    rows.append(dict(step=i,loss=float(l),mse=float(residual.square().mean()),
                          dynamic=float((residual-residual.mean(2,keepdim=True)).square().mean()),gradient=float(g)))
        torch.save(dict(kind=kind,seed=seed,simple_seed=SEEDS[seed],steps=steps,model=net.state_dict()),p)
        pd.DataFrame(rows).to_csv(OUT/f"curve-{p.stem}.csv",index=False)
        stat.update(parameters=sum(v.numel() for v in net.parameters()),result=p.name)
        print(p.stem,rows[-1],flush=True)


if __name__=="__main__":
    from research.temporal_residual.evaluation import Forecast
    ap=argparse.ArgumentParser();ap.add_argument("--kinds",nargs="+",default=["V-NULL","V-DEF","V-OVER","V-FULL"]);ap.add_argument("--steps",type=int,default=700);ap.add_argument("--seeds",nargs="+",type=int,default=[271]);a=ap.parse_args()
    raw=long_fit().split(20,2)
    measured=[load_block(origins("validation"),j) for j in range(10)]
    for seed in a.seeds:
        native=DifferentiableNative();base=Foundation("lttta",SEEDS[seed],native)
        base.alternative=Forecast("simple",SEEDS[seed],native)
        with experiment(f"V-SOURCE-{seed}-{a.steps}","B0","Reconstruct full measured histories before shifted issue",dict(head_seed=seed,simple_seed=SEEDS[seed],shift=8,source="fit/validation only")) as stat:
            fit=collect(raw,base);val=collect(measured,base);stat["calls"]=native.calls
        for k in a.kinds:train(k,seed,a.steps,fit,val)
