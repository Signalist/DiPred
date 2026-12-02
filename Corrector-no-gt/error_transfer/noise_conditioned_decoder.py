"""Remove a paired-member estimate of the noise-induced part of an inter-window message."""
import argparse

import pandas as pd
import torch
import torch.nn.functional as F

from .data import Episodes, ROOT, groups
from .decoder_error_state import DEPTH, perpendicular
from .decoder_forecast import DecoderForecast
from .decoder_noise_response import filename
from .metrics import record
from .refinement_response import seeds_for
from wake_audit.evaluate import configure


ACTIONS = ("base","raw","compensated","current","amplified","energy")


class NoiseConditioned(DecoderForecast):
    def __init__(self,seed,action):
        super().__init__(seed,"innovation_dir")
        self.action = action
        coef = torch.load(filename(seed),map_location="cuda")["weights"]["noise"]
        self.noise_filter = coef.T.reshape(2*DEPTH,40,3,3).contiguous()

    def begin(self,x,horizon,excluded=None):
        super().begin(x,horizon,excluded)
        self.noise_state = None

    def step(self,t,noise=None):
        net = self.base.gain.path.native.native.net.net
        injections = []
        count = 0

        def observe(module,args):
            nonlocal count
            if count % 4 == 0:
                injections.append(args[0])
            count += 1

        hook = net.register_forward_pre_hook(observe)
        try:
            p = self.issue(t,noise)
        finally:
            hook.remove()
        assert count == 4*(1 if noise is None else len(p))
        injected = torch.cat(injections).flatten(1,2)
        current = F.conv2d(injected,self.noise_filter,padding=1)
        previous,self.noise_state = self.noise_state,current
        if not t or self.action=="base":
            return p,p,p
        original = self.readout("innovation_dir",t)
        q = current if self.action=="current" else current-previous
        q = q.reshape(len(p),2,DEPTH,32,64)
        noise_readout = torch.einsum("bckyx,kt->bctyx",q,self.basis)
        noise_readout = perpendicular(noise_readout,p-p.mean(2,keepdim=True))
        if self.action=="raw":
            d = original
        elif self.action=="amplified":
            d = original+noise_readout
        elif self.action=="energy":
            norm = lambda v:v.square().sum((2,3,4),keepdim=True)
            d = original*(norm(original-noise_readout)/norm(original).clamp_min(1.e-24)).sqrt()
        else:
            d = original-noise_readout
        v = (p+d).contiguous()
        self.base.gain.path.strong.h=v
        return v,p,p+original


@torch.inference_mode()
def score(seeds,actions,horizon,noise):
    ds=Episodes("dipred","dev")
    cases=ds.cases(horizon,"dev")
    for seed in seeds:
        for act in actions:
            model=NoiseConditioned(seed,act)
            out=[]
            for batch in groups(cases,4):
                s=ds.load(batch,horizon)
                model.begin(s[:,:,:20].contiguous(),horizon)
                for t in range(0,horizon,20):
                    v,p,raw=model.step(t,seeds_for(batch,noise,t))
                    y=s[:,:,20+t:40+t]
                    if not v.isfinite().all():
                        raise RuntimeError((act,seed,t))
                    record(out,"single_diffusion",seed,"dev",act,batch,t,v,y)
                    d=v-p
                    q=v-raw
                    cols=torch.stack(((2*d*(y-p)-d.square()).mean((1,2,3,4)),d.square().mean((1,2,3,4)),
                                      (2*q*(y-raw)-q.square()).mean((1,2,3,4))),1).cpu().tolist()
                    for row,a in zip(out[-len(batch):],cols):
                        row.update(zip(("direct","energy","extra_direct"),a))
            df=pd.DataFrame(out)
            tag="zero" if noise is None else str(noise)
            dest=ROOT/"results/matched"/f"decoder_forecast_noise_dev_{horizon}_s{seed}_{tag}_{act}.csv.gz"
            df.to_csv(dest,index=False)
            a=df[df.t>=20].groupby(["condition","file"])[["mse","direct","extra_direct"]].mean().groupby("condition").mean().mean()
            print("control variate",seed,act,horizon,tag,a.to_dict(),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    ap.add_argument("--actions",nargs="+",choices=ACTIONS,default=list(ACTIONS))
    ap.add_argument("--horizon",type=int,default=200)
    ap.add_argument("--noise-seed",type=int)
    args=ap.parse_args()
    configure("cuda")
    score(args.seeds,args.actions,args.horizon,args.noise_seed)
