"""Apply a trained coefficient model to one legal 20-frame observation window."""
import argparse

import numpy as np
import torch

from cadence_data import AMP, Context, Issue, UNIT, acquire, unpack
from calibrator import context_values,strip_context
from causal_state import state_inputs
from direction_data import features_from,physical,tiles
from episode_data import Support,observed_stats
from fit_proposal import SCOPES,SEEDS,final_proposal,location
from horizon_data import horizon_tokens
from kinematics_data import device,observed
from readout_data import frozen_state,proposal_space
from score_calibrator import calibrators
from score_horizon import heads
from score_robust import direct_models
from strong_center import frozen_center
from support_data import HERE,context_tokens


class WindowIssue:
    def __init__(self, method, scope, seed, arm, design="blocked", terminal=False):
        device()
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=True
        self.native=Issue("strong")
        self.context=Context()
        self.history=frozen_center()
        self.retained=frozen_state()
        self.support=Support()
        self.method=method
        self.arm=arm
        self.denoises=0
        if method=="calibrated":
            m,_=calibrators(scope,seed,(arm,),design,terminal)
            self.model=m[arm]
            self.proposal_info=(scope,seed,design)
            self.proposal=None
        elif method=="horizon":
            m,_=heads(HERE/f"horizon_{scope}_{seed}",(arm,))
            self.model=m[arm]
        elif method=="robust":
            m,_=direct_models(HERE/f"robust_{scope}_{seed}",(arm,))
            self.model=m[arm]
        else:
            raise ValueError(method)

    @torch.inference_mode()
    def __call__(self,x):
        if x.ndim==4:
            x=x[None]
        if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite [B,2,20,32,64] velocity field")
        x=x.contiguous()
        b,f,_,self.denoises=acquire(self.native.native,x)
        assert self.denoises==4*len(x)
        v=b+UNIT*unpack(self.native.direct((f-self.native.norm["mean"])/self.native.norm["scale"])[0])
        ctx,refs=self.context(x,b,v,benchmarks=True)
        keys=("hist","support","history_issue","center","scale")
        with torch.autocast(device_type="cuda",dtype=AMP):
            hist=tiles(self.history(*[ctx[k].float() for k in keys],None))
        query=features_from(x,ctx["support"].float(),refs)
        for k in ("mag","odd","u"):
            query[k]=query[k].half()
        center=hist+self.retained(*state_inputs(query,slice(None),"state_carry"))
        phys,persist,_,_=observed(x)
        s=observed_stats(x,self.support)["cross"].reshape(len(x),6,4,4,8,4)
        cross=s.mean(2).movedim(1,3).reshape(len(x),4,8,24)
        u,axes,feature=proposal_space(tiles(x),center,hist,{k:tiles(t) for k,t in refs.items()},
                                      cross,torch.cat((phys,persist),-1))
        scale=query["unit"][:,0]
        if self.method=="calibrated":
            if self.proposal is None:
                scope,seed,design=self.proposal_info
                self.proposal,_=final_proposal(location("proposal",scope,seed,design),scope,seed,feature.shape[-1])
            amp=self.proposal(feature,scale)
            tokens=context_tokens(x,self.support)
            coeff,_,_=self.model(strip_context(feature),amp,scale,tokens["key"],context_values(tokens,self.arm))
        elif self.method=="horizon":
            tokens=horizon_tokens(x,self.support)
            coeff,_,_=self.model(strip_context(feature),scale,tokens["key"],tokens["aligned"],tokens["misplaced"],self.arm)
        else:
            coeff=self.model(feature,scale)
        axis=torch.stack((u,axes["aligned"]),-1)
        return physical(center+(coeff[:,None,:,:,None,:]*axis).sum(-1))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed")
    p.add_argument("forecast")
    p.add_argument("--method",choices=("calibrated","horizon","robust"),default="horizon")
    p.add_argument("--scope",choices=SCOPES,default="all")
    p.add_argument("--seed",type=int,choices=SEEDS,default=42)
    p.add_argument("--arm")
    p.add_argument("--design",choices=("blocked","interleaved"),default="interleaved")
    p.add_argument("--terminal",action="store_true")
    a=p.parse_args()
    arm=a.arm or dict(calibrated="aligned_support",horizon="long_aligned",robust="risk_robust")[a.method]
    model=WindowIssue(a.method,a.scope,a.seed,arm,a.design,a.terminal)
    sample=torch.as_tensor(np.load(a.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
    np.save(a.forecast,model(sample).cpu().numpy())
