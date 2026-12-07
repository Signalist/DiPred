"""Issue the learned two-response corrector from one observed window."""
import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from condition_issue import Native, STEPS, conditioned_issue, directions as perturbations, load_tangents, native_defaults, native_map
from issue_history_response import PureHistory, ROOT, load_responses
from kinematics_data import physical
from learn_response import CHECKPOINTS, LOCK, OUT, design, replay
from matched_modality import paths, validate
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from train_prefix import configure


class Issuer:
    def __init__(self, fold, arm):
        self.history=PureHistory(fold)
        self.arm=arm
        self.native=None if arm=="zero_native" else Native()
        self.steps=[]
        self.weight=OUT/f"fold{fold}_{arm}"
        assert read_json(OUT/"receipt.json")["fits"][self.weight.name]==sha_file(self.weight/"receipt.json")
        if self.native is not None:
            self.hook=self.native.net.net.register_forward_pre_hook(lambda _,args:self.steps.append(int(args[1][0])))

    @torch.no_grad()
    def read(self,x,u,p,b,t,response,rate):
        a=self.history.point(x,u,p,rate)
        q=SimpleNamespace(observed=x,upstream=u,strict=p,anchor=a,native=b,rows=[{"rate":rate} for _ in x])
        vectors=dict(upstream_difference=u-a,proxy_difference=p-a,history_secant=response[0],upstream_secant=response[1],
                     native_tangent=t,mistimed_tangent=t.roll(4,dims=2),native_point=b-a)
        z,v=design(q,vectors,self.history.path.helper)[self.arm]
        return (a+replay(self.weight,z,v,CHECKPOINTS[-1])).cpu()

    @torch.no_grad()
    def __call__(self,x,rate):
        assert x.shape[1:]==(2,20,32,64) and x.isfinite().all() and rate in (1,2)
        native_defaults()
        torch.cuda.synchronize()
        now=perf_counter()
        d=perturbations(x,self.history.path.helper)["aligned"]
        u=physical(self.history.path.center(x)[0])
        p=torch.stack([model(x,rate) for model in self.history.path.strict]).mean(0)
        assert self.history.path.native is None and self.history.path.center.issue.native is None
        assert all(not m.source.spatial.engine.steps for m in self.history.path.strict)
        h=self.history.secant(x,rate,d)
        self.steps.clear()
        if self.native is None:
            b,t=p,h[1]
        elif self.arm=="point_response":
            observation=(x-self.native.mean)/self.native.std
            b=native_map(self.native,observation,torch.zeros_like(observation))
            t=h[1]
        else:
            b,t=conditioned_issue(self.native,x,d)
        if self.native is not None:
            assert self.steps==list(STEPS)
        result=self.read(x,u,p,b,t,h,rate)
        torch.cuda.synchronize()
        self.elapsed=(perf_counter()-now)*1000
        return result


def audit():
    observed,_=paths()
    validate(observed)
    packet=torch.load(observed,map_location="cpu",weights_only=False)
    history,native=load_responses(),load_tangents()
    assert packet["rows"]==history["rows"]==native["rows"]
    _,ids=fold_arrays(packet["rows"],FOLDS[0])
    scores=[]
    for arm in ("native_response","point_response","zero_native"):
        engine=Issuer(0,arm)
        for rate in (1,2):
            i=next(j for j in ids if packet["rows"][j]["rate"]==rate)
            interval=slice(i,i+1)
            x=packet["x"][interval].cuda().contiguous()
            u=packet["shared"]["strong_state_history"][interval].cuda()
            p=torch.stack([m["strict_full"][interval] for m in packet["pred"].values()]).mean(0).cuda()
            h=torch.stack([history[k][interval].cuda() for k in ("strong_history","upstream_history")])
            b=packet["shared"]["native"][interval].cuda()
            t=native["fields"]["aligned"][interval].cuda()
            pred=engine(x,rate)
            if arm=="zero_native":
                replayed=engine.read(x,u,p,p,h[1],h,rate)
                changed=engine.read(x,u,p,b,t,h,rate)
                assert torch.equal(replayed,changed)
            else:
                replayed=engine.read(x,u,p,b,t,h,rate)
                if arm=="point_response":
                    assert torch.equal(replayed,engine.read(x,u,p,b,h[1],h,rate))
            q=(pred-replayed).abs()
            scores.append(dict(arm=arm,rate=rate,file=packet["rows"][i]["file"],denoises=len(engine.steps),history_passes=3,
                               elapsed_ms=engine.elapsed,rms=q.square().mean().sqrt().item(),peak=q.max().item()))
    result=pd.DataFrame(scores)
    assert sorted(result.denoises.tolist())==[0,0,4,4,4,4] and result.rms.lt(8e-5).all()
    record=ROOT/"online.csv"
    result.to_csv(record,index=False)
    write(ROOT/"online.json",dict(code=sha_file(__file__),frozen=sha_file(LOCK),observations=sha_file(observed),
          table=sha_file(record),new_native_denoises=int(result.denoises.sum()),history_passes=int(result.history_passes.sum()),
          target_reads=0,zero_native_swap_equal=True,point_tangent_swap_equal=True))
    print(result.to_string(index=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("predicted",type=Path,nargs="?")
    p.add_argument("--arm",choices=("native_response","point_response","zero_native"),default="native_response")
    p.add_argument("--fold",type=int,default=0,choices=range(len(FOLDS)))
    p.add_argument("--rate",type=int,default=2,choices=(1,2))
    p.add_argument("--audit",action="store_true")
    args=p.parse_args()
    configure()
    torch.set_num_threads(4)
    if args.audit:
        audit()
        return
    if args.observed is None or args.predicted is None:
        p.error("both input observations and output forecast paths are required")
    x=torch.as_tensor(np.load(args.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
    assert x.shape==(2,20,32,64)
    out=Issuer(args.fold,args.arm)(x.unsqueeze(0).contiguous(),args.rate)
    np.save(args.predicted,out[0].numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
