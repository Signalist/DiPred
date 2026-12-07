"""Run the spectral phase corrector from one 20-frame observed window."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from condition_issue import Native,STEPS as NATIVE_STEPS,directions,native_defaults,native_map
from fit_phase_residual import OUT as MODELS,ROOT,STEPS,inference
from free_phase_fit import OUT as FREE
from issue_centres import CHOICES,load_centres,means,observed
from issue_history_response import PureHistory
from kinematics_data import physical
from neural_phase import inputs
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from train_prefix import configure


class Issue:
    def __init__(self,fold,domain,use_native,free=False):
        self.pure=PureHistory(fold)
        self.domain=domain
        self.free=free
        self.native=Native() if use_native else None
        self.arm="native_phase" if use_native else "zero_native"
        self.steps=[]
        root=(FREE if free else MODELS/"screen")
        model=f"{fold}_{('free_native' if use_native else 'free_history')}" if free else f"{fold}_42_{self.arm}"
        self.path=root/model
        proof=read_json(root/"receipt.json")
        assert proof["fits"][model]==sha_file(self.path/"receipt.json")
        if self.native is not None:
            self.hook=self.native.net.net.register_forward_pre_hook(lambda _,a:self.steps.append(int(a[1][0])))

    @torch.no_grad()
    def read(self,x,h,b,u,base,rate):
        r=torch.full((len(x),),rate,device=x.device)
        z,c,d=inputs(x,h,b,u,r,self.pure.path.helper)[self.arm]
        if self.free:
            d=torch.full_like(d,float(np.tanh(1.0)))
        return base.cpu()+inference((z,c,d),self.path,STEPS[-1],self.arm)[0]

    @torch.no_grad()
    def __call__(self,x,rate):
        assert x.shape[1:]==(2,20,32,64) and rate in (1,2) and x.isfinite().all()
        native_defaults()
        torch.cuda.synchronize()
        now=perf_counter()
        u=physical(self.pure.path.center(x)[0])
        p=torch.stack([m(x,rate) for m in self.pure.path.strict]).mean(0)
        assert self.pure.path.native is None and self.pure.path.center.issue.native is None
        assert all(not m.source.spatial.engine.steps for m in self.pure.path.strict)
        self.steps.clear()
        if self.native is None:
            b=p
        else:
            cond=(x-self.native.mean)/self.native.std
            b=native_map(self.native,cond,torch.zeros_like(cond))
            assert self.steps==list(NATIVE_STEPS)
        if self.domain=="measured":
            h=self.pure.point(x,u,p,rate)
            perturbation=directions(x,self.pure.path.helper)["aligned"]
            secant=self.pure.secant(x,rate,perturbation)
            delta=means((x,b,[{"rate":rate} for _ in x]),h,p,u,secant,self.pure.fold,self.pure.path.helper)
            base=h+delta[0 if self.native else 1]
        else:
            h=base=p
        out=self.read(x,h,b,u,base,rate)
        torch.cuda.synchronize()
        self.millis=(perf_counter()-now)*1000
        return out


@torch.no_grad()
def audit():
    data=[]
    for domain in CHOICES:
        obs,_=observed(domain)
        saved=load_centres(domain)
        assert obs["rows"]==saved["rows"]
        _,held=fold_arrays(obs["rows"],FOLDS[0])
        for use_native in (True,False):
            m=Issue(0,domain,use_native)
            for rate in (1,2):
                j=next(i for i in held if obs["rows"][i]["rate"]==rate)
                k=slice(j,j+1)
                x=obs["x"][k].cuda().contiguous()
                h=saved["anchor"][k].cuda()
                u=obs["shared"]["strong_state_history"][k].cuda()
                p=torch.stack([z["strict_full"][k] for z in obs["pred"].values()]).mean(0).cuda()
                b=obs["shared"]["native"][k].cuda() if use_native else p
                if domain=="numerical":
                    h=base=p
                else:
                    base=h+saved["mean_native" if use_native else "mean_history"][k].cuda()
                out=m(x,rate)
                stable=m.read(x,h,b,u,base,rate)
                if not use_native:
                    swap=m.read(x,h,p.neg(),u,base,rate)
                    assert torch.equal(swap,stable)
                e=(out-stable).abs()
                data.append(dict(domain=domain,arm=m.arm,rate=rate,file=obs["rows"][j]["file"],elapsed_ms=m.millis,
                                 denoises=len(m.steps),rms=e.square().mean().sqrt().item(),peak=e.max().item()))
    t=pd.DataFrame(data)
    assert len(t)==8 and sorted(t.denoises.tolist())==[0,0,0,0,4,4,4,4] and t.rms.lt(8e-5).all(),t
    path=ROOT/"online.csv"
    t.to_csv(path,index=False)
    write(ROOT/"online.json",dict(code=sha_file(Path(__file__)),models=sha_file(MODELS/"screen"/"receipt.json"),
          target_reads=0,new_native_denoises=int(t.denoises.sum()),table=sha_file(path),zero_native_swap_equal=True))
    print(t.to_string(index=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("predicted",type=Path,nargs="?")
    p.add_argument("--audit",action="store_true")
    p.add_argument("--zero-native",action="store_true")
    p.add_argument("--free-angle",action="store_true")
    p.add_argument("--fold",choices=range(len(FOLDS)),type=int,default=0)
    p.add_argument("--rate",choices=(1,2),type=int,default=2)
    p.add_argument("--modality",choices=CHOICES,default="measured")
    a=p.parse_args()
    configure()
    torch.set_num_threads(4)
    if a.audit:
        audit()
        return
    if a.observed is None or a.predicted is None:
        p.error("the observed and predicted NumPy file paths are required")
    x=torch.as_tensor(np.load(a.observed,allow_pickle=False),dtype=torch.float32,device="cuda")
    assert x.shape==(2,20,32,64)
    out=Issue(a.fold,a.modality,not a.zero_native,a.free_angle)(x.unsqueeze(0).contiguous(),a.rate)[0]
    np.save(a.predicted,out.numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
