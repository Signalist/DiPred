"""Issue a projected residual forecast from one actual 20-frame observation."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from condition_issue import Native,STEPS as NATIVE_STEPS,directions,native_defaults,native_map
from fit_hodge import OUT,ROOT,STEPS,inference,make
from hodge_dataset import table
from issue_centres import CHOICES,load_centres,means,observed
from issue_history_response import PureHistory
from kinematics_data import physical
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from train_prefix import configure


class Issue:
    def __init__(self,fold,domain,use_native):
        self.pure=PureHistory(fold)
        self.domain=domain
        self.native=Native() if use_native else None
        self.arm="transverse" if use_native else "zero_transverse"
        self.steps=[]
        screen=OUT/"screen"
        name=f"{fold}_42_{self.arm}"
        self.model=screen/name
        assert read_json(screen/"receipt.json")["fits"][name]==sha_file(self.model/"receipt.json")
        if self.native is not None:
            self.hook=self.native.net.net.register_forward_pre_hook(lambda _,a:self.steps.append(int(a[1][0])))

    @torch.no_grad()
    def read(self,x,h,p,b,base,rate,dxdy):
        r=torch.full((len(x),),rate,device=x.device)
        spacing=torch.as_tensor(dxdy,device=x.device,dtype=x.dtype).expand(len(x),-1)
        z=make(x,h,p,b,r,self.pure.path.helper)[int(self.native is None)]
        return base.cpu()+inference(z,spacing,self.model,self.arm,STEPS[-1])

    @torch.no_grad()
    def __call__(self,x,rate,dxdy):
        assert x.shape[1:]==(2,20,32,64) and rate in (1,2) and x.isfinite().all()
        assert len(dxdy)==2 and np.isfinite(dxdy).all() and min(dxdy)>0
        native_defaults()
        torch.cuda.synchronize()
        now=perf_counter()
        p=torch.stack([m(x,rate) for m in self.pure.path.strict]).mean(0)
        assert self.pure.path.native is None and self.pure.path.center.issue.native is None
        assert all(not m.source.spatial.engine.steps for m in self.pure.path.strict)
        self.steps.clear()
        if self.native is None:
            b=p
        else:
            condition=(x-self.native.mean)/self.native.std
            b=native_map(self.native,condition,torch.zeros_like(condition))
            assert self.steps==list(NATIVE_STEPS)
        if self.domain=="measured":
            u=physical(self.pure.path.center(x)[0])
            h=self.pure.point(x,u,p,rate)
            perturbation=directions(x,self.pure.path.helper)["aligned"]
            secant=self.pure.secant(x,rate,perturbation)
            labels=[{"rate":rate} for _ in x]
            delta=means((x,b,labels),h,p,u,secant,self.pure.fold,self.pure.path.helper)
            base=h+delta[0 if self.native else 1]
        else:
            h=base=p
        out=self.read(x,h,p,b,base,rate,dxdy)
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
        spacing=table(domain)
        for use_native in (True,False):
            issue=Issue(0,domain,use_native)
            for rate in (1,2):
                i=next(j for j in held if obs["rows"][j]["rate"]==rate)
                k=slice(i,i+1)
                file=obs["rows"][i]["file"]
                x=obs["x"][k].cuda().contiguous()
                p=torch.stack([z["strict_full"][k] for z in obs["pred"].values()]).mean(0).cuda()
                b=obs["shared"]["native"][k].cuda() if use_native else p
                if domain=="numerical":
                    h=base=p
                else:
                    h=saved["anchor"][k].cuda()
                    base=h+saved["mean_native" if use_native else "mean_history"][k].cuda()
                actual=issue(x,rate,spacing[file])
                cached=issue.read(x,h,p,b,base,rate,spacing[file])
                if not use_native:
                    assert torch.equal(issue.read(x,h,p,p.neg(),base,rate,spacing[file]),cached)
                delta=(actual-cached).abs()
                data.append(dict(domain=domain,arm=issue.arm,rate=rate,file=file,elapsed_ms=issue.millis,
                                 denoises=len(issue.steps),rms=delta.square().mean().sqrt().item(),peak=delta.max().item()))
    result=pd.DataFrame(data)
    assert sorted(result.denoises.tolist())==[0,0,0,0,4,4,4,4] and result.rms.lt(8e-5).all(),result
    path=ROOT/"online.csv"
    result.to_csv(path,index=False)
    write(ROOT/"online.json",dict(code=sha_file(Path(__file__)),models=sha_file(OUT/"screen"/"receipt.json"),
          target_reads=0,new_native_denoises=int(result.denoises.sum()),table=sha_file(path),zero_native_swap_equal=True))
    print(result.to_string(index=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("predicted",type=Path,nargs="?")
    p.add_argument("--audit",action="store_true")
    p.add_argument("--zero-native",action="store_true")
    p.add_argument("--fold",choices=range(len(FOLDS)),type=int,default=0)
    p.add_argument("--rate",choices=(1,2),type=int,default=2)
    p.add_argument("--modality",choices=CHOICES,default="measured")
    p.add_argument("--spacing",type=float,nargs=2,metavar=("DX","DY"))
    a=p.parse_args()
    configure()
    torch.set_num_threads(4)
    if a.audit:
        audit()
        return
    if a.observed is None or a.predicted is None or a.spacing is None:
        p.error("observed and predicted NumPy paths and the evaluation grid --spacing DX DY are required")
    x=torch.as_tensor(np.load(a.observed,allow_pickle=False),dtype=torch.float32,device="cuda")
    assert x.shape==(2,20,32,64)
    out=Issue(a.fold,a.modality,not a.zero_native)(x.unsqueeze(0).contiguous(),a.rate,a.spacing)[0]
    np.save(a.predicted,out.numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
