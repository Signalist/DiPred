"""Freeze training-only normalizers and issue the matched deep-change neural head."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from capture_bottleneck import GRID,ROOT,load
from condition_issue import Native
from issue_bottleneck import Forecaster
from issue_centres import CHOICES,observed
from issue_history_response import PureHistory
from latent_probe import RANK,extract,fingerprint_features,flatten_grid,innovations,normalize,on_cpu,standard
from neural_bottleneck import Decoder,OUT as FIT,STEPS,condition_maps,context
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from spectral_phase_data import load as panels
from train_prefix import configure

OUT=ROOT/"neural_issue"


@torch.no_grad()
def freeze():
    OUT.mkdir(exist_ok=True)
    data,_=panels()
    for domain,p in data.items():
        bank=load(domain)
        bank={k:bank[k].cuda() for k in ("clean","deep","skip")}
        rate=torch.tensor([r["rate"] for r in p.rows],device=p.x.device)
        _,physical,levels=extract(p.x,p.history,p.proxy,p.base,p.pure,p.native,bank,rate)
        values=levels["deep_change"]
        for fold,g in enumerate(FOLDS):
            train,hold=fold_arrays(p.rows,g)
            stats=standard(flatten_grid(physical[train]).double())
            fit=normalize(flatten_grid(physical[train]).double(),stats)
            feature=fingerprint_features(values,fit,train,.03)
            z=normalize(flatten_grid(physical[hold]).double(),stats)
            probe=innovations(values[hold],z,feature).reshape(len(hold),*GRID,RANK).permute(0,3,1,2).float()
            reference=condition_maps(p,bank,train)["deep_change"][hold]
            torch.testing.assert_close(probe,reference,rtol=1e-5,atol=1e-6)
            fn=OUT/f"{domain}_{fold}_normalizer.pt"
            transform={k:feature[k] for k in ("stats","weights","projection")}
            torch.save(on_cpu(dict(stats=stats,feature=transform)),fn)
    write(OUT/"freeze.json",dict(code=sha_file(__file__),fits=sha_file(FIT/"receipt.json"),
          products={p.name:sha_file(p) for p in OUT.glob("*.pt")},verified_fold_normalizers=6))


class NeuralForecast(Forecaster):
    def __init__(self,fold,domain):
        self.pure=PureHistory(fold)
        self.domain=domain
        self.native=Native()
        self.steps=[]
        lock=read_json(OUT/"freeze.json")
        assert lock["fits"]==sha_file(FIT/"receipt.json")
        model=FIT/f"{domain}_{fold}_deep_change_{STEPS[-1]}.pt"
        recipe=OUT/f"{domain}_{fold}_normalizer.pt"
        assert read_json(FIT/"receipt.json")["products"][model.name]==sha_file(model)
        assert lock["products"][recipe.name]==sha_file(recipe)
        self.net=Decoder().cuda().eval()
        self.net.load_state_dict(torch.load(model,map_location="cuda",weights_only=True))
        self.transform=torch.load(recipe,map_location="cuda",weights_only=True)

    @torch.no_grad()
    def read(self,x,h,p,c,zero,b,stages,rate):
        r=torch.full((len(x),),rate,device=x.device)
        _,q,views=extract(x,h,p,c,zero,b,stages,r)
        norm=normalize(flatten_grid(q).double(),self.transform["stats"])
        z=innovations(views["deep_change"],norm,self.transform["feature"])
        z=z.reshape(len(x),*GRID,RANK).permute(0,3,1,2).contiguous().float()
        a,query=context(SimpleNamespace(x=x,native=b,base=c,history=h))
        return (c+self.net(a,z,query)[0]).cpu()


@torch.no_grad()
def audit():
    results=[]
    raw=pd.read_csv(FIT/"physical_leads.csv.gz")
    saved_error=raw[raw.arm.eq("deep_change")&raw.checkpoint.eq(STEPS[-1])]
    data,_=panels()
    for domain in CHOICES:
        p=data[domain]
        frame,_=observed(domain)
        _,held=fold_arrays(frame["rows"],FOLDS[0])
        f=NeuralForecast(0,domain)
        for rate in (1,2):
            j=next(i for i in held if frame["rows"][i]["rate"]==rate)
            row=frame["rows"][j]
            output=f(frame["x"][j:j+1].cuda().contiguous(),rate)
            # This label comparison runs after the label-free issuer has returned.
            mse=(output.double()-p.target[j:j+1].cpu().double()).square().mean((0,1,3,4))
            match=saved_error[saved_error.modality.eq(domain)&saved_error.rate.eq(rate)&
                              saved_error.file.eq(row["file"])&saved_error.origin.eq(row["origin"])].sort_values("lead")
            assert match.lead.tolist()==list(range(1,21))
            drift=(mse-torch.tensor(match.mse.to_numpy())).abs().max().item()
            assert drift<5e-6
            results.append(dict(domain=domain,file=row["file"],rate=rate,steps=len(f.steps),millis=f.millis,
                                maximum_physical_lead_mse_drift=drift))
    result=pd.DataFrame(results)
    assert result.steps.eq(4).all()
    file=OUT/"online.csv"
    result.to_csv(file,index=False)
    write(OUT/"online.json",dict(code=sha_file(__file__),normalizers=sha_file(OUT/"freeze.json"),
          table=sha_file(file),new_denoises=int(result.steps.sum()),target_reads_inside_issuer=0))
    print(result.to_string(index=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("predicted",type=Path,nargs="?")
    p.add_argument("--domain",choices=CHOICES,default="measured")
    p.add_argument("--rate",choices=(1,2),type=int,default=2)
    p.add_argument("--fold",choices=range(len(FOLDS)),type=int,default=0)
    p.add_argument("--freeze",action="store_true")
    p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    configure()
    torch.set_num_threads(4)
    if a.freeze:
        freeze()
    if a.audit:
        audit()
    if a.freeze or a.audit:
        return
    if a.observed is None or a.predicted is None:
        p.error("two NumPy file paths are required")
    x=torch.as_tensor(np.load(a.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
    assert x.shape==(2,20,32,64)
    field=NeuralForecast(a.fold,a.domain)(x[None].contiguous(),a.rate)
    np.save(a.predicted,field[0].numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
