"""Issue a frozen mean and bidirectional, zero-window-mean residual."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from fit_smoother import OUT,ROOT,STEPS,predict,preparation
from issue_centres import CHOICES,load_centres,observed
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from train_prefix import configure

_FIXED_MEAN_ENTRY = ROOT.parent / "matched_history_response" / "issue_mean.py"
_spec = spec_from_file_location("locked_diPred_mean_entry", _FIXED_MEAN_ENTRY)
_mean = module_from_spec(_spec)
_spec.loader.exec_module(_mean)
MeanIssuer = _mean.MeanIssuer


class Issue(MeanIssuer):
    def __init__(self,fold,scope):
        super().__init__(fold,42)
        root=OUT/scope
        self.state_folder=root/f"{fold}_42_bidirectional"
        proof=read_json(root/"receipt.json")
        assert proof["fits"][self.state_folder.name]==sha_file(self.state_folder/"receipt.json")

    @torch.no_grad()
    def read(self,x,u,p,b,t,h,rate):
        frozen=super().read(x,u,p,b,t,h,rate)
        anchor=self.history.point(x,u,p,rate)
        physical_rate=torch.full((len(x),),rate,device=x.device)
        q,_,support=preparation(x,anchor,p,b,physical_rate,self.history.path.helper)
        return predict(q,support,frozen.cuda(),self.state_folder,"bidirectional",STEPS[-1])


@torch.no_grad()
def audit(scope):
    issuer=Issue(0,scope)
    log=[]
    for domain in CHOICES:
        source,_=observed(domain)
        centre=load_centres(domain)
        _,ids=fold_arrays(source["rows"],FOLDS[0])
        for rate in (1,2):
            j=next(i for i in ids if source["rows"][i]["rate"]==rate)
            ids_one=slice(j,j+1)
            x=source["x"][ids_one].cuda().contiguous()
            b=source["shared"]["native"][ids_one].cuda()
            p=torch.stack([f["strict_full"][ids_one] for f in source["pred"].values()]).mean(0).cuda()
            anchor=centre["anchor"][ids_one].cuda()
            base=anchor+centre["mean_native"][ids_one].cuda()
            q,_,s=preparation(x,anchor,p,b,torch.tensor([rate],device=x.device),issuer.history.path.helper)
            guessed=issuer(x,rate)
            archived=predict(q,s,base,issuer.state_folder,"bidirectional",STEPS[-1])
            distance=(guessed-archived).abs()
            log.append(dict(domain=domain,file=source["rows"][j]["file"],rate=rate,
                            denoises=len(issuer.steps),history_passes=3,elapsed_ms=issuer.elapsed,
                            rms=distance.square().mean().sqrt().item(),max_abs=distance.max().item()))
    result=pd.DataFrame(log)
    assert len(result)==4 and result.denoises.eq(4).all() and result.rms.lt(8e-5).all(),result
    output=ROOT/f"online_{scope}.csv"
    result.to_csv(output,index=False)
    write(ROOT/f"online_{scope}.json",dict(code=sha_file(__file__),fit=sha_file(OUT/scope/"receipt.json"),
          table=sha_file(output),new_denoises=int(result.denoises.sum()),history_passes=int(result.history_passes.sum()),
          target_reads=0))
    print(result.to_string(index=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("forecast",type=Path,nargs="?")
    p.add_argument("--audit",action="store_true")
    p.add_argument("--fold",choices=range(len(FOLDS)),type=int,default=0)
    p.add_argument("--rate",choices=(1,2),type=int,default=2)
    p.add_argument("--scope",choices=("measured","mixed"),default="mixed")
    a=p.parse_args()
    configure()
    torch.set_num_threads(4)
    if a.audit:
        audit(a.scope)
        return
    if a.observed is None or a.forecast is None:
        p.error("both observed and forecast paths are required")
    x=torch.as_tensor(np.load(a.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
    assert x.shape==(2,20,32,64)
    prediction=Issue(a.fold,a.scope)(x.unsqueeze(0).contiguous(),a.rate)
    np.save(a.forecast,prediction[0].numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
