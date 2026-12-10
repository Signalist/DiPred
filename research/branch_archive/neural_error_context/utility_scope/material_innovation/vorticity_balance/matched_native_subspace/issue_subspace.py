"""Issue a trained subspace-control forecast from a single original sampling path."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file
from episode_model import build_inputs
from fit_complement import predict as complement
from fit_complement_native import lawful
from fit_horizon_state import save_receipt
from fit_nested_ensemble import freeze_experts
from fit_output_coordinates import ARMS as OUTPUT,load as load_output
from fit_pair_state import forward,load as load_input
from fit_subspace_input import MODES as INPUT,ROOT,variants
from hidden_cache import HiddenArchive
from issue_episode import Captured
from issue_pair_state import PairIssuer
from issue_prospective_band import TIMES
from measured_replay import PIV,observations
from observation_space import geometry
from prepare_prefix_direction import common_observed
from regime_data import HISTORY
from response_reliability import ResponseInputs
from ridge_data import FOLDS
from run_innovations import read_json
from train_prefix import configure


class SubspaceIssuer(PairIssuer):
    def __init__(self,fold,role,kind,arm):
        super().__init__(fold,42,role,"pair_aligned",960)
        self.forecast_weights.pop("pair_aligned")
        self.kind=kind
        self.select(fold,arm)
        space=ROOT/"history_spaces"/role/"source"/f"fold{fold}.pt"
        registered=read_json(ROOT/"input"/f"{role}_42"/"receipt.json")
        assert sha_file(space)==registered["history_spaces"][space.name]
        self.moment=torch.load(space,map_location="cuda",weights_only=True)
        self.forecast_weights["spatial_covariance"]=sha_file(space)

    def select(self,fold,arm):
        self.arm=arm
        origin=ROOT/self.kind/f"{self.role}_42"
        path=origin/str(fold)/arm
        notes=read_json(origin/"receipt.json")
        assert sha_file(path/"receipt.json")==notes["fits"][f"{fold}/{arm}"]
        loader=load_input if self.kind=="input" else load_output
        self.net=loader(path,960)
        self.forecast_weights[arm]=sha_file(path/"step960.pt")

    @torch.inference_mode()
    def issue_field(self,p,packet):
        x=p.data["x"]
        rate=x.new_tensor(p.data["rows"].rate.to_numpy())
        ref=p.data["refs"]
        if self.role=="measured":
            pair=freeze_experts(p,Captured(x,packet),self.complete)
            center=p.base()+pair[:,0]+pair[:,1]
        else:
            legal=lawful(p,self.cutoff,self.helper,"complement_native")
            center=p.base()+complement(self.fine,legal,"high_history").to(x)
        ep=build_inputs(x,rate,center,ref["native"],ref[HISTORY],packet[0],self.proxy)
        known=ResponseInputs.from_episode(ep)
        observed=common_observed(x,rate)
        local=geometry(observed,self.moment)[0]
        shifted=geometry(observed,self.moment,"shifted")[0]
        if self.kind=="input":
            p=dict(variants(known,local,shifted))[self.arm]
            corrected=forward(self.net,(p,p),slice(None),"pair_mse")[0]
        else:
            q=shifted if self.arm=="shifted" else local
            corrected=self.net(*known.view(slice(None),"response_signed"),q,self.arm)
        point=center+corrected
        assert point.shape==x.shape and point.isfinite().all()
        return point.cpu(),center.cpu()

    @torch.inference_mode()
    def field(self,p,packet):
        return self.issue_field(p,packet)[0]


def audit(model,args):
    archive=HiddenArchive()
    runs,data_id=observations()
    raw=runs["measured_original"]
    center_record=PIV/"recenter"/"issue.json"
    q=read_json(center_record)
    storage=CACHE/q["cache"]
    assert sha_file(storage)==q["tensor"] and q["targets_read"]==0
    frozen=torch.load(storage,map_location="cpu",weights_only=False)
    ids=["file","group","boundary","rate"]
    assert raw["rows"][ids].to_dict("records")==[{k:z[k] for k in ids} for z in frozen["rows"]]
    center=frozen["centres"][str(args.fold)][:,0]
    check=[]
    for r,p in raw["rows"][raw["rows"].group.isin(FOLDS[args.fold])].groupby("rate"):
        known=p.index[:1].tolist()
        x=raw["x"][known].cuda().contiguous()
        v=tuple(d[known].cuda() for d in (raw["refs"]["native"],raw["refs"][HISTORY],center))
        cached=model.correct(x,int(r),v,archive.lookup(x))
        torch.cuda.synchronize()
        start=perf_counter()
        issued,packet=model.single_issue(x,int(r))
        torch.cuda.synchronize()
        middle=perf_counter()
        final=model.correct(x,int(r),issued,packet)
        torch.cuda.synchronize()
        end=perf_counter()
        err=(cached-final).square().mean().sqrt().item()
        assert err<2e-4,err
        check.append(dict(file=p.iloc[0].file,rate=int(r),physical_rms_m_s=err,
                          native_and_frozen_issue_ms=(middle-start)*1e3,correction_ms=(end-middle)*1e3))
    out=ROOT/"online"/f"{args.role}_{args.family}_{args.arm}"
    out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(check).to_csv(out/"windows.csv",index=False)
    save_receipt(out,"receipt.json",code=sha_file(__file__),weights=model.forecast_weights,
                 reference=sha_file(center_record),native_stages=TIMES,observed=data_id,
                 future_labels_read=0,new_native_denoises=len(check)*4,new_confirmation_opened=0)
    print(pd.DataFrame(check).to_string(index=False),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input",type=Path)
    cli.add_argument("--output",type=Path)
    cli.add_argument("--rate",choices=(1,2),type=int)
    cli.add_argument("--role",choices=("measured","mixed"),default="measured")
    cli.add_argument("--fold",choices=(0,1,2),type=int,default=0)
    cli.add_argument("--family",choices=("input","structured"),default="input")
    cli.add_argument("--arm")
    cli.add_argument("--audit",action="store_true")
    a=cli.parse_args()
    available=INPUT if a.family=="input" else OUTPUT
    a.arm=a.arm or ("outside" if a.family=="input" else "structured")
    if a.arm not in available or (a.role=="mixed" and a.family=="structured"):
        cli.error("The requested role and arm do not have a registered model.")
    if not a.audit and (a.input is None or a.output is None or a.rate is None or a.output.exists()):
        cli.error("Supply an observed array, a cadence, and an unused output path.")
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    model=SubspaceIssuer(a.fold,a.role,a.family,a.arm)
    if a.audit:
        audit(model,a)
    else:
        v=np.load(a.input,allow_pickle=False)
        if v.shape!=(2,20,32,64) or not np.isfinite(v).all():
            cli.error("Expected finite physical velocity shaped 2 × 20 × 32 × 64.")
        x=torch.as_tensor(v,dtype=torch.float32,device="cuda").unsqueeze(0)
        result=model.correct(x,a.rate,*model.single_issue(x,a.rate))
        with a.output.open("xb") as f:
            np.save(f,result[0].numpy(),allow_pickle=False)
