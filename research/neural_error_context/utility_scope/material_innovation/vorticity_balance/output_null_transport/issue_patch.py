"""Forecast from observed velocity using one original four-denoise DiPred issuance."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file
from capture_output_components import PatchArchive,ROOT,TerminalCapture,projections
from fit_complement import predict
from fit_complement_native import lawful
from fit_direction_readout import FINE
from fit_horizon_state import save_receipt
from fit_medium_transfer import Panel
from fit_motion_patch import ARMS as MOTION_ARMS,OUT as TRANSPORT,TransportPatch
from fit_patch import ARMS,OUT,ROLES,build_frozen,load
from hidden_cache import HiddenArchive
from issue_hidden import HiddenIssuer
from issue_numeric_seed import bind
from issue_prospective_band import TIMES
from learn_observed_motion import OUT as MOTION,load as motion_net,observed
from measured_replay import PIV,observations
from patch_readout import make_input
from regime_data import HISTORY
from ridge_data import FOLDS
from run_innovations import read_json
from score_components import checked
from train_prefix import configure


class AttachedCapture(TerminalCapture):
    def __init__(self,network):
        self.network=network
        self.kernels,self.reconstruct,self.info=projections(self.network.out)


class Issuer(HiddenIssuer):
    def __init__(self,fold,seed,kind,arm,role,budget,step):
        super().__init__(fold,seed,"hidden_aligned","measured")
        self.forecast_weights.pop("hidden_aligned")
        self.attached=AttachedCapture(self.network)
        self.arm=arm
        v=checked(FINE.parent.parent/"audit","source_thresholds.csv")
        dims=v[v.fold.eq(fold)&v.selected][["band_height","band_width"]].drop_duplicates()
        assert len(dims)==1
        self.cutoff=tuple(int(w) for w in dims.iloc[0])
        self.remainder,self.prefix=build_frozen(fold,self.cutoff,seed)
        self.motion=None
        place=(TRANSPORT/f"{seed}_{budget}" if kind=="transport" else OUT/f"{role}_{seed}_{budget}")
        note=read_json(place/"receipt.json")
        parent=place/f"{fold}/{arm}"
        assert sha_file(parent/"receipt.json")==note["fits"][f"{fold}/{arm}"]
        f=place/f"coordinates_{fold}.pt"
        assert sha_file(f)==note["coordinates"][str(fold)]
        a,b,c=torch.load(f,map_location="cpu",weights_only=True)
        self.coordinates={k:tuple(t.cuda() for t in pair) for k,pair in a.items()},b.cuda(),c.cuda()
        self.model=load(parent,step,TransportPatch) if kind=="transport" else load(parent,step)
        self.forecast_weights[arm]=sha_file(parent/f"step{step}.pt")
        self.forecast_weights["coordinates"]=sha_file(f)
        self.forecast_weights["remainder"]=sha_file(FINE/f"{fold}/complement_native/step960.pt")
        if kind=="transport":
            q=MOTION/str(seed)/str(fold)
            earlier=read_json(q.parent/"receipt.json")["folds"][str(fold)]
            assert sha_file(q/"receipt.json")==earlier
            self.motion=motion_net(q)
            self.forecast_weights["observed_transport"]=sha_file(q/"motion.pt")

    def capture(self,x,rate):
        def issue(y):
            with torch.inference_mode(False):
                return self.single_issue(y,rate)

        old,hidden,rms=self.attached.collect(x,issue)
        row,null,center=(t.half().to(x) for t in hidden)
        return (*old,dict(row=row,null=null,center=center)),rms

    @torch.inference_mode()
    def correct(self,x,rate,prior,old,new):
        b,h,c=prior
        clocks=x.new_full((len(x),),rate)
        features,base,seed=self.prepare(x,clocks,b,h,c)
        meta=pd.DataFrame(dict(rate=[rate]*len(x)))
        p=Panel("measured",bind(x,h,b,base,None,meta,features["features"][:2]),base,seed)
        anchor=p.base()
        fixed=anchor+predict(self.remainder,lawful(p,self.cutoff,self.helper,"complement_native"),"high_history").to(x)
        packet=make_input(x,clocks,anchor,fixed,b,old[0],new,self.coordinates,self.prefix)
        if self.motion is None:
            d,_,_=self.model(*packet.view(slice(None),self.arm))
        else:
            velocity=self.motion(observed(x,clocks))
            tag="row_physical" if self.arm=="row_transport" else "null_residual"
            mode={"null_transport":1.,"null_static":0.,"null_reverse":-1.,"row_transport":1.}[self.arm]
            d,_,_=self.model(*packet.view(slice(None),tag),velocity,mode)
        o=packet.anchor+d
        assert torch.isfinite(o).all() and o.shape==x.shape
        return o.cpu()


def audit(model,args):
    earlier,patch=HiddenArchive(),PatchArchive()
    bank,signature=observations()
    p=bank["measured_original"]
    receipt=PIV/"recenter/issue.json"
    note=read_json(receipt)
    f=CACHE/note["cache"]
    assert sha_file(f)==note["tensor"] and note["targets_read"]==0
    stored=torch.load(f,map_location="cpu",weights_only=False)
    keys=["file","group","boundary","rate"]
    rows=p["rows"]
    assert rows[keys].to_dict("records")==[{k:r[k] for k in keys} for r in stored["rows"]]
    center=stored["centres"][str(args.fold)][:,0]
    yield_rows=[]
    for r,q in rows[rows.group.isin(FOLDS[args.fold])].groupby("rate"):
        ix=q.index[:1].tolist()
        x=p["x"][ix].cuda().contiguous()
        base=tuple(v[ix].cuda() for v in (p["refs"]["native"],p["refs"][HISTORY],center))
        expected=model.correct(x,int(r),base,earlier.lookup(x),patch.lookup(x))
        torch.cuda.synchronize()
        started=perf_counter()
        fresh,proof=model.capture(x,int(r))
        torch.cuda.synchronize()
        issued=perf_counter()
        out=model.correct(x,int(r),*fresh)
        torch.cuda.synchronize()
        finished=perf_counter()
        delta=(out-expected).square().mean().sqrt().item()
        assert delta<2e-4
        yield_rows.append(dict(file=q.iloc[0].file,rate=int(r),rms_m_s=delta,
                              row_reconstruction_rms=float(proof[0,0]),native_arithmetic_rms=float(proof[0,1]),
                              issued_ms=(issued-started)*1000,correction_ms=(finished-issued)*1000))
    out=ROOT/"online"/f"{args.kind}_{args.arm}_{args.seed}"
    out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(yield_rows).to_csv(out/"windows.csv",index=False)
    save_receipt(out,"receipt.json",code=sha_file(__file__),source=signature,observed_anchor=sha_file(receipt),
                 frozen_weights=model.forecast_weights,fold=args.fold,seed=args.seed,arm=args.arm,
                 native_stages=TIMES,native_calls=len(yield_rows),new_native_denoises=4*len(yield_rows),
                 future_labels_read=0,new_confirmation_opened=0)
    print(pd.DataFrame(yield_rows).to_string(index=False),flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--kind",choices=("patch","transport"),default="transport")
    cli.add_argument("--arm",choices=(*ARMS,*MOTION_ARMS),default="null_transport")
    cli.add_argument("--role",choices=ROLES,default="mixed")
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    cli.add_argument("--fold",type=int,choices=(0,1,2),default=0)
    cli.add_argument("--rate",type=int,choices=(1,2))
    cli.add_argument("--budget",type=int,choices=(240,480,960),default=480)
    cli.add_argument("--step",type=int,choices=(240,480,960),default=480)
    cli.add_argument("--input",type=Path)
    cli.add_argument("--output",type=Path)
    cli.add_argument("--audit",action="store_true")
    x=cli.parse_args()
    if x.arm not in (ARMS if x.kind=="patch" else MOTION_ARMS):
        cli.error("Select an arm of the requested kind")
    if not x.audit and (x.input is None or x.output is None or x.rate is None or x.output.exists()):
        cli.error("Supply the observed file, cadence, and unused output")
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    stats=Issuer(x.fold,x.seed,x.kind,x.arm,x.role,x.budget,x.step)
    if x.audit:
        audit(stats,x)
        return
    a=np.load(x.input,allow_pickle=False)
    if a.shape!=(2,20,32,64) or not np.isfinite(a).all():
        cli.error("Expected physical 2 × 20 × 32 × 64 finite observed array")
    v=torch.as_tensor(a,device="cuda",dtype=torch.float32).unsqueeze(0)
    out=stats.correct(v,x.rate,*stats.capture(v,x.rate)[0])
    with x.output.open("xb") as f:
        np.save(f,out[0].numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
