"""Issue hidden-conditioned corrections with the untouched four-step Native sampler."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from acquire import CACHE
from acquire_poitiers import sha_file
from crosslead_hidden import fields_for, model_inputs
from fit_hidden import load
from fit_horizon_state import save_receipt
from fit_medium_transfer import Panel
from hidden_cache import HiddenArchive, RECORD, projection
from issue_horizon import HorizonIssuer
from issue_numeric_seed import bind
from issue_prospective_band import TIMES
from local_context_operator import pool
from measured_replay import PIV, observations
from regime_data import HISTORY
from ridge_data import FOLDS
from run_innovations import read_json
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
MODES=("hidden_aligned","hidden_parallel","clean_fields","final_fields")


class HiddenIssuer(HorizonIssuer):
    def __init__(self, fold, seed, arm, role="mixed"):
        super().__init__(fold,())
        directory=ROOT/f"fits/{role}_{seed}"
        report=read_json(directory/"receipt.json")
        path=directory/f"{fold}/{arm}"
        assert sha_file(path/"receipt.json")==report["fits"][f"{fold}/{arm}"]
        scales=directory/f"{fold}/scales.pt"
        assert sha_file(scales)==report["scales"][str(fold)]
        self.scales=tuple(tuple(t.cuda() for t in item) for item in torch.load(scales,map_location="cpu",weights_only=True))
        self.head=load(path,960)
        self.arm=arm
        self.forecast_weights[arm]=sha_file(path/"step960.pt")
        parent=self.engine.spatial.engine.reference.native.native
        self.network=parent.net.net
        self.units=(parent.mean,parent.std)
        info=read_json(RECORD/"receipt.json")["identity"]
        seeds=info["projection_seeds"]
        count=info["channels_each"]
        self.pre=projection(self.network.out.in_channels,count,seeds[0]).cuda()
        self.mid=projection(self.network.mid.b.out_channels,count,seeds[1]).cuda()

    def single_issue(self, observed, rate):
        times,staged,middle,readout=[],[],[],[]

        def model_step(_,args):
            times.append(int(args[1][0]))

        def clean_layer(_,args,output):
            mean,std=self.units
            staged.append(pool(output.unflatten(1,(2,20))*std+mean))
            readout.append(torch.einsum("ncxy,cp->npxy",F.avg_pool2d(args[0],4).float(),self.pre))

        def middle_layer(_,__,output):
            middle.append(torch.einsum("ncxy,cp->npxy",output.float(),self.mid))

        handles=(self.network.register_forward_pre_hook(model_step),
                 self.network.out.register_forward_hook(clean_layer),
                 self.network.mid.register_forward_hook(middle_layer))
        try:
            forecast=self.forecasts(observed,rate)
        finally:
            for handle in handles:
                handle.remove()
        assert times==TIMES and len(staged)==len(middle)==len(readout)==4
        torch.testing.assert_close(staged[-1],pool(forecast[0]),rtol=1e-5,atol=3e-6)
        packet=torch.cat((torch.stack(readout,dim=2),torch.stack(middle,dim=2)),dim=1)
        return forecast,(torch.stack(staged,dim=1).half().to(observed),packet.half().to(observed))

    @torch.inference_mode()
    def correct(self, x, rate, forecasts, packet):
        b,h,c=forecasts
        rates=x.new_full((len(x),),rate)
        original,d,z=self.prepare(x,rates,b,h,c)
        rows=pd.DataFrame(dict(rate=[rate]*len(x)))
        bound=bind(x,h,b,d,None,rows,original["features"][:2])
        panel=Panel("measured",bound,d,z)
        inputs=model_inputs(fields_for(panel,packet),self.scales)[self.arm]
        delta,_,_=self.head(*inputs,parallel=self.arm=="hidden_parallel")
        anchor=panel.base()
        result=anchor+delta
        assert torch.equal(result[:,:,:1],anchor[:,:,:1]) and result.isfinite().all()
        return result.cpu()


def audit(arm):
    fold,seed=0,42
    system=HiddenIssuer(fold,seed,arm)
    hidden=HiddenArchive()
    archive,known=observations()
    panel=archive["measured_original"]
    parent=PIV/"recenter/issue.json"
    note=read_json(parent)
    path=CACHE/note["cache"]
    assert sha_file(path)==note["tensor"] and note["targets_read"]==0
    bound=torch.load(path,map_location="cpu",weights_only=False)
    keys=["file","group","boundary","rate"]
    rows=panel["rows"]
    assert rows[keys].to_dict("records")==[{k:r[k] for k in keys} for r in bound["rows"]]
    exact=bound["centres"][str(fold)][:,0]
    traces=[]
    for rate,p in rows[rows.group.isin(FOLDS[fold])].groupby("rate"):
        i=p.index[:1].tolist()
        observed=panel["x"][i].cuda().contiguous()
        old=tuple(q[i].cuda() for q in (panel["refs"]["native"],panel["refs"][HISTORY],exact))
        known_packet=hidden.lookup(observed)
        expected=system.correct(observed,int(rate),old,known_packet)
        torch.cuda.synchronize()
        start=perf_counter()
        issued,packet=system.single_issue(observed,int(rate))
        torch.cuda.synchronize()
        upstream=1000*(perf_counter()-start)
        start=perf_counter()
        actual=system.correct(observed,int(rate),issued,packet)
        torch.cuda.synchronize()
        correction=1000*(perf_counter()-start)
        diff=(actual-expected).square().mean().sqrt().item()
        hidden_difference=(packet[1]-known_packet[1]).square().mean().sqrt().item()
        assert diff<2e-4 and hidden_difference<.001,(diff,hidden_difference)
        traces.append(dict(rate=int(rate),original=p.iloc[0].file,point_rms_m_s=diff,
                           feature_rms=hidden_difference,upstream_with_capture_ms=upstream,corrector_ms=correction))
    out=ROOT/"online"/arm
    out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(traces).to_csv(out/"windows.csv",index=False)
    save_receipt(out,"receipt.json",code=sha_file(__file__),observations=known,source=sha_file(RECORD/"receipt.json"),
                 center_issue=sha_file(parent),mode=arm,weights=system.forecast_weights,
                 recorded_native_steps=TIMES,new_native_denoises=4*len(traces),future_values_read=0,new_confirmation_opened=0)
    print(pd.DataFrame(traces).to_string(index=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--rate",type=int,choices=(1,2))
    parser.add_argument("--fold",type=int,choices=(0,1,2),default=0)
    parser.add_argument("--arm",choices=MODES,default="hidden_aligned")
    parser.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    if args.audit:
        audit(args.arm)
        return
    if args.input is None or args.output is None or args.rate is None or args.output.exists():
        parser.error("Supply an observed sequence and cadence, and an unused output path")
    arr=np.load(args.input,allow_pickle=False)
    if arr.shape!=(2,20,32,64) or not np.isfinite(arr).all():
        parser.error("Expected finite physical observed velocities shaped (2,20,32,64)")
    x=torch.as_tensor(arr,device="cuda",dtype=torch.float32).unsqueeze(0)
    stats=HiddenIssuer(args.fold,42,args.arm)
    output=stats.correct(x,args.rate,*stats.single_issue(x,args.rate))
    with args.output.open("xb") as f:
        np.save(f,output[0].numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
