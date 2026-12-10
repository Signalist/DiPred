"""Issue the frozen selector and projected field from one observed velocity window."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from block_data import HERE, endpoints
from build_relative_source import encode
from episode_data import Support
from fit_block_state import SEEDS
from fit_dynamic import setup
from fit_phase import trusted
from fit_relative_probe import OUT as RELATIVE
from fit_shear_transfer import OUT as NATIVE_ORIGIN, features
from fit_slow_state import OUT as FIT, eval_arm
from kinematics_data import digest
from prepare_members import OUT as TRAIN_CACHE, hash_array, issue
from replay_relative_endpoints import read_model
from revision_data import ReferenceIssue
from slow_state import SLOW_ARMS, SlowHead, slow_pack


@torch.inference_mode()
def from_fields(rows,fields,seed,arm):
    fixed = NATIVE_ORIGIN/"42"
    alpha = trusted(RELATIVE,"signed.pt")["source_constant"]
    anchor = json.loads((fixed/"definition.json").read_text())["anchor"]
    h,n = endpoints(rows,fields,anchor,fixed)
    desc,_ = features("aligned",fields,rows,anchor)
    net,names,center,scale = read_model("signed")
    z = pd.DataFrame(encode(fields["x"],desc,n.cuda(),h.cuda()))
    learned = net(((torch.tensor(z[names].to_numpy(np.float32))-center)/scale).tanh()).flatten()
    baseline = h+learned[:,None,None,None,None]*(n-h)
    p = slow_pack(rows,fields,(h,n),alpha)
    model = SlowHead(p.high.phase.shared.shape[1]).cuda().eval()
    location = FIT/str(seed)/arm
    trusted(location,"step480.pt")
    model.load_state_dict(torch.load(location/"step480.pt",map_location="cpu",weights_only=True))
    _,delta,_ = eval_arm(model,p,arm)
    point = baseline+delta
    assert point.shape==fields["x"].shape and point.isfinite().all()
    return dict(prediction=point,selector=baseline,increment=delta,
                selector_weight=learned,weights_sha256=digest(location/"step480.pt"))


@torch.inference_mode()
def infer(x,rate,seed,arm):
    if x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64) or len(x)==0 or not x.isfinite().all():
        raise ValueError("Expected finite nonempty physical velocity [N,2,20,32,64].")
    x = x.float().contiguous()
    r = pd.DataFrame({"rate":np.full(len(x),rate)})
    native,short = ReferenceIssue(),Support()
    torch.cuda.synchronize()
    start = perf_counter()
    data,calls = issue(x,native,short)
    data["x"] = x
    result = from_fields(r,data,seed,arm)
    torch.cuda.synchronize()
    counts = dict(native_denoises=calls,seconds_including_heads=perf_counter()-start,seed=seed,arm=arm,rate=rate)
    assert calls==4*len(x)
    return dict(**result,**counts)


def smoke(path,seed,arm):
    if path.exists():
        raise FileExistsError(path)
    cache = trusted(TRAIN_CACHE,"velocity_bank.pt")
    book = torch.load(TRAIN_CACHE/"velocity_bank.pt",map_location="cpu",weights_only=True)
    fields = {k:v[:1] for k,v in book.items() if k!="y"}
    x = fields["x"]
    live = infer(x,1,seed,arm)
    archived = from_fields(pd.DataFrame({"rate":[1]}),fields,seed,arm)
    diff = (live["prediction"]-archived["prediction"]).square().mean().sqrt().item()
    assert diff<8e-5,diff
    evidence = {k:v for k,v in live.items() if not torch.is_tensor(v)}
    evidence.update(input_sha256=hash_array(x[0].contiguous()),forecast_sha256=hash_array(live["prediction"][0].contiguous()),
                    cache=cache["products"]["velocity_bank.pt"],cache_replay_rms=diff,
                    true_future_read_by_inference=False,code=digest(Path(__file__)),new_confirmation_opened=0)
    write(path,evidence)
    print(evidence)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observations",type=Path,nargs="?")
    p.add_argument("output",type=Path,nargs="?")
    p.add_argument("--rate",type=int,choices=(1,2),default=1)
    p.add_argument("--seed",type=int,choices=SEEDS,default=42)
    p.add_argument("--arm",choices=SLOW_ARMS,default="slow_signed_parallel")
    p.add_argument("--smoke",type=Path)
    a = p.parse_args()
    setup()
    if a.smoke is not None:
        smoke(a.smoke,a.seed,a.arm)
    else:
        if a.observations is None or a.output is None:
            p.error("Provide an observed tensor and a new output path, or use --smoke.")
        if a.output.exists():
            raise FileExistsError(a.output)
        observed = torch.load(a.observations,map_location="cpu",weights_only=True)
        result = infer(observed,a.rate,a.seed,a.arm)
        with a.output.open("xb") as f:
            torch.save(result,f)
