"""Run the strictly observed counterpart without constructing or calling DiPred."""

import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from audit_coverage import write
from audit_first_native import OUT as FIRST
from causal_transport import CausalHead
from dense_hindcast import support_error
from direction_data import physical
from episode_data import Support
from fit_block_state import SEEDS
from fit_dynamic import setup
from fit_phase import trusted
from fit_regime_coverage import load_source_model
from fit_shear_transfer import HISTORY, OUT as SCHEDULE, features
from history_basis import XOnlyCenter
from kinematics_data import digest
from phase_corrector import predict
from prepare_initial_field import model_from
from prepare_members import OUT as CACHE, hash_array
from probe_observability import score

from fit_history_route import FIRST as PROFILE, OUT as FIT, build, observed_views


@torch.inference_mode()
def from_fields(rows, fields, seed):
    assert set(fields)=={"x","error","strict_history"}
    hpack, h_arm = features(HISTORY,fields,rows,"strict_history")
    hnet = load_source_model(SCHEDULE/"42"/HISTORY,hpack.shared.shape[1],480)
    history = predict(hnet,hpack,h_arm).cpu()
    v = observed_views(rows,fields,history)
    first_model = model_from(FIRST/"42"/"history_only",v[-2].shape[1])
    early = score(first_model,v[-2],v[-1])
    trusted(PROFILE,"scalar_profile.csv")
    c = pd.read_csv(PROFILE/"scalar_profile.csv").coefficient.to_numpy()
    p = build(v,early,c)
    checkpoint = FIT/str(seed)/"causal_direct"
    trusted(checkpoint,"step480.pt")
    model = CausalHead(p.features.phase.shared.shape[1]).cuda().eval()
    model.load_state_dict(torch.load(checkpoint/"step480.pt",weights_only=True,map_location="cpu"))
    idx = torch.arange(len(history),device=p.anchor.device)
    point = torch.cat([model(p,i,"causal_direct")[0].cpu() for i in idx.split(12)])
    assert torch.equal(point[:,:,0],p.anchor.cpu()[:,:,0])
    assert point.shape==fields["x"].shape and point.isfinite().all()
    return dict(prediction=point,strict_history=fields["strict_history"],history_endpoint=history,
                first_and_scalar=p.anchor.cpu(),point_weight=digest(checkpoint/"step480.pt"))


@torch.inference_mode()
def infer(observations, rate, seed):
    if observations.ndim!=5 or tuple(observations.shape[1:])!=(2,20,32,64) or not len(observations) or not observations.isfinite().all():
        raise ValueError("Expected finite nonempty physical velocity [N,2,20,32,64].")
    x = observations.float().contiguous().cpu()
    history, support = XOnlyCenter(),Support()
    assert history.issue.native is None
    torch.cuda.synchronize()
    start = perf_counter()
    h,e = [],[]
    for src in x.split(6):
        a = src.cuda()
        h.append(physical(history(a)[0]).cpu())
        e.append(support_error(a,support).cpu())
    fields = dict(x=x, strict_history=torch.cat(h),error=torch.cat(e))
    result = from_fields(pd.DataFrame({"rate":[rate]*len(x)}),fields,seed)
    torch.cuda.synchronize()
    return dict(**result,native_denoises=0,seconds=perf_counter()-start,seed=seed,rate=rate)


def smoke(path, seed):
    if path.exists():
        raise FileExistsError(path)
    cache = trusted(CACHE,"velocity_bank.pt")
    dataset = torch.load(CACHE/"velocity_bank.pt",map_location="cpu",weights_only=True)
    fields = {k:dataset[k][:1] for k in ("x","strict_history","error")}
    a = infer(fields["x"],1,seed)
    b = from_fields(pd.DataFrame({"rate":[1]}),fields,seed)
    difference = (a["prediction"]-b["prediction"]).square().mean().sqrt().item()
    assert difference<8e-5,difference
    receipt = {k:v for k,v in a.items() if not torch.is_tensor(v)}
    receipt.update(input_sha256=hash_array(fields["x"][0].contiguous()),cache_rms=difference,
                   code=digest(Path(__file__)),cache=cache["products"]["velocity_bank.pt"],
                   inference_reads_future=False,new_confirmation_opened=0)
    write(path,receipt)
    print(receipt)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations",type=Path,nargs="?")
    parser.add_argument("output",type=Path,nargs="?")
    parser.add_argument("--seed",type=int,choices=SEEDS,default=42)
    parser.add_argument("--rate",type=int,choices=(1,2),default=1)
    parser.add_argument("--smoke",type=Path)
    args=parser.parse_args()
    setup()
    if args.smoke is not None:
        smoke(args.smoke,args.seed)
    else:
        if args.observations is None or args.output is None:
            parser.error("Provide the observations tensor and a new output file, or use --smoke.")
        data = torch.load(args.observations,map_location="cpu",weights_only=True)
        output = infer(data,args.rate,args.seed)
        with args.output.open("xb") as f:
            torch.save(output,f)
