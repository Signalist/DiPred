"""Use a single native forward trajectory to transport an observed-error tangent."""

import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from torch.autograd import forward_ad
from torch.nn import functional as F

from acquire import CACHE
from acquire_poitiers import sha_file
from episode_model import coarse
from fit_horizon_state import save_receipt, verify
from fit_pairs import AUX, auxiliary
from hidden_cache import tensor_keys
from issue import Native
from issue_direction_panel import KEYS, OUT as ISSUED_DIRECTIONS, TAG, accepted
from measured_replay import observations
from observed_pairs import SUPPORT
from pilot_response import STAGES
from ridge_data import FOLDS
from score_components import checked
from state_data import CHECKPOINT
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
ISSUED = ROOT / "issued"
ARMS = ("signed_history", "motion_history", "shift_history")
LAG = 4
FIRST = 8


def spatial_to(x, shape):
    n,c,t,h,w = x.shape
    values = x.transpose(1,2).reshape(n*t,c,h,w)
    result = F.interpolate(values,size=shape,mode="bilinear",align_corners=False)
    return result.reshape(n,t,c,*shape).transpose(1,2)


@torch.no_grad()
def history_tangents(x, rate, aux):
    small = coarse(x)
    labels = torch.arange(FIRST,20,device=x.device)
    context = labels[:,None]-LAG-torch.arange(SUPPORT-1,-1,-1,device=x.device)
    assert context.min()>=0 and context.max()<20 and (context<labels[:,None]).all()
    n,c,_,h,w = small.shape
    size = len(labels)
    past = small[:,:,context].permute(0,2,1,3,4,5).reshape(n*size,c,SUPPORT,h,w)
    lags = torch.full((len(past),),LAG,device=x.device,dtype=torch.long)
    forecast,_ = aux(past,rate.repeat_interleave(size),lags)
    forecast = forecast.reshape(n,size,c,h,w).transpose(1,2)
    truth = small[:,:,labels]
    signed = spatial_to(truth-forecast,x.shape[-2:])
    motion = spatial_to(truth-small[:,:,labels-LAG],x.shape[-2:])
    def normalize(a):
        return a.square().mean((1,3,4),keepdim=True).sqrt()
    power = normalize(signed)
    reference = normalize(motion)
    assert reference.min()>1e-10 and power.min()>1e-10
    matched = motion * (power/reference)
    shift = signed.roll(signed.shape[-1]//4,dims=-1)
    out = {k:torch.cat((torch.zeros_like(x[:,:,:FIRST]),v),dim=2)
           for k,v in zip(ARMS,(signed,matched,shift))}
    for q in out.values():
        torch.testing.assert_close(normalize(q),normalize(out[ARMS[0]]),rtol=3e-6,atol=2e-9)
        assert q[:,:,:FIRST].count_nonzero()==0
    return out


@torch.no_grad()
def derivative(native, past, physical_tangent):
    stages = []
    def count(_, args):
        stages.append(int(args[1][0]))
    handle = native.net.net.register_forward_pre_hook(count)
    try:
        with forward_ad.dual_level():
            history = forward_ad.make_dual(past,physical_tangent)
            primal, tangent = forward_ad.unpack_dual(native(history))
    finally:
        handle.remove()
    assert stages==list(STAGES)
    assert primal.isfinite().all() and tangent is not None and tangent.isfinite().all()
    return primal,tangent


def verify_stage(out=ISSUED):
    note = verify(out)
    assert note["code"] == sha_file(__file__) and note["protocol"] == sha_file(ROOT/"PROTOCOL.md")
    assert note["future_target_reads"] == note["new_confirmation_opened"] == 0
    file = CACHE/note["archive"]
    assert note["archive_sha256"] == sha_file(file)
    fields = torch.load(file,map_location="cpu",weights_only=True)
    rows = pd.read_csv(out/"windows.csv")
    assert set(fields) == set(ARMS) and all(len(x)==len(rows) and x.isfinite().all() for x in fields.values())
    return fields,rows,note


def run(smoke):
    out = ROOT/"preflight" if smoke else ISSUED
    if (out/"receipt.json").is_file():
        _,rows,_ = verify_stage(out)
        print(f"Verified existing {len(rows)} signed-history response windows.")
        return
    _,roster,previous = accepted()
    keys = [*KEYS,"fold","past_sha256"]
    source = checked(ISSUED_DIRECTIONS,"roster.csv")
    roster = roster.merge(source[keys+["source_row"]],on=keys,validate="one_to_one",how="left")
    assert roster.source_row.notna().all()
    panels,identity = observations()
    dev = panels[TAG]
    assert previous["observations"] == identity
    native = Native()
    models = verify(AUX)
    fields,times,records = [],[],[]
    for fold in range(len(FOLDS)):
        forward = auxiliary(fold,models)["forward"]
        selected = roster[roster.fold.eq(fold)]
        if smoke:
            selected = selected.sort_values(["file","rate","boundary"]).groupby("rate").head(1)
        for offset in range(0,len(selected),8):
            rows = selected.iloc[offset:offset+8].reset_index(drop=True)
            ids = rows.source_row.to_list()
            x = dev["x"][ids].cuda().contiguous()
            assert tensor_keys(x) == rows.past_sha256.to_list()
            rate = x.new_tensor(rows.rate.to_numpy())
            cues = history_tangents(x,rate,forward)
            point = dev["refs"]["native"][ids].to(x)
            values = {}
            for name,perturbation in cues.items():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                mem = torch.cuda.memory_allocated()
                start = perf_counter()
                actual,response = derivative(native,x,perturbation)
                torch.cuda.synchronize()
                elapsed = 1000*(perf_counter()-start)
                peak = (torch.cuda.max_memory_allocated()-mem)/2**20
                drift = (point-actual).square().mean((1,2,3,4)).sqrt()
                assert drift.max()<2e-4 and response.square().mean().sqrt()>1e-10
                times.append(dict(fold=fold,offset=offset,arm=name,windows=len(rows),milliseconds=elapsed,
                                  peak_extra_mib=peak,native_rms_m_s=float(drift.max()),batch_native_calls=4,
                                  mean_response_rms_m_s=float(response.square().mean().sqrt())))
                values[name] = response.cpu()
                rows[f"{name}_native_rms_m_s"] = drift.cpu().numpy()
            records.append(rows)
            fields.append(values)
        print(f"Fold {fold} issued {len(selected)} fixed transport windows and three matched probes",flush=True)
    table = pd.concat(records,ignore_index=True)
    assert table.source_row.is_unique
    out.mkdir(exist_ok=True)
    code,protocol = sha_file(__file__),sha_file(ROOT/"PROTOCOL.md")
    file = CACHE/f"native-history-transport-{code[:12]}-{protocol[:12]}-{out.name}.pt"
    temporary = file.with_suffix(".partial")
    torch.save({k:torch.cat([a[k] for a in fields]) for k in ARMS},temporary)
    temporary.replace(file)
    table.to_csv(out/"windows.csv",index=False)
    pd.DataFrame(times).to_csv(out/"runtime.csv",index=False)
    save_receipt(out,"receipt.json",code=code,protocol=protocol,archive=file.name,archive_sha256=sha_file(file),
                 response_roster=sha_file(ROOT.parent/"issued_panel"/"receipt.json"),observations=identity,
                 auxiliary=sha_file(AUX/"receipt.json"),lag=LAG,first_observed_target=FIRST,
                 stages=STAGES,native_checkpoint=sha_file(CHECKPOINT),smoke=smoke,windows=len(table),
                 offline_native_denoises=len(table)*len(ARMS)*len(STAGES),forward_calls_per_candidate_window=4,
                 new_confirmation_opened=0,future_target_reads=0)
    verify_stage(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    opts = parser.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(opts.smoke)
