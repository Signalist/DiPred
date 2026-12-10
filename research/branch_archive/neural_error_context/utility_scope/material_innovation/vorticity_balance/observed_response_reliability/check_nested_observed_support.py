"""Hold all common descriptors fixed and restore two extra past observations."""
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from episode_model import UNIT, coarse
from fit_episode import FITS
from fit_horizon_state import save_receipt
from hidden_cache import tensor_keys
from medium_matching import matched_ids
from prepare_prefix_direction import common_observed
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from test_full_observed_support import ARMS, CUTS, Material, fit_proxy, held_risks
from train_prefix import configure

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def nested(x, rate):
    core = coarse(common_observed(x,rate))
    native_clock = coarse(x)
    fast = rate == 1
    history, additional, last, targets = [],[],[],[]
    for cutoff in CUTS:
        past = core[:,:,:cutoff]
        final = past[:,:,-1:]
        old = (past.mean(2,keepdim=True),past.diff(dim=2).square().mean(2,keepdim=True).sqrt(),
               final-past.mean(2,keepdim=True))
        common = (torch.cat((past[:,:,-4:],*old),dim=2)/UNIT).asinh().flatten(1,2)
        endpoint = torch.where(fast,2*cutoff-1,cutoff+9)
        near, far = [0,2*cutoff-2],[0,9]
        a = native_clock[:,:,near]
        b = native_clock[:,:,far]
        real = torch.where(fast[:,None,None,None,None],a,b)
        age = torch.where(fast[:,None],endpoint.new_tensor(near),endpoint.new_tensor(far))-endpoint[:,None]
        extra_clock = age.to(x)*rate[:,None]*.02/.4
        assert (age < 0).all()
        repeat_time = x.new_tensor((-.12,-.04)).expand(len(x),2)/.4
        h,w = common.shape[-2:]
        for rows, value, clock in ((history,past[:,:,[cutoff-4,cutoff-2]],repeat_time),
                                    (additional,real,extra_clock)):
            rows.append(torch.cat((common,(value/UNIT).asinh().flatten(1,2),
                                   clock[:,:,None,None].expand(-1,-1,h,w)),dim=1))
        last.append(final[:,:,0])
        targets.append(core[:,:,cutoff:cutoff+2])
    common_only = torch.stack(history,dim=2)
    all_observed = torch.stack(additional,dim=2)
    assert torch.equal(common_only[:,:14],all_observed[:,:14])
    return Material(common_only,all_observed,torch.stack(last,dim=2),torch.cat(targets,dim=2))


def build(pool, rows):
    x = pool.data["x"][rows]
    return nested(x,x.new_tensor(pool.data["rows"].iloc[rows].rate.to_numpy()))


def run():
    bank = MatchedWindows()
    out = ROOT / "nested_observations"
    out.mkdir(exist_ok=True)
    base = FITS / "measured_prefix_42_480"
    note = out / "definition.json"
    identity = dict(code=sha_file(__file__),proxy_code=sha_file(ROOT/"test_full_observed_support.py"),
                    source=bank.provenance,schedule=sha_file(base/"receipt.json"),arms=list(ARMS))
    if not note.exists():
        write(note,identity)
    assert read_json(note)==identity
    observed,fits=[],{}
    for fold in range(len(FOLDS)):
        source, _, targets, matches, *_ = bank.fold(fold)
        ids = matched_ids(matches,len(source.data["rows"]))["measured"]
        data = build(source,ids)
        order = read_json(base/str(fold)/"direct_moment"/"order.json")
        seen = set(tensor_keys(source.data["x"][ids]))
        for arm in ARMS:
            folder=out/str(fold)/arm
            model=fit_proxy(folder,data,arm,order,sha_file(note),False)
            fits[f"{fold}/{arm}"]=sha_file(folder/"receipt.json")
            with torch.inference_mode():
                for p in targets:
                    assert seen.isdisjoint(tensor_keys(p.data["x"]))
                    x=build(p,slice(None))
                    value=model(*x.view(slice(None),arm))
                    observed.extend(held_risks(p,x,x.observed-value,arm,fold))
        print("Identical common descriptors and matched extra-slot proxy budget",fold,flush=True)
    x=pd.DataFrame(observed)
    x.to_csv(out/"past_target_risks.csv.gz",index=False,compression=GZIP)
    d=["scope","rate"]
    y=x.groupby(d+["file","arm"]).mse.mean().groupby(level=d+["arm"]).mean().unstack("arm")
    summary=y.assign(extra_gain_pct=100*(1-y.all_observed/y.common_only))
    summary.to_csv(out/"paired_past_summary.csv")
    save_receipt(out,"receipt.json",definition=sha_file(note),fits=fits,updates=len(fits)*480,
                 new_native_denoises=0,new_confirmation_opened=0)
    print(summary.to_string(),flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
