"""Issue one 20-frame physical prediction from a single measured observed window."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file
from band_state import arm_inputs, support_pairs
from episode_data import Support
from fit_band_state import load
from fit_horizon_state import fixed_forecast, save_receipt
from issue_horizon import HorizonIssuer
from issue_numeric_seed import bind
from issue_prospective_band import TIMES
from measured_replay import PIV, observations
from private_state import features
from regime_data import HISTORY
from ridge_data import FOLDS
from run_innovations import read_json
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
DEPLOYABLE = ("band_ordered","full_ordered","band_motion")


class BandIssuer(HorizonIssuer):
    def __init__(self, fold, arm):
        super().__init__(fold, ())
        if arm not in DEPLOYABLE:
            raise ValueError(arm)
        folder = ROOT/"fits/42"
        note = read_json(folder/"receipt.json")
        thresholds = folder/"source_thresholds.csv"
        assert sha_file(thresholds) == note["products"][thresholds.name]
        selected = pd.read_csv(thresholds).query("fold==@fold and selected")
        cutoffs = selected[["band_height","band_width"]].drop_duplicates()
        assert len(cutoffs) == 1
        self.cutoff = None if arm == "full_ordered" else tuple(cutoffs.iloc[0].tolist())
        self.arm = arm
        path = folder/str(fold)/arm
        assert sha_file(path/"receipt.json") == note["fits"][f"{fold}/{arm}"]
        self.corrector = load(path,960)
        self.forecast_weights[arm] = sha_file(path/"step960.pt")
        self.helper = Support()

    @torch.inference_mode()
    def correct(self, x, rate, native, history, center):
        dt = x.new_full((len(x),), rate)
        old, direct, seed = self.prepare(x,dt,native,history,center)
        rows = pd.DataFrame(dict(rate=[rate]*len(x)))
        legal = bind(x,history,native,direct,None,rows,old["features"][:2])
        _, drive, local, _, _, clock = features(legal,x,seed,direct,dt)
        pairs = support_pairs(x,clock,self.helper,self.cutoff)
        delta, _, _ = self.corrector(drive,local,*arm_inputs(pairs,self.arm))
        published = fixed_forecast(direct,seed)
        prediction = published+delta
        assert torch.equal(prediction[:,:,:1],published[:,:,:1]) and prediction.isfinite().all()
        return prediction.cpu()


def audit():
    fold = 0
    system = BandIssuer(fold,"band_ordered")
    pack, identity = observations()
    data = pack["measured_original"]
    parent = PIV/"recenter/issue.json"
    registration = read_json(parent)
    archive = CACHE/registration["cache"]
    assert sha_file(archive) == registration["tensor"] and registration["targets_read"] == 0
    centers = torch.load(archive,map_location="cpu",weights_only=False)
    metadata = ["file","group","boundary","rate"]
    assert data["rows"][metadata].to_dict("records")==[{k:r[k] for k in metadata} for r in centers["rows"]]
    expected = centers["centres"][str(fold)][:,0]
    windows = []
    for rate, part in data["rows"][data["rows"].group.isin(FOLDS[fold])].groupby("rate"):
        i = part.index[:1].tolist()
        x = data["x"][i].cuda().contiguous()
        reference = tuple(t[i].cuda() for t in (data["refs"]["native"],data["refs"][HISTORY],expected))
        check = system.correct(x,int(rate),*reference)
        torch.cuda.synchronize()
        start = perf_counter()
        fresh = system.forecasts(x,int(rate))
        torch.cuda.synchronize()
        issue_time = 1000*(perf_counter()-start)
        start = perf_counter()
        prediction = system.correct(x,int(rate),*fresh)
        torch.cuda.synchronize()
        correction_time = 1000*(perf_counter()-start)
        rms = (prediction-check).square().mean().sqrt().item()
        assert rms < 2e-4, rms
        windows.append(dict(rate=int(rate),file=part.iloc[0].file,rms_m_s=rms,
                            native_and_references_ms=issue_time,corrector_with_support_ms=correction_time))
    output = ROOT/"online"
    output.mkdir(exist_ok=True)
    pd.DataFrame(windows).to_csv(output/"windows.csv",index=False)
    save_receipt(output,"receipt.json",code=sha_file(__file__),observation=identity,reference=sha_file(parent),
                 fold=fold,native_steps=TIMES,trajectories=len(windows),new_native_denoises=4*len(windows),
                 future_values_read=0,new_confirmation_opened=0,weights=system.forecast_weights)
    print(pd.DataFrame(windows).to_string(index=False),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--rate",type=int,choices=(1,2))
    parser.add_argument("--fold",type=int,choices=(0,1,2),default=0)
    parser.add_argument("--arm",choices=DEPLOYABLE,default="band_ordered")
    parser.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    configure()
    torch.set_num_threads(4)
    if args.audit:
        audit()
        return
    if args.input is None or args.output is None or args.rate is None or args.output.exists():
        parser.error("Supply --input, --output and --rate with an unused output path")
    seen = np.load(args.input,allow_pickle=False)
    if seen.shape != (2,20,32,64) or not np.isfinite(seen).all():
        parser.error("Expected finite physical velocities of shape (2,20,32,64)")
    x = torch.as_tensor(seen,device="cuda",dtype=torch.float32).unsqueeze(0)
    system = BandIssuer(args.fold,args.arm)
    y = system.correct(x,args.rate,*system.forecasts(x,args.rate))
    with args.output.open("xb") as out:
        np.save(out,y[0].numpy(),allow_pickle=False)


if __name__ == "__main__":
    main()
