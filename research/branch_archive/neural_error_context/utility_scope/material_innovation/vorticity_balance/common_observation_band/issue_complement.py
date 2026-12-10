"""Issue the neural spatial-remainder forecast from exactly twenty measured frames."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file
from complement_state import lawful_inputs, support
from fit_complement import load
from fit_horizon_state import fixed_forecast, save_receipt
from issue_horizon import HorizonIssuer
from issue_prospective_band import TIMES
from measured_replay import PIV, observations
from regime_data import HISTORY
from ridge_data import FOLDS
from run_innovations import read_json
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
ARM = "high_history"
ROLE = "mixed"
SEEDS = (42,7,109)


class RemainderIssuer(HorizonIssuer):
    def __init__(self, fold, seed):
        super().__init__(fold, ())
        receipt = ROOT/"audit/receipt.json"
        spectrum = ROOT/"audit/source_thresholds.csv"
        assert sha_file(spectrum)==read_json(receipt)["products"][spectrum.name]
        p = pd.read_csv(spectrum).query("fold==@fold and selected")[["band_height","band_width"]].drop_duplicates()
        assert len(p)==1
        self.cutoff = tuple(p.iloc[0].tolist())
        release = ROOT/f"frequency_complement/{seed}"
        note = read_json(release/"receipt.json")
        key = f"{fold}/{ROLE}/{ARM}"
        model = release/key
        assert sha_file(model/"receipt.json")==note["fits"][key]
        self.corrector = load(model,960,self.cutoff)
        self.forecast_weights[ARM] = sha_file(model/"step960.pt")

    @torch.inference_mode()
    def correct(self, x, rate, b, h, center):
        clock = torch.full((len(x),),rate,device=x.device,dtype=torch.long)
        _,direct,seed = self.prepare(x,clock.to(x),b,h,center)
        fields = lawful_inputs(x,b,h,direct,clock,self.cutoff,self.helper)
        change,_ = self.corrector(*support(fields,ARM))
        frozen = fixed_forecast(direct,seed)
        forecast = frozen + change
        assert torch.equal(forecast[:,:,:1],frozen[:,:,:1]) and forecast.isfinite().all()
        return forecast.cpu()


def audit():
    fold,seed=0,42
    model = RemainderIssuer(fold,seed)
    panels,identity = observations()
    panel = panels["measured_original"]
    note = PIV/"recenter/issue.json"
    proof = read_json(note)
    path = CACHE/proof["cache"]
    assert sha_file(path)==proof["tensor"] and proof["targets_read"]==0
    center = torch.load(path,map_location="cpu",weights_only=False)
    columns = ["file","group","boundary","rate"]
    assert panel["rows"][columns].to_dict("records")==[{k:r[k] for k in columns} for r in center["rows"]]
    points = center["centres"][str(fold)][:,0]
    rows = []
    for rate,p in panel["rows"][panel["rows"].group.isin(FOLDS[fold])].groupby("rate"):
        i = p.index[:1].tolist()
        x = panel["x"][i].cuda().contiguous()
        cached = tuple(q[i].cuda() for q in (panel["refs"]["native"],panel["refs"][HISTORY],points))
        expected = model.correct(x,int(rate),*cached)
        torch.cuda.synchronize()
        begin = perf_counter()
        issued = model.forecasts(x,int(rate))
        torch.cuda.synchronize()
        native_ms = 1000*(perf_counter()-begin)
        start = perf_counter()
        actual = model.correct(x,int(rate),*issued)
        torch.cuda.synchronize()
        tail_ms = 1000*(perf_counter()-start)
        err = (actual-expected).square().mean().sqrt().item()
        assert err < 2e-4,err
        rows.append(dict(rate=int(rate),file=p.iloc[0].file,rms_m_s=err,
                         one_native_and_references_ms=native_ms,correction_ms=tail_ms))
    out = ROOT/"frequency_complement/online"
    out.mkdir(exist_ok=True)
    info = pd.DataFrame(rows)
    info.to_csv(out/"windows.csv",index=False)
    save_receipt(out,"receipt.json",code=sha_file(__file__),observations=identity,center_issue=sha_file(note),
                 weights=model.forecast_weights,fold=fold,seed=seed,native_steps=TIMES,inputs=len(rows),
                 new_native_denoises=4*len(rows),future_values_read=0,new_confirmation_opened=0)
    print(info.to_string(index=False),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--rate",type=int,choices=(1,2))
    parser.add_argument("--seed",type=int,choices=SEEDS,default=42)
    parser.add_argument("--fold",type=int,choices=(0,1,2),default=0)
    parser.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    if args.audit:
        audit()
        return
    if args.input is None or args.output is None or args.rate is None or args.output.exists():
        parser.error("Supply a real observed sequence, cadence, and unused output path")
    observed = np.load(args.input,allow_pickle=False)
    if observed.shape!=(2,20,32,64) or not np.isfinite(observed).all():
        parser.error("Expected a finite (2,20,32,64) velocity field")
    x = torch.as_tensor(observed,device="cuda",dtype=torch.float32).unsqueeze(0)
    model = RemainderIssuer(args.fold,args.seed)
    y = model.correct(x,args.rate,*model.forecasts(x,args.rate))
    with args.output.open("xb") as f:
        np.save(f,y[0].numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
