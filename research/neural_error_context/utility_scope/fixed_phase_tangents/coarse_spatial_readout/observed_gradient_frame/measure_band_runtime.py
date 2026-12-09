"""Measure paired batch-one costs with the common forecast fields cached."""

from time import perf_counter

import numpy as np
import pandas as pd
import torch

from audit_gradient_probe import packet
from band_readout import ARMS, features
from boundary_data import HALF, load_fold
from fit_dynamic import setup
from fit_matched_simple import SIMPLE, WIDTHS, architecture, normalization, pack
from fit_phase import save, trusted
from issue_band_fit import load
from issue_boundary import prepare
from run_band_fit import BAND
from run_gradient_probe import HERE, PREVIOUS
from stage_refinement_fields import filestamp


def time_call(call):
    start = perf_counter()
    call()
    torch.cuda.synchronize()
    return (perf_counter()-start)*1000


@torch.inference_mode()
def run():
    setup()
    torch.set_num_threads(4)
    mean_std = normalization()
    rng = np.random.default_rng(1021)
    data = []
    for j in (0,1,2):
        measured,_ = load_fold(j)
        original = measured["held"][0]
        row = {k:v[:1] for k,v in packet(original,original["hidden"]).items()}
        aux = HALF/str(j)/"auxiliary"/"outer"
        q,a,s = features(prepare(row,aux))
        h,p,b = pack({"x":row["observed"],"b":row["native"]},mean_std)
        neural = {"fine":BAND/"42"/str(j)/"fine"/"step384.pt",
                  "fine_no_auxiliary":BAND/"42"/str(j)/"fine_no_auxiliary"/"step384.pt",
                  "joint":PREVIOUS/"numerical_refit"/str(j)/"mixed_detail"/"step384.pt"}
        calls = {}
        for name,weight in neural.items():
            direction,key = ARMS[name]
            model = load(weight)
            precomputed = q[key].contiguous()
            calls[name] = lambda m=model, x=precomputed, mode=direction: m(x,a,s,mode)[0]
        for name,width in WIDTHS.items():
            weight = SIMPLE/str(j)/name/"step384.pt"
            scale = trusted(weight.parent,weight.name)["residual_scale"]
            model = architecture(width).eval()
            model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
            calls[name] = lambda m=model, residual_scale=scale: b+residual_scale*m(h,p)
        for call in calls.values():
            for _ in range(8):
                call()
        torch.cuda.synchronize()
        for trial in range(32):
            for arm in rng.permutation(list(calls)):
                data.append(dict(fold=j,trial=trial,arm=arm,cached_head_milliseconds=time_call(calls[arm])))
    result=pd.DataFrame(data)
    root=HERE/"runtime"
    root.mkdir(exist_ok=True)
    result.to_csv(root/"raw.csv",index=False)
    result.groupby("arm").cached_head_milliseconds.quantile([.1,.5,.9]).unstack().to_csv(root/"quantiles.csv")
    save(root, code=filestamp(__file__), device=torch.cuda.get_device_name(), batch=1,
         frame_count=20, timing_scope="cached model forward and residual addition", new_native_denoises=0)
    print(result.groupby("arm").cached_head_milliseconds.quantile([.1,.5,.9]).unstack().to_string())


if __name__ == "__main__":
    run()
