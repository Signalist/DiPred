"""Replay neural fine bands and measure the cached-input model latency."""

import argparse
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from audit_gradient_probe import packet
from band_readout import ARMS, features
from boundary_data import HALF, load_fold
from fit_dynamic import setup
from fit_phase import save, trusted
from issue_band_fit import issue, load
from issue_boundary import prepare
from run_band_fit import BAND
from run_gradient_probe import HERE, TRANSFER, archive
from stage_refinement_fields import filestamp


def latency(ready, model, key):
    q,a,s = ready
    mode, name = ARMS[key]
    fields = [q[name][:1].contiguous(), a[:1].contiguous(), s[:1].contiguous()]
    for _ in range(10):
        model(*fields, mode)
    torch.cuda.synchronize()
    results = []
    for i in range(25):
        t = perf_counter()
        model(*fields, mode)
        torch.cuda.synchronize()
        results.append((perf_counter()-t) * 1e3)
    return results


@torch.inference_mode()
def run(seeds):
    setup()
    torch.set_num_threads(4)
    meta = trusted(TRANSFER,"registration.csv")
    inputs = torch.load(archive(meta,"packet_file","packet_sha256"),map_location="cpu",weights_only=True)
    diff, times = [], []
    for j in (0,1,2):
        m,_ = load_fold(j)
        measured = m["held"][0]
        panels = {"measured_original":packet(measured,measured["hidden"])}
        for tag,rec in inputs.items():
            fold,scope = tag.split("/")
            if int(fold) == j:
                panels[scope] = packet(rec,rec["direct"])
        head = HALF / str(j) / "auxiliary" / "outer"
        pilot = {k:v[:1] for k,v in panels["measured_original"].items()}
        ready = features(prepare(pilot,head))
        for seed in seeds:
            root = BAND / str(seed) / str(j)
            stamp = trusted(root,"mixed_order.csv")
            stored = torch.load(archive(stamp,"issue","issue_sha256"),map_location="cpu",weights_only=True)
            arms = list(ARMS) if seed !=42 else ["fine","fine_no_auxiliary"]
            for arm in arms:
                model = load(root/arm/"step384.pt")
                if seed == 42:
                    for trial,value in enumerate(latency(ready,model,arm)):
                        times.append(dict(fold=j,arm=arm,trial=trial,cached_input_ms=value))
                for scope, fields in panels.items():
                    result = issue(fields,head,model,arm)
                    prior = stored[scope][384][arm]
                    torch.testing.assert_close(result,prior,atol=6e-7,rtol=4e-6)
                    diff.append(dict(fold=j,seed=seed,arm=arm,scope=scope,windows=len(result),
                                     maximum_difference=(result-prior).abs().max().item()))
    report = pd.DataFrame(diff)
    name = "audit_" + "_".join(map(str,seeds))
    dest = BAND / name
    dest.mkdir(exist_ok=True)
    report.to_csv(dest/"replay.csv",index=False)
    if times:
        t = pd.DataFrame(times)
        assert np.isfinite(t.cached_input_ms).all()
        t.to_csv(dest/"timing.csv",index=False)
    save(dest, code=filestamp(__file__), issuer=filestamp(HERE/"issue_band_fit.py"),
         seeds=seeds, maximum_difference=float(report.maximum_difference.max()),
         reproduced_leads=int(report.windows.sum())*20,
         device=torch.cuda.get_device_name(), new_native_denoises=0, new_confirmation_opened=0)
    print("Reproduced", int(report.windows.sum())*20, "neural lead forecasts.",flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("seeds",nargs="+",type=int)
    run(cli.parse_args().seeds)
