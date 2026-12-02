"""Propagate a signed early-window velocity discrepancy through the same frozen denoiser to disjoint later frames."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, sha
from .data import Episodes, ROOT, groups
from .full_residual_denoiser_covariance import ObservedDenoiser, WINDOWS
from .full_residual_matched_age import predict_without_source_donors
from .full_residual_train import atomic_save
from .single_forecast import Forecast
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure


TAG = "full_residual_denoiser_messages"
SIGNALS = ("strong_update", "clean_update", "history", "true_error")


def parts(signal):
    mean = signal.mean(2, keepdim=True).expand_as(signal)
    clock = torch.arange(10, device=signal.device, dtype=signal.dtype) - 4.5
    clock = (clock / clock.square().mean().sqrt())[None, None, :, None, None]
    trend = (signal * clock).mean(2, keepdim=True) * clock
    return mean, trend, signal-mean-trend


@torch.inference_mode(False)
@torch.enable_grad()
def transmit(clean, noisy, std, directions):
    # Each source cotangent occupies only physical frames 1..10 of this one future block.
    # Scaling the physical discrepancy by the native units sets an input metric; the mechanism
    # is tested against a direct time transfer with identical source information.
    outputs = []
    for idx, signal in enumerate(directions):
        source = torch.cat((signal / std, torch.zeros_like(signal)), 2)
        gradient = torch.autograd.grad(clean, noisy, source, retain_graph=idx+1<len(directions))[0]
        outputs.append((gradient[:, :, 10:] * std).detach())
    return outputs


def direct(signal):
    drift, trend, rest = parts(signal)
    # Opposite and same time order span even and odd parts of the available early waveform.
    return [drift, trend, rest, rest.flip(2), signal.roll(2, -1), signal.roll(-2, -1)]


def measurements(data, seed):
    model = Forecast()
    native = model.gain.path.native.native
    draw = IssuedDraw(native)
    model.gain.path.native = draw
    original = native.net.net
    trace = ObservedDenoiser(original, 33)
    native.net.net = trace
    raw_calls = []
    handle = original.register_forward_pre_hook(lambda net,args: raw_calls.append(int(args[1][0])))
    rows, grams, per_vjp = [], [], []
    count = 0
    started = perf_counter()
    cases = data.cases(200, "fit", seed)
    peak = 0
    try:
        for batch in groups(cases, 4):
            assert len(batch)==4 and len({r["file"] for r in batch})==1 and len({r["start"] for r in batch})==4
            swap = torch.tensor([2,3,0,1],device="cuda")
            seq = data.load(batch,200)
            x = seq[:, :, :20].contiguous()
            trace.window = 1
            trace.labels.clear()
            raw_calls.clear()
            def observe(t, h, p):
                nonlocal peak
                window = 1+t//20
                assert trace.window==window
                trace.window += 1
                if window not in WINDOWS:
                    return
                noisy, clean = trace.trace
                trace.trace = None
                b = draw.field
                early = slice(0,10)
                late = slice(10,20)
                stage = clean.detach()*native.std+native.mean
                y = seq[:, :, 20*window:20*(window+1)]
                e = y-p
                fields = {"strong_update":p[:,:,early]-b[:,:,early],
                          "clean_update":p[:,:,early]-stage[:,:,early],
                          "history":h[:,:,-10:]-p[:,:,early], "true_error":e[:,:,early]}
                components = {key:parts(v) for key,v in fields.items()}
                cotangents = []
                for key in SIGNALS:
                    for block in components[key]:
                        cotangents.extend([block, block[swap]])
                torch.cuda.synchronize()
                start = perf_counter()
                derivatives = transmit(clean,noisy,native.std,cotangents)
                torch.cuda.synchronize()
                per_vjp.append((perf_counter()-start)/len(cotangents))
                peak = max(peak,torch.cuda.max_memory_allocated())
                # The part assigned to a mean or wave here is measured only over the late ten frames.
                base = [p[:,:,late]-x.mean(2,keepdim=True), b[:,:,late]-p[:,:,late], p[:,:,early]-p[:,:,late],
                        b[:,:,early]-b[:,:,late], h[:,:,-10:]-p[:,:,late]]
                for ki,key in enumerate(SIGNALS):
                    matched = derivatives[6*ki:6*(ki+1):2]
                    other = [v[swap] for v in derivatives[6*ki+1:6*(ki+1):2]]
                    fields_all = base + direct(fields[key]) + matched + other + [v[swap] for v in matched] + [e[:,:,late]]
                    all_fields = torch.stack(fields_all,1).double()
                    mean = all_fields.mean(3,keepdim=True)
                    for kind,z in (("mean",mean),("wave",all_fields-mean)):
                        flat = z.flatten(2)
                        gram = (flat@flat.mT)/flat.size(2)
                        grams.append(gram.cpu().numpy())
                        for r,err in zip(batch,e.double().square().mean((1,2,3,4)).tolist()):
                            rows.append(dict(file=r["file"],condition=r["re"],origin=r["start"],window=window,
                                             signal=key,component=kind,mse_full_window=err))
            predict_without_source_donors(model,x,10,batch,observe)
            assert raw_calls==trace.labels==[99,66,33,0]*10
            count+=len(batch)*len(raw_calls)
    finally:
        handle.remove()
        native.net.net=original
    audit=dict(seed=seed,windows=WINDOWS,code_sha=sha(Path(__file__)),native_sha=sha(CHECKPOINT),
               cases=len(cases),source_native_calls=count,seconds=perf_counter()-started,
               cotangents_per_inspected_draw=len(SIGNALS)*6,median_ms_one_vjp_batch4=1000*float(np.median(per_vjp)),
               peak_collection_mib=peak/2**20)
    return pd.DataFrame(rows), np.concatenate(grams), audit


BASE = list(range(5))
DIRECT = list(range(5,11))
MATCH = [11,12,13]
OTHER = [14,15,16]
WRONG = [17,18,19]
ARMS = dict(base=BASE, direct=BASE+DIRECT, derivative=BASE+MATCH, combined=BASE+DIRECT+MATCH,
            mean_message=BASE+DIRECT+MATCH[:1], changing_message=BASE+DIRECT+MATCH[1:],
            other_jacobian=BASE+DIRECT+OTHER, wrong_origin=BASE+DIRECT+WRONG)


def fit(gram, ids):
    m = gram[np.ix_(ids,ids)]
    diag = m.diagonal().clip(min=1e-25)
    scale = np.sqrt(diag)
    normalized = m/scale[:,None]/scale[None,:]
    return np.linalg.solve(normalized+.04*np.eye(len(ids)), gram[ids,-1]/scale)/scale


def score(table, grams):
    held = sorted(table.condition.unique())[2::3]
    table = table.assign(role=np.where(table.condition.isin(held),"held","fit"))
    rows, weights = [], {}
    # Fit independent responses at W2 and later using only the seven source Re.
    for (signal, component, stage), part in table.groupby(["signal","component",table.window.clip(upper=5)]):
        fit_part = part[part.role=="fit"]
        w = 1 / (fit_part.groupby("condition").file.transform("nunique") * fit_part.groupby("file").file.transform("size"))
        moments = np.average(grams[fit_part.index], axis=0, weights=w)
        for arm,ids in ARMS.items():
            coef = fit(moments,ids)
            weights[signal,component,stage,arm]=coef
            g = grams[part.index]
            # Divide by two because only ten of the twenty physical frames receive a correction.
            gain = (2*g[:,ids,-1]@coef - np.einsum("i,nij,j->n",coef,g[:,ids][:,:,ids],coef))*.5
            rows.append(part.assign(arm=arm,gain=gain))
    d = pd.concat(rows,ignore_index=True)
    out = []
    keys = ["role","signal","component","arm"]
    for label, sub in [("W2,5,9",d)] + [(f"W{j}",d[d.window==j]) for j in WINDOWS]:
        re = sub.groupby(keys+["condition","file"])[["gain","mse_full_window"]].mean().groupby(keys+["condition"]).mean()
        eq = re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
        s = pd.concat((re,eq)).reset_index()
        out.append(s.assign(period=label,gain_pct=100*s.gain/s.mse_full_window))
    return d, pd.concat(out,ignore_index=True), weights


def main(seeds):
    data = Episodes("dipred","fit")
    for seed in seeds:
        table,grams,audit = measurements(data,seed)
        assert len(table)==len(grams) and np.isfinite(grams).all()
        d,s,w = score(table,grams)
        result = ROOT/"results"
        tag = f"{TAG}_s{seed}"
        d.to_csv(result/(tag+"_records.csv.gz"),index=False)
        s.to_csv(result/(tag+"_summary.csv"),index=False)
        atomic_save(dict(audit=audit,weights=w),ROOT/"weights"/(tag+".pt"))
        (result/(tag+"_audit.json")).write_text(json.dumps(audit,indent=2)+"\n")
        print(seed,s.query('role=="held" and condition=="equal_Re" and period=="W2,5,9"').pivot(
              index=["component","arm"],columns="signal",values="gain_pct").round(3).to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,nargs="+",default=[42,7])
    args=p.parse_args()
    configure("cuda")
    main(args.seeds)
