"""Closed-loop directional error updates from the issued single-path decoder state."""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import Episodes, ROOT, groups
from .decoder_error_state import DecoderState, DEPTH, asset, contrasts, features_for, perpendicular, prediction
from .inflow_observability import Observer
from .metrics import record
from .refinement_response import seeds_for
from wake_audit.evaluate import configure


POLICIES = ("base", "innovation_dir", "field_delta_dir", "field_pair_dir", "current_dir",
            "initial_dir", "reverse", "blank", "equal_field")
WIDTHS = {"context": 36, "visible": 360, "previous_visible": 360, "field_change": 432,
          "initial": 432, "hidden": 432, "change": 432}


class DecoderForecast(DecoderState):
    def __init__(self, seed, policy, training="zero"):
        super().__init__()
        self.policy = policy
        self.rule = policy if policy not in ("reverse", "blank", "equal_field") else "innovation_dir"
        self.weights = torch.load(asset(seed,training), map_location="cuda")["weights"]
        self.kernels = {}
        active = [] if policy == "base" else [self.rule]
        if policy == "equal_field":
            active.append("field_delta_dir")
        for name in active:
            coeff = self.weights[name]["coef"].double() * self.weights[name]["gain"]
            keys = features_for(name)
            for key, part in zip(keys, coeff.split([WIDTHS[k] for k in keys])):
                if key in ("change", "hidden", "initial"):
                    part = part - self.precise_rows @ (self.precise_rows.T @ part)
                side = 1 if key == "context" else 3
                self.kernels[name, key] = part.T.reshape(2*DEPTH, -1, side, side).float().contiguous()
        y, x = torch.meshgrid(torch.arange(32, device="cuda"), torch.arange(64, device="cuda"), indexing="ij")
        self.grid = torch.stack((torch.ones_like(x), x/63, y/31), 0)

    def readout(self, name, t):
        h, p, b, hidden, last_b, last_hidden = self.fields
        context = [torch.cat((v.mean(2), contrasts(v, self.basis)), 1) for v in (self.x, h, p, b)]
        age = self.grid[:1].new_full((1,32,64), t/(80+t))
        context.append(torch.cat((self.grid,age)).expand(len(p), -1, -1, -1))
        modes = F.conv2d(torch.cat(context, 1), self.kernels[name,"context"])
        for key in features_for(name)[1:]:
            if key == "visible":
                v = b.flatten(1,2)
            elif key == "previous_visible":
                v = last_b.flatten(1,2)
            elif key == "field_change":
                v = self.velocity_change(h,p,b,last_b)
            elif key == "hidden":
                v = hidden
            elif key == "change":
                if self.policy == "blank":
                    continue
                v = hidden - last_hidden
            elif key == "initial":
                v = self.initial
            else:
                raise KeyError(key)
            modes += F.conv2d(v, self.kernels[name,key], padding=1)
        modes = modes.reshape(len(p), 2, DEPTH, 32, 64)
        q = torch.einsum("bckyx,kt->bctyx", modes, self.basis)
        return perpendicular(q, p - p.mean(2, keepdim=True))

    def step(self, t, noise=None):
        p = self.issue(t, noise)
        if not t or self.policy == "base":
            return p, p
        d = self.readout(self.rule, t)
        if self.policy == "reverse":
            # Reflect the physical lead order; restore orthogonality and the
            # reference energy so attenuation cannot explain the comparison.
            alt = perpendicular(d.flip(2), p - p.mean(2, keepdim=True))
        elif self.policy == "equal_field":
            alt = self.readout("field_delta_dir", t)
        else:
            alt = None
        if alt is not None:
            axes = (2, 3, 4)
            scale = d.square().sum(axes, keepdim=True) / alt.square().sum(axes, keepdim=True).clamp_min(1.e-24)
            d = alt * scale.sqrt()
        v = (p + d).contiguous()
        self.base.gain.path.strong.h = v
        return v, p


@torch.inference_mode()
def evaluate(seeds, policies, horizon, noise, training="zero"):
    ds = Episodes("dipred","dev")
    cases = ds.cases(horizon,"dev")
    for seed in seeds:
        for policy in policies:
            model = DecoderForecast(seed,policy,training)
            out = []
            for batch in groups(cases,4):
                s = ds.load(batch,horizon)
                model.begin(s[:,:,:20].contiguous(),horizon)
                for t in range(0,horizon,20):
                    v,p = model.step(t,seeds_for(batch,noise,t))
                    if not v.isfinite().all():
                        raise RuntimeError((seed,policy,t))
                    y = s[:,:,20+t:40+t]
                    record(out,"single_diffusion",seed,"dev",policy,batch,t,v,y)
                    d = v-p
                    cols = torch.stack(((2*d*(y-p)-d.square()).mean((1,2,3,4)),
                                        d.square().mean((1,2,3,4)),
                                        (d*(p-p.mean(2,keepdim=True))).mean((1,2,3,4)),
                                        d.mean(2).abs().amax((1,2,3))),1).cpu().tolist()
                    for row, values in zip(out[-len(batch):], cols):
                        row.update(zip(("direct","energy","parallel_work","max_time_mean"),values))
            df = pd.DataFrame(out)
            tag = "zero" if noise is None else str(noise)
            variant = "" if training=="zero" else "_mixed"
            path = ROOT/"results/matched"/f"decoder_forecast{variant}_dev_{horizon}_s{seed}_{tag}_{policy}.csv.gz"
            df.to_csv(path,index=False)
            means = df[df.t >= 20].groupby(["condition","file"])[["mse","direct"]].mean().groupby("condition").mean().mean()
            print("released",seed,policy,horizon,tag,means.to_dict(),flush=True)


@torch.inference_mode()
def audit(seed):
    ds = Episodes("dipred","dev")
    rows = ds.cases(200,"dev")[:3]
    x = ds.load(rows,200)[:,:,:20].contiguous()
    idx = torch.arange(2048,device=x.device)
    results = {}
    for noise in (None, 37):
        model = DecoderForecast(seed,"innovation_dir")
        vanilla = Observer()
        vanilla.gain.begin(x,60,"ordered")
        model.begin(x,60)
        checks = []
        for t in (0,20,40):
            samples = seeds_for(rows,noise,t)
            same_h = model.base.gain.path.strong.h
            p = model.issue(t,samples)
            ref, _ = vanilla.gain.path.native.draw(same_h,samples)
            native_diff = float((model.base.gain.path.native.field-ref).abs().max())
            if native_diff != 0:
                raise RuntimeError(("hook changed native forecast",native_diff))
            v,f = vanilla.gain.predict(t,samples,"full")
            v = vanilla.gain.release(t,v,f,"speed_lead",vanilla.w,"full")
            if not t:
                torch.testing.assert_close(p,v,rtol=1.e-5,atol=1.e-6)
                continue
            d = model.readout("innovation_dir",t)
            z = model.design(t,idx,set(features_for("innovation_dir")))
            exact = prediction(z,"innovation_dir",model.weights,model.basis,p-p.mean(2,keepdim=True))
            rel = float((d-exact).norm()/exact.norm().clamp_min(1.e-16))
            null = z["change"].double()
            leakage = float((null@model.precise_rows).norm()/null.norm().clamp_min(1.e-20))
            checks.append(dict(relative_fused_error=rel,omitted_leakage=leakage,
                               unmodified_base_delta=float((v-p).abs().max()),native_same_input_delta=native_diff,calls_per_trajectory=model.calls))
            if rel > .005 or leakage > 1.e-6 or float((v-p).abs().max()) > 1.e-5:
                raise RuntimeError(checks[-1])
        results["zero" if noise is None else str(noise)] = checks
    (ROOT/"results/decoder_forecast_invariants.json").write_text(json.dumps(results,indent=2)+"\n")
    print(results,flush=True)


@torch.inference_mode()
def timing(seed):
    ds = Episodes("dipred","dev")
    x = ds.load(ds.cases(200,"dev")[:1],200)[:,:,:20].contiguous()
    results = []
    for name in ("base","innovation_dir","field_delta_dir"):
        model = Observer() if name == "base" else DecoderForecast(seed,name)
        def release():
            if name != "base":
                model.begin(x,200)
                for t in range(0,200,20):
                    model.step(t)
            else:
                model.gain.begin(x,200,"ordered")
                for t in range(0,200,20):
                    p,f = model.gain.predict(t,None,"full")
                    model.gain.release(t,p,f,"speed_lead",model.w,"full")
        for _ in range(3):
            release()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        values = []
        for _ in range(15):
            tic = time.perf_counter()
            release()
            torch.cuda.synchronize()
            values.append(1000*(time.perf_counter()-tic))
        parameters = 0 if name=="base" else sum(v.numel() for v in model.kernels.values())
        results.append(dict(arm=name,median_ms=np.median(values),p90_ms=np.quantile(values,.9),
                            peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                            learned_coefficients=parameters,kernel_bytes=4*parameters,denoiser_calls=40))
        del model
    pd.DataFrame(results).to_csv(ROOT/"results/decoder_forecast_cost.csv",index=False)
    print(results,flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=("score","audit","cost"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42,7])
    ap.add_argument("--policies", nargs="+", choices=POLICIES, default=list(POLICIES))
    ap.add_argument("--horizon", type=int, default=200)
    ap.add_argument("--noise-seed", type=int)
    ap.add_argument("--training", choices=("mixed","zero"),default="zero")
    args = ap.parse_args()
    configure("cuda")
    if args.task == "score":
        evaluate(args.seeds,args.policies,args.horizon,args.noise_seed,args.training)
    elif args.task == "audit":
        audit(args.seeds[0])
    else:
        timing(args.seeds[0])
