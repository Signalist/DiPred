"""Test whole-residual parity at a fixed native forecast without changing the learned head."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .data import Episodes, groups
from .full_residual import FullResidual, weights
from .local_pulse_credit import Trajectory
from .parent_innovation_denoising_score import gain_difference
from .reflection_residual_readout import FRAMES, R, reflection
from .reflection_residual_readout_score import matched
from .transport_split_score import METRICS, PULSES, measurements

TAG = "reflection_residual_projection"
MODES = ("original", "physical_full", "physical_full_matched", "physical_wave_matched", "scalar_wave_matched")
AXES = (1,2,3,4)


def physical_output(model, context, h, raw, t, mode):
    a, b = model(context, reflection(h,mode), reflection(raw,mode), t)
    return reflection(a+b, mode)


def oscillating(field):
    return field-field.mean(2, keepdim=True)


@torch.inference_mode()
def run(native, dev, seed):
    path = weights(32, "temporal", "direct", seed, "issued")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    assert saved["backbone_sha256"]==sha(CHECKPOINT)
    assert saved["config"]["architecture"]=="issued"
    model = FullResidual(32,"temporal",architecture="issued").cuda().eval()
    model.load_state_dict(saved["model"])
    cases = dev.cases(200,"dev")
    rows, geometry = [], []
    with Trajectory(native) as trace:
        for batch in groups(cases,4):
            truth = dev.load(batch,200)
            prefix = truth[:, :, :FRAMES].contiguous()
            ctx = model.prepare(prefix)
            coordinates = {name: model.prepare(reflection(prefix,name)) for name in ("physical","scalar")}
            many = model.prepare(prefix.repeat(len(MODES),1,1,1,1))
            h = prefix
            for t in range(0,200,FRAMES):
                if t not in PULSES:
                    h,_ = trace.issue(model,ctx,h,t)
                    continue
                trace.stages.clear()
                raw,a,b = model.issue(native,ctx,h,t)
                assert trace.stages==[99,66,33,0]
                original = a+b
                projected = {name: .5*(original+physical_output(model,xy,h,raw,t,name))
                             for name,xy in coordinates.items()}
                physical, scalar = projected["physical"], projected["scalar"]
                mean = original.mean(2,keepdim=True)
                waveform = oscillating(original)
                offsets = (original,physical,matched(physical,original),
                           mean+matched(oscillating(physical),waveform),
                           mean+matched(oscillating(scalar),waveform))
                for edit in offsets[-2:]:
                    torch.testing.assert_close(edit.mean(2,keepdim=True),mean,atol=1.e-7,rtol=1.e-6)
                    torch.testing.assert_close(oscillating(edit).square().mean(AXES),waveform.square().mean(AXES),
                                               atol=1.e-8,rtol=1.e-5)
                outputs = [(raw+a+b).contiguous(), *((raw+delta).contiguous() for delta in offsets[1:])]
                following,_ = trace.issue(model,many,torch.cat(outputs),t+FRAMES)
                real = truth[:, :, t+FRAMES:t+2*FRAMES]
                next_real = truth[:, :, t+2*FRAMES:t+3*FRAMES]
                identifiers = [dict(seed=seed,file=r["file"],condition=r["re"],origin=r["start"],t=t) for r in batch]
                columns = tuple(f"{stage}_{kind}" for stage in ("current","next") for kind in METRICS)
                for name,here,next_field in zip(MODES,outputs,following.split(len(batch))):
                    measure = torch.cat((measurements(here,real),measurements(next_field,next_real)),dim=1)
                    rows.extend(dict(**key,arm=name,**dict(zip(columns,v))) for key,v in zip(identifiers,measure.tolist()))
                delta = original-physical
                values = (original.square().mean(AXES), delta.square().mean(AXES), waveform.square().mean(AXES),
                          oscillating(delta).square().mean(AXES))
                for key,v in zip(identifiers,torch.stack(values,dim=1).tolist()):
                    geometry.append(dict(**key,energy=v[0],removed_energy=v[1],wave_energy=v[2],removed_wave_energy=v[3]))
                h = outputs[0]
        assert trace.calls==len(cases)*4*(10+len(PULSES)*len(MODES))
    table = pd.DataFrame(rows)
    table.to_csv(R/f"{TAG}_{seed}_files.csv.gz",index=False)
    pd.DataFrame(geometry).to_csv(R/f"{TAG}_{seed}_geometry.csv",index=False)
    contrasts = []
    for scope, part in [("all",table),*table.groupby("t")]:
        for metric in columns:
            value = part.groupby(["condition","file","arm"])[metric].mean().unstack()
            for arm in MODES[1:]:
                paired = gain_difference((-value).assign(field_energy=value.original),arm,"original")
                contrasts.append(dict(seed=seed,scope=scope,metric=metric,arm=arm,control="original",**paired))
    report = pd.DataFrame(contrasts)
    report.to_csv(R/f"{TAG}_{seed}_paired.csv",index=False)
    budget = dict(seed=seed,code=sha(Path(__file__)),backbone=sha(CHECKPOINT),weights=sha(path),mode=MODES,
                  validation_cases=len(cases),sample_denoiser_calls=trace.calls)
    (R/f"{TAG}_{seed}_budget.json").write_text(json.dumps(budget,indent=2)+"\n")
    print(report.query('scope=="all"').round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    run(Native(),Episodes("dipred","dev"),args.seed)
