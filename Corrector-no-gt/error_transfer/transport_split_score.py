"""Compare autonomous rollouts and change only the registration cues in a fixed model."""
import argparse
import json

import pandas as pd
import torch

from flow import Native
from .conditional_window_score import BATCH
from .data import Episodes, groups
from .delayed_history_score import controls
from .history_perturbation_score import runtime, score, summarize
from .local_pulse_credit import Trajectory
from .parent_innovation_denoising_score import gain_difference
from .transport_split_corrector import ARMS, FRAMES, LEARNERS, R, TAG, model_for, observed_fields

PULSES = (20,80,160)
MODES = ("ordered","shuffled","mean_cues","empty_cues","no_branch")
METRICS = ("mse","four_frame_mse")
AXES = (1,2,3,4)


def measurements(p,y):
    e = p-y
    diff = e[:,:,4:]-e[:,:,:-4]
    return torch.stack((e.square().mean(AXES),diff.square().mean(AXES)),1)


@torch.inference_mode()
def probe(native, dev, seed):
    model, meta = model_for(native,seed,"ordered",last=True)
    cases = dev.cases(200,"dev")
    rows, geometry = [], []
    with Trajectory(native) as trace:
        for batch in groups(cases,BATCH):
            truth = dev.load(batch,200)
            prefix = truth[:,:,:FRAMES].contiguous()
            h = prefix
            ctx = model.prepare(prefix)
            repeats = model.prepare(prefix.repeat(len(MODES),1,1,1,1))
            unit = ctx[0][1]
            keys = [dict(seed=seed,file=c["file"],condition=c["re"],origin=c["start"]) for c in batch]
            for t in range(0,200,FRAMES):
                if t not in PULSES:
                    h,_ = trace.issue(model,ctx,h,t)
                    continue
                trace.stages.clear()
                raw,a,b = model.core.issue(native,ctx[0],h,t)
                assert trace.stages==[99,66,33,0]
                features = model.context_fields(ctx,h,raw,a,b)
                decomposition = observed_fields(raw,h,unit,"ordered")
                common,cues = decomposition[:,:4],decomposition[:,4:]
                variants = [cues,cues.index_select(2,model.order),cues.mean(2,keepdim=True).expand_as(cues),
                            torch.zeros_like(cues)]
                corrections = [model.decode(ctx,features,torch.cat((common,item),1)) for item in variants]
                corrections.append(torch.zeros_like(raw))
                releases = [(raw+a+(b+c)).contiguous() for c in corrections]
                follow,_ = trace.issue(model,repeats,torch.cat(releases).contiguous(),t+FRAMES)
                keep = corrections[0]
                err1 = cues[:,2:4].square().mean(AXES)
                err4 = cues[:,6:8].square().mean(AXES)
                base1 = common[:,:2].square().mean(AXES)
                base4 = common[:,2:].square().mean(AXES)
                adjacent = (keep-keep.mean(2,keepdim=True)).square().mean(AXES)
                signals = torch.stack((base1,base4,err1,err4,keep.square().mean(AXES), adjacent),1)
                for key,v in zip(keys,signals.cpu().tolist()):
                    geometry.append(dict(**key,t=t,**dict(zip(("one_lag_msq","four_lag_msq",
                        "one_lag_remainder_msq","four_lag_remainder_msq","branch_msq","branch_wave_msq"),v))))
                y = truth[:,:,t+FRAMES:t+2*FRAMES]
                y2 = truth[:,:,t+2*FRAMES:t+3*FRAMES]
                for scope,batch_out,target in (("current",releases,y),("next",follow.split(len(batch)),y2)):
                    for mode,output in zip(MODES,batch_out):
                        error = measurements(output,target)
                        shift = (output-batch_out[0]).square().mean(AXES)
                        stats = torch.cat((error,shift[:,None]),1)
                        for key,values in zip(keys,stats.cpu().tolist()):
                            rows.append(dict(**key,t=t,scope=scope,mode=mode,
                                             **dict(zip((*METRICS,"change_msq"),values))))
                h = releases[0]
        expected = len(cases)*4*(200//FRAMES+len(PULSES)*len(MODES))
        assert trace.calls==expected
    budget = dict(seed=seed,case_count=len(cases),t=PULSES,modes=MODES,checkpoint=meta["sha256"],
                  step=meta["selected"],sample_denoiser_calls=expected,deployment_extra_calls=0)
    (R/f"{TAG}_{seed}_probe_budget.json").write_text(json.dumps(budget,indent=2)+"\n")
    pd.DataFrame(geometry).to_csv(R/f"{TAG}_{seed}_probe_geometry.csv",index=False)
    result = pd.DataFrame(rows)
    result.to_csv(R/f"{TAG}_{seed}_probe_files.csv.gz",index=False)
    sections = pd.concat((result.assign(window="all"),result.assign(window=result.t.astype(str))))
    paired = []
    for (scope,window),table in sections.groupby(["scope","window"]):
        for metric in METRICS:
            grouped = table.groupby(["condition","file","mode"])[metric].mean().unstack("mode")
            for control in MODES[1:]:
                values = (-grouped).assign(field_energy=grouped[control])
                paired.append(dict(seed=seed,scope=scope,window=window,metric=metric,candidate="ordered",
                                   control=control,**gain_difference(values,"ordered",control)))
    frame = pd.DataFrame(paired)
    frame.to_csv(R/f"{TAG}_{seed}_probe_paired.csv",index=False)
    print(frame.query('window=="all"').round(6).to_string(index=False),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("all","score","summary","probe","runtime"))
    p.add_argument("--seeds",nargs="+",type=int,default=(42,))
    args = p.parse_args()
    native,dev = Native(),Episodes("dipred","dev")
    if args.task in ("all","score"):
        for seed in args.seeds:
            score(native,dev,seed,TAG,LEARNERS,model_for)
    if args.task in ("all","summary"):
        summarize(args.seeds,TAG,LEARNERS,model_for)
        controls(native,dev,args.seeds,tag=TAG,arms=ARMS,loader=model_for)
    if args.task in ("all","probe"):
        for seed in args.seeds:
            probe(native,dev,seed)
    if args.task in ("all","runtime"):
        for seed in args.seeds:
            runtime(native,dev,seed,TAG,LEARNERS,model_for)
