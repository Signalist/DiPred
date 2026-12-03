"""Isolate the mode score from the sign head on recorded physical interventions."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from flow import Native, sha
from .conditional_window_score import timing_rows
from .data import Episodes
from .local_pulse_credit import R, Trajectory
from .local_pulse_credit_score import PulseCorrector, path as legacy_path
from .local_pulse_ranking import TAG
from .local_pulse_ranking_score import (EVAL_SEEDS, PAIRS, build, bundle_path, deployed, estimate,
                                        grouped, outcomes, vectorized_legacy)
from .parent_innovation_denoising_score import gain_difference
from . import local_pulse_ranking_score


def exchange(mode,sign):
    return torch.stack((mode[...,0],sign[...,1]),dim=-1)


def concordance(estimated, target):
    # Include the zero-increment option in each set of pairwise comparisons.
    scores = torch.cat((estimated,estimated.new_zeros(len(estimated),1)),dim=1)
    truth = torch.cat((target,target.new_zeros(len(target),1)),dim=1)
    lhs,rhs = PAIRS
    diff = truth[:,lhs]-truth[:,rhs]
    ordering = scores[:,lhs]-scores[:,rhs]
    wins = (diff*ordering).sign().mul(.5).add(.5)
    emphasis = diff.abs()
    return (wins*emphasis).sum(1)/emphasis.sum(1).clamp_min(1.e-12)


def acceptance(choices):
    """Test the same proposed signed release with rejection based on measured benefit."""
    paired=[]
    keys=["condition","file","origin","t"]
    scores=["mse_now","mse_next","mse_joint"]
    for seed,table in choices.query('scope=="development"').groupby("seed"):
        base=table.query('arm=="none"').set_index(keys)
        for name,d in table.groupby("arm"):
            if name in ("none","oracle"):
                continue
            trial=d.set_index(keys).sort_index()
            prior=base.loc[trial.index,scores]
            for target in ("mse_next","mse_joint"):
                take=trial[target].lt(prior[target])
                rejection=trial[scores].where(take,prior)
                gain=-rejection
                for measure in scores:
                    z=pd.DataFrame({"accepted":gain[measure],"none":-prior[measure],
                                    "field_energy":prior[measure],"take":take.astype(float)})
                    grouped=z.groupby(level=["condition","file"]).mean()
                    result=gain_difference(grouped,"accepted","none")
                    paired.append(dict(seed=seed,arm=name,accept_metric=target,eval_metric=measure,
                                       accepted_pct=100*grouped["take"].groupby(level=0).mean().mean(),**result))
    result=pd.DataFrame(paired)
    result.to_csv(R/f"{TAG}_acceptance_paired.csv",index=False)
    print(result.query('arm=="ranked" and accept_metric==eval_metric').round(5).to_string(index=False),flush=True)


def main():
    torch.set_num_threads(1)
    archive=torch.load(bundle_path(),map_location="cpu")
    assert archive["score_code"]==sha(Path(local_pulse_ranking_score.__file__))
    models={arm:(build(arm,w,"cpu"),w["mean"],w["std"]) for arm,w in archive["arms"].items()}
    models["legacy"]=vectorized_legacy("cpu")
    records,agreement=[],[]
    for seed in EVAL_SEEDS:
        meta,features,_,labels,base,_=grouped(seed,"dev")
        scores={arm:estimate(head,features,mean,std) for arm,(head,mean,std) in models.items()}
        truth=labels["joint"].max(dim=-1).values
        for arm,score in scores.items():
            weighted=concordance(score[...,0],truth)
            agreement.append(meta.assign(arm=arm,weighted_concordance=weighted.numpy()))
        absolute=scores["absolute"]
        ranking=scores["ranked"]
        combined={"none":torch.zeros_like(absolute),"absolute":absolute,"ranked":ranking,
                  "ranked_mode_absolute_sign":exchange(ranking,absolute),
                  "absolute_mode_ranked_sign":exchange(absolute,ranking),
                  "shuffled_mode_absolute_sign":exchange(scores["shuffled"],absolute)}
        records.append(outcomes(meta,labels,base,combined,"development",5))
    table=pd.concat(records,ignore_index=True)
    table.to_csv(R/f"{TAG}_sign_exchange_files.csv.gz",index=False)
    raw=pd.concat(agreement,ignore_index=True)
    mean=raw.groupby(["seed","arm","condition","file"]).weighted_concordance.mean().groupby(
        ["seed","arm","condition"]).mean().groupby(["seed","arm"]).mean().reset_index()
    mean.to_csv(R/f"{TAG}_pair_concordance.csv",index=False)
    out=[]
    for seed,d in table.groupby("seed"):
        for metric in ("mse_next","mse_joint","placement_joint"):
            w=d.groupby(["condition","file","arm"])[metric].mean().unstack("arm")
            for arm in sorted(set(w.columns)-{"none","absolute"}):
                for control in ("none","absolute"):
                    q=(-w).assign(field_energy=w[control])
                    out.append(dict(seed=seed,metric=metric,arm=arm,control=control,
                                    **gain_difference(q,arm,control)))
    summary=pd.DataFrame(out)
    summary.to_csv(R/f"{TAG}_sign_exchange_paired.csv",index=False)
    print(mean.round(4).to_string(index=False),flush=True)
    print(summary.query('metric=="mse_next" and control=="absolute"').round(5).to_string(index=False),flush=True)
    acceptance(pd.read_csv(R/f"{TAG}_choices.csv.gz"))


@torch.inference_mode()
def compare_implementations():
    native=Native()
    data=Episodes("dipred","dev")
    stored=torch.load(legacy_path(42),map_location="cpu")
    specs={"max_abs":{}, "audit_calls":{}}
    run=[]
    for seed in EVAL_SEEDS:
        heads=deployed(native,seed)
        anchor,_,base_bytes=heads["parent"]
        dense,digest,size=heads["legacy"]
        original=PulseCorrector(anchor,stored["arms"]["joint"]).eval()
        starts=data.cases(200,"dev")
        # Same measured prefixes and their own deterministic releases for both implementations.
        seq=data.load([starts[0],starts[len(starts)//2]],0)
        contexts=[model.prepare(seq) for model in (original,dense)]
        states=[seq,seq]
        max_error=0.
        with Trajectory(native) as trace:
            for t in range(0,200,20):
                states=[trace.issue(model,ctx,h,t)[0] for model,ctx,h in zip((original,dense),contexts,states)]
                torch.testing.assert_close(*states,rtol=1.e-5,atol=5.e-7)
                max_error=max(max_error,float((states[0]-states[1]).abs().max()))
            assert trace.calls==160
            specs["audit_calls"][seed]=trace.calls
        specs["max_abs"][seed]=max_error
        original_file_bytes=base_bytes+legacy_path(42).stat().st_size
        implementations={"original":(original,digest,original_file_bytes),"vectorized":(dense,digest,size)}
        values=timing_rows(native,seed,implementations,seq[:1])
        run.append(values)
    result=pd.concat(run,ignore_index=True)
    result.to_csv(R/f"{TAG}_implementation_runtime.csv",index=False)
    (R/f"{TAG}_implementation_audit.json").write_text(json.dumps(specs,indent=2)+"\n")
    print(result.groupby(["seed","arm"]).h200_ms.median().round(3).to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime",action="store_true")
    options=p.parse_args()
    if options.runtime:
        compare_implementations()
    else:
        main()
