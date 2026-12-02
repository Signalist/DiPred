"""Score natural forecasts and antithetic responses after paired history training."""
import argparse
import json

import pandas as pd

from flow import Native
from .contrast_history_score import probe
from .data import Episodes
from .history_perturbation_score import aggregate, probe_summary, runtime, score, summarize
from .output_residual_score import model_for as full_control
from .paired_history_training import ARMS, LEARNERS, R, TAG, trained
from .parent_innovation_denoising_score import gain_difference


def model_for(native,seed,arm,last=False,tag=TAG):
    if arm in ARMS:
        assert tag==TAG
        return trained(native,seed,arm,last)
    return full_control(native,arm,seed,"normal")


def summarize_pairs(rows):
    columns=["center_mse","half_response","raw_half_response","nominal_mse","compensation"]
    indices=pd.concat((rows.assign(pulse_at="all"),rows.assign(pulse_at=rows.t.astype(str))))
    values=[]
    for keys,g in indices.groupby(["seed","role","learner","intervention","pulse_at"]):
        table=aggregate(g,columns)
        for re,v in [("equal_Re",table.mean()),*table.iterrows()]:
            values.append(dict(zip(("seed","role","learner","intervention","pulse_at"),keys),
                               condition=re,response_removed_pct=100*(1-v.half_response/v.raw_half_response),
                               pair_mse=v.center_mse+v.half_response,**v.to_dict()))
    pd.DataFrame(values).to_csv(R/f"{TAG}_pair_summary.csv",index=False)

    out=[]
    for (role,name,t),g in indices.groupby(["role","intervention","pulse_at"]):
        for seed in [*sorted(g.seed.unique()),"combined"]:
            h=g if seed=="combined" else g[g.seed.eq(seed)]
            h=h.assign(pair_mse=h.center_mse+h.half_response)
            means=h.groupby(["condition","file","learner"])[["center_mse","half_response","nominal_mse","pair_mse"]].mean()
            for control in ("reversed","paired","field"):
                baseline=means.xs(control,level="learner")
                candidate=means.xs("contrast",level="learner")
                for quantity in ("half_response","center_mse","pair_mse"):
                    x=pd.DataFrame(dict(candidate=-candidate[quantity],control=-baseline[quantity],
                                        field_energy=baseline["nominal_mse"]))
                    stats=gain_difference(x,"candidate","control")
                    out.append(dict(seed=seed,role=role,intervention=name,pulse_at=t,control=control,
                                    measure=quantity,**stats))
    plot=pd.DataFrame(out)
    plot.to_csv(R/f"{TAG}_pair_delta.csv",index=False)
    print(plot.query('seed=="combined" and role=="dev" and pulse_at=="all" and intervention=="contrast"')
          .round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("score","summary","runtime","probe"))
    p.add_argument("--seeds",type=int,nargs="+",default=(42,))
    a=p.parse_args()
    if a.task=="summary":
        summarize(a.seeds,TAG,LEARNERS,model_for)
        raise SystemExit
    native=Native()
    dev=Episodes("dipred","dev")
    if a.task=="probe":
        outputs,metadata,pairs=[],[],[]
        for role in ("dev","fit"):
            dataset=dev if role=="dev" else Episodes("dipred","fit")
            for seed in a.seeds:
                d,b=probe(native,dataset,seed,role,LEARNERS,model_for,pairs)
                outputs.extend(d)
                metadata.append(b)
        frame=pd.DataFrame(outputs)
        frame.to_csv(R/f"{TAG}_probe_files.csv.gz",index=False)
        (R/f"{TAG}_probe_budget.json").write_text(json.dumps(metadata,indent=2)+"\n")
        probe_summary(frame,TAG,"contrast",("reversed","paired","field"),("contrast","reversed","own"))
        table=pd.DataFrame(pairs)
        table.to_csv(R/f"{TAG}_pair_files.csv.gz",index=False)
        summarize_pairs(table)
    else:
        for seed in a.seeds:
            {"score":score,"runtime":runtime}[a.task](native,dev,seed,TAG,LEARNERS,model_for)
