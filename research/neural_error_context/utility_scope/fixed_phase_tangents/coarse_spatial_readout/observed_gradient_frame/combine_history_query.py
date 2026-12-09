"""Aggregate the matched history-anchor comparisons over three seeds."""

import pandas as pd

from fit_history_query import DESTINATION, VARIANTS
from fit_phase import GZIP, save, trusted
from plot_gradient_probe import LABELS, render
from run_gradient_probe import HERE
from score_innovation_assay import METRICS, files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

REPEAT = HERE/"history_repeat"
SEEDS = (42,7,109)


def run():
    records=[]
    ids=[]
    for seed in SEEDS:
        p=DESTINATION if seed==42 else REPEAT/str(seed)
        note=trusted(p,"physical_leads.csv.gz")
        assert note["seed"]==seed
        records.append(pd.read_csv(p/"physical_leads.csv.gz",low_memory=False))
        ids.append(filestamp(p/"receipt.json"))
    data=pd.concat(records,ignore_index=True)
    unique=["scope","file","group","fold","boundary","rate","lead","arm","checkpoint","seed"]
    assert not data.duplicated(unique).any()
    home=REPEAT/"replication"
    home.mkdir(exist_ok=True)
    results,absolute=[],[]
    for (scope,checkpoint), group in data.groupby(["scope","checkpoint"]):
        arms=("frozen_history","history_fine","fine_no_auxiliary","reference","native","cartesian_signed")
        for seed,table in [(0,group),*((s,g) for s,g in group.groupby("seed"))]:
            values=files(table,["arm"],METRICS)
            absolute.append(values.groupby("arm").mean().reset_index().assign(scope=scope,checkpoint=checkpoint,seed=seed))
            for metric in METRICS[:-1]:
                risk=values[metric].unstack("arm")
                for a in VARIANTS:
                    for b in arms:
                        if a!=b:
                            results.append(dict(scope=scope,checkpoint=checkpoint,seed=seed,metric=metric,
                                                arm=a,reference=b,**boot(risk[[a,b]],gain)))
    scores=pd.DataFrame(results)
    scores.to_csv(home/"paired.csv",index=False)
    pd.concat(absolute,ignore_index=True).to_csv(home/"absolute.csv",index=False)
    data.to_csv(home/"physical_leads.csv.gz",index=False,compression=GZIP)
    save(home, code=filestamp(__file__), sources=ids, seeds=SEEDS,
         new_native_denoises=0,new_confirmation_opened=0)
    labels={a:LABELS[a] for a in ("native","reference","cartesian_signed")}
    labels.update(frozen_history=("Frozen history","#6e7570"),history_fine=("History fine","#3786b8"),
                  history_native_fine=("History + Native fine","#d34932"))
    render(home,home/"figures",labels,384)
    print(scores.query('seed==0 and checkpoint==384 and reference=="history_fine" and metric in ["mse","first","early5","late5","dynamic","lag1","lag4"]')[
        ["scope","metric","effect_pct","file_lo","file_hi"]].to_string(index=False))


if __name__=="__main__":
    run()
