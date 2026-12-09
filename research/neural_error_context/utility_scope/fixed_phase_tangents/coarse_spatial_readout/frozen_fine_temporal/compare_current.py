"""Compare the temporal arms to archived baselines on exactly matched held leads."""

import pandas as pd

from fit_phase import save, trusted
from run_band_fit import BAND
from run_temporal import ANCHOR_NAME, HERE, MODELS, OUT
from score_innovation_assay import files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

FINAL=HERE/"comparison"
BASIS=BAND.parent/"matched_simple_extended"


def run():
    root=OUT/"replication"
    issued=trusted(root,"physical_leads.csv.gz")
    baseline=trusted(BASIS,"physical_leads.csv.gz")
    frames=pd.read_csv(root/"physical_leads.csv.gz",low_memory=False).query('checkpoint==384')
    prior=pd.read_csv(BASIS/"physical_leads.csv.gz",low_memory=False).query('checkpoint==2000').copy()
    prior["arm"]=prior.arm+"_2000"
    keys=["scope","fold","group","file","origin","boundary","rate","lead"]
    lead_table=frames.query('arm==@ANCHOR_NAME').drop_duplicates(keys)[keys]
    aligned=prior.merge(lead_table,on=keys,validate="many_to_one")
    assert len(aligned)==len(prior)==2*len(lead_table)
    merged=pd.concat((frames,prior),ignore_index=True)
    absolute, comparisons=[],[]
    metrics=("mse","dynamic","mean_field","lag1","lag4")
    for scope,data in merged.groupby("scope"):
        risk=files(data,["arm"],metrics)
        absolute.append(risk.groupby("arm").mean().reset_index().assign(scope=scope))
        for metric in metrics:
            mat=risk[metric].unstack("arm")
            for arm in (*MODELS,ANCHOR_NAME):
                for ref in (ANCHOR_NAME,"native","history","reference","simple_refit_2000",
                            "simple_capacity_2000","ordinary_ridge","cartesian_signed","convolution"):
                    if ref!=arm and ref in mat and mat[[arm,ref]].notna().all().all():
                        comparisons.append(dict(scope=scope,metric=metric,arm=arm,reference=ref,
                                                **boot(mat[[arm,ref]],gain)))
    FINAL.mkdir(exist_ok=True)
    pd.concat(absolute,ignore_index=True).to_csv(FINAL/"absolute.csv",index=False)
    scores=pd.DataFrame(comparisons)
    scores.to_csv(FINAL/"paired.csv",index=False)
    save(FINAL,code=filestamp(__file__),source=issued["products"]["physical_leads.csv.gz"],
         matched_simple=baseline["products"]["physical_leads.csv.gz"],matched_baseline_leads=len(prior),
         new_native_denoises=0,new_confirmation_opened=0)
    print(scores.query('metric=="mse" and arm=="state_one"')[["scope","reference","effect_pct"]].to_string(index=False))


if __name__=="__main__":
    run()
