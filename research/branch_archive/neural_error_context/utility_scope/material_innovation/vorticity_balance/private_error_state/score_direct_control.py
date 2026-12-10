"""Score learned private states against query-by-query direct encoding at matched capacity."""

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from fit_direct_control import OUT as DIRECT
from fit_horizon_state import save_receipt
from fit_measured_scope import SEEDS,STEPS
from fit_private import OUT as PRIVATE
from physical_scores import fit_scores
from score_components import checked
from score_external import GZIP
from score_horizon import interval_raw
from score_private import KEYS, LABELS, common_times, compare_prior

ARM="immediate_query"
PAIRS=(("recurrent_seed",ARM),("parallel_seed",ARM),(ARM,"joint_by_rate_lead"),
       (ARM,"fixed_motion"),(ARM,"native"),(ARM,"simple_refit"),(ARM,"ordinary_ridge"))
DISPLAY=dict(LABELS,immediate_query="Per-frame direct encoder")


def run():
    refs=compare_prior()
    parts,jobs=[],{}
    for seed in SEEDS:
        a=PRIVATE/"main"/str(seed)
        b=DIRECT/str(seed)
        inherited=checked(a,"physical_leads.csv.gz")
        produced=checked(b,"physical_leads.csv.gz")
        base=inherited.query("arm=='seed_only' and lead==1")
        first=produced.query("lead==1").merge(base[KEYS+["mse"]],on=KEYS,validate="many_to_one")
        assert (first.mse_x==first.mse_y).all()
        parts.append(pd.concat((inherited,produced),ignore_index=True))
        jobs[str(seed)]={k:sha_file(path/"receipt.json") for k,path in (("private",a),("direct",b))}
    raw=pd.concat((*parts,refs),ignore_index=True)
    k=["scope","file","boundary","rate","seed","arm","checkpoint"]
    assert not raw.duplicated(k+["lead"]).any() and raw.groupby(k).lead.nunique().eq(20).all()
    out=DIRECT/"score"
    out.mkdir(exist_ok=True)
    fit_scores(raw,PAIRS,STEPS).to_csv(out/"paired.csv",index=False)
    per_seed=[fit_scores(raw[raw.seed.isin((0,seed))],PAIRS,STEPS).assign(seed=seed) for seed in SEEDS]
    pd.concat(per_seed,ignore_index=True).to_csv(out/"seed_paired.csv",index=False)
    interval_raw(raw,PAIRS).to_csv(out/"interval_paired.csv",index=False)
    common_times(raw,PAIRS).to_csv(out/"common_time_paired.csv",index=False)
    raw.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    plot = raw[raw.arm.isin(DISPLAY) & raw.checkpoint.isin((0,480))]
    for (scope,rate), data in plot.groupby(["scope","rate"]):
        z=data.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert z.index.tolist()==list(range(1,21))
        render(z,DISPLAY,out/f"{scope}_{rate}")
    assert len(list(out.glob("*.png")))==8 and all(Image.open(p).size==(1500,600) for p in out.glob("*.png"))
    save_receipt(out,"receipt.json",code=sha_file(__file__),fits=jobs,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
