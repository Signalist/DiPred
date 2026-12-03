"""Check continuous, source-held calibration of the whole mask and its components."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from flow import PROTOCOL, sha
from .single_window_endpoint import BASE, MASK, ORTHOGONAL, PARALLEL, TAG as ENDPOINT
from .single_window_endpoint_transfer import TAG as TRANSFER
from .single_window_patch_transport import MODES
from .single_window_residual import FRAMES, stratum_weights, summarize
from .single_window_ridge_state import OUTPUT
from .single_window_supervised_state_transfer import paired
from .train_signed_field import R

TAG = "single_window_endpoint_calibration"
VARIANTS = {MASK:"mask_continuous", PARALLEL:"parallel_continuous", ORTHOGONAL:"orthogonal_continuous"}
DISCRETE = {MASK:"drop_early_calibrated", PARALLEL:"parallel_calibrated", ORTHOGONAL:"orthogonal_calibrated"}
PAIRS = tuple((arm, control) for arm in VARIANTS.values() for control in (BASE,"linear_decoder"))
KEYS = ["dataset","file","origin","condition","seed"]


def assemble(tag):
    checked = R/f"{tag}_verification.json"
    reference = json.loads(checked.read_text())
    archive, diag = (R/f"{tag}_{kind}.csv.gz" for kind in ("windows","mask_diagnostics"))
    assert sha(archive)==reference["output"] and sha(diag)==reference["diagnostics"]
    all_metrics = pd.read_csv(archive)
    arms = (BASE,"linear_decoder",*VARIANTS,*DISCRETE.values())
    named = all_metrics[all_metrics.arm.isin(arms)]
    wide = named.pivot(index=KEYS,columns="arm",values="mse").reset_index()
    components = pd.read_csv(diag)
    return wide.merge(components,on=KEYS,validate="one_to_one"),sha(checked)


def calibrated(base,full,energy,alpha):
    return (1.-alpha)*base+alpha*full+(alpha*alpha-alpha)*energy


def run():
    src,source = assemble(ENDPOINT)
    archive,reference = assemble(TRANSFER)
    scalars=json.loads((R/f"{ENDPOINT}_verification.json").read_text())["scalars"]
    scores=[]
    models={}
    for name,table in (("source",src),("foil",archive)):
        fraction=table.raw_parallel_fraction
        energy=table.correction_energy*MODES/OUTPUT
        terms={MASK:energy,PARALLEL:fraction*energy,ORTHOGONAL:(1.-fraction)*energy}
        for arm,dimension in terms.items():
            target=table[DISCRETE[arm]]
            estimate=calibrated(table[BASE],table[arm],dimension,scalars[DISCRETE[arm]])
            np.testing.assert_allclose(estimate,target,rtol=2.e-6,atol=1.e-10)
        if name=="source":
            selection=table.dataset=="source_selection"
            held=table.loc[selection]
            weights=stratum_weights([dict(file=r.file,re=r.condition) for r in held.itertuples()])
            for arm,dimension in terms.items():
                e=dimension[selection].to_numpy()
                d=.5*(held[BASE]-held[arm]+e).to_numpy()
                fitted=float((weights@d)/max(float(weights@e),1.e-18))
                models[arm]=float(np.clip(fitted,0.,1.))
        variants={**{arm:table[arm] for arm in (BASE,"linear_decoder")},
                  **{new:calibrated(table[BASE],table[old],terms[old],models[old])
                     for old,new in VARIANTS.items()}}
        data=pd.concat((table[KEYS].assign(arm=arm,mse=values) for arm,values in variants.items()),ignore_index=True)
        data["role"]=name
        scores.append(data)
    result=pd.concat(scores,ignore_index=True)
    source_rows=result.query('role=="source"').drop(columns="role")
    foil_rows=result.query('role=="foil"').drop(columns="role")
    table=pd.concat((summarize(source_rows,PAIRS),paired(foil_rows,PAIRS,("mse",))),ignore_index=True)
    data_path=R/f"{TAG}_windows.csv.gz"
    result.to_csv(data_path,index=False)
    table.to_csv(R/f"{TAG}_paired.csv",index=False)
    (R/f"{TAG}_verification.json").write_text(json.dumps(
        dict(code=sha(Path(__file__)),protocol=sha(PROTOCOL),frames=FRAMES,source=source,foil=reference,
             output=sha(data_path),scales=models,denoiser_calls=0,
             scope="Fixed component proposals; one continuous scalar chosen on source selection."),indent=2)+"\n")
    print(models,flush=True)
    print(table.round(5).to_string(index=False))


if __name__=="__main__":
    run()
