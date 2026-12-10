"""Repeat the matched comparison through 768 updates with a verified initial ledger."""

import numpy as np
import pandas as pd
import torch

from fine_anchor import HERE, registered_inputs
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from generator import draw
from matched_training import fit_model, forecast
from run_band_fit import BAND
from run_gradient_probe import CACHE, TRANSFER, archive, point_scores
from run_temporal import ANCHOR_NAME, OUT as EARLIER, designs, fitted_model
from score_innovation_assay import files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp
from temporal_state import FineTemporalState

OUT=HERE/"extended_budget"
SEED=42
STAGES=(384,768)
MODES=("convolution","state_four")


def ledger(fold,metadata):
    a,b=(draw(pd.DataFrame(x),STAGES[-1],SEED) for x in metadata)
    out=np.asarray([np.r_[m[:2],n[:2]+len(metadata[0])] for m,n in zip(a,b)])
    reference=BAND/str(SEED)/str(fold)
    trusted(reference,"mixed_order.csv")
    np.testing.assert_array_equal(out[:384],pd.read_csv(reference/"mixed_order.csv",header=None).to_numpy())
    return out


def fit(fold):
    train,held,target,binding=designs(fold)
    m,n,*_=registered_inputs(fold)
    draws=ledger(fold,(m["fitting"][0]["rows"],n["rows"]))
    archived=trusted(EARLIER/str(SEED)/str(fold),"mixed_order.csv")
    points=torch.load(archive(archived,"issue","issue_sha256"),map_location="cpu",weights_only=True)
    runs={scope:{ANCHOR_NAME:{s:v[1].cpu() for s in STAGES}} for scope,v in held.items()}
    dest=OUT/str(fold)
    dest.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(draws).to_csv(dest/"mixed_order.csv",index=False,header=False)
    max_difference=0.0
    for arm in MODES:
        pred,_=fit_model(FineTemporalState,arm,"aligned",train,held["measured_original"],target.cuda(),draws,
                         dest/arm,SEED,checkpoints=STAGES)
        runs["measured_original"][arm]=pred
        for scope,ready in held.items():
            if scope!="measured_original":
                runs[scope][arm]={s:forecast(fitted_model(dest/arm/f"step{s}.pt"),ready,arm,"aligned") for s in STAGES}
            old=points[scope][arm][384]
            current=runs[scope][arm][384]
            difference=(current-old).abs().max().item()
            torch.testing.assert_close(current,old,rtol=4e-6,atol=5e-7)
            max_difference=max(max_difference,difference)
        print("Extended matched fit",fold,arm,"max step 384 velocity difference",max_difference,flush=True)
    issued=CACHE/f"frozen-temporal-extended-both-{fold}.pt"
    torch.save(runs,issued)
    identity=dict(fold=fold,issue=issued.name,issue_sha256=filestamp(issued))
    save(dest,**identity,code=filestamp(__file__),anchor=binding["outer_weight"],
         code_state=filestamp(HERE/"temporal_state.py"),replayed_384_max_field_difference=max_difference,
         new_native_denoises=0,new_confirmation_opened=0)
    return identity


def score(handles):
    source=trusted(TRANSFER,"registration.csv")
    labels=torch.load(archive(source,"targets_file","targets_sha256"),map_location="cpu",weights_only=True)
    result=[]
    for row in handles:
        j=row["fold"]
        m,_,_,p,_=registered_inputs(j)
        forecasts=torch.load(archive(row,"issue","issue_sha256"),map_location="cpu",weights_only=True)
        for scope,cloud in forecasts.items():
            if scope=="measured_original":
                q,y,_=m["held"]
            else:
                q,y=p[scope],labels[f"{j}/{scope}"]
            for s,a in cloud[ANCHOR_NAME].items():
                f={k:v[s] for k,v in cloud.items()}
                result.append(point_scores(q,y,a,f,scope,j).assign(checkpoint=s))
    return pd.concat(result,ignore_index=True)


def run():
    setup()
    torch.set_num_threads(4)
    results=score([fit(f) for f in (0,1,2)])
    results=results.assign(first=results.mse.where(results.lead.eq(1)),early5=results.mse.where(results.lead.le(5)),
                           late5=results.mse.where(results.lead.ge(16)))
    rows=[]
    for scope,q in results.groupby("scope"):
        metrics=("mse","first","early5","late5","dynamic","mean_field","lag1","lag4")
        d=files(q,["arm","checkpoint"],metrics)
        for metric in metrics:
            a=d[metric].unstack(["arm","checkpoint"])
            pairs=[(("state_four",k),("convolution",k)) for k in STAGES]
            pairs += [((k,768),(k,384)) for k in MODES]
            pairs += [((k,768),(ANCHOR_NAME,768)) for k in MODES]
            for x,y in pairs:
                view=a[[x,y]].copy()
                view.columns=[0,1]
                rows.append(dict(scope=scope,metric=metric,arm=x[0],checkpoint=x[1],
                                 reference=y[0],reference_checkpoint=y[1],**boot(view,gain)))
    original=EARLIER/str(SEED)
    trusted(original,"physical_leads.csv.gz")
    old=pd.read_csv(original/"physical_leads.csv.gz",low_memory=False).query('checkpoint==384 and arm in @MODES')
    current=results.query('checkpoint==384 and arm in @MODES')
    matching=["scope","fold","group","file","boundary","rate","lead","arm"]
    pair=current.merge(old,on=matching,validate="one_to_one")
    assert len(pair)==len(old)==len(current)
    np.testing.assert_allclose(pair.mse_x,pair.mse_y,rtol=5e-6,atol=1e-9)
    maximum_mse_difference=float((pair.mse_x-pair.mse_y).abs().max())
    totals=pd.DataFrame(rows)
    totals.to_csv(OUT/"paired.csv",index=False)
    results.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    save(OUT,code=filestamp(__file__),protocol=filestamp(HERE/"BUDGET_PROTOCOL.md"),
         seed=SEED,maximum_replayed_mse_difference=maximum_mse_difference,replayed_leads=len(pair),complete_updates=3*len(MODES)*STAGES[-1],additional_updates=3*len(MODES)*(768-384),
         new_native_denoises=0,new_confirmation_opened=0)
    print(totals.query('metric=="mse" and checkpoint==768').to_string(index=False),flush=True)


if __name__=="__main__":
    run()
