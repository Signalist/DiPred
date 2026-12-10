"""Diagnose direction and amplitude of actual issued legal temporal corrections."""

import numpy as np
import pandas as pd
import torch

from fine_anchor import HERE, registered_inputs
from fit_phase import GZIP, save, trusted
from run_gradient_probe import TRANSFER, archive, point_scores
from run_temporal import ANCHOR_NAME, OUT
from score_innovation_assay import files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

ROOT=HERE/"direction_budget"
CANDIDATES=("convolution","state_one","state_four")
SEEDS=(42,7,109)


def projection(x,y,dims,positive):
    a=(x*y).sum(dims,keepdim=True)/(y.square().sum(dims,keepdim=True).clamp_min(1e-20))
    if positive:
        a=a.clamp_min(0)
    return a*y


def components(fields,target,forecasts,fold,scope,seed):
    anchor=forecasts[ANCHOR_NAME][384]
    residual=target-anchor
    predictions={"frozen_fine":anchor}
    direct=forecasts["convolution"][384]-anchor
    for k in CANDIDATES:
        q=forecasts[k][384]
        update=q-anchor
        mean=update.mean(2,keepdim=True)
        predictions.update({
            k+"_actual":q,
            k+"_oracle_window_scale":anchor+projection(residual,update,(1,2,3,4),True),
            k+"_oracle_per_lead_scale":anchor+projection(residual,update,(1,3,4),True),
            k+"_window_mean":anchor+mean,
            k+"_within_window":anchor+(update-mean),
        })
        if k!="convolution":
            along=projection(update,direct,(1,3,4),False)
            orthogonal=update-along
            torch.testing.assert_close((along*orthogonal).mean((1,3,4)),
                                       torch.zeros_like(update[:,0,:,0,0]),atol=7e-11,rtol=0)
            predictions[k+"_along_convolution"]=anchor+along
            predictions[k+"_outside_convolution"]=anchor+orthogonal
    data=point_scores(fields,target,anchor,predictions,scope,fold).assign(seed=seed)
    for k in CANDIDATES:
        exact=data[data.arm.eq(k+"_actual")].utility.to_numpy().reshape(-1,20).mean(1)
        pair=data[data.arm.isin([k+"_window_mean",k+"_within_window"])]
        parts=pair.groupby("arm").utility.apply(lambda z:z.to_numpy().reshape(-1,20).mean(1))
        np.testing.assert_allclose(exact,np.stack(parts).sum(0),rtol=2e-4,atol=2e-9)
    return data


def run():
    torch.set_num_threads(4)
    register=trusted(TRANSFER,"registration.csv")
    labels=torch.load(archive(register,"targets_file","targets_sha256"),map_location="cpu",weights_only=True)
    out=[]
    for j in (0,1,2):
        m,_,_,num,_=registered_inputs(j)
        for seed in SEEDS:
            manifest=trusted(OUT/str(seed)/str(j),"mixed_order.csv")
            points=torch.load(archive(manifest,"issue","issue_sha256"),map_location="cpu",weights_only=True)
            for scope,p in points.items():
                if scope=="measured_original":
                    q,y,_=m["held"]
                else:
                    q,y=num[scope],labels[f"{j}/{scope}"]
                out.append(components(q,y,p,j,scope,seed))
        print("Correction directions scored by original file",j,flush=True)
    ROOT.mkdir(exist_ok=True)
    observed=pd.concat(out,ignore_index=True)
    metrics=("mse","energy","alignment","utility","dynamic","mean_field","lag1","lag4")
    absolutes,rates=[],[]
    for scope,group in observed.groupby("scope"):
        values=files(group,["arm"],metrics)
        absolutes.append(values.groupby("arm").mean().reset_index().assign(scope=scope))
        r=values.mse.unstack("arm")
        for arm in r.columns:
            for ref in ("frozen_fine",*[(k+"_actual") for k in CANDIDATES if arm.startswith(k)]):
                if arm!=ref:
                    rates.append(dict(scope=scope,arm=arm,reference=ref,**boot(r[[arm,ref]],gain)))
    table=pd.DataFrame(rates)
    table.to_csv(ROOT/"paired.csv",index=False)
    pd.concat(absolutes,ignore_index=True).to_csv(ROOT/"absolute.csv",index=False)
    observed.to_csv(ROOT/"physical_leads.csv.gz",index=False,compression=GZIP)
    save(ROOT,protocol=filestamp(HERE/"DIRECTION_BUDGET_PROTOCOL.md"),code=filestamp(__file__),
         seeds=SEEDS,model_bindings=[filestamp(OUT/str(s)/"receipt.json") for s in SEEDS],
         uses_future_only_for_scoring_and_offline_scales=True,new_native_denoises=0,new_confirmation_opened=0)
    print(table.query('reference=="frozen_fine" and arm.str.startswith("state_four")',engine="python")[
        ["scope","arm","effect_pct","file_lo","file_hi"]].to_string(index=False))


if __name__=="__main__":
    run()
