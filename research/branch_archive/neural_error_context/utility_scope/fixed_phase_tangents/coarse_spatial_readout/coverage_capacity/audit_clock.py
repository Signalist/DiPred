"""Separate shared-target error and disagreement between existing cadence forecasts."""

import pandas as pd
import numpy as np
import torch

from differential_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from score_innovation_assay import files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

from field_data import development
from spatial_model import SpatialCorrector
from train_coverage import FIELD_FIT, HERE, METHODS, OUT, SEED, STEPS, forward


DEST=OUT/"clock_audit"
ANCHOR="frozen_spatial"


def rms2(q):
    return q.square().mean((1,3,4))


@torch.no_grad()
def predict_fields(p,selection):
    """Use recorded fold weights. This path reads no target tensors."""
    base=p["center"]
    result={ANCHOR:base}
    for name,(_,width) in METHODS.items():
        arm=SpatialCorrector(width).cuda()
        field=torch.empty_like(base)
        for g,idx in selection.items():
            loc=OUT/str(g)/name
            trusted(loc,f"step{STEPS[-1]}.pt")
            arm.load_state_dict(torch.load(loc/f"step{STEPS[-1]}.pt",map_location="cpu",weights_only=True))
            q=dict(query=p["query"]["empty_recurrent"],scale=p["scale"],base=base)
            field[idx],_,_=forward(arm,q,idx)
        result[name]=field
    return result


def common_clock(predictions,target,meta):
    a,b=[],[]
    for _,same in meta.groupby(["file","boundary"]):
        q=same.sort_values("rate")
        assert q.rate.tolist()==[1,2]
        i,j=q.index.to_list()
        a.append(i)
        b.append(j)
    assert len(a)==len(b)==26
    y=target[a,:,1::2]
    assert torch.equal(y,target[b,:,:10])
    m=meta.iloc[a][["file","group","boundary"]].copy()
    rows=[]
    for name,field in predictions.items():
        fast=field[a,:,1::2]
        slow=field[b,:,:10]
        centre=0.5*(fast+slow)
        spread=0.5*(fast-slow)
        f=rms2(y-fast)
        s=rms2(y-slow)
        c=rms2(y-centre)
        d=rms2(spread)
        pair=.5*(f+s)
        torch.testing.assert_close(pair,c+d,rtol=8e-6,atol=5e-9)
        raw=m.loc[m.index.repeat(10)].reset_index(drop=True)
        raw["seconds"]=np.tile(np.arange(1,11)*.04,len(m))
        raw["arm"]=name
        for tag,t in (("fast_mse",f),("slow_mse",s),("mean_field_mse",c),("cadence_disagreement",d),
                      ("cadence_average_risk",pair)):
            raw[tag]=t.cpu().numpy().reshape(-1)
        rows.append(raw)
    return pd.concat(rows,ignore_index=True)


def single_first(predictions,target,meta):
    a=predictions[ANCHOR]
    fields=meta[["file","group","rate","boundary"]]
    y=target[:,:,:1]
    b=a[:,:,:1]
    base=rms2(y-b)
    records=[]
    for name,t in predictions.items():
        d=t[:,:,:1]-b
        mse=rms2(y-t[:,:,:1])
        energy=rms2(d)
        align=((y-b)*d).mean((1,3,4))
        torch.testing.assert_close(mse,base-2*align+energy,rtol=7e-6,atol=6e-9)
        records.append(fields.assign(arm=name,mse=mse.cpu().numpy().flatten(),base=base.cpu().numpy().flatten(),
                                     energy=energy.cpu().numpy().flatten(),alignment=align.cpu().numpy().flatten()))
    return pd.concat(records,ignore_index=True)


def main():
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    name,p=next(development(Support()))
    assert name=="strong"
    m=p["meta"]
    selection={int(g):ix.index.to_numpy() for g,ix in m.groupby("group")}
    y=p["truth"]
    predictions=predict_fields({k:v for k,v in p.items() if k in ("center","query","scale")},selection)
    clock=common_clock(predictions,y,m).assign(seed=SEED)
    first=single_first(predictions,y,m).assign(seed=SEED)
    first_rows=[]
    for pace,q in first.groupby("rate"):
        z=files(q,["arm"],("mse","base","energy","alignment")).groupby(level="arm").mean()
        z["energy_pct"]=100*z.energy/z["base"]
        z["twice_alignment_pct"]=200*z.alignment/z["base"]
        first_rows.append(z.reset_index().assign(rate=pace))
    first_summary=pd.concat(first_rows,ignore_index=True)
    method=["fast_mse","slow_mse","mean_field_mse","cadence_disagreement","cadence_average_risk"]
    w=files(clock,["arm"],method)
    mean=w.groupby(level="arm").mean()
    ref=mean.loc[ANCHOR,"cadence_average_risk"]
    summary=100*(mean.loc[ANCHOR]-mean)/ref
    summary=summary.add_suffix("_net_gain_pp")
    res=[]
    for a in METHODS:
        g=w.cadence_average_risk.unstack("arm")
        res.append(dict(arm=a,reference=ANCHOR,**boot(g[[a,ANCHOR]],gain)))
    paired=pd.DataFrame(res)
    DEST.mkdir(exist_ok=True)
    clock.to_csv(DEST/"common_targets.csv.gz",index=False,compression=GZIP)
    first.to_csv(DEST/"first_lead.csv",index=False)
    first_summary.to_csv(DEST/"first_components.csv",index=False)
    mean.to_csv(DEST/"clock_components.csv")
    summary.to_csv(DEST/"gain_components_pp.csv")
    paired.to_csv(DEST/"paired.csv",index=False)
    # Match the issued predictions, rather than infer correctness from the decomposition identity.
    compare=pd.read_csv(OUT/"comparison"/"paired.csv").query('checkpoint==384 and metric=="mse"')
    for pace,k in ((1,"fast_mse"),(2,"slow_mse")):
        for a in METHODS:
            gold=compare[(compare.arm.eq(a))&compare.reference.eq(ANCHOR)&compare.clock.eq(f"matched{pace}")]
            assert len(gold)==1
            np.testing.assert_allclose(gold.candidate_mse.iloc[0],mean.loc[a,k],rtol=7e-6,atol=4e-9)
    save(DEST,code=filestamp(__file__),common_time_points=10,registered_pairs=26,
         decomposition_is_offline_only=True,new_native_denoises=0,new_confirmation_opened=0)
    print("Common actual time risk changes in baseline percentage points",flush=True)
    print(summary.round(5).to_string(),flush=True)
    print("First lead risk decomposition",flush=True)
    print(first_summary[["arm","rate","energy_pct","twice_alignment_pct"]].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
