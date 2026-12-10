"""Locate the extrapolation failure of the trained exposure-conditioned neural head."""
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from conditional_exposure import OUT as NETWORKS, from_previous, observation, reader, tensors
from coverage_directions import REPLACEMENTS, checked_model, coverage_splits, rates, scale
from fit_excitation_coverage import STEPS
from fit_operator import predict
from fit_signed_state import inputs, readouts
from probe_repeatability import PANEL_NAMES, ROOT, load_panels, select
from regime_data import CENTER, moments, spread
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from score_components import checked
from score_external import GZIP


OUT = ROOT / "checkpoint_audit"
ARM = "exposure_signed"
SEED = 42


@torch.inference_mode()
def estimate(model, design):
    return torch.cat([model(a,b)[0] for a,b in zip(*(x.split(8) for x in design))])


def coeffs(p,e,d):
    rr = rates(p)
    out=[]
    for r in (1,2):
        keep = rr.eq(r)
        u,v = e[keep],d[keep]
        out.append(float(((u*v).mean()/v.square().mean().clamp_min(1e-12)).clamp(-2,2)))
    return out


@torch.no_grad()
def record(p,d,rate_fit,step,fold,scope,truth_isolation,causal,products):
    e = p["y"]-p["c"]
    v = p["c"]
    inner = moments(e,d)
    energy = moments(d,d)
    full = moments(e,e)
    oracle = (inner/energy.clamp_min(1e-12)).clamp(0,2)
    flip = torch.where(inner>=0.,1.,-1.)
    baseline = v+d
    same_sign = v+spread(oracle)*d
    true_sign = v+spread(flip)*d
    best = v+spread((inner/energy.clamp_min(1e-12)).clamp(-2,2))*d
    calibrated = v+scale(rate_fit,rates(p))*d
    summary = p["rows"][["file","group","rate","boundary"]].reset_index(drop=True).copy()
    if "actual_file" in p["rows"]:
        summary["file"]=p["rows"].actual_file.to_numpy()
    values = {"physical_mse":(e-d).square().mean((1,2,3,4)),"release_mse":full.mean((1,2,3,4)),
              "alignment":inner.mean((1,2,3,4)),"energy":energy.mean((1,2,3,4)),
              "aligned_energy_share": (energy*(inner>=0.)).sum((1,2,3,4))/energy.sum((1,2,3,4)).clamp_min(1e-12),
              "oracle_sign_change_mse":(true_sign-p["y"]).square().mean((1,2,3,4)),
              "oracle_amplitude_only_mse":(same_sign-p["y"]).square().mean((1,2,3,4)),
              "oracle_both_mse":(best-p["y"]).square().mean((1,2,3,4))}
    for k,x in values.items():
        summary[k] = x.cpu().numpy()
    products.append(summary.assign(scope=scope,fold=fold,checkpoint=step))
    if scope=="source_training":
        return
    meta=inputs(p,list(range(len(p["rows"]))))
    for dest, choices in (
        (causal, ((CENTER,v),("learned_unscaled",baseline),("source_rescale",calibrated))),
        (truth_isolation, (("learned_unscaled",baseline),("true_sign_fixed_energy",true_sign),
                           ("true_positive_amplitude",same_sign),("true_sign_and_amplitude",best), (CENTER,v))),
    ):
        for k,y in choices:
            dest.extend(dict(z,scope=scope) for z in readouts(meta,y,k,step,SEED,"numerical",fold))


def main():
    panels,encoded,identity=load_panels()
    OUT.mkdir(parents=True,exist_ok=True)
    checkpoint=NETWORKS/str(SEED)
    proof=read_json(checkpoint/"receipt.json")
    cfg=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"CHECKPOINT_PROTOCOL.md"),data=identity,
             trained=sha_file(checkpoint/"receipt.json"),arm=ARM,seed=SEED,steps=list(STEPS))
    stamp=OUT/"definition.json"
    if stamp.exists():
        assert read_json(stamp)==cfg
    else:
        write(stamp,cfg)
    source,causal,diagnostic,all_windows=[],[],[],[]
    verified=checked(checkpoint,"physical_leads.csv.gz")
    for fold,held in enumerate(FOLDS):
        train,forecasts=from_previous(coverage_splits(panels,encoded,held),fold,SEED)
        training=tensors(train,*forecasts,observation(train["x"]),ARM)
        current=[]
        readers=[checked_model(s,fold,p) for s,p in ((SEED,"broad"),(SEED,"narrow"),(REPLACEMENTS[SEED],"broad"))]
        for scope,p,f in zip(PANEL_NAMES,panels,encoded):
            _,j=fold_arrays(p["rows"].to_dict("records"),held)
            test=select(p,j)
            views=tuple(predict(a,f,j,"solve_blank").cuda() for a in readers)
            current.append((scope,test,tensors(test,*views,observation(test["x"]),ARM)))
        folder=checkpoint/str(fold)/ARM
        assert sha_file(folder/"receipt.json")==proof["fits"][f"{fold}/{ARM}"]
        for step in STEPS:
            net=reader(folder,training[0].shape[1],step)
            delta=estimate(net,training)
            g=coeffs(train,train["y"]-train["c"],delta)
            source.extend(dict(checkpoint=step,fold=fold,rate=r+1,gain=x) for r,x in enumerate(g))
            record(train,delta,g,step,fold,"source_training",diagnostic,causal,all_windows)
            for scope,test,design in current:
                record(test,estimate(net,design),g,step,fold,scope,diagnostic,causal,all_windows)
        print(f"fold {fold}: both frozen checkpoints audited",flush=True)
    for name,rows in (("causal",causal),("truth_only",diagnostic)):
        p=pd.DataFrame(rows)
        keys=["scope","file","rate","boundary","lead","checkpoint"]
        reproduced=p[p.arm=="learned_unscaled"][keys+["mse"]].merge(verified[verified.arm==ARM][keys+["mse"]],
                                                                  on=keys,validate="one_to_one")
        assert len(reproduced)==len(p[p.arm=="learned_unscaled"])==len(verified[verified.arm==ARM])
        assert (reproduced.mse_x-reproduced.mse_y).abs().max()<5e-9
        p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16))
                 ).to_csv(OUT/f"{name}_leads.csv.gz",index=False,compression=GZIP)
    long=pd.concat(all_windows,ignore_index=True)
    long.to_csv(OUT/"windows.csv",index=False)
    pd.DataFrame(source).to_csv(OUT/"source_gains.csv",index=False)
    metrics=["physical_mse","release_mse","alignment","energy","aligned_energy_share",
             "oracle_sign_change_mse","oracle_amplitude_only_mse","oracle_both_mse"]
    v=(long.groupby(["scope","checkpoint","rate","file"],as_index=False)[metrics].mean()
       .groupby(["scope","checkpoint","rate"],as_index=False)[metrics].mean())
    v.to_csv(OUT/"summary.csv",index=False)
    write(OUT/"receipt.json",dict(definition=sha_file(stamp),updates=0,new_native_denoises=0,new_confirmation_opened=0,
                                  products={p.name:sha_file(p) for p in OUT.iterdir() if p.is_file() and p.name!="receipt.json"}))


if __name__=="__main__":
    main()
