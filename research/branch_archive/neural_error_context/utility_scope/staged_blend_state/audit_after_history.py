"""Find actual useful Native diversity after the learned strictly observed branch."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_exact_originals import draws, interval
from blend_data import HERE, load_issued
from blend_state_model import StateReader, build
from fit_blend import OUT as FIT, SEEDS
from fit_dynamic import setup
from fit_history_action import OUT as HISTORY, history_batch
from fit_phase import GZIP, output_rows, save, trusted
from kinematics_data import digest
from score_blend import KEYS, METRICS, PAIRED, file_view
from score_phase import pairs

OUT=HERE/"diversity"
PAIRS={"mix_native_signed":("history_signed","signed"),"mix_native_frozen":("history_signed","native_staged")}
REFS=("fixed_blend","history_signed","signed","native_staged")


@torch.inference_mode()
def released(packet,folder,index):
    head=StateReader(packet.full.shape[1]).cuda().eval()
    label="step480.pt"
    trusted(folder,label)
    head.load_state_dict(torch.load(folder/label,map_location="cpu",weights_only=True))
    idx=torch.as_tensor(index,device=packet.full.device)
    return torch.cat([head(packet,k,"signed")[0].cpu() for k in idx.split(16)])


def utilities(point,base,truth):
    d=point-base
    error=truth-base
    dims=(1,2,3,4)
    hh=error.square().mean(dims)
    nn=(truth-point).square().mean(dims)
    dot=(error*d).mean(dims)
    energy=d.square().mean(dims)
    torch.testing.assert_close(nn,hh-2*dot+energy,atol=5e-8,rtol=5e-5)
    return [q.cpu().numpy() for q in (hh,nn,dot,energy)]


def weight(terms):
    s=(terms.groupby(["domain","file"])[["history_risk","dot","energy"]].mean()
       .groupby(level=0).mean())
    scaled=s[["dot","energy"]].div(s.history_risk,axis=0).mean()
    return float(np.clip(scaled["dot"]/max(scaled.energy,1e-20),0.,1.))


@torch.inference_mode()
def evaluate(kind,seeds,coefficients=None):
    rows,raw,identity=load_issued(kind)
    inputs=build(raw)
    h=history_batch(raw)
    score_rows,details,parents,coords=[],[],{},["domain","panel","file","origin","rate","fold","input_sha256"]
    for seed in seeds:
        for fold in (range(4) if kind=="source" else ["deployment"]):
            here=FIT/str(seed)/str(fold)
            other=HISTORY/str(seed)/str(fold)
            ids=np.arange(len(rows)) if kind=="development" else np.flatnonzero(rows.fold.eq(fold))
            selected=rows.iloc[ids]
            targets=raw["y"][ids]
            baseline=inputs.centre[ids].cpu()
            signed=released(inputs,here/"signed",ids)
            pure=released(h,other/"fit",ids)
            fields=dict(fixed_blend=baseline,history_signed=pure,signed=signed,native_staged=raw["n"][ids])
            scaled=coefficients[str(seed)] if coefficients else {}
            for mix, pair in PAIRS.items():
                a,b=(fields[k] for k in pair)
                mse,nn,dot,energy=utilities(b,a,targets)
                alpha=np.clip(dot/np.maximum(energy,1e-20),0,1)
                details.append(selected[coords].assign(seed=seed,pair=mix,history_risk=mse,native_risk=nn,dot=dot,energy=energy,
                              offline_scalar=alpha,offline_oracle_mse=mse-2*alpha*dot+alpha**2*energy))
                fields[mix]=.5*(a+b)
                if mix in scaled:
                    coeff=scaled[mix]
                    fields[f"{mix}_constant"]=a+(b-a)*coeff
            for arm,point in fields.items():
                output_rows(score_rows,selected,arm,480,seed,point,targets,baseline)
            parents[f"{seed}/{fold}"]=dict(primary=digest(here/"receipt.json"),history=digest(other/"receipt.json"))
    return pd.DataFrame(score_rows),pd.concat(details,ignore_index=True),identity,parents


def assess(raw,dest):
    file=file_view(raw)
    avg=file.groupby(KEYS[:-1])[METRICS].mean().reset_index().assign(seed="mean_seed")
    full=pd.concat((file.assign(seed=lambda a:a.seed.astype(str)),avg),ignore_index=True)
    full.to_csv(dest/"file_metrics.csv.gz",index=False,compression=GZIP)
    full.groupby([*KEYS[:5],"seed"])[METRICS].mean().reset_index().to_csv(dest/"absolute.csv",index=False)
    exact,stats,rng={},[],np.random.default_rng(14131)
    for lab,p in full.groupby([*KEYS[:4],"seed"]):
        by={arm:r.set_index("file").sort_index() for arm,r in p.groupby("arm")}
        for a in PAIRS.keys()|{f"{x}_constant" for x in PAIRS.keys()}:
            if a not in by:
                continue
            for ref in REFS:
                z,b=by[a],by[ref]
                assert z.index.equals(b.index)
                for var in PAIRED:
                    out=pairs(z,b,var,rng)
                    n=len(z)
                    if lab[-1]=="mean_seed" and lab[3]=="pooled" and 3<=n<=10:
                        if n not in exact:
                            exact[n]=draws(n)
                        out["group_lo"],out["group_hi"]=interval(z[var].to_numpy(),b[var].to_numpy(),*exact[n])
                    stats.append(dict(zip([*KEYS[:4],"seed"],lab),arm=a,reference=ref,metric=var,**out))
    results=pd.DataFrame(stats)
    results.to_csv(dest/"paired.csv",index=False)
    print(results.query('rate=="pooled" and seed=="mean_seed" and metric=="mse" and reference=="history_signed"')[
          ["domain","panel","arm","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


def main(seeds):
    OUT.mkdir(exist_ok=True)
    source,terms,sid,source_heads=evaluate("source",seeds)
    coefficients={}
    for seed,p in terms.groupby("seed"):
        coefficients[str(seed)]={name:weight(q) for name,q in p.groupby("pair")}
    path=OUT/"source_projected_weights.json"
    path.write_text(__import__("json").dumps(coefficients,indent=2,sort_keys=True)+"\n")
    dev,detail,did,dev_heads=evaluate("development",seeds,coefficients)
    for tag,rows,products in (("source",source,terms),("development",dev,detail)):
        area=OUT/tag
        area.mkdir(exist_ok=True)
        rows.to_csv(area/"physical_leads.csv.gz",index=False,compression=GZIP)
        products.to_csv(area/"signed_utility.csv.gz",index=False,compression=GZIP)
        assess(rows,area)
        save(area,kind=tag,seeds=list(seeds),offline_oracle_scoring_only=True,
             new_native_denoises=0,new_confirmation_opened=0)
    save(OUT,code=digest(Path(__file__)),protocol=digest(HERE/"DIVERSITY_PROTOCOL.md"),seeds=list(seeds),
         source_issued=sid,development_issued=did,source_heads=source_heads,development_heads=dev_heads,
         source_metrics=digest(OUT/"source"/"receipt.json"),development_metrics=digest(OUT/"development"/"receipt.json"),
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=list(SEEDS))
    args=a.parse_args()
    setup()
    main(tuple(dict.fromkeys(args.seeds)))
