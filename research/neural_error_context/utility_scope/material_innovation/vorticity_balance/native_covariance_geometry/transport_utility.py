"""Measure sign, energy and training-only scaling of diagnostic true-prefix transport."""
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from diagnose_covariance import conditioned,shuffle_frames
from issue_draws import ROOT,cache
from ridge_data import FOLDS
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from spectral_phase_data import load as panels

OUT=ROOT/"transport"


def optimal(rows):
    return max(0.,rows["dot"].sum()/max(1e-12,rows["energy"].sum()))


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    note=read_json(ROOT/"issue.json")
    bank,_=panels()
    actions=[]
    for domain,p in bank.items():
        path=cache(domain)
        assert sha_file(path)==note["sources"][domain]["fingerprint"]
        a=torch.load(path,map_location="cpu",weights_only=False)
        e=p.target[a["indices"]]-p.base[a["indices"]]
        for repeat,d in enumerate(a["draws"].cuda()):
            d=d-d.mean(1,keepdim=True)
            ds=dict(aligned=d,frame_scrambled=shuffle_frames(d),space_shift=d.roll((2,4),dims=(-2,-1)))
            for arm,raw in ds.items():
                u=conditioned(raw,e).to(e)
                dot=(u*e).mean((1,3,4))
                energy=u.square().mean((1,3,4))
                before=e.square().mean((1,3,4))
                for i,r in enumerate(a["rows"]):
                    fixed={k:r[k] for k in ("file","group","rate","origin","boundary")}
                    for lead in range(6,21):
                        idx=lead-1
                        actions.append(dict(fixed,domain=domain,repeat=repeat,arm=arm,lead=lead,
                              dot=float(dot[i,idx]),energy=float(energy[i,idx]),before=float(before[i,idx])))
    t=pd.DataFrame(actions)
    weights=[]
    records=[]
    for (domain,rep,arm),s in t.groupby(["domain","repeat","arm"]):
        for fold,group in enumerate(FOLDS):
            held=s.group.isin(group)
            f,q=s.loc[~held],s.loc[held].copy()
            assert set(f.file).isdisjoint(set(q.file))
            a=optimal(f)
            weights.append(dict(domain=domain,repeat=rep,arm=arm,fold=fold,training_scale=a))
            q["outer_scaled"]=q.before-2*a*q["dot"]+a*a*q.energy
            q["fixed"]=q.before-2*q["dot"]+q.energy
            # Future-assisted per-window scaling is an explicitly separate upper bound.
            keys=["file","rate","origin"]
            v=q.groupby(keys)[["dot","energy"]].transform("sum")
            o=v["dot"].clip(lower=0)/v.energy.clip(lower=1e-12)
            q["oracle_scale"]=q.before-2*o*q["dot"]+o*o*q.energy
            q["training_scale"]=a
            records.append(q)
    s=pd.concat(records,ignore_index=True)
    s.to_csv(OUT/"actions.csv.gz",index=False)
    pd.DataFrame(weights).to_csv(OUT/"training_scales.csv",index=False)
    rows=[]
    for (domain,rep,arm),x in s.groupby(["domain","repeat","arm"]):
        z=x.groupby(["group","file"])[["before","fixed","outer_scaled","oracle_scale","dot","energy"]].mean()
        for mode in ("fixed","outer_scaled","oracle_scale"):
            rows.append(dict(domain=domain,repeat=rep,arm=arm,mode=mode,**boot(z[[mode,"before"]],gain)))
    v=pd.DataFrame(rows)
    v.to_csv(OUT/"paired.csv",index=False)
    print(v[["domain","repeat","arm","mode","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),issue=sha_file(ROOT/"issue.json"),rows=len(s),
          true_prefix_in_all_variants=True,new_denoises=0,products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))


if __name__=="__main__":
    main()
