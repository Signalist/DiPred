"""Physical scoring of learned signed coefficients, fixed centres and matched controls."""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from direction_data import physical
from fit_probe import targets
from fit_readout import LocalReadout
from kinematics_data import device, digest
from readout_data import CENTERS, VALID, batches, frozen_state
from score_differential import trace
from score_directions import COMPARISONS, HERE, IDS, PRIOR, dot


def fit_models(scope,seed,steps,centers):
    p = HERE/f"fit_{scope}"
    result = {}
    for center in centers:
        for arm in COMPARISONS:
            name = f"{center}_{arm}_{seed}_{steps}"
            path = p/(name+".pt")
            record = json.loads(path.with_suffix(".json").read_text())
            assert digest(path) == record["weights"]
            w = torch.load(path,map_location="cpu")
            model = LocalReadout(w["width"]).cuda().eval().requires_grad_(False)
            model.load_state_dict(w["weights"])
            result[center,arm]=(model,record)
    return result


@torch.inference_mode()
def run(scopes,seed,steps,centers):
    device()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    original = frozen_state()
    ready = {s:fit_models(s,seed,steps,centers) for s in scopes}
    physical_rows = {s:[] for s in scopes}
    for role in VALID:
        for header,y,scale,proposals in batches(role,original):
            observed_amp = scale[:,0,...,0]
            future = physical(y)
            zero = torch.zeros_like(future)
            for center in centers:
                h,native,alternatives,info = proposals[center]
                real_h = physical(h)
                for scope,decoders in ready.items():
                    for arm, direction in alternatives.items():
                        model, _ = decoders[center,arm]
                        a = model(info,observed_amp)[:,None,:,:,None,:]
                        vectors = torch.stack((native,direction),-1)
                        correction = (a*vectors).sum(-1)
                        delta = physical(correction)
                        base = dot(y-h,y-h).mean((1,2,3,4))
                        added = (dot(correction,correction)-2*dot(y-h,correction)).mean((1,2,3,4))
                        measured=((future-real_h-delta).square().mean((1,2,3,4)))
                        torch.testing.assert_close(measured,base+added,atol=1.e-8,rtol=3.e-5)
                        rows = [dict(m,seed=seed,center=center) for m in header]
                        physical_rows[scope].extend(trace(rows,arm,real_h+delta,future,real_h,zero,delta))
    references = pd.read_csv(PRIOR,low_memory=False).query("seed==42")
    keep = ("native","simple_refit","strong_direct","strong_H","ordinary_logit","ordinary_ridge","strong_state",
            "adapt_matrix","strong_state_history","fforma6","empirical")
    references = references[references.arm.isin(keep)]
    oracle = pd.read_csv(HERE/"physical_leads.csv.gz").query("arm in ['aligned','native_rank1']")
    oracle["arm"] = "oracle_"+oracle["arm"]
    for scope, all_rows in physical_rows.items():
        root = HERE/(f"fit_{scope}" if seed == 42 else f"score_{scope}_seed{seed}")
        root.mkdir(exist_ok=True)
        raw = pd.DataFrame(all_rows)
        assert not raw.duplicated(IDS+["seed","center","arm","lead"]).any()
        raw.to_csv(root/"physical_leads.csv.gz",index=False)
        with_ref = pd.concat((raw, *[references.assign(center=k,seed=seed) for k in centers],
                              oracle[oracle.center.isin(centers)].assign(seed=seed)),ignore_index=True)
        keys = ["center","role","domain","file","rate","seed","arm"]
        m = ["mse","mean_field","dynamic","lag1","lag4","fluctuation","fluct_corr"]
        files = with_ref.groupby(keys)[m].mean()
        for segment, include in (("first",with_ref.lead.eq(1)),("early5",with_ref.lead.le(5)),("late5",with_ref.lead.ge(16))):
            files[segment] = with_ref[include].groupby(keys).mse.mean()
        files = files.reset_index()
        files.to_csv(root/"files.csv.gz",index=False)
        rows = []
        for center,x in files.groupby("center"):
            cap = x["arm"].unique()
            tests = [("all_source",x),*list(x.groupby("domain"))]
            if scope=="cylinder_high":
                full = raw[["role","domain","file","group"]].drop_duplicates()
                x = x.merge(full,on=["role","domain","file"],validate="many_to_one")
                tests=[("high_band",x[targets(x,scope)])]
            for domain,f in tests:
                for arm in COMPARISONS:
                    for ref in sorted(set(keep + COMPARISONS) & set(cap)):
                        if arm==ref:
                            continue
                        for k in ("mse","dynamic","lag1","lag4","first","early5","late5"):
                            a=paired(f,k,"arm",arm,ref)
                            rows.append(dict(center=center,cohort=domain,arm=arm,reference=ref,metric=k,**a))
        pd.DataFrame(rows).to_csv(root/"paired.csv",index=False)
        curves = with_ref.groupby(keys+["lead"]).mse.mean().groupby(
            level=["center","role","domain","rate","seed","arm","lead"]).mean().reset_index()
        curves.to_csv(root/"curves.csv",index=False)
        if scope=="all":
            colors = dict(native="Native",ordinary_logit="Ordinary convex",strong_state="Strong state",
                          aligned="Learned aligned",history="History direction",spatial="Shifted",
                          oracle_aligned="Offline aligned bound")
            requested = curves[curves.domain.isin(("source","numerical_cylinder")) & curves.rate.eq(1)]
            for (center,domain),x in requested.groupby(["center","domain"]):
                compact = x[x.arm.isin(colors)].pivot(index="lead",columns="arm",values="mse")
                assert list(compact.index)==list(range(1,21))
                render(compact,colors,root/f"{center}_{domain}")
        receipt = {str(k):v[1]["weights"] for k,v in ready[scope].items()}
        (root/"score.json").write_text(json.dumps(dict(oracle_target_not_input=True,
            score_code=digest(__import__("pathlib").Path(__file__)),source_references=digest(PRIOR),
            new_native_denoises=0,models=receipt,complete_physical_leads=20),indent=2)+"\n")
        print(scope,len(raw),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scopes",nargs="+",choices=("all","cylinder_high"),default=("all","cylinder_high"))
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--centers",nargs="+",choices=CENTERS,default=CENTERS)
    p.add_argument("--steps",type=int,default=1200)
    a = p.parse_args()
    run(a.scopes,a.seed,a.steps,a.centers)
