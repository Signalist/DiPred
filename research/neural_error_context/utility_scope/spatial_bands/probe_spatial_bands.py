"""Measure and compare real physical spatial-scale contributions without new issues."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from kinematics_data import device, digest
from revision_data import ROLES, load_roles


HERE = Path(__file__).resolve().parent
BANDS = ("detail_2","detail_4","detail_8","coarse_8")
H = "strong_state_history"
SHARED = ("ordinary_logit","empirical","fforma6")
BANKS = dict(matched_history=(*SHARED,"persistence","past_mean"),
             matched_native=(*SHARED,"native","strong_direct"))
REFS = (H,*SHARED,"native","strong_direct","persistence","past_mean")
RIDGE = .03


def bands(field):
    result = []
    for _ in range(3):
        a,b,c,d = field[...,::2,::2],field[...,::2,1::2],field[...,1::2,::2],field[...,1::2,1::2]
        result.append(torch.cat((a-b+c-d,a+b-c-d,a-b-c+d),1)*.5)
        field = (a+b+c+d)*.5
    return [*result,field]


def cross_terms(refs, right, scale, weight):
    m = refs.movedim(1,-1).reshape(len(refs),-1,refs.shape[1]).double()
    y = right.reshape(len(right),-1).double()
    weight = weight[:,None,None]/scale
    return torch.einsum("bki,bkj->ij",m,m*weight),torch.einsum("bki,bk->i",m,y*weight.squeeze(-1))


def equations(pool, cohort, index, selected):
    gram, rhs = {},{}
    share = np.where(cohort.iloc[index].domain.eq("source"),.5/(cohort.iloc[index].domain.eq("source").sum()),
                     .5/(cohort.iloc[index].domain.ne("source").sum()))
    n = len(selected)
    for k in range(0,len(index),15):
        tag = index[k:k+15]
        h = pool[H][tag]
        y = pool["y"][tag]-h
        left = [bands(pool[x][tag]-h) for x in selected]
        right = bands(y)
        dim = h[0].numel()
        for i,(name,band) in enumerate(zip(BANDS,right)):
            stack = torch.stack([left[j][i] for j in range(n)],dim=1)
            a,b = cross_terms(stack,band,dim,h.new_tensor(share[k:k+len(tag)],dtype=torch.double))
            gram[name] = gram.get(name,0)+a
            rhs[name] = rhs.get(name,0)+b
    return gram,rhs


def solve(gram,rhs):
    diagonal = gram.diag().clamp_min(1e-16)
    fit = torch.linalg.solve(gram+RIDGE*diagonal.diag(),rhs)
    assert fit.isfinite().all()
    return fit.float()


@torch.inference_mode()
def main():
    device()
    pool,table,identity = load_roles(ROLES,("y",*REFS))
    learn = np.flatnonzero(table.role.isin(("fit","sim_fit")).to_numpy())
    held = np.flatnonzero(table.role.isin(("source_selection","sim_validation")).to_numpy())
    models = {}
    for label,bank in BANKS.items():
        gram,rhs = equations(pool,table,learn,bank)
        models[label+"_global"] = (bank,[solve(sum(gram.values()),sum(rhs.values()))]*4)
        models[label+"_spatial"] = (bank,[solve(gram[k],rhs[k]) for k in BANDS])
    rows = []
    for off in range(0,len(held),12):
        ids = held[off:off+12]
        y = pool["y"][ids]
        h = pool[H][ids]
        dim = y[0].numel()
        target = bands(y-h)
        outputs = {k:bands(pool[k][ids]-h) for k in REFS}
        error_baseline = sum(t.square().flatten(1).sum(-1)/dim for t in target)
        assert ((y-h).square().flatten(1).mean(-1)-error_baseline).abs().max()<2e-8
        for name,(bank,weight) in models.items():
            outputs[name] = [sum(coeff*outputs[k][i] for coeff,k in zip(w,bank))
                             for i,w in enumerate(weight)]
        for method,z in outputs.items():
            risk = torch.stack([(v-e).square().flatten(1).sum(-1)/dim for e,v in zip(target,z)],dim=-1)
            for tag,banded in zip(table.iloc[ids].to_dict("records"),risk.tolist()):
                rows.append(dict(tag,arm=method,whole_mse=sum(banded),**dict(zip(BANDS,banded))))
    raw = pd.DataFrame(rows)
    assert raw.groupby(["role","file"]).ngroups==23
    raw.to_csv(HERE/"physical_bands.csv.gz",index=False)
    k = ["role","domain","file","arm"]
    stats = ["whole_mse",*BANDS]
    files = raw.groupby(k)[stats].mean().reset_index()
    files.to_csv(HERE/"files.csv",index=False)
    files.groupby(["role","domain","arm"])[stats].mean().to_csv(HERE/"equal_file_summary.csv")
    labels = ["role","domain","file"]
    baseline = files[files.arm.eq(H)].drop(columns="arm")
    chosen = files[files.arm.isin(("native","ordinary_logit","strong_direct"))]
    paired = chosen.merge(baseline,on=labels,validate="many_to_one",suffixes=("_source","_H"))
    replaced = pd.concat([paired[labels+["arm"]].assign(
        band=band, baseline_mse=paired.whole_mse_H,
        hybrid_mse=paired.whole_mse_H - paired[f"{band}_H"] + paired[f"{band}_source"])
        for band in BANDS],ignore_index=True)
    replaced.to_csv(HERE/"single_band_replacement.csv",index=False)
    (HERE/"receipt.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)),fit_windows=len(learn),validation_windows=len(held),
        axis_preserves_physical_mse=True,caches={k:v["cache_sha"] for k,v in identity.items()},
        native_calls=0,independent_confirmation_opened=0,
        coefficients={m:dict(bank=k,bands={b:x.tolist() for b,x in zip(BANDS,w)}) for m,(k,w) in models.items()},
    ),indent=2)+"\n")
    print("Scored exact spatial-band decomposition and matched supervised readouts on",len(held),"real windows.")


if __name__=="__main__":
    main()
