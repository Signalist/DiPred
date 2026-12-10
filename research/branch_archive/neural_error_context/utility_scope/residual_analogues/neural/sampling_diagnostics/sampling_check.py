"""Check how much real residual energy aligns with same-location interpolation contrasts."""

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired
from band_basis import BANDS, bands
from fit_material import set_device
from kinematics_data import digest
from measured_overlap import IDENT
from revision_data import RAW, load_roles
from revision_refs import compare_simple

HERE=Path(__file__).resolve().parent
OUT=HERE/"records"
BASE="simple_refit"
H=slice(4,28)
W=slice(4,60)


def reconstructions(index, actual):
    h=2*np.arange(H.start,H.stop)
    w=2*np.arange(W.start,W.stop)
    one,three=map(torch.empty_like,(actual,actual))
    author=[]
    for file,known in index.groupby("file"):
        starts=known.origin.to_numpy(dtype=np.int64)+20
        start,end=starts.min(),starts.max()+20
        with h5py.File(RAW/file,"r") as item:
            whole=np.stack([item[k][start:end] for k in ("u","v")]).astype(np.float32)
        for ix,u in zip(known.index,starts):
            frames=whole[:,u-start:u-start+20]
            exact=frames[:,:,::2,::2]
            assert np.array_equal(exact,actual[ix].cpu().numpy())
            for m,d in ((one,1),(three,3)):
                ax=frames[:,:,(h-d)[:,None],w[None,:]]+frames[:,:,(h+d)[:,None],w[None,:]]
                ay=frames[:,:,h[:,None],(w-d)[None,:]]+frames[:,:,h[:,None],(w+d)[None,:]]
                m[ix,:,:,H,W]=torch.as_tensor(.25*(ax+ay),device=actual.device)
        author.append(dict(file=file,native_shape=list(whole.shape[-2:]),original_windows=len(known),
                           exact_target_frames=len(known)*20))
    centered, away=(v[:,:,:,H,W] for v in (one,three))
    return {"near_axial":centered,"curvature_cancelled":(9*centered-away)/8},author


def band_check(data,meta,contrasts):
    y=data["y"][:,:,:,H,W]
    base=data[BASE][:,:,:,H,W]
    other=data["ordinary_logit"][:,:,:,H,W]
    candidates={BASE:base,"midpoint":.5*(base+other),"ordinary_logit":other}
    dimension=y[0,:,0].numel()
    diagnostic=[]
    for strategy,ref in contrasts.items():
        difference=bands(y-ref)
        physical=(y-ref).square().flatten(1).mean(1)
        assert torch.allclose(sum(v.square().flatten(1).sum(1)/(dimension*20) for v in difference),physical,rtol=2e-6,atol=2e-9)
        for arm,p in candidates.items():
            residual=bands(y-p)
            for band,e,d in zip(BANDS,residual,difference):
                e,d=(v.transpose(1,2).flatten(2) for v in (e,d))
                E=e.square().flatten(1).sum(1)
                D=d.square().flatten(1).sum(1)
                cross=(e*d).flatten(1).sum(1)
                gain=(cross/D.clamp_min(1e-16)).clamp(0,2)
                rec=(e-d).square().flatten(1).sum(1)
                upper=(e-gain[:,None,None]*d).square().flatten(1).sum(1)
                sd=d-d.mean(1,keepdim=True)
                delta1=(sd[:,1:]-sd[:,:-1]).square().flatten(1).mean(1)/(sd.square().flatten(1).mean(1).clamp_min(1e-15))
                delta4=(sd[:,4:]-sd[:,:-4]).square().flatten(1).mean(1)/(sd.square().flatten(1).mean(1).clamp_min(1e-15))
                numbers=torch.stack((E,D,cross,rec,upper),dim=-1).cpu().numpy()/(dimension*20)
                names=["canonical_mse","contrast_mse","inner","alternate_target_mse","oracle_correction_mse"]
                t=pd.concat((meta.reset_index(drop=True),pd.DataFrame(numbers,columns=names)),axis=1)
                diagnostic.append(t.assign(arm=arm,ref=strategy,band=band,contrast_lag1_ratio=delta1.cpu().numpy(),
                                           contrast_lag4_ratio=delta4.cpu().numpy()))
    return pd.concat(diagnostic,ignore_index=True)


@torch.inference_mode()
def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    source,index,archive=load_roles(("fit","source_selection"),["x","y","native",BASE,"ordinary_logit"])
    compare_simple(source)
    replacements,usage=reconstructions(index,source["y"])
    rows=band_check(source,index[list(IDENT)],replacements)
    assert len(rows)==138*3*2*len(BANDS)
    rows.to_csv(OUT/"physical_contrasts.csv",index=False)
    pd.DataFrame(usage).to_csv(OUT/"verified_raw_inputs.csv",index=False)
    keys=["role","domain","file","rate","arm","band","ref"]
    metrics=["canonical_mse","contrast_mse","inner","alternate_target_mse","oracle_correction_mse","contrast_lag1_ratio","contrast_lag4_ratio"]
    f=rows.groupby(keys)[metrics].mean().reset_index()
    f.to_csv(OUT/"physical_files.csv",index=False)
    joined=f.groupby(["role","arm","band","ref"])[metrics].mean().reset_index()
    joined["contrast_fraction"]=joined.contrast_mse/joined.canonical_mse
    joined["contrast_cosine"]=joined.inner/(joined.contrast_mse*joined.canonical_mse)**.5
    joined.to_csv(OUT/"summary.csv",index=False)
    limits=[]
    all_bands=f.groupby(keys[:-2]+["ref"])[["canonical_mse","oracle_correction_mse"]].sum().reset_index().assign(band="whole")
    for identity,g in pd.concat((f,all_bands),ignore_index=True).groupby(["role","arm","band","ref"]):
        old=g.assign(choice="fixed",risk=g.canonical_mse)
        ceiling=g.assign(choice="contrast_oracle",risk=g.oracle_correction_mse)
        compare=paired(pd.concat((old,ceiling)),"risk","choice","contrast_oracle","fixed")
        limits.append(dict(zip(("role","arm","band","ref"),identity),**compare))
    pd.DataFrame(limits).to_csv(OUT/"oracle_alignment_paired.csv",index=False)
    evidence=dict(code=digest(Path(__file__)),source=archive,paired_raw_targets=138*20,original_files=len(usage),
                  cropped_shape=[24,56],sample_offsets=[1,3],native_calls=0,independent_confirmation_opened=0,
                  official_scoring_target_unchanged=True)
    (OUT/"receipt.json").write_text(json.dumps(evidence,indent=2)+"\n")
    print("Verified",len(usage),"original raw files and",len(rows),"matched spatial-residual records",flush=True)


if __name__=="__main__":
    main()
