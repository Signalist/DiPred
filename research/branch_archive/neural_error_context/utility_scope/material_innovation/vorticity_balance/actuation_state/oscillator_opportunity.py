"""Issue legal history extrapolations and audit their signed forecast direction."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file
from audit_direction import time_derivative
from audit_local_opportunity import blocks,direction,physical
from data_band import MatchedWindows
from fit_dictionary import BASIS,COVERAGE,EXPERTS,batches
from fit_horizon_state import save_receipt,verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive
from intersection import field,orthogonal,patches
from issue_direction_panel import KEYS,TAG
from physical_scores import fit_scores
from probe_actuation import OUT as PROBE,ROOT,read_sets
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_direction_panel import ANCHOR,OUT as PREVIOUS,equal_amplitude
from score_external import GZIP
from train_prefix import configure

ISSUED=ROOT/"oscillator_issued"
OUT=ROOT/"oscillator_scores"
ARMS=("ordered","activity","constant","nominal","reversed","trend")


def extrapolate(past,frequency,cadence,linear=False):
    n,c,_,h,w=past.shape
    dt=.02*cadence.astype(float)
    times=dt[:,None]*np.arange(-19,21)[None,:]
    if linear:
        scale=times/.38
        design=np.stack((np.ones_like(times),scale,np.zeros_like(scale)),axis=-1)
    else:
        argument=2*np.pi*frequency[:,None]*times
        design=np.stack((np.ones_like(times),np.cos(argument),np.sin(argument)),axis=-1)
    a=design[:,:20]
    gram=np.einsum("nti,ntj->nij",a,a)/20+np.diag([0.,.01,.01])[None]
    x=past.transpose(1,2).reshape(n,20,-1).double().cpu().numpy()
    coef=np.linalg.solve(gram,np.einsum("nti,ntv->niv",a,x)/20)
    y=np.einsum("nti,niv->ntv",design[:,20:],coef).reshape(n,20,c,h,w)
    return torch.from_numpy(y).transpose(1,2).float()


def issue():
    if (ISSUED/"receipt.json").exists():
        return
    _,held,_,query=read_sets()
    all_pred=checked(PROBE,"predictions.csv")
    predicted=all_pred[all_pred.part.eq("held")]
    columns=["fold",*KEYS]
    keys=pd.MultiIndex.from_frame(held[columns])
    field_=query[held.source_row.to_list()]
    results={}
    rate=held.rate.to_numpy()
    for arm in ARMS:
        named={"constant":"mean","nominal":"mean","reversed":"ordered","trend":"mean"}.get(arm,arm)
        available=predicted[predicted.arm.eq(named)].set_index(columns)
        choice="forcing_hz" if arm=="nominal" else "predicted_hz"
        f=available.loc[keys,choice].to_numpy()
        x=field_.flip(2) if arm=="reversed" else field_
        results[arm]=extrapolate(x,f,rate,linear=arm=="trend")
        assert results[arm].isfinite().all()
    code=sha_file(__file__)
    archive=CACHE/f"actuation-oscillator-{code[:16]}.pt"
    torch.save(results,archive)
    ISSUED.mkdir(exist_ok=True)
    held.to_csv(ISSUED/"roster.csv",index=False)
    save_receipt(ISSUED,"receipt.json",code=code,protocol=sha_file(ROOT/"OSCILLATOR_PROTOCOL.md"),
                 state=sha_file(PROBE/"receipt.json"),archive=archive.name,archive_hash=sha_file(archive),
                 future_reads=0,independent_confirmation_opened=0,new_native_denoises=0)


def centered(x):
    return x-x.mean(dim=2,keepdim=True)


@torch.inference_mode()
def run():
    issue()
    frozen=verify(ISSUED)
    path=CACHE/frozen["archive"]
    assert frozen["archive_hash"]==sha_file(path) and frozen["code"]==sha_file(__file__)
    generated=torch.load(path,map_location="cpu",weights_only=True)
    registered=checked(ISSUED,"roster.csv").reset_index().set_index(["fold",*KEYS])
    bank,archive=MatchedWindows(),HiddenArchive()
    cov,basis,experts=map(verify,(COVERAGE,BASIS,EXPERTS))
    readonly=checked(PREVIOUS,"physical_leads.csv.gz")
    saved=[]
    for fold in range(len(FOLDS)):
        _,_,_,panels=batches(bank,archive,fold,cov,basis,experts)
        panel,item,p=next(q for q in panels if q[0].scope==TAG)
        rows=panel.data["rows"].assign(fold=fold)
        where=registered.loc[pd.MultiIndex.from_frame(rows[["fold",*KEYS]]),"index"].to_list()
        d=item.base.fine.data
        a=patches(d.direction).double()
        norm=a.norm(dim=-1,keepdim=True)
        u=a/norm.clamp_min(1e-14)
        b=patches(d.native-d.centers[:,1]).double()
        projected=b-(b*u).sum(-1,keepdim=True)*u
        v=projected/projected.norm(dim=-1,keepdim=True).clamp_min(1e-14)
        basis_=torch.stack((u,v),dim=3)
        def outside(x):
            return field(orthogonal(patches(x).double(),basis_),x)
        residual=blocks(panel.data["y"]-p)
        dynamic=centered(p)
        base_amp=.1*time_derivative(p).double().square().mean((1,2,3,4),keepdim=True).sqrt()
        remove=direction(blocks(outside(dynamic)))
        values={k:centered(x[where].to(p))-dynamic for k,x in generated.items()}
        values["damp"]=-dynamic
        records(saved,panel,fold,ANCHOR,0,42,p.cpu())
        for arm,x in values.items():
            raw=outside(x)
            if arm!="damp":
                records(saved,panel,fold,arm+"_fixed",0,42,(p+equal_amplitude(raw,base_amp)).float().cpu())
            packed=blocks(raw)
            ordinary=direction(packed)
            independent=direction(packed-(packed*remove).sum(-1,keepdim=True)*remove) if arm!="damp" else ordinary
            for name,y in (("phase",ordinary),("shape",independent)):
                delta=(residual*y).sum(-1,keepdim=True)*y
                records(saved,panel,fold,arm+"_"+name,0,42,(p+physical(delta,p)).cpu())
        print(f"Fold {fold}: scored sealed oscillator and fixed-direction controls on {len(p)} windows",flush=True)
    full=with_columns(pd.DataFrame(saved))
    anchor_parity(full,readonly,ANCHOR,ANCHOR)
    compare=[(k,ANCHOR) for k in sorted(set(full.arm)-{ANCHOR})]
    for tail in ("fixed","phase","shape"):
        compare.extend((a+"_"+tail,k+"_"+tail) for a in ("ordered","nominal")
                       for k in ("constant","reversed","trend") if a!=k)
    stats=fit_scores(full,compare,[0])
    OUT.mkdir(exist_ok=True)
    full.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    stats.to_csv(OUT/"paired.csv",index=False)
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),issued=sha_file(ISSUED/"receipt.json"),
                 anchors=sha_file(EXPERTS/"receipt.json"),truth_assisted=["phase","shape"],
                 new_confirmation_opened=0,native_denoises=0)
    print(stats.query("rate==0 and view=='full' and metric=='mse' and reference==@ANCHOR")
          [["arm","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run()
