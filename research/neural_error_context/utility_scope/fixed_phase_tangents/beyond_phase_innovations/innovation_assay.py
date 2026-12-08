"""Cross-fit legal non-phase innovation probes, issue sealed forecasts, and score."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from calibration_data import held_archive, source
from differential_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from phase_basis import fit, infer, limit, oracle, weights
from piv_bridge import common
from run_phase import OUT as PHASE, SEEDS, locked
from stage_refinement_fields import filestamp, trusted_bank

from innovation_packets import HERE, NUM, input_tensors, measured, numeric_inputs, numeric_targets, training
from phase_removed_geometry import ARMS, coefficient_terms, field

OUT=HERE/"assay"
READERS={
    "native_clock":("native_innovation",None),
    "native_support":("native_innovation","aligned"),
    "native_scrambled":("native_innovation","shifted"),
    "history_clock":("history_innovation",None),
    "history_support":("history_innovation","aligned"),
    "shifted_native_support":("shifted_innovation","aligned"),
}
DIMS=(1,3,4)


def features(p,way,context):
    lead=p["lead"]
    return lead if context is None else torch.cat((lead,p["context"][way][context]),dim=-1)


def estimates(p,y,rows):
    w=weights(rows,y.device)*p["scale"].flatten().square()
    w=w/w.mean()
    m={a:coefficient_terms(z,y-p["base"])/p["scale"] for a,z in p["bands"].items()}
    return {k:{a:b.cpu() for a,b in fit(features(p,b,c),m[b],w,.3).items()} for k,(b,c) in READERS.items()}


@torch.inference_mode()
def issue_points(p,models):
    base=p["base"]
    pts={"frozen":base.cpu()}
    updates={}
    for k,(a,b) in READERS.items():
        f=features(p,a,b)
        coeff=torch.stack([infer(f,{a:v.to(f.device) for a,v in m[k].items()}) for m in models]).mean(0)
        coeff=limit(coeff*p["scale"],p["budget"])
        d=field(p["bands"][a],coeff,base)
        cap=d.square().mean(DIMS).sqrt()
        assert (cap<=p["budget"]+3e-8).all()
        updates[k]=d.cpu()
        pts[k]=(base+d).cpu()
    return dict(point=pts,actions=updates,bands={a:v.cpu() for a,v in p["bands"].items()},
                budget=p["budget"].cpu(),rank=p["rank"].cpu())


def long_rows(m,seed,scope,arm,values):
    t=m.loc[m.index.repeat(20)].reset_index(drop=True)
    return t.assign(scope=scope,seed=seed,arm=arm,lead=np.tile(np.arange(1,21),len(m)),
                    **{a:(v.numpy().reshape(-1) if v.ndim==2 else np.repeat(v.numpy(),20)) for a,v in values.items()})


def measures(y,point,mask,base,delta):
    e=y-point
    def mean(a,v):
        return (a*v).sum(DIMS)/(2*v.sum(DIMS).clamp_min(1))
    visible=mask.all(2,keepdim=True)
    assert (visible.sum((1,2,3,4))>0).all()
    center=e.mean(2,keepdim=True)
    def lag(k):
        v=mask[:,:,k:]*mask[:,:,:-k]
        q=e[:,:,k:]-e[:,:,:-k]
        return ((q.square()*v).sum((1,2,3,4))/(2*v.sum((1,2,3,4)))).cpu()
    raw=y-base
    energy=mean(delta.square(),mask)
    alignment=mean(raw*delta,mask)
    original=mean(raw.square(),mask)
    mse=mean(e.square(),mask)
    torch.testing.assert_close(mse,original-2*alignment+energy,atol=1e-8,rtol=7e-6)
    motion=point-point.mean(2,keepdim=True)
    corr_target=y-y.mean(2,keepdim=True)
    power=(motion.square()*visible).sum((1,2,3,4))
    actual=(corr_target.square()*visible).sum((1,2,3,4))
    fluctuation=(power/(40*visible.sum((1,2,3,4)))).cpu()
    corr=((motion*corr_target*visible).sum((1,2,3,4))/(power*actual).clamp_min(1e-20).sqrt()).cpu()
    return dict(base=original,mse=mse,energy=energy,alignment=alignment,utility=2*alignment-energy,
                dynamic=mean((e-center).square(),visible).mean(1),mean_field=mean(center.square(),visible).squeeze(1),
                lag1=lag(1),lag4=lag(4),fluctuation=fluctuation,fluct_corr=corr)


def evaluate(pack,target,meta,seed,scope,visible=None):
    base=pack["point"]["frozen"]
    valid=torch.ones_like(target[:,:1]) if visible is None else visible[:,None].to(target)
    exact=measures(target,base,valid,base,torch.zeros_like(base))["mse"]
    real=[]
    for k,p in pack["point"].items():
        d=pack["actions"].get(k,torch.zeros_like(base))
        real.append(long_rows(meta,seed,scope,k,measures(target,p,valid,base,d)))
    ideal=[]
    for arm,z in pack["bands"].items():
        ceiling=oracle(z.cuda(),(target-base).cuda(),pack["budget"].cuda(),None if visible is None else visible.cuda()).cpu()
        ideal.append(long_rows(meta,seed,scope,arm,dict(reference=exact,oracle_mse=exact-ceiling,
                                                       cap=pack["budget"],rank=pack["rank"].float())))
    return pd.concat(real,ignore_index=True),pd.concat(ideal,ignore_index=True)


@torch.inference_mode()
def issue_measured():
    setup()
    torch.set_num_threads(4)
    helper=Support()
    bank,_,_=source()
    archive=held_archive()
    for s in SEEDS:
        for j in range(4):
            out=OUT/str(s)/str(j)
            out.mkdir(exist_ok=True,parents=True)
            _,f,sc,_=locked(s,j)
            source_,y,p=training(s,j,bank,f,sc,helper)
            models=estimates(p,y,source_)
            torch.save(models,out/"fit.pt")
            scope,meta,target,q,identity=measured(s,j,archive,helper)
            forecast_=issue_points(q,[models])
            rows=meta[["file","group","origin","boundary","rate","input_sha256"]]
            r,z=evaluate(forecast_,target.cpu(),rows,s,scope)
            reference=PHASE/str(s)/str(j)
            known=pd.read_csv(reference/"held_leads.csv.gz").query('arm=="phase_lead"')
            same=r.query('arm=="frozen"').merge(known,on=["file","input_sha256","lead"],validate="one_to_one")
            assert len(same)==len(known)
            np.testing.assert_allclose(same.base,same.mse_y,rtol=5e-6,atol=5e-9)
            r.to_csv(out/"leads.csv.gz",index=False,compression=GZIP)
            z.to_csv(out/"oracle.csv.gz",index=False,compression=GZIP)
            save(out,scope=scope,seed=s,fold=j,held=len(rows),source_windows=len(source_),
                 source_groups=sorted(source_.group.unique().astype(int).tolist()),
                 held_groups=sorted(meta.group.unique().astype(int).tolist()),code=filestamp(__file__),
                 baseline=identity,new_native_denoises=0,new_confirmation_opened=0)
            print(s,j,scope,"matched once-issued innovations scored",flush=True)


@torch.inference_mode()
def issue_test():
    from dataset_v5 import LOCAL

    setup()
    torch.set_num_threads(4)
    helper=Support()
    raw,note=trusted_bank("poitiers_inputs")
    point,record=trusted_bank("poitiers_predictions")
    h=PHASE/"poitiers"
    meta=json.loads((h/"receipt.json").read_text())
    path=LOCAL/"fixed_blend_residual"/meta["bank"]
    assert raw["rows"]==point["rows"] and not record["read_future"] and not meta["target_opened"]
    assert filestamp(path)==meta["bank_sha256"]
    final=torch.load(path,map_location="cpu",weights_only=True)
    rate=np.full(len(raw["rows"]),2)
    p=common(pd.DataFrame(dict(rate=rate)),raw["raw"])
    f=note["scale"]
    numeric,registry,identity=numeric_inputs()
    num_rate=torch.as_tensor(registry.rate.to_numpy(),device="cuda")
    rate=torch.as_tensor(rate,device="cuda")
    dirs={}
    for seed in SEEDS:
        tag=str(seed)
        trained=[]
        for j in range(4):
            root=OUT/tag/str(j)
            trusted(root,"fit.pt")
            trained.append(torch.load(root/"fit.pt",map_location="cpu",weights_only=True))
        b=final[tag]["fields"]
        z=input_tensors(p["x"].cuda(),p["native"].cuda()/f,p["h"].cuda()/f,
                        b["fixed_half"].cuda(), b["phase_lead"].cuda(),b["two_band_scale"].cuda(),rate,helper)
        # Prior measured protocol applies the expanded outer head at old Poitiers.
        dirs.setdefault("poitiers",{})[tag]=issue_points(z,[trained[3]])
        x=numeric["x"].cuda()
        main=numeric["predictions"]
        z=input_tensors(x,main["native"].cuda(),main["spatial_history"].cuda(),main["spatial_midpoint"].cuda(),
                        main[f"history__{tag}"].cuda(),main[f"frozen_calibrated__{tag}"].cuda(),num_rate,helper)
        dirs.setdefault("numeric",{})[tag]=issue_points(z,trained)
        print(seed,"old valid predictions issued without target labels",flush=True)
    root=LOCAL/"fixed_blend_residual"
    for scope,b in dirs.items():
        dest=root/f"innovation_beyond_phase_{scope}.pt"
        tmp=dest.with_suffix(".part")
        torch.save(b,tmp)
        tmp.replace(dest)
        out=OUT/scope
        out.mkdir(exist_ok=True)
        save(out,bank=dest.name,bank_sha=filestamp(dest),targets_opened=False,
             observation_source=identity if scope=="numeric" else filestamp(h/"receipt.json"),
             pinfo="all_four_measured_fits" if scope=="numeric" else "expanded_measured_fit",
             new_native_denoises=0,new_confirmation_opened=0)


def exact_pairs(meta,x,y,expected):
    counter=0
    for _,rows in meta.groupby(["file","boundary"]):
        pair=rows.sort_values("rate")
        assert pair.rate.tolist()==[1,2]
        a,b=pair.index.tolist()
        assert torch.equal(x[a,:,1::2],x[b,:,-10:]) and torch.equal(x[a,:,-1],x[b,:,-1])
        assert torch.equal(y[a,:,1::2],y[b,:,:10])
        counter+=1
    assert counter==expected


def score_test():
    from dataset_v5 import LOCAL
    from poitiers_refinement import old_data

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    for scope in ("poitiers","numeric"):
        out=OUT/scope
        lock=json.loads((out/"receipt.json").read_text())
        bank=LOCAL/"fixed_blend_residual"/lock["bank"]
        assert not lock["targets_opened"] and lock["bank_sha"]==filestamp(bank)
        issued=torch.load(bank,map_location="cpu",weights_only=True)
        if scope=="numeric":
            p,meta0,_=numeric_inputs()
            labels,yhash=numeric_targets()
            assert [(m["file"],m["rate"],m["boundary"],m["origin"]) for m in labels["rows"]]==[
                     (m.file,m.rate,m.boundary,m.origin) for _,m in meta0.iterrows()]
            y=labels["y"]
            exact_pairs(meta0,p["x"],y,26)
            mask=None
            meta=meta0[["file","group","origin","boundary","rate"]]
        else:
            p,yhash,labels=old_data(True)
            y,mask=labels["y"],labels["mask"]
            meta=pd.DataFrame(p["rows"])[["file","group","origin"]].assign(rate=2,boundary=-1)
        points,oracles=[],[]
        for s,pt in issued.items():
            r,z=evaluate(pt,y,meta,int(s),scope,mask)
            points.append(r)
            oracles.append(z)
        dest=out/"score"
        dest.mkdir(exist_ok=True)
        pd.concat(points,ignore_index=True).to_csv(dest/"leads.csv.gz",index=False,compression=GZIP)
        pd.concat(oracles,ignore_index=True).to_csv(dest/"oracle.csv.gz",index=False,compression=GZIP)
        save(dest,issue=filestamp(out/"receipt.json"),target=yhash,new_native_denoises=0,new_confirmation_opened=0)
        print(scope,len(meta),"registered test windows scored",flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("phase",choices=("measured","issue","score"))
    {"measured":issue_measured,"issue":issue_test,"score":score_test}[a.parse_args().phase]()
