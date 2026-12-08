"""Test whether the existing signed span adds to the strongest lead-only phase readout."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from calibration_data import held_archive, held_fold
from differential_data import Support
from fit_dynamic import setup
from fit_mixed_piv import base_meta
from fit_phase import GZIP, save, trusted
from phase_basis import basis, descriptors, infer as ridge_apply, limit, reconstruct, rms
from piv_bridge import SPLITS, loaded_bridge
from ridge_field_refinement import forecast
from run_phase import OUT as PHASE, SEEDS, inputs, locked
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp
from train_phase_state import packet

from fit_phase_transport_span import HERE, OUT as FIT, PRIOR, prep, infer
from span_model import ARMS

OUT=HERE/"complement"
DIMS=(1,3,4)


def forecast_lead(k,x,b,raw,fac,g,prior):
    phase,d,r,refs=inputs(k,x,b,raw,fac,g,1.)
    point=refs["two_band_scale"]
    z=basis(phase["aligned"],d,r,"aligned")
    budget=rms(r)
    a=limit(ridge_apply(descriptors(k,"lead"),prior)*k.scale.flatten()[:,None,None],budget)
    return (point+reconstruct(z,a,point)).cpu(),budget.cpu()


def orth_join(base,lead,v,cap):
    phase=lead-base
    u=phase/rms(phase).clamp_min(1e-14)[:,None,:,None,None]
    fields={}
    budgets=[]
    for a,p in v.items():
        d=p-base
        perp=d-(d*u).mean(DIMS,keepdim=True)*u
        fields[a]=perp
        budgets.append(rms(perp))
    current=rms(phase)
    free=(cap.square()-current.square()).clamp_min(0).sqrt()
    valid=torch.stack(budgets).min(0).values>1e-12
    required=torch.where(valid,torch.minimum(rms(fields["signed_span"]),free),0.)
    result={}
    for a,d in fields.items():
        factor=required/rms(d).clamp_min(1e-14)
        correction=d*factor[:,None,:,None,None]
        torch.testing.assert_close(rms(correction),required,rtol=8e-6,atol=3e-9)
        assert float(((phase*correction).mean(DIMS)).abs().max())<5e-9
        assert (rms(phase+correction)<=torch.maximum(cap,current)+2e-7).all()
        result[a]=correction
    return result


def scores(lead,raw,y,meta,seed,scope,mask=None):
    visibility=torch.ones_like(y[:,:1]) if mask is None else mask[:,None].to(y)
    area=visibility.mean(DIMS)
    err=y-lead
    reference=(err.square()*visibility).mean(DIMS)/area
    r=[]
    m=meta.loc[meta.index.repeat(20)].reset_index(drop=True).assign(lead=np.tile(np.arange(1,21),len(meta)))
    for a,d in raw.items():
        a0=(err*d*visibility).mean(DIMS)/area
        energy=(d.square()*visibility).mean(DIMS)/area
        point=((err-d).square()*visibility).mean(DIMS)/area
        v=dict(reference=reference,mse=point,alignment=a0,energy=energy)
        r.append(m.assign(seed=seed,scope=scope,arm=a,**{k:z.flatten().numpy() for k,z in v.items()}))
    return pd.concat(r,ignore_index=True)


@torch.inference_mode()
def issue():
    from dataset_v5 import LOCAL

    setup()
    torch.set_num_threads(4)
    helper=Support()
    cache=held_archive()
    for seed in SEEDS:
        for j in range(4):
            scope,meta,k,y,refs=held_fold(j,seed,cache)
            m,*_=loaded_bridge(j)
            ids=np.flatnonzero(m.panel.eq(scope)&m.group.isin(SPLITS[j]))
            assert meta.input_sha256.tolist()==base_meta(m.iloc[ids]).input_sha256.tolist()
            w,fac,scalar,identity=locked(seed,j)
            d=forecast(k,w)-k.mean
            n=refs["native"].cuda()
            x=cache[2]["x"][ids].cuda()
            phase=PHASE/str(seed)/str(j)
            trusted(phase,"fit.pt")
            h=torch.load(phase/"fit.pt",map_location="cpu",weights_only=True)["phase_lead"]
            lead,cap=forecast_lead(k,x,n,d,fac,scalar,{a:b.cuda() for a,b in h.items()})
            p=packet(k,x,n,d,fac,scalar,helper)
            leaf=FIT/str(seed)/str(j)
            memo=trusted(leaf,"linear.pt")
            z=prep(x,p,dict(native=n,history=cache[2]["h"][ids].cuda()),k.mean,helper,memo["source_beta"])
            nets={}
            for arm in ARMS:
                path=leaf/arm
                name=f"step{PRIOR}.pt"
                trusted(path,name)
                nets[arm]={PRIOR:torch.load(path/name,map_location="cpu",weights_only=True)}
            linear=torch.load(leaf/"linear.pt",map_location="cpu",weights_only=True)
            values=infer(z,nets,linear)
            f=scores(lead,orth_join(values[f"two_band_scale/{PRIOR}"],lead,
                                  {arm:values[f"{arm}/{PRIOR}"] for arm in ARMS},cap),y.cpu(),
                     meta[["file","group","rate","origin","input_sha256"]],seed,scope)
            historic=pd.read_csv(phase/"held_leads.csv.gz").query('arm=="phase_lead"')
            same=f.query('arm=="signed_span"').merge(historic,on=["file","input_sha256","lead"],validate="one_to_one")
            assert len(same)==len(y)*20
            np.testing.assert_allclose(same.reference,same.mse_y,rtol=6e-6,atol=3e-9)
            out=OUT/str(seed)/str(j)
            out.mkdir(exist_ok=True,parents=True)
            f.to_csv(out/"leads.csv.gz",index=False,compression=GZIP)
            save(out,scope=scope,seed=seed,fold=j,old_phase=filestamp(phase/"receipt.json"),
                 span_fit=filestamp(leaf/"receipt.json"),code=filestamp(__file__),
                 new_native_denoises=0,new_confirmation_opened=0)
    m1=json.loads((PHASE/"poitiers"/"receipt.json").read_text())
    m2=json.loads((FIT/"poitiers"/"receipt.json").read_text())
    assert not m1["target_opened"] and not m2["future_labels_used"]
    root=LOCAL/"fixed_blend_residual"
    a=root/m1["bank"]
    b=root/m2["bank"]
    assert filestamp(a)==m1["bank_sha256"] and filestamp(b)==m2["bank_sha"]
    original=torch.load(a,map_location="cpu",weights_only=True)
    saved=torch.load(b,map_location="cpu",weights_only=True)
    result={}
    for s,z in saved.items():
        lead=original[s]["fields"]["phase_lead"]
        cap=rms(original[s]["ridge"])
        base=z["values"][f"two_band_scale/{PRIOR}"]
        result[s]=dict(lead=lead,actions=orth_join(base,lead,{arm:z["values"][f"{arm}/{PRIOR}"] for arm in ARMS},cap))
    target=root/"phase_forecast_complement_poitiers.pt"
    tmp=target.with_suffix(".part")
    torch.save(result,tmp)
    tmp.replace(target)
    loc=OUT/"poitiers"
    loc.mkdir(exist_ok=True,parents=True)
    save(loc,bank=target.name,bank_sha=filestamp(target),opened=False,
         code=filestamp(__file__),new_native_denoises=0,new_confirmation_opened=0)


def score():
    from dataset_v5 import LOCAL
    from poitiers_refinement import old_data

    torch.set_num_threads(4)
    loc=OUT/"poitiers"
    note=json.loads((loc/"receipt.json").read_text())
    path=LOCAL/"fixed_blend_residual"/note["bank"]
    assert note["opened"] is False and filestamp(path)==note["bank_sha"]
    bank=torch.load(path,map_location="cpu",weights_only=True)
    old,y_sha,truth=old_data(True)
    meta=pd.DataFrame(old["rows"])[["file","group","origin"]].assign(rate=2)
    scored=pd.concat([scores(v["lead"],v["actions"],truth["y"],meta,int(s),"poitiers",truth["mask"])
                      for s,v in bank.items()],ignore_index=True)
    sink=loc/"score"
    sink.mkdir(exist_ok=True)
    scored.to_csv(sink/"leads.csv.gz",index=False,compression=GZIP)
    save(sink,issued=filestamp(loc/"receipt.json"),truth=y_sha,
         new_native_denoises=0,new_confirmation_opened=0)
    prior=pd.read_csv(PHASE/"poitiers"/"held_leads.csv.gz").query('arm=="phase_lead"')
    same=scored.query('arm=="signed_span"').merge(prior,on=["file","origin","seed","lead"],validate="one_to_one")
    assert len(same)==35*3*20
    np.testing.assert_allclose(same.reference,same.mse_y,rtol=6e-6,atol=4e-9)
    tables=[scored]
    for seed in SEEDS:
        for j in range(4):
            q=OUT/str(seed)/str(j)
            trusted(q,"leads.csv.gz")
            tables.append(pd.read_csv(q/"leads.csv.gz"))
    x=pd.concat(tables,ignore_index=True)
    rows=[]
    for name,t in x.groupby("scope"):
        r=t.groupby(["group","file","arm","seed"])[["reference","mse"]].mean().groupby(["group","file","arm"]).mean()
        for arm,u in r.groupby(level="arm"):
            rows.append(dict(scope=name,arm=arm,reference="phase_lead",**boot(u[["mse","reference"]],gain)))
        peer=r.mse.unstack("arm")
        for a in ("shifted_span","unsigned_span"):
            rows.append(dict(scope=name,arm="signed_span",reference=a,**boot(peer[["signed_span",a]],gain)))
    doc=pd.DataFrame(rows)
    doc.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=filestamp(__file__),new_native_denoises=0,new_confirmation_opened=0)
    print(doc.round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("issue","score"))
    (issue if p.parse_args().phase=="issue" else score)()
