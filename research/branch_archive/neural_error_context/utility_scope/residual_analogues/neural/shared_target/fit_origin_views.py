"""Matched measured-only retraining on repeated or genuinely shifted issue starts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from fit_material import REFERENCES, banks, set_device
from issue_measured import restore as base_model
from kinematics_data import digest
from measured_attention import ANCHOR, ID, OUT as BASE, StateReadout, available, batches, choose, train
from physical_metrics import rows
from projected_phase import short_issues
from episode_data import Support
from revision_data import load_roles
from revision_refs import compare_simple

HERE=Path(__file__).resolve().parent
OUT=HERE/"origin_fit"
SEED=42
KEYS=("signed_native","motion_native")
VARIANTS=("repeat_base","shifted_real")
METRICS=("mse","dynamic","mean_field","lag1","lag4","first","early5","late5","energy")
ARMS=[part+"_"+k for part in VARIANTS for k in KEYS]


def schedules(index,anc):
    start=batches(index,SEED,720)
    slots=anc.assign(pos=np.arange(len(anc))+len(index)).pivot(index="file",columns="shift",values="pos")
    assert list(slots.columns)==[0,4,8] and len(slots)==31 and not slots.isna().any().any()
    rng=np.random.default_rng(SEED+201)
    result={k:[] for k in VARIANTS}
    for step,one in enumerate(start):
        from_file=index.file.iloc[one[-4:]].to_numpy()
        phase=rng.integers(1,3,len(from_file))
        chosen=slots.loc[from_file].to_numpy()
        result["repeat_base"].append(np.concatenate((one[:-4],chosen[:,0])))
        result["shifted_real"].append(np.concatenate((one[:-4],chosen[np.arange(len(from_file)),phase])))
    n=len(index)
    assert all(set(k[-4:])<=set(range(n,n+len(anc))) for series in result.values() for k in series)
    return result


def predict(model,f,k):
    return torch.cat([model(*(v[j:j+12] for v in f),k)[0] for j in range(0,len(f[0]),12)])


@torch.inference_mode()
def score(root,bank,index,training):
    values=[]
    meta=index[list(ID)+["shift"]].to_dict("records")
    y,center=bank["y"],bank[ANCHOR]
    for s in (360,720):
        for label,v in [(k,bank[k]) for k in REFERENCES]:
            values.extend(dict(q,checkpoint=s) for q in rows(meta,label,v,y,center))
        for variant in VARIANTS:
            for a in KEYS:
                path=root/variant/f"{a}_{s}.pt"
                assert training[variant][a]["weights"][str(s)]==digest(path)
                net=StateReadout().cuda().eval()
                net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
                p=center+predict(net,available(bank,a),a)
                values.extend(dict(q,checkpoint=s) for q in rows(meta,variant+"_"+a,p,y,center))
        prior=base_model("signed_native",BASE/"42",s)
        p=center+predict(prior,available(bank,"signed_native"),"signed_native")
        values.extend(dict(q,checkpoint=s) for q in rows(meta,"previous_signed_native",p,y,center))
    return pd.DataFrame(values)


def report(raw):
    assert not raw.duplicated([*ID,"shift","checkpoint","arm","lead"]).any()
    assert raw.groupby([*ID,"shift","checkpoint","arm"]).lead.size().eq(20).all()
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False)
    t=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                 late5=raw.mse.where(raw.lead.ge(16)))
    keys=["panel","stratum","checkpoint","role","domain","rate","file","arm"]
    f=t.groupby(keys)[list(METRICS)].mean().reset_index()
    f.to_csv(OUT/"physical_files.csv",index=False)
    all_=[]
    for (p,s,c),g in f.groupby(keys[:3]):
        for arm in ARMS:
            for ref in [v for v in (*ARMS,ANCHOR,"native","previous_signed_native") if arm!=v]:
                use=g[g.arm.isin((arm,ref))]
                for k in METRICS[:8]:
                    out=paired(use,k,"arm",arm,ref)
                    level=use.groupby("arm")[k].mean()
                    all_.append(dict(panel=p,stratum=s,checkpoint=c,arm=arm,reference=ref,metric=k,
                                     absolute=level[arm],reference_absolute=level[ref],**out))
    pd.DataFrame(all_).to_csv(OUT/"paired.csv",index=False)
    curves=t.groupby([*keys,"lead"]).mse.mean().groupby(level=["panel","stratum","checkpoint","arm","lead"]).mean().reset_index()
    curves.to_csv(OUT/"curves.csv",index=False)
    names=dict(native="Native DiPred",simple_refit="Frozen SimpleRes",previous_signed_native="Ordinary training",
               shifted_real_signed_native="Shifted starts, signed",repeat_base_signed_native="Repeated start, signed",
               shifted_real_motion_native="Shifted starts, motion",repeat_base_motion_native="Repeated start, motion")
    for (p,s),g in curves[curves.checkpoint.eq(720)].groupby(["panel","stratum"]):
        display=g.pivot(index="lead",columns="arm",values="mse")
        assert display.index.tolist()==list(range(1,21))
        render(display,names,OUT/f"{p}_{s}")


def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    data,rows_meta,lineage=banks()
    f,fi=choose(data,rows_meta,"fit")
    v,vi=choose(data,rows_meta,"development")
    archive,meta,source=load_roles(("fit","source_selection"),["x","y",*REFERENCES])
    compare_simple(archive)
    archive["support"]=short_issues(archive["x"],Support())
    mask=meta.role.eq("fit").to_numpy()
    train_views={k:v[mask] for k,v in archive.items()}
    test_views={k:v[~mask] for k,v in archive.items()}
    same=meta[mask].reset_index(drop=True)
    other=meta[~mask].reset_index(drop=True).assign(panel="staggered",stratum="all")
    assert set(fi.file)==set(same.file) and set(vi.file)==set(other.file)
    assert set(fi.file).isdisjoint(other.file) and not set(meta[mask].file).intersection(set(meta[~mask].file))
    evidence=pd.read_csv(HERE/"records"/"training_start_identity.csv")
    assert evidence.query('group=="exact_training_window"').shape[0]==31
    assert evidence.query('group=="new_origin_training_file"').shape[0]==62
    same_files=fi.file.to_numpy()
    combined={k:torch.cat((u,train_views[k])) for k,u in f.items()}
    coindex=np.concatenate((same_files,same.file.to_numpy()))
    ratio=schedules(fi,same)
    assert all(np.array_equal(coindex[x],coindex[y]) for x,y in zip(ratio["repeat_base"],ratio["shifted_real"]))
    risk=json.loads((BASE/"42"/"receipt.json").read_text())["training_risk_scale"]
    models={}
    for tag,seq in ratio.items():
        root=OUT/tag
        root.mkdir(exist_ok=True)
        models[tag]={}
        for arm in KEYS:
            models[tag][arm]=train(root,arm,available(combined,arm),combined[ANCHOR],combined["y"],
                                  seq,SEED,risk,(360,720))
    full=pd.concat((score(OUT,v,vi.assign(shift=-1),models),score(OUT,test_views,other,models)),ignore_index=True)
    report(full)
    item=dict(code=digest(Path(__file__)),native_calls=0,source=lineage,staggered_archive=source,
              identity_audit=digest(HERE/"records"/"training_start_identity.csv"),fit_original_files=fi.file.nunique(),
              held_original_files=vi.file.nunique(),equal_file_sequence=True,trained_heads=models,
              raw_physical_rows=len(full),matched_first_eight_slots=True,known_windows_in_repeat=31,
              shifted_windows_in_candidate=62, confirmation_opened=0)
    (OUT/"receipt.json").write_text(json.dumps(item,indent=2)+"\n")
    print("Both measured origin training schedules scored",len(full),"physical leads.",flush=True)


if __name__=="__main__":
    main()
