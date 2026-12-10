"""Rebuild frozen points only from previous caches and derive exact risk quadratics."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from episode_data import Support
from fit_material import HISTORY, inputs, model_from, output, set_device
from frozen_inputs import load_activity, load_registered
from history_basis import XOnlyCenter
from kinematics_data import digest
from material import ANCHOR
from projected_phase import short_issues
from readout_data import VALID

from features import CHUNKS, MODES, feature_packs

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
CACHE=Path(os.environ.get("DIPRED_CONDITIONAL_RELIABILITY_CACHE","/tmp/dipred-conditional-reliability"))
MODELS=("history_material","native_material")
BASELINES=("native",ANCHOR,"prior_final",HISTORY,"ordinary_logit","empirical","fforma6")
SEED=42
STEP=720


def orthogonality(s,y,h,m):
    """Per-lead sufficient statistics for squared physical risk."""
    mean=lambda a:a.mean((1,3,4))
    da=h.double()-s.double()
    db=m.double()-s.double()
    e=y.double()-s.double()
    return torch.stack((mean(e.square()),mean(da.square()),mean(db.square()),mean(da*db),mean(e*da),mean(e*db)),dim=-1)


def atomic(payload,path):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(f".{os.getpid()}.part")
    torch.save(payload,tmp)
    tmp.replace(path)


def canon():
    roots=BASE/"replication"/str(SEED)
    ri=json.loads((roots/"receipt.json").read_text())
    helper=Support()
    base,bi,rec=load_registered(VALID,XOnlyCenter(),helper)
    p,pi,acc=load_activity("development")
    bi["panel"],bi["stratum"]="canonical","canonical"
    pi["panel"]="activity"
    networks={}
    for arm in MODELS:
        f=roots/f"{arm}_{STEP}.pt"
        assert ri["training"][arm]["weights"][str(STEP)]==digest(f)
        networks[arm]=model_from(f)
    records=[]
    for bank,index in ((base,bi),(p,pi)):
        bank["support"]=torch.cat([short_issues(part.contiguous(),helper) for part in bank["x"].split(24)])
        predictions={a:[] for a in MODELS}
        for first in range(0,len(index),12):
            ids=np.arange(first,min(first+12,len(index)))
            for arm in MODELS:
                d,*_=output(networks[arm],inputs(bank,ids,arm),arm)
                predictions[arm].append(bank[ANCHOR][ids]+d)
        predictions={k:torch.cat(v) for k,v in predictions.items()}
        records.append((bank,index,predictions))
    assert len(bi)==372 and len(pi)==42
    return records,dict(checkpoint=digest(roots/"receipt.json"), canonical=rec, activity=acc)


def extension():
    nested=BASE/"controlled_transfer"
    needed=json.loads((nested/"issue.json").read_text())
    target=json.loads((nested/"target.json").read_text())
    issued=Path(os.environ.get("DIPRED_CONTROLLED_TRANSFER_CACHE","/tmp/dipred-controlled-transfer-v1"))
    pa,pb=issued/needed["issued_path"],issued/target["target_path"]
    assert digest(pa)==needed["issued_sha256"]==target["issued_sha256"]
    assert digest(pb)==target["target_sha256"]
    archive=torch.load(pa,map_location="cpu",weights_only=False)
    future=torch.load(pb,map_location="cpu",weights_only=False)
    assert torch.equal(future["y"][::2,:,1::2],future["y"][1::2,:,:10])
    index=pd.DataFrame(archive["rows"]).assign(stratum="existing_extension")
    fields=archive["prediction"]
    bank={k:fields[k].cuda() for k in BASELINES}
    bank.update(x=archive["x"].cuda(),y=future["y"].cuda())
    tool=Support()
    bank["support"]=torch.cat([short_issues(part.contiguous(),tool) for part in bank["x"].split(24)])
    predict={a:fields[f"{a}__{SEED}"].cuda() for a in MODELS}
    return [(bank,index,predict)],dict(issue=needed["issued_sha256"],target=target["target_sha256"])


def check(pools):
    prior=pd.read_csv(BASE/"replication"/str(SEED)/"physical_leads.csv.gz",
                      usecols=["file","domain","role","member","origin","rate","panel","arm","lead","mse","checkpoint"])
    idcols=["file","domain","role","member","origin","rate","panel","arm"]
    prior=prior.loc[prior.checkpoint.eq(STEP)&prior.arm.isin(MODELS)]
    merged=[]
    for bank,index,p in pools:
        for a in MODELS:
            fast=(bank["y"]-p[a]).square().mean(dim=(1,2,3,4)).cpu().numpy()
            merged.append(index[idcols[:-1]].assign(arm=a,replayed=fast))
    probe=pd.concat(merged).merge(prior.groupby(idcols).mse.mean().reset_index(),on=idcols,validate="one_to_one")
    assert len(probe)==414*2
    relative=np.abs(probe.replayed-probe.mse)/probe.mse.clip(lower=1e-9)
    assert relative.max()<.003
    return float(relative.max())


def make(records,path):
    blocks=[]
    for bank,index,fields in records:
        for a in range(0,len(index),16):
            z=slice(a,min(a+16,len(index)))
            x,err,b,h,s,y=[bank[k][z] for k in ("x","support","native",HISTORY,ANCHOR,"y")]
            p,q=fields[MODELS[0]][z],fields[MODELS[1]][z]
            f=feature_packs(x,err,b,h,s,p,q)
            risk=orthogonality(s,y,p,q)
            assert all(torch.isfinite(v).all() for v in f.values())
            # Check risk decomposes the actual frozen endpoints.
            t0,aa,bb,ab,ea,eb=risk.unbind(-1)
            for mode,computed in ((p,t0+aa-2*ea),(q,t0+bb-2*eb)):
                actual=(y.double()-mode.double()).square().mean((1,3,4))
                assert torch.allclose(actual,computed,rtol=2e-9,atol=2e-12)
            blocks.append(dict(meta=index.iloc[z].to_dict("records"), feats={a:v.cpu() for a,v in f.items()},
                stats=risk.cpu(),fields={k:v.cpu() for k,v in
                   {**{k:bank[k][z] for k in BASELINES},**{m:fields[m][z] for m in MODELS},"y":y}.items()}))
    payload={k:{j:torch.cat([b[k][j] for b in blocks]) for j in blocks[0][k]}
             for k in ("feats","fields")}
    payload.update(stats=torch.cat([b["stats"] for b in blocks]),meta=sum((v["meta"] for v in blocks),[]))
    atomic(payload,path)
    return dict(sha256=digest(path),file=path.name,total=len(payload["meta"]))


@torch.inference_mode()
def main():
    set_device()
    reference,info=canon()
    compare=check(reference)
    hold,extra=extension()
    tag=hashlib.sha256(json.dumps(dict(code=digest(Path(__file__)),feats=digest(HERE/"features.py"),
                                      prior=info,extra=extra),sort_keys=True).encode()).hexdigest()[:20]
    ids={}
    for n,records in (("development",reference),("extension",hold)):
        name=CACHE/f"{n}-{tag}.pt"
        ids[n]=make(records,name)
        print("Saved",ids[n]["total"],n,"same-window field sets",flush=True)
    out=dict(info=info,extra=extra,cache=ids,extract=digest(Path(__file__)),feats=digest(HERE/"features.py"),
             candidate_step=STEP,candidate_seed=SEED,paired_existing_physical_max_relative=compare,
             extras_in_calibrator_training=False, added_native_calls=0,confirmation_files_opened=0,
             archive_group_lengths=list(CHUNKS))
    (HERE/"extract.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()
