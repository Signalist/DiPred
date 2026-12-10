"""Separate observation acquisition, frozen field issuance and supervised labels."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/"native_query_reliability"
META=PREVIOUS/"refinement_support_metadata"
MIXED=HERE.parent/"mixed_piv_state"
OUT=HERE/"source"
FOLDS=tuple(range(4))
SEEDS=(42,7,109)


def bank_path(name):
    from dataset_v5 import LOCAL
    d=LOCAL/"fixed_blend_residual"
    d.mkdir(exist_ok=True,parents=True)
    return d/f"{name}.pt"


def filestamp(path):
    with Path(path).open("rb") as stream:
        h=sha256()
        for b in iter(lambda:stream.read(2**20),b""):
            h.update(b)
    return h.hexdigest()


def trusted_bank(stage):
    receipt=json.loads((OUT/f"{stage}.json").read_text())
    p=bank_path(stage)
    assert filestamp(p)==receipt["sha256"]
    record=torch.load(p,map_location="cpu",weights_only=True)
    if "rows_json" in record:
        record["rows"]=json.loads(record.pop("rows_json"))
    return record,receipt


def atomic_bank(name,fields,**meta):
    OUT.mkdir(exist_ok=True,parents=True)
    p=bank_path(name)
    dest=OUT/f"{name}.json"
    draft=p.with_suffix(".part")
    payload=dict(fields)
    if "rows" in payload:
        payload["rows_json"]=json.dumps(payload.pop("rows"),default=lambda x:x.item())
    torch.save(payload,draft)
    draft.replace(p)
    record=dict(**meta,sha256=filestamp(p),cache_name=p.name,code=filestamp(Path(__file__)),new_confirmation_opened=0)
    temp=dest.with_suffix(".part")
    temp.write_text(json.dumps(record,sort_keys=True,indent=2)+"\n")
    temp.replace(dest)


def selection():
    from issue_measured_source import ENDPOINTS
    proof=json.loads((META/"receipt.json").read_text())
    assert proof["no_new_velocity_bytes_read"] and proof["new_confirmation_opened"]==0
    p=META/"roster.json"
    assert filestamp(p)==proof["products"]["roster.json"]
    q=json.loads(p.read_text())
    assert len(q)==15
    return [dict(row["record"],panel="fixed_blend_refinement",ends=list(ENDPOINTS)) for row in q]


def extract(kind,files=None):
    from acquire import take_source
    cases=selection()
    xs,registries=[],[]
    for case in cases:
        if files is not None and case["file"] not in files:
            continue
        data,meta=take_source(case,kind)
        assert data.shape==(4,2,20,32,64) and data.isfinite().all()
        assert len(meta)==4
        xs.append(data.float().contiguous())
        registries.extend(dict(m,file=str(m["file"]),group=int(m["group"]),domain="real_controlled_cylinder") for m in meta)
    return torch.cat(xs),registries


def observed():
    x,rows=extract("observed")
    p=pd.DataFrame(rows)
    assert len(p)==60 and len(x)==60 and p.file.nunique()==15
    assert (p.dt-p.rate*.02).abs().max()<2e-5
    assert p.groupby(["file","boundary"]).rate.nunique().eq(2).all()
    atomic_bank("observed",dict(x=x,rows=rows),roster=filestamp(META/"roster.json"),
                original_count=15,windows=len(x),future_values_read=False,new_native_denoises=0)
    print("Observed refinement source staged",len(x),flush=True)


@torch.no_grad()
def issue():
    from acquire_poitiers import sha_file
    from episode_data import Support
    from fit_measured_scope import OUT as SPECIALIST
    from fit_operator import predict,restore
    from issue_history_response import PureHistory
    from issue_prospective_band import Forecaster,TIMES
    from issue_source_anchors import reference_batch
    from local_context_operator import CUTS,SCALE,observed_features,pool,query_features
    from train_prefix import configure

    configure()
    torch.set_num_threads(4)
    p,pre=trusted_bank("observed")
    approved=json.loads((OUT/"observed_disjoint.json").read_text())
    assert approved["observed_receipt"]==filestamp(OUT/"observed.json")
    use=approved["admitted_rows"]
    rows=pd.DataFrame(p["rows"]).iloc[use].reset_index(drop=True)
    x=p["x"][use]
    forecaster=Forecaster()
    helper=Support()
    anchors={j:PureHistory(j) for j in (0,1,2)}
    models={}
    fingerprints={}
    for seed in SEEDS:
        parent=SPECIALIST/str(seed)
        release=json.loads((parent/"receipt.json").read_text())
        for fold in FOLDS:
            slot=f"{fold}/expanded_motion"
            path=parent/slot
            assert release["fits"][slot]==sha_file(path/"receipt.json")
            models[seed,fold]=restore(path,480)
            fingerprints[f"{seed}/{fold}"]=sha_file(path/"step480.pt")
    raw={k:torch.empty_like(x) for k in ("x","b","v","simple")}
    predictions={f"{s}/{j}":torch.empty_like(x) for s in SEEDS for j in FOLDS}
    counts=0
    for rate,at in rows.groupby("rate"):
        for ix in np.array_split(at.index.to_numpy(),max(1,(len(at)+3)//4)):
            history=x[ix].cuda().contiguous()
            shared,others=forecaster(history,int(rate))
            engine=forecaster.spatial.engine
            assert engine.steps==TIMES and engine.reference.denoises==4*len(ix)
            counts+=engine.reference.denoises
            b=shared["native"].cuda()
            strong=shared["strong_state_history"].cuda()
            h=torch.stack([z["strict_full"] for z in others.values()]).mean(0).cuda()
            bases={}
            for k,v in anchors.items():
                bases[k]=reference_batch(history,int(rate),b,h,strong,[v])[0][:,0].cuda()
            first,residual=observed_features(history,helper)
            displacement=torch.cat([history[:,:,t:t+4]-history[:,:,t-1:t+3] for t in CUTS],dim=2)
            coarse=pool(displacement)/SCALE
            motion=coarse*(residual.square().mean(dim=2,keepdim=True).sqrt()/
                           coarse.square().mean(dim=2,keepdim=True).sqrt().clamp_min(1e-8))
            for fold in FOLDS:
                center=bases[fold if fold<3 else 0]
                q,d=query_features(history,center,h,b,history.new_full((len(ix),),int(rate)))
                packet=dict(c=center,features=(first,motion,q,d))
                for seed in SEEDS:
                    estimate=predict(models[seed,fold],packet,list(range(len(ix))),"solve_aligned")
                    assert estimate.isfinite().all()
                    predictions[f"{seed}/{fold}"][ix]=estimate.cpu()
            raw["x"][ix],raw["b"][ix]=x[ix],shared["native"]
            raw["v"][ix],raw["simple"][ix]=shared["strong_direct"],shared["simple_refit"]
            print("Shared refinement issues",counts//4,"of",len(x),flush=True)
    assert counts==4*len(x)
    atomic_bank("issue",dict(raw=raw,specialist=predictions,rows=rows.to_dict("records"),indices=use),
                admitted=filestamp(OUT/"observed_disjoint.json"),observed=filestamp(OUT/"observed.json"),
                specialist_weights=fingerprints,windows=len(x),native_steps=TIMES,new_native_denoises=counts,
                future_values_read=False)
    print("Completed one trajectory per admitted source window",flush=True)


def target():
    published,spec=trusted_bank("issue")
    forecasts=json.loads((OUT/"predictions.json").read_text())
    assert forecasts["issue"]==filestamp(OUT/"issue.json") and not forecasts["future_values_read"]
    eligible={r["file"] for r in published["rows"]}
    y,m=extract("target",eligible)
    assert m==published["rows"]
    atomic_bank("target",dict(y=y,rows=m),depends_on_forecast=filestamp(OUT/"predictions.json"),
                issue=filestamp(OUT/"issue.json"),windows=len(y),new_native_denoises=0)
    print("Training labels opened after immutable forecasts",len(y),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("phase",choices=("observed","issue","target"))
    globals()[a.parse_args().phase]()
