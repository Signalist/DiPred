"""Compare measured zero shot with held-Reynolds numerical coefficient calibration."""

import json

import numpy as np
import pandas as pd
import torch

from differential_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from innovation_assay import evaluate
from innovation_packets import numeric_inputs, numeric_targets
from native_after_history import HERE, OUT, PEERS, calibrate, describe, predict, state_from_observed
from phase_basis import rms
from score_innovation_assay import files, shared_clock
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

DEST=HERE/"numeric_calibration"


def subset(p,i):
    a={k:v[i] for k,v in p.items() if isinstance(v,torch.Tensor)}
    a["bands"]={k:v[i] for k,v in p["bands"].items()}
    a["context"]={k:{name:v[i] for name,v in modes.items()} for k,modes in p["context"].items()}
    return a


def compare(p):
    q=[]
    plans=[("full",p),*( (f"rate{k}",v) for k,v in p.groupby("rate") )]
    plans.extend((f"matched{k}",v) for k,v in shared_clock(p).groupby("rate"))
    for name,raw in plans:
        d=files(raw,["arm"],("mse",)).mse.unstack("arm")
        for a,b in (
            ("local_native_after_history","frozen"),("local_native_after_history","zero_shot_native_after_history"),
            ("local_native_after_history","local_native_after_h_clock"),
            ("local_native_after_history","local_native_after_h_shifted_support"),
            ("local_native_after_history","local_displaced_after_history"),
            ("zero_shot_native_after_history","frozen"),
        ):
            q.append(dict(scope="numeric_development",clock=name,arm=a,reference=b,**boot(d[[a,b]],gain)))
    return pd.DataFrame(q)


@torch.inference_mode()
def run():
    from dataset_v5 import LOCAL

    setup()
    torch.set_num_threads(4)
    helper=Support()
    raw,m,identity=numeric_inputs()
    truth,stamp=numeric_targets()
    assert pd.DataFrame(truth["rows"])[["file","group","boundary","rate","origin"]].equals(
        m[["file","group","boundary","rate","origin"]])
    loc=OUT/"numeric"
    rec=json.loads((loc/"receipt.json").read_text())
    path=LOCAL/"fixed_blend_residual"/rec["bank"]
    assert not rec["targets_opened"] and filestamp(path)==rec["bank_sha"]
    archived=torch.load(path,map_location="cpu",weights_only=True)
    y=truth["y"].cuda()
    x=raw["x"].cuda()
    rate=torch.as_tensor(m.rate.to_numpy(),device=x.device)
    obs=state_from_observed(x,rate,helper)
    size=x.square().mean((1,2,3,4)).sqrt().clamp_min(1e-4)
    lead=(torch.arange(1,21,device=x.device,dtype=x.dtype)/20)[None,:,None].expand(len(x),-1,-1)
    lead=torch.cat((lead,rate.float()[:,None,None].expand_as(lead)/2),dim=2)
    meta=m[["file","group","origin","rate","boundary"]]
    rows=[]
    DEST.mkdir(exist_ok=True,parents=True)
    for seed,v in archived.items():
        base=v["point"]["frozen"].cuda()
        radius=v["budget"].cuda()
        basis={a:z.cuda() for a,z in v["bands"].items()}
        # No altered source forecast or direction: the remaining radius is already the orthogonal cap.
        pack=dict(bands=basis,base=base,budget=radius,rank=v["rank"].cuda(),
                  lead=lead,scale=size[:,None,None],original_cap=radius,consumed=torch.zeros_like(base))
        pack["context"]=describe(pack,obs)
        for group,f in m.groupby("group"):
            held=f.index.to_numpy()
            fit_o=np.flatnonzero(m.group.ne(group).to_numpy())
            assert not set(m.file.iloc[fit_o])&set(f.file)
            q=subset(pack,fit_o)
            weights=calibrate(q,y[fit_o],m.iloc[fit_o])
            j=DEST/seed/str(group)
            j.mkdir(exist_ok=True,parents=True)
            torch.save(weights,j/"fit.pt")
            p=predict(subset(pack,held),[weights])
            zero=v["point"]["native_after_history"][held]
            p["point"]={("frozen" if k=="frozen" else "local_"+k):v_ for k,v_ in p["point"].items()}
            p["actions"]={"local_"+k:v_ for k,v_ in p["actions"].items()}
            p["point"]["zero_shot_native_after_history"]=zero
            d=zero-v["point"]["frozen"][held]
            torch.testing.assert_close(rms(d).clamp_max(radius[held].cpu()),rms(d),rtol=2e-5,atol=2e-8)
            p["actions"]["zero_shot_native_after_history"]=d
            a,_=evaluate(p,y[held].cpu(),meta.iloc[held],int(seed),"numeric_development")
            a.to_csv(j/"leads.csv.gz",index=False,compression=GZIP)
            rows.append(a)
            save(j,seed=int(seed),held_group=int(group),training_groups=sorted(set(map(int,m.group.iloc[fit_o]))),
                 training_windows=len(fit_o),held_windows=len(held),
                 new_native_denoises=0,new_confirmation_opened=0)
    raw_pred=pd.concat(rows,ignore_index=True)
    old=pd.read_csv(loc/"score"/"leads.csv.gz").query('arm=="native_after_history"')
    same=raw_pred.query('arm=="zero_shot_native_after_history"').merge(old,on=["file","origin","rate","seed","lead"],validate="one_to_one")
    assert len(same)==len(old)
    np.testing.assert_allclose(same.mse_x,same.mse_y,rtol=5e-6,atol=3e-9)
    score=compare(raw_pred)
    score.to_csv(DEST/"paired.csv",index=False)
    save(DEST,raw_identity=identity,initial_trial=filestamp(loc/"receipt.json"),target=stamp,code=filestamp(__file__),
         trained_on_existing_development_trajectory_labels=True,new_native_denoises=0,new_confirmation_opened=0)
    print(score.round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
