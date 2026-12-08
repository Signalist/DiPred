"""Warm-refit real residual experts with original-file-held old facility supervision."""

from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import CACHE,sha_file,write
from data_band import MatchedWindows
from diagnose_poitiers_routing import legal_inputs
from episode_model import UNIT
from experts_model import predict
from fit_actual_predictors import input_bundle
from fit_clock import CONDITIONED,PREVIOUS,ROOT,geometry,metadata,packed
from fit_coverage import records as physical_rows
from fit_episode import strategy
from fit_experts import initial,restore
from fit_fine_coverage import meld
from fit_horizon_state import save_receipt,verify
from fit_joint_risk import HISTORY_FITS,NATIVE_FITS
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import load
from fit_residual_coordinates import coefficients
from hidden_cache import HiddenArchive,RECORD,tensor_keys
from issue_conditioned import ContextIssuer
from medium_matching import matched_ids
from poitiers_panel import VELOCITY_RATIO
from replay_hidden_poitiers import ARCHIVE,OUT as HIDDEN,capture,get_observed
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

OUTPUT = ROOT/"facility_refit"
STEPS = (240,480)


def actual_source():
    bank,archive = MatchedWindows(),HiddenArchive()
    a,b,held,match,_,cutoff,*_ = bank.fold(0)
    base,proxy = strategy("measured",0,42,cutoff)
    models = [load(p/"0"/"pair_mse",960) for p in (NATIVE_FITS,HISTORY_FITS)]
    mix = coefficients(0)
    n = len(a.data["rows"])
    matched = matched_ids(match,n)
    ia,ib = matched["measured"],[k-n for k in matched["numerical"]]
    inputs = meld(input_bundle(a,ia,archive,base,proxy,models,mix,0),
                   input_bundle(b,ib,archive,base,proxy,models,mix))
    target = torch.cat((a.data["y"][ia],b.data["y"][ib]))
    meta = pd.concat((metadata(a,ia,"measured"),metadata(b,ib,"numerical")),ignore_index=True)
    path = CONDITIONED/"fits"/"42"
    stats = path/"stats_0.json"
    assert sha_file(stats)==read_json(path/"receipt.json")["products"][stats.name]
    s = read_json(stats)
    std = tuple(inputs.past.new_tensor(s[k]) for k in ("center","scale"))
    visits = PREVIOUS/"coverage"/"order_0.json"
    assert sha_file(visits)==read_json(visits.parent/"receipt.json")["products"][visits.name]
    local = {k:i for i,k in enumerate(matched["mixed"])}
    points = read_json(visits)["mixed"]
    mixed = [[local[i] for i in ([k for k in row if k<n][:2]+[k for k in row if k>=n][:2])] for row in points]
    assert all(len(row)==4 for row in mixed)
    source = [[local[k] for k in row] for row in points]
    assert len(source)==len(mixed)==480
    seen = set(tensor_keys(a.data["x"][ia])+tensor_keys(b.data["x"][ib]))
    actual = []
    for panel in held:
        assert seen.isdisjoint(tensor_keys(panel.data["x"]))
        values = input_bundle(panel,slice(None),archive,base,proxy,models,mix)
        kind = "measured" if panel.scope.startswith("measured") else "numerical"
        actual.append((panel,packed(values,std,metadata(panel,slice(None),kind))))
    return geometry(inputs,std,meta),target,mixed,source,actual,bank.provenance


def actual_old():
    raw,tag,identity = get_observed()
    assert (HIDDEN/"capture.json").is_file()
    source = capture(raw,tag,identity)
    engine = ContextIssuer(0,("expert_aligned",))
    legal = legal_inputs(raw,source,engine)
    norm = tuple(legal.past.new_tensor(engine.standard[k]) for k in ("center","scale"))
    meta = pd.DataFrame(raw["rows"]).reset_index(drop=True)
    item = geometry(legal,norm,None)
    target = ARCHIVE/"target.json"
    proof = read_json(target)
    labels = CACHE/f"{tag}-labels.pt"
    assert sha_file(labels)==proof["labels"] and proof["issue"]==identity
    assert not any(row["excluded_content"] for row in proof["target_ledger"])
    truth = torch.load(labels,map_location="cpu",weights_only=True)
    y = truth["y"].to(legal.past)*VELOCITY_RATIO
    mask = truth["mask"].to(device=y.device,dtype=torch.bool)
    assert meta.groupby("file").group.nunique().eq(1).all()
    assert meta.group.nunique()==meta.file.nunique()==5
    return item,y,mask,truth,meta,identity,sha_file(target)


def choose(meta,blocked,count,seed):
    firms = [g.index.to_numpy() for file,g in meta.groupby("file") if file!=blocked]
    rng = np.random.default_rng(seed)
    examples = []
    for _ in range(480):
        drawn = rng.permutation(len(firms))
        batch = []
        for group in drawn:
            pick = rng.choice(firms[group],size=count//len(firms),replace=False)
            batch.extend(pick.tolist())
        assert len(batch)==count and not meta.iloc[batch].file.eq(blocked).any()
        examples.append(batch)
    return examples


def loss(model,office,y,mask,choose_ids):
    index = torch.as_tensor(choose_ids,device=y.device)
    v,delta,g = model(office,index,"expert_aligned")
    residual = v-y[index]
    if mask is None:
        err = residual.square().mean((1,3,4))
    else:
        inside = mask[index]
        err = torch.where(inside[:,None],residual,0).square().sum((1,3,4))/(2*inside.sum((2,3))).clamp_min(1)
    return err,delta.square().mean(),g.mean()


def refit(path,source,ys,external,y,masked,schedule_a,schedule_b,identity):
    if (path/"receipt.json").exists():
        assert verify(path)["definition"]==identity
        return
    path.mkdir(exist_ok=True,parents=True)
    old = CONDITIONED/"expert_fits"/"42"/"0"/"expert_aligned"
    torch.manual_seed(42)
    model = restore(old,480,initial(0)).train()
    opt = torch.optim.AdamW(model.parameters(),lr=.0002,weight_decay=.001)
    started = perf_counter()
    rows = []
    for k,(i,j) in enumerate(zip(schedule_a,schedule_b),1):
        opt.zero_grad(set_to_none=True)
        parts = []
        if i:
            parts.append(loss(model,source,ys,None,i))
        if j:
            parts.append(loss(model,external,y,masked,j))
        error = torch.cat([item[0] for item in parts])
        (error.mean()/UNIT**2).backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(),.8)
        assert torch.isfinite(norm)
        opt.step()
        values = (error.mean(),error[:,0].mean(),error[:,:5].mean(),error[:,-5:].mean(),
                  torch.stack([part[1] for part in parts]).mean(),torch.stack([part[2] for part in parts]).mean(),norm)
        rows.append([k,perf_counter()-started,len(i),len(j),*torch.stack(values).detach().cpu().tolist()])
        if k in STEPS:
            torch.save(model.state_dict(),path/f"step{k}.pt")
    result = pd.DataFrame(rows,columns=("step","seconds","source","facility","mse","first","early5","late5",
                                        "action_energy","mean_gate","gradient"))
    assert np.isfinite(result.to_numpy()).all()
    result.to_csv(path/"train.csv",index=False)
    save_receipt(path,"receipt.json",definition=identity,updates=len(rows),seed=42,
                 parameters=sum(p.numel() for p in model.parameters()),new_native_denoises=0,new_confirmation_opened=0)


def export_local(model,data,indices):
    ii = torch.as_tensor(indices,device=data.normalized.device)
    with torch.inference_mode():
        return model(data,ii,"expert_aligned")[0].cpu()/VELOCITY_RATIO


def run():
    source,ys,mixed,source_batches,test,provenance = actual_source()
    external,y,masked,truth,meta,identity,target = actual_old()
    OUTPUT.mkdir(exist_ok=True)
    definition = OUTPUT/"definition.json"
    info = dict(code={name:sha_file(ROOT/name) for name in ("fit_facility.py","FACILITY.md")},
                native=sha_file(RECORD/"receipt.json"),source=provenance,facility=identity,true_labels=target,
                arms=["source_continuation","mixed_facility","facility_only"],steps=list(STEPS),seed=42,
                initialization=sha_file(CONDITIONED/"expert_fits"/"42"/"receipt.json"))
    if not definition.exists():
        write(definition,info)
    assert info==read_json(definition)
    digest = sha_file(definition)
    path = OUTPUT/"source_continuation"
    none = [[] for _ in range(480)]
    refit(path,source,ys,external,y,masked,source_batches,none,digest)
    fits = {"source_continuation":sha_file(path/"receipt.json")}
    results, real, roster = [], [], []
    original = restore(CONDITIONED/"expert_fits"/"42"/"0"/"expert_aligned",480,initial(0))
    for fold,blocked in enumerate(sorted(meta.file.unique())):
        indices = np.flatnonzero(meta.file.eq(blocked).to_numpy()).tolist()
        tags = meta.iloc[indices].to_dict("records")
        panel = SimpleNamespace(rows=tags,target=truth["y"][indices],mask=truth["mask"][indices])
        refs = {"frozen":external.fine.centers[indices,0].cpu()/VELOCITY_RATIO,
                "issued":export_local(original,external,indices)}
        for arm,value in refs.items():
            results.extend(dict(t,scope="poitiers_dev_loso") for t in physical_rows(panel,value,"measured",arm,0,42))
        for arm,ordered,count in (("mixed_facility",mixed,4),("facility_only",none,8)):
            picked = choose(meta,blocked,count,180+fold)
            path = OUTPUT/str(fold)/arm
            refit(path,source,ys,external,y,masked,ordered,picked,digest)
            fits[f"{fold}/{arm}"] = sha_file(path/"receipt.json")
            use = sorted({i for visit in picked for i in visit})
            roster.extend(meta.iloc[use][["file","group","origin","x_sha256"]].assign(
                held_file=blocked,fold=fold,arm=arm).to_dict("records"))
        for arm in ("source_continuation","mixed_facility","facility_only"):
            folder = OUTPUT/arm if arm=="source_continuation" else OUTPUT/str(fold)/arm
            for step in STEPS:
                model = restore(folder,step,initial(0))
                issued = export_local(model,external,indices)
                results.extend(dict(t,scope="poitiers_dev_loso") for t in physical_rows(panel,issued,"measured",arm,step,42))
                for original_panel,context in test:
                    result = predict(model,context,"expert_aligned")[0].cpu()
                    records(real,original_panel,fold,arm,step,42,result)
        print(f"Fold {fold} withheld {blocked}: all matched predictions complete",flush=True)
    external_leads = with_columns(pd.DataFrame(results))
    key = ["scope","file","origin","arm","checkpoint","seed"]
    assert not external_leads.duplicated(key+["lead"]).any() and external_leads.groupby(key).lead.nunique().eq(20).all()
    external_leads.to_csv(OUTPUT/"facility_leads.csv.gz",index=False,compression=GZIP)
    with_columns(pd.DataFrame(real)).to_csv(OUTPUT/"source_hold.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(roster).to_csv(OUTPUT/"train_originals.csv",index=False)
    save_receipt(OUTPUT,"receipt.json",definition=digest,fits=fits,updates=480*len(fits),
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run()
