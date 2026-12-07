"""Fit matched corrections under nested source-history residuals."""
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire import save
from acquire_poitiers import sha_file, write
from episode_data import Support
from load_signal import measured_fold
from nested_history import FILES, ISSUE, ROOT, already_issued
from observed_attention import AttendedResidual, LOCK as PRIOR_LOCK, checkpoint as prior_checkpoint, pred as prior_pred
from observed_attention import support_fields, rows as score_rows
from ridge_data import FOLDS, SCALE
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from scale_screen import binding, feature_views
from score_external import GZIP, METRICS
from train_prefix import configure
from train_ridge import schedule

LOCK = ROOT / "corrector_lock.json"
MODELS = ROOT / "correctors"
STEPS = (160,320)
ARMS = (
    ("crossfit_native","crossfit","native"),
    ("crossfit_zero","crossfit","zero"),
    ("crossfit_no_response","crossfit","no_response"),
    ("matched_native","matched_seen","native"),
    ("matched_zero","matched_seen","zero"),
)
PAIRS = (
    ("crossfit_native","crossfit_zero"),
    ("matched_native","matched_zero"),
    ("outer_native","outer_zero"),
    ("crossfit_native","matched_native"),
    ("crossfit_zero","matched_zero"),
    ("crossfit_native","crossfit_no_response"),
    ("crossfit_native","outer_native"),
    ("crossfit_native","frozen_history"),
    ("crossfit_native","ordinary_ridge"),
    ("crossfit_native","prior_final"),
    ("crossfit_native","simple_refit"),
    ("crossfit_native","empirical"),
    ("crossfit_native","fforma6"),
    ("matched_native","frozen_history"),
)


def seal(helper):
    import inspect
    source = Path(inspect.getfile(type(helper))).resolve()
    old_models = [prior_checkpoint(42,f,a)/"receipt.json" for f in range(len(FOLDS)) for a in ("signed","zero_native")]
    record = dict(code=sha_file(__file__), history_design=sha_file(FILES), issue=sha_file(ISSUE),
                  old_training_lock=sha_file(PRIOR_LOCK),
                  old_models={str(path.parent.name):sha_file(path) for path in old_models},
                  support=sha_file(source), auxiliary_tree=sha_file(helper.ff.tree_path),
                  auxiliary_weights=sha_file(source.parent.parent/"history_state"/"history.pt"),
                  arms=[list(x) for x in ARMS],steps=list(STEPS),native_denoises=0)
    if LOCK.exists():
        assert read_json(LOCK)==record
    else:
        write(LOCK,record)


def query_inputs(batch, center, keys, values, mode):
    rate = torch.tensor([r["rate"] for r in batch.rows],device=center.device)
    q = batch.strict if mode=="zero" else batch.native
    views = feature_views(batch.observed,center,batch.strict,q,rate)
    tensor = views["zero_native" if mode=="zero" else "raw"]
    responses = torch.zeros_like(values) if mode=="no_response" else values
    return tensor,keys,responses


def fit(inputs, center, target, order, loc, seed):
    loc.mkdir(parents=True,exist_ok=True)
    p=loc/"receipt.json"
    seq=loc/"order.json"
    if p.exists():
        r=read_json(p)
        assert r["lock"]==sha_file(LOCK) and r["order"]==sha_file(seq)
        assert order==read_json(seq)
        return
    write(seq,order)
    torch.manual_seed(seed)
    model=AttendedResidual().cuda()
    optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    logs=[]
    weights={}
    for j, batch in enumerate(order,1):
        change,state=model(*(x[batch] for x in inputs))
        e=(center[batch]+change-target[batch])/SCALE
        loss=e.square().mean()
        if j==1:
            assert change.abs().max()==0
        optim.zero_grad(set_to_none=True)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1).item()
        qgrad=model.query.weight.grad.norm().item()
        optim.step()
        if j in (1,2) or j%20==0:
            logs.append((j,loss.item(),grad,qgrad,state.var().item(),change.square().mean().item(),
                         e[:,:,:5].square().mean().item(),e[:,:,15:].square().mean().item()))
        if j in STEPS:
            path=loc/f"step{j}.pt"
            save(model.state_dict(),path)
            weights[path.name]=sha_file(path)
    assert np.isfinite(logs).all() and logs[1][2]>0
    names=("step","scaled_mse","gradient_norm","query_gradient_norm","state_variance","correction_m_s2",
           "scaled_first5","scaled_last5")
    with (loc/"train.csv").open("w") as stream:
        writer=csv.writer(stream)
        writer.writerow(names)
        writer.writerows(logs)
    write(p,dict(lock=sha_file(LOCK),order=sha_file(seq),weights=weights,logs=sha_file(loc/"train.csv"),
                 total=STEPS[-1],params=sum(v.numel() for v in model.parameters())))


@torch.no_grad()
def readout(inputs, center, loc, step):
    note=read_json(loc/"receipt.json")
    path=loc/f"step{step}.pt"
    assert note["lock"]==sha_file(LOCK) and note["weights"][path.name]==sha_file(path)
    model=AttendedResidual().cuda().eval()
    model.load_state_dict(torch.load(path,map_location="cuda",weights_only=True))
    forecast=(center+model(*inputs)[0]).cpu()
    assert forecast.isfinite().all()
    return forecast


def source_panel(blob, y, frozen, anchors, helper, fold):
    a=measured_fold(blob,y,frozen,fold,42,True,"fit")
    b=measured_fold(blob,y,frozen,fold,42,True,"held")
    assert not {r["file"] for r in a.rows}&{r["file"] for r in b.rows}
    assert a.rows==anchors[fold]["rows"]
    tr = support_fields(a.observed,helper)
    te = support_fields(b.observed,helper)
    seen={label: x.cuda() for label,x in anchors[fold]["centers"].items()}
    return a,b,seen,tr,te


def folder(seed, fold, name):
    return MODELS/f"{seed}_{fold}_{name}"


def operate(panel, seed, fold):
    fit_data,held,history,(fkeys,fvals),(hkeys,hvals)=panel
    order=schedule(list(range(len(fit_data.rows))),seed)
    frozen_study = seed == 42
    variants = ARMS if frozen_study else (*ARMS,("outer_native","outer","native"),("outer_zero","outer","zero"))
    for name,source,term in variants:
        center = fit_data.anchor if source=="outer" else history[source]
        z=query_inputs(fit_data,center,fkeys,fvals,term)
        fit(z,center,fit_data.target,order,folder(seed,fold,name),seed)
        print(seed,fold,name,"fit",flush=True)
    test={mode:query_inputs(held,held.anchor,hkeys,hvals,mode) for mode in ("native","zero","no_response")}
    raw=[]
    for step in STEPS:
        predicted={name:readout(test[mode],held.anchor,folder(seed,fold,name),step) for name,_,mode in variants}
        if frozen_study:
            predicted["outer_native"]=prior_pred(test["native"],held.anchor,prior_checkpoint(seed,fold,"signed"),step)
            predicted["outer_zero"]=prior_pred(test["zero"],held.anchor,prior_checkpoint(seed,fold,"zero_native"),step)
        predicted.update({k:v.cpu() for k,v in held.competitors.items()})
        predicted.update(native=held.native.cpu(),frozen_history=held.anchor.cpu())
        raw.extend(score_rows(held,predicted,seed,step))
    return raw


def did(v):
    return gain(v[...,:2])-gain(v[...,2:])


def summarize(raw):
    result=[]
    for rate,panel in ((0,raw),*raw.groupby("rate")):
        for step,x in panel.groupby("checkpoint"):
            for seed,y in ((0,x),*x.groupby("seed")):
                for metric in METRICS:
                    wide=y.groupby(["group","file","arm"])[metric].mean().unstack()
                    assert len(wide)==16
                    for arm,reference in PAIRS:
                        table=wide[[arm,reference]]
                        result.append(dict(rate=rate,checkpoint=step,seed=seed,metric=metric,arm=arm,
                                           reference=reference,**boot(table,gain),
                                           files_won=int(table[arm].lt(table[reference]).sum())))
                    for left,right in (("crossfit","matched"),("crossfit","outer")):
                        cols=[f"{a}_{b}" for a in (left,right) for b in ("native","zero")]
                        values=boot(wide[cols],did)
                        del values["candidate_mse"],values["reference_mse"]
                        result.append(dict(rate=rate,checkpoint=step,seed=seed,metric=metric,
                                           arm=f"{left}_interaction",reference=right,**values))
    return pd.DataFrame(result)


def parity(frame):
    names={"outer_native":"signed","outer_zero":"zero_native"}
    prior=Path(PRIOR_LOCK).parent/"attention_pilot"
    receipt=read_json(prior/"receipt.json")
    lead_file=prior/"physical_leads.csv.gz"
    assert receipt["products"][lead_file.name]==sha_file(lead_file)
    source=pd.read_csv(lead_file)
    key=["file","origin","rate","checkpoint","arm","lead"]
    a=frame[(frame.seed==42)&frame.arm.isin(names)].assign(arm=lambda z:z.arm.map(names)).set_index(key).mse
    b=source[source.arm.isin(names.values())].set_index(key).mse
    b=b.reindex(a.index)
    assert a.index.is_unique and b.notna().all()
    gap=float((a-b).abs().max())
    assert gap<1e-8, gap
    return gap


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",action="append",type=int)
    args=parser.parse_args()
    seeds=sorted(set(args.seed or [42]))
    configure()
    torch.set_num_threads(4)
    blob,y,frozen=binding()
    helper=Support()
    seal(helper)
    anchors=already_issued()
    panels=[source_panel(blob,y,frozen,anchors,helper,f) for f in range(len(FOLDS))]
    leads=[]
    for seed in seeds:
        for fold,p in enumerate(panels):
            leads.extend(operate(p,seed,fold))
    frame=pd.DataFrame(leads)
    key=["file","origin","rate","checkpoint","arm","seed"]
    assert not frame.duplicated([*key,"lead"]).any() and frame.groupby(key).lead.nunique().eq(20).all()
    frame=frame.assign(first=frame.mse.where(frame.lead.eq(1)),early5=frame.mse.where(frame.lead.le(5)),
                       late5=frame.mse.where(frame.lead.ge(16)))
    gap=parity(frame) if 42 in seeds else None
    where=ROOT/("scores" if len(seeds)>1 else f"pilot_{seeds[0]}")
    where.mkdir(exist_ok=True)
    frame.to_csv(where/"physical_leads.csv.gz",index=False,compression=GZIP)
    pairs=summarize(frame)
    pairs.to_csv(where/"paired.csv",index=False)
    write(where/"receipt.json",dict(lock=sha_file(LOCK),seeds=seeds,rows=len(frame),native_denoises=0,
         previous_max_mse_drift=gap,products={p.name:sha_file(p) for p in where.glob("*.csv*")}))
    print(pairs.query('rate==0 and checkpoint==320 and seed==0 and metric=="mse"')
          [["arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False))


if __name__=="__main__":
    main()
