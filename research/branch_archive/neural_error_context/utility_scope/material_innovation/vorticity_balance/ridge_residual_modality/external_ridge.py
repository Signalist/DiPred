"""Freeze the PIV-trained residual readouts before independent targets are decoded."""
import argparse
from pathlib import Path

import pandas as pd
import torch

from acquire import save
from acquire_poitiers import CACHE, sha_file, write
from history_ridge import panel
from issue_external import ISSUE as BASE_ISSUE, paths as base_paths, validate_issue
from poitiers_panel import CASES, CASES_DIR, VELOCITY_RATIO
from ridge_data import ROOT, features, load
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from score_external import DISPLAY, GZIP, METRICS, TARGET as BASE_TARGET, measurements
from train_ridge import ARMS, RUNS, SEEDS, STEPS, Residual, fit_model, inputs, schedule

RELEASE = ROOT/"poitiers_model_lock.json"
POINT_ISSUE = ROOT/"poitiers_issue.json"
OUT = ROOT/"poitiers_scores"
BASES = ("ridge","history")
LABELS = (*[f"{base}_{arm}" for base in BASES for arm in ARMS],)
COMPARE = (
    ("ridge_with_native","ordinary_ridge"),
    ("ridge_without_native","ordinary_ridge"),
    ("ridge_with_native","ridge_without_native"),
    ("ridge_with_native","history_without_native"),
    ("ridge_without_native","history_without_native"),
    ("history_with_native","history_without_native"),
    ("history_without_native","strong_state_history"),
    ("ridge_with_native","simple_refit"),
    ("ridge_with_native","full"),
    ("ridge_with_native","prior_final"),
)


def checkpoint(base, arm, seed):
    path = RUNS/f"release_{base}_{arm}_{seed}_all"
    return path/"receipt.json", path/f"step{STEPS[-1]}.pt"


def freeze():
    if RELEASE.exists():
        return read_json(RELEASE)
    assert not BASE_TARGET.exists(), "external targets cannot precede this lock"
    torch.set_num_threads(4)
    p = {"ridge":load()["measured"].to("cuda"), "history":panel()}
    fit = list(range(len(p["ridge"].rows)))
    identity = {}
    for seed in SEEDS:
        order = schedule(fit,seed)
        write(RUNS/f"schedule_{seed}_all.json",order)
        for base in BASES:
            for arm in ARMS:
                record,path = checkpoint(base,arm,seed)
                if not record.exists():
                    fit_model(p[base],order,f"release_{base}",arm,seed,"all")
                proof = read_json(record)
                assert proof["data"]==sha_file(ROOT/"data_identity.json")
                assert proof["products"][path.name]==sha_file(path)
                identity[f"{base}_{arm}_{seed}"]=sha_file(path)
    assert not BASE_TARGET.exists()
    stamp=dict(checkpoints=identity,provenance=sha_file(ROOT/"data_identity.json"),
               procedure=sha_file(ROOT/"EXTERNAL_PROTOCOL.md"),implementation=sha_file(__file__),
               trained_on="RealPDE measured development only",
               external_truth_present=False,seed=list(SEEDS),step=STEPS[-1])
    write(RELEASE,stamp)
    print("External readouts locked before any Poitiers target",flush=True)
    return stamp


def extra_path():
    return CACHE / f"ridge-readouts-{sha_file(RELEASE)[:20]}-poitiers.pt"


@torch.no_grad()
def issue():
    proof=read_json(RELEASE)
    assert proof["implementation"]==sha_file(__file__)
    assert proof["procedure"]==sha_file(ROOT/"EXTERNAL_PROTOCOL.md")
    original,_=base_paths()
    run=validate_issue(original)
    if POINT_ISSUE.exists():
        seen=read_json(POINT_ISSUE)
        assert seen["tensor"]==sha_file(extra_path()) and seen["upstream_issue"]==sha_file(BASE_ISSUE)
        return
    assert not BASE_TARGET.exists()
    packed=torch.load(original,map_location="cpu",weights_only=False)
    rows=packed["rows"]
    x=packed["x"].cuda()
    terms={k:packed["shared"][k].cuda()*VELOCITY_RATIO for k in ["ordinary_ridge","strong_state_history","native"]}
    strict=torch.stack([a["strict_full"] for a in packed["predictions"].values()]).mean(0).cuda()*VELOCITY_RATIO
    rates=torch.tensor([r["rate"] for r in rows])
    alternatives={"ridge":(terms["ordinary_ridge"],terms["strong_state_history"]),
                  "history":(terms["strong_state_history"],strict)}
    preds={}
    for seed in SEEDS:
        preds[seed]={}
        for base,(center,counter) in alternatives.items():
            for arm in ARMS:
                _,weights=checkpoint(base,arm,seed)
                key=f"{base}_{arm}"
                assert proof["checkpoints"][f"{key}_{seed}"]==sha_file(weights)
                m=Residual().cuda().eval()
                m.load_state_dict(torch.load(weights,map_location="cuda",weights_only=True))
                third=terms["native"] if arm=="with_native" else counter
                q=inputs(features(x,center,counter,third,rates),arm)
                y=m(q)+center
                assert y.isfinite().all()
                preds[seed][key]=y.cpu()/VELOCITY_RATIO
    assert not BASE_TARGET.exists()
    tensor=extra_path()
    save(dict(rows=rows,pred=preds),tensor)
    write(POINT_ISSUE,dict(tensor=sha_file(tensor),upstream_issue=sha_file(BASE_ISSUE),weights=sha_file(RELEASE),
                          count=run["windows"],upstream_denoises=run["native_denoises"],new_denoises=0,
                          external_targets_read=0))
    print("Measured-readout issues sealed",len(rows),flush=True)


def comparisons(lead):
    result=[]
    for seed,t in ((0,lead),*lead.groupby("seed")):
        for metric in METRICS:
            d=t.groupby(["group","file","arm"])[metric].mean().unstack("arm")
            for a,b in COMPARE:
                q=d[[a,b]]
                assert len(q)==len(CASES)
                result.append(dict(seed=seed,metric=metric,arm=a,reference=b,
                                   files_improved=int(q[a].lt(q[b]).sum()),**boot(q,gain)))
    return pd.DataFrame(result)


def score():
    torch.set_num_threads(4)
    seal=read_json(POINT_ISSUE)
    targets=read_json(BASE_TARGET)
    assert seal["tensor"]==sha_file(extra_path())
    assert seal["upstream_issue"]==sha_file(BASE_ISSUE)==targets["issue"]
    base,y=base_paths()
    assert targets["labels"]==sha_file(y)
    known=torch.load(base,map_location="cpu",weights_only=False)
    issued=torch.load(extra_path(),map_location="cpu",weights_only=False)
    outcome=torch.load(y,map_location="cpu",weights_only=True)
    assert known["rows"]==issued["rows"]
    lead=[]
    for seed in SEEDS:
        terms={**known["shared"],**known["predictions"][str(seed)],**issued["pred"][seed]}
        for name in {k for pair in COMPARE for k in pair}|set(DISPLAY):
            lead+=measurements(known["rows"],name,seed,terms[name],outcome["y"],outcome["mask"])
    raw=pd.DataFrame(lead)
    assert raw.groupby(["file","origin","arm","seed"]).lead.nunique().eq(20).all()
    raw=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                   late5=raw.mse.where(raw.lead.ge(16)))
    OUT.mkdir(exist_ok=True)
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    result=comparisons(raw)
    result.to_csv(OUT/"paired.csv",index=False)
    curve=raw.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
    curve.to_csv(OUT/"curves.csv")
    from analyze_alignment import render
    render(curve,dict(native="Native DiPred",simple_refit="SimpleRes",ordinary_ridge="Frozen ridge",
                      ridge_with_native="PIV residual",ridge_without_native="PIV without Native increment",
                      history_without_native="Zero Native"),OUT/"poitiers")
    write(OUT/"receipt.json",dict(code=sha_file(__file__),model_lock=sha_file(RELEASE),forecast=sha_file(POINT_ISSUE),
         truth=sha_file(BASE_TARGET),use="External pressure test",new_denoises=0,
         products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))
    print(result[(result.seed==0)&(result.metric=="mse")][["arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("freeze","issue","score"))
    {"freeze":freeze,"issue":issue,"score":score}[cli.parse_args().stage]()
