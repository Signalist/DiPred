"""Fit the matched history-only competitor and audit same-weight phase dependence."""

from phase_regime_data import ARMS, ROOT, descriptors, load

import argparse

import numpy as np
import pandas as pd
import torch

from audit_coverage import OUT as COVERAGE, write
from fit_phase import GZIP, OUT as POINT, STEPS, output_rows, package, points, save, training, trusted
from history_basis import native_defaults
from kinematics_data import device, digest
from phase_corrector import PhaseHead, predict
from score_phase import add_groups, pairs

OUT = ROOT/"controls"
FREE = ("aligned","history_only","same_weights_shifted_phase","same_weights_history_phase",
        "same_weights_matched_motion","aligned_mean_only","aligned_dynamic_only")


def history_input(d,rows):
    x,h,e = (d[k].cuda() for k in ("x","strict_history","error"))
    return descriptors(x,h,h,h,e,rows.rate.to_numpy())


def per_file(table,out):
    rng = np.random.default_rng(157)
    records = []
    for scope,data in (("all",table),("native_wins",table[table.native_wins]),
                       ("history_wins",table[~table.native_wins])):
        for step in STEPS:
            select = data[data.checkpoint.isin((0,step))]
            groups = ["domain","panel","rate"]
            for tag,d in select.groupby(groups):
                vals = {a:p.groupby("file")[["mse","dynamic","mean_field","first","late5"]].mean()
                        for a,p in d.groupby("arm")}
                known = [a for a in (*FREE,"frozen_point","strict_history","prior_final","ordinary_logit","simple_refit")
                         if a in vals]
                contrasts = [(a,"aligned") for a in FREE[1:]]
                contrasts.extend((a,b) for a in ("history_only","aligned_mean_only","aligned_dynamic_only")
                                 for b in ("frozen_point","strict_history"))
                for a,b in contrasts:
                    if a in known and b in known:
                        for m in ("mse","dynamic","mean_field","first","late5"):
                            result = pairs(vals[a],vals[b],m,rng)
                            if result:
                                records.append(dict(zip(groups,tag),arm=a,reference=b,metric=m,scope=scope,
                                                    checkpoint=step,**result))
    raw = pd.DataFrame(records)
    raw.to_csv(out/"paired.csv",index=False)
    return raw


def run(seed):
    prior = POINT/str(seed)
    root = OUT/str(seed)
    root.mkdir(parents=True,exist_ok=True)
    trusted(prior,"windows.csv.gz")
    fixed = trusted(COVERAGE,"case_risks.csv.gz")
    cases = pd.read_csv(COVERAGE/"case_risks.csv.gz")
    rows,fields,_,identity = load()
    assert rows.input_sha256.tolist()==cases.input_sha256.tolist()
    tr,va = (np.flatnonzero(rows.phase.eq(k)) for k in ("fit","development"))
    fit,held = (rows.iloc[idx].reset_index(drop=True) for idx in (tr,va))
    t,d = ({k:v[idx] for k,v in fields.items()} for idx in (tr,va))
    history,scope = history_input(t,fit),history_input(d,held)
    strong = package(d,held,fixed["anchor"])
    draws = pd.read_csv(prior/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
    y = t["y"].cuda()
    scales = y.new_tensor([fixed["fixed_risk"][k] for k in fit.domain])
    spec = root/"definition.json"
    names = ("CONTROLS.md","dependence_check.py","phase_corrector.py","phase_regime_data.py")
    write(spec,dict(code={file:digest(ROOT/file) for file in names},data=identity,
                    prior=digest(prior/"receipt.json"),coverage=digest(COVERAGE/"receipt.json"),
                    optimizer="same as driver",history_only_uses_native=False,seed=seed))
    folder = root/"history_only"
    training(folder,history,y,scales,draws,"aligned",seed,digest(spec),STEPS)
    assert trusted(folder,"train.csv")["parameters"]==trusted(prior/"aligned","train.csv")["parameters"]
    records = []
    for step in STEPS:
        a = PhaseHead(strong.shared.shape[1]).cuda().eval()
        h = PhaseHead(history.shared.shape[1]).cuda().eval()
        name = f"step{step}.pt"
        for model,directory in ((a,prior/"aligned"),(h,folder)):
            trusted(directory,name)
            model.load_state_dict(torch.load(directory/name,map_location="cpu",weights_only=True))
        forecast = predict(h,scope,"aligned").cpu()
        y,p = d["y"],strong.anchor.cpu()
        output_rows(records,held,"history_only",step,seed,forecast,y,p)
        current = predict(a,strong,"aligned").cpu()
        for arm in ARMS[1:]:
            field = predict(a,strong,arm).cpu()
            output_rows(records,held,f"same_weights_{arm}",step,seed,field,y,p)
        change = current-p
        mean = change.mean(2,keepdim=True)
        output_rows(records,held,"aligned_mean_only",step,seed,p+mean,y,p)
        output_rows(records,held,"aligned_dynamic_only",step,seed,p+change-mean,y,p)
    raw = pd.DataFrame(records)
    raw.to_csv(root/"physical_leads.csv.gz",index=False,compression=GZIP)
    old = pd.read_csv(prior/"windows.csv.gz")
    joined = add_groups(pd.concat((points(raw),old),ignore_index=True),cases[cases.phase.eq("development")])
    result = per_file(joined,root)
    save(root,definition=digest(spec),fit=digest(folder/"receipt.json"),history_only_without_native=True,
         new_native_denoises=0,new_confirmation_opened=0)
    print(result.query('scope=="all" and checkpoint==480 and metric=="mse"')[
        ["domain","panel","arm","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    args = p.parse_args()
    device()
    native_defaults()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.seed)
