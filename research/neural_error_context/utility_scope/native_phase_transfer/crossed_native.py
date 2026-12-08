"""Fit the missing explicit-Native versus history corners at a fixed point."""

from phase_regime_data import ROOT, descriptors, load

import argparse

import numpy as np
import pandas as pd
import torch

from audit_coverage import OUT as COVERAGE, write
from dependence_check import OUT as CONTROLS
from fit_phase import GZIP, OUT as POINT, STEPS, output_rows, points, save, training, trusted
from history_basis import native_defaults
from kinematics_data import device, digest
from phase_corrector import PhaseHead, predict
from score_phase import KEY, pairs

OUT = ROOT/"crossed_native"
MISSING = ("ridge_history_query","history_native_query")
SEEDS = (42,7,109)
PAIRS = (("aligned","ridge_history_query"),("history_native_query","history_only"),
         ("aligned","history_native_query"),("ridge_history_query","history_only"))
METRICS = ("mse","dynamic","mean_field","first","early5","late5","lag1","lag4")


def fields_for(data,meta,anchor,query):
    x,base,native,h,error = (data[k].cuda() for k in ("x",anchor,query,"strict_history","error"))
    return descriptors(x,base,native,h,error,meta.rate.to_numpy())


def evaluate(table,out,seeds):
    dims = ["domain","panel","rate","checkpoint"]
    case = [*KEY,"checkpoint","arm"]
    expect = len(seeds)
    assert table.groupby(case).seed.nunique().eq(expect).all()
    merged = table.groupby(case)[list(METRICS)].mean().reset_index().assign(seed="mean_seed")
    variants = pd.concat((table.assign(seed=table.seed.astype(str)),merged),ignore_index=True)
    rng = np.random.default_rng(413112)
    report = []
    for tag,d in variants.groupby([*dims,"seed"]):
        by = {arm:p.groupby("file")[list(METRICS)].mean() for arm,p in d.groupby("arm")}
        for arm,ref in PAIRS:
            assert len(by[arm])==len(by[ref])
            for m in METRICS:
                result = pairs(by[arm],by[ref],m,rng)
                if result:
                    report.append(dict(zip((*dims,"seed"),tag),arm=arm,reference=ref,metric=m,**result))
    result = pd.DataFrame(report)
    result.to_csv(out/"paired.csv",index=False)
    variants.groupby([*dims,"seed","arm","file"])[list(METRICS)].mean().to_csv(out/"files.csv.gz",compression=GZIP)
    return result


def run(seeds):
    OUT.mkdir(exist_ok=True)
    receipts = {seed:dict(point=digest(POINT/str(seed)/"receipt.json"),history=digest(CONTROLS/str(seed)/"receipt.json"))
                for seed in seeds}
    source = trusted(COVERAGE,"roster.csv.gz")
    cases = pd.read_csv(COVERAGE/"roster.csv.gz")
    rows,all_fields,_,identity = load()
    assert rows.input_sha256.tolist()==cases.input_sha256.tolist()
    take = [np.flatnonzero(rows.phase.eq(v)) for v in ("fit","development")]
    fit,held = (rows.iloc[ix].reset_index(drop=True) for ix in take)
    a,b = ({k:v[ix] for k,v in all_fields.items()} for ix in take)
    del all_fields
    truth = a["y"].cuda()
    scale = truth.new_tensor([source["fixed_risk"][k] for k in fit.domain])
    x = {name:(fields_for(a,fit,base,query),fields_for(b,held,base,query))
         for name,(base,query) in zip(MISSING,((source["anchor"],"strict_history"),("strict_history","native")))}
    actual = []
    for seed in seeds:
        root = OUT/str(seed)
        root.mkdir(exist_ok=True)
        known = POINT/str(seed)
        spec = root/"definition.json"
        names = ("CROSSED_NATIVE.md","crossed_native.py","phase_corrector.py","phase_regime_data.py")
        write(spec,dict(code={file:digest(ROOT/file) for file in names},data=identity,
                        source=digest(COVERAGE/"receipt.json"),earlier=receipts[seed],seed=seed))
        draws = pd.read_csv(known/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
        results,identities = [],{}
        for name,(train,deploy) in x.items():
            folder = root/name
            training(folder,train,truth,scale,draws,"aligned",seed,digest(spec),STEPS)
            identities[name] = digest(folder/"receipt.json")
            for step in STEPS:
                p = folder/f"step{step}.pt"
                trusted(folder,p.name)
                net = PhaseHead(train.shared.shape[1]).cuda().eval()
                net.load_state_dict(torch.load(p,map_location="cpu",weights_only=True))
                velocity = predict(net,deploy,"aligned").cpu()
                output_rows(results,held,name,step,seed,velocity,b["y"],deploy.anchor.cpu())
            print(seed,name,"finished",flush=True)
        table = pd.DataFrame(results)
        table.to_csv(root/"physical_leads.csv.gz",index=False,compression=GZIP)
        window = points(table)
        window.to_csv(root/"windows.csv.gz",index=False,compression=GZIP)
        p = pd.read_csv(known/"windows.csv.gz").query('arm=="aligned"')
        h = pd.read_csv(CONTROLS/str(seed)/"physical_leads.csv.gz").query('arm=="history_only"')
        actual.append(pd.concat((window,p,points(h)),ignore_index=True))
        save(root,definition=digest(spec),fits=identities,new_native_denoises=0,new_confirmation_opened=0)
    report = evaluate(pd.concat(actual,ignore_index=True),OUT,seeds)
    save(OUT,fit_receipts={seed:digest(OUT/str(seed)/"receipt.json") for seed in seeds},
         seeds=seeds,new_native_denoises=0,new_confirmation_opened=0)
    print(report.query('checkpoint==480 and seed=="mean_seed" and metric in ("mse","dynamic")')[
        ["domain","panel","arm","reference","metric","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=list(SEEDS))
    args = p.parse_args()
    device()
    native_defaults()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.seeds)
