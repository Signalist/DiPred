"""Stress-test three source-fixed activity models with matched external comparators."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from PIL import Image
import torch

from acquire_poitiers import CACHE, sha_file, write
from analyze_alignment import render
from fit_coverage import records
from fit_measured_activity import OUT as FIRST, restore
from fit_measured_scope import SEEDS, with_columns
from measured_activity import predict
from poitiers_panel import VELOCITY_RATIO
from replay_activity import ARM_NAMES, REFERENCES, build_features
from replay_poitiers import ARCHIVE, FOLD, OUT as PRIOR
from replicate_activity import ARMS, CORE, OUT as MODELS, transform
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from score_components import checked
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"activity_poitiers_replicated"


@torch.no_grad()
def run():
    configure()
    OUT.mkdir(exist_ok=True)
    register, issue, target = (ARCHIVE/key for key in ("registration.json","issue.json","target.json"))
    initial = read_json(issue)
    tag = sha_file(register)[:20]
    cache = CACHE/f"{tag}-issued.pt"
    assert initial["issued_tensor"]==sha_file(cache) and initial["labels_read"]==0
    raw = torch.load(cache,map_location="cpu",weights_only=False)
    assert "y" not in raw
    fit_receipts = {str(seed):sha_file(MODELS/str(seed)/"receipt.json") for seed in SEEDS}
    stamp = dict(code=sha_file(__file__),feature_issuer=sha_file(Path(__file__).with_name("replay_activity.py")),
                 native=sha_file(issue),target=sha_file(target),first=sha_file(FIRST/"receipt.json"),
                 references=sha_file(PRIOR/"receipt.json"),fits=fit_receipts,fold=FOLD,rate=2)
    manifest = OUT/"definition.json"
    if not manifest.exists():
        write(manifest,stamp)
    assert read_json(manifest)==stamp
    p,clock = build_features(raw)
    p["rows"] = pd.DataFrame(dict(rate=clock.cpu().numpy()))
    scale = checked(FIRST,"fit_activity.csv").set_index("fold").loc[FOLD,["fast","slow"]].tolist()
    factors = p["c"].new_tensor(scale)
    predictions = []
    for seed in SEEDS:
        for arm in ARMS:
            model = FIRST if seed==42 and arm in CORE else MODELS/str(seed)
            key = f"{FOLD}/{arm}"
            weight = model/key
            assert sha_file(weight/"receipt.json")==read_json(model/"receipt.json")["fits"][key]
            value = predict(restore(weight,480),transform(p,factors,arm))/VELOCITY_RATIO
            predictions.append((seed,arm,value))
    truth = read_json(target)
    path = CACHE/f"{tag}-labels.pt"
    assert truth["labels"]==sha_file(path) and truth["issue"]==sha_file(issue)
    assert all(not r["excluded_content"] for r in truth["target_ledger"])
    labels = torch.load(path,map_location="cpu",weights_only=True)
    batch = SimpleNamespace(rows=raw["rows"],target=labels["y"],mask=labels["mask"])
    rows = [dict(r,scope="poitiers_previously_used") for seed,arm,y in predictions
            for r in records(batch,y,"poitiers_measured",arm,0,seed)]
    data = with_columns(pd.DataFrame(rows))
    keys = ["file","origin","seed","arm"]
    assert not data.duplicated(keys+["lead"]).any() and data.groupby(keys).lead.nunique().eq(20).all()
    before = checked(PRIOR,"physical_leads.csv.gz")
    total = pd.concat((data,before[before.arm.isin(REFERENCES)]),ignore_index=True)
    tracked = []
    for label, frame in [("all",total),*((str(s),total[total.seed.eq(s) | total.arm.isin(REFERENCES[:4])]) for s in SEEDS)]:
        for metric in ("mse","first","early5","late5","dynamic","mean_field","lag1","lag4"):
            p = frame.groupby(["group","file","arm"])[metric].mean().unstack("arm")
            for ref in (*ARMS[1:],*REFERENCES):
                tracked.append(dict(seed=label,arm="scale_signed",reference=ref,metric=metric,**boot(p[["scale_signed",ref]],gain)))
    result = pd.DataFrame(tracked)
    names = {k:v for k,v in ARM_NAMES.items() if k in total.arm.unique()}
    p = total[total.arm.isin(names)].groupby(["file","lead","arm"]).mse.mean()
    leads = p.groupby(level=["lead","arm"]).mean().unstack("arm")
    assert leads.index.tolist()==list(range(1,21))
    render(leads,names,OUT/"poitiers")
    charts = ("poitiers_mse.png","poitiers_correction.png")
    assert all(Image.open(OUT/f).size==(1500,600) for f in charts)
    files = {"physical_leads.csv.gz":data,"paired.csv":result,"curves.csv":leads.reset_index()}
    for f,t in files.items():
        t.to_csv(OUT/f,index=False,compression=GZIP if f.endswith(".gz") else None)
    write(OUT/"receipt.json",dict(definition=sha_file(manifest),windows=len(batch.rows),
          new_native_denoises=0,new_confirmation_opened=0,products={f:sha_file(OUT/f) for f in (*files,*charts)}))
    print(result.query("seed=='all'&metric=='mse'")[
        ["arm","reference","effect_pct","file_lo","file_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    run()
