"""Fit and score matched transport-assisted physical forecasts."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import paired, render
from fit_utility import KEYS, SCREEN, fit_arm
from history_basis import native_defaults
from kinematics_data import device, digest
from local_data import load_pool, sample_scale
from physical_metrics import rows as physical_rows
from readout_data import FIT, VALID
from score_calibrator import METRICS
from score_directions import IDS
from score_utility import GROUP
from transport_corrector import ARMS, TransportCorrector
from utility_data import schedule
from utility_model import ANCHORS


HERE = Path(__file__).resolve().parent
OUT = HERE/"screen"


def fit(path):
    p,index,identity = load_pool(FIT)
    plan = schedule(index,750,42)
    scale = float(sample_scale(p["x"]).median())
    root = path/"42"
    root.mkdir(exist_ok=True,parents=True)
    data = dict(training=identity,available_windows=len(index),native_calls=0,training_order="first_750_registered_draws",
                transport_code=digest(HERE/"probe_transport.py"),fit_code=digest(Path(__file__)))
    for arm in ARMS:
        fit_arm(p,plan,arm,scale,42,root,data,target=lambda *args:args[0].new_zeros(()),
                objective=lambda _,unused,mark:(mark,mark),factory=TransportCorrector)


@torch.inference_mode()
def score(path):
    pool,table,identity = load_pool(VALID)
    models = {}
    weights = {}
    for arm in ARMS:
        p = path/"42"/f"{arm}.pt"
        card = json.loads(p.with_suffix(".json").read_text())
        assert card["weights"]==digest(p)
        m = TransportCorrector(card["scale"],arm).cuda().eval()
        m.load_state_dict(torch.load(p,map_location="cpu"))
        models[arm],weights[arm] = m,card["weights"]
    score = []
    for i in range(0,len(table),12):
        sl = slice(i,i+12)
        x,h,c,q,e,y = (pool[k][sl] for k in KEYS)
        for arm,net in models.items():
            with torch.autocast("cuda",dtype=torch.bfloat16):
                result,_,_ = net(x,h,c,q,e)
            for anchor,v in zip(ANCHORS,(h,c)):
                info = [dict(r,anchor=anchor,seed=42) for r in table.iloc[sl].to_dict("records")]
                score.extend(physical_rows(info,arm,result[anchor],y,v))
    added = pd.DataFrame(score)
    assert len(added)==44640 and not added.duplicated([*IDS,"anchor","arm","lead"]).any()
    added.to_csv(path/"physical_leads.csv.gz",index=False)
    previous = pd.read_csv(SCREEN/"scores/physical_leads.csv.gz",low_memory=False)
    data = pd.concat((added,previous),ignore_index=True)
    z = data.groupby(GROUP)[["mse","mean_field","dynamic","lag1","lag4","dot","energy"]].mean()
    for label,mask in (("first",data.lead.eq(1)),("early5",data.lead.le(5)),("late5",data.lead.ge(16))):
        z[label] = data[mask].groupby(GROUP).mse.mean()
    files = z.reset_index()
    files[files.arm.isin(ARMS)].to_csv(path/"files.csv",index=False)
    comparisons = []
    refs = ("fixed","point","within_file","ordinary_logit","adapt_matrix","strong_H","native","simple_refit")
    for (a,d),block in files.groupby(["anchor","domain"]):
        for arm in ARMS:
            for ref in sorted((set((*refs,*ARMS))&set(block.arm))-{arm}):
                for metric in METRICS:
                    r = paired(block[block.arm.isin((arm,ref))],metric,"arm",arm,ref)
                    if r:
                        comparisons.append(dict(anchor=a,domain=d,arm=arm,reference=ref,metric=metric,**r))
    pd.DataFrame(comparisons).to_csv(path/"paired.csv",index=False)
    key = [*GROUP,"lead"]
    curves = data.groupby(key).mse.mean().groupby(level=["anchor","domain","rate","arm","lead"]).mean().reset_index()
    curves.to_csv(path/"curves.csv",index=False)
    display = dict(native="Native DiPred", fixed="Frozen anchor", point="Ordinary point MSE",
                   transport_aligned="Aligned transport",transport_displaced="Displaced transport",
                   vorticity_motion="Vorticity motion")
    for (a,d,r),block in curves.groupby(["anchor","domain","rate"]):
        if d in ("source","numerical_cylinder","rayleigh_benard"):
            frames = block[block.arm.isin(display)].pivot(index="lead",columns="arm",values="mse")
            render(frames,display,path/f"{a}_{d}_r{r}")
    (path/"receipt.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)),development=identity,windows=len(table),model_weights=weights,
        new_native_calls=0,independent_confirmation_opened=0,
    ),indent=2)+"\n")
    print("Scored three transport-assisted correctors on 372 complete observed validation windows.")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=OUT)
    p.add_argument("--phase",choices=("fit","score","all"),default="all")
    a = p.parse_args()
    device()
    native_defaults()
    if a.phase in ("fit","all"):
        fit(a.output)
    if a.phase in ("score","all"):
        score(a.output)
