"""Verify complete physical scores, matched file contrasts and legal issue."""

import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from fit_utility import HERE, SCREEN
from global_window import NEW, ORIGINS, ROOT
from issue_utility import UtilityIssue
from kinematics_data import digest
from score_directions import IDS
from utility_data import CROSSED, WITHIN
from utility_model import ARMS


INITIAL_FIT_SHA = "5176813b9861350c5db5b2611606bb7a5ac5e3be960b651d29949eb0a845057a"
GLOBAL_FIT_SHA = "11f9a66d2896b99b242f9233752242de080fab6535b4ee6524e3d046a0f1ba04"


def read(path):
    return json.loads(path.read_text())


def models(root,methods,seed,receipt):
    draw,params = set(),set()
    data = {}
    for mode in methods:
        stem = root/str(seed)
        card = read(stem/f"{mode}.json")
        assert card["code"] in (INITIAL_FIT_SHA,GLOBAL_FIT_SHA,digest(HERE/"fit_utility.py"))
        assert card["data_module"]==digest(HERE/"utility_data.py")
        assert card["implementation"]==digest(HERE/"utility_model.py")
        assert card["weights"]==digest(stem/f"{mode}.pt")==receipt["weights"][mode]
        assert card["updates"]==900 and card["new_denoises"]==0 and not card["validation_selection"]
        log = pd.read_csv(stem/f"{mode}_training.csv")
        assert len(log)==900 and np.isfinite(log.to_numpy()).all()
        assert log.correction_energy.iloc[0]==0 and log.correction_energy.iloc[1]>0
        assert log.context_gradient.iloc[1:6].max()>0
        draw.add(card["draws"])
        params.add(card["trainable"])
        data[mode]=card
    assert len(draw)==len(params)==1
    return data


def verify_draws(path,fit):
    frame = pd.read_csv(path).sort_values(["step","slot"])
    assert digest(path)==fit["same_window_schedule"]
    assert len(frame)==7200 and frame.groupby("step").slot.nunique().eq(8).all()
    for offsets in (WITHIN,CROSSED):
        for i,j in offsets:
            a,b = [frame[frame.slot.eq(k)].reset_index(drop=True) for k in (i,j)]
            assert a.rate.eq(b.rate).all() and a.domain.eq(b.domain).all()
            if offsets is WITHIN:
                assert a.file.eq(b.file).all() and a.member.eq(b.member).all()
                assert (a.origin-b.origin).abs().ge(20).all()
            else:
                assert a.file.ne(b.file).all()


def physical(first,second):
    base = pd.read_csv(first/"physical_leads.csv.gz",low_memory=False)
    adjust = pd.read_csv(second/"physical_leads.csv.gz",low_memory=False)
    raw = pd.concat((base[base.arm.isin(("fixed",*ARMS))],adjust),ignore_index=True)
    key = [*IDS,"anchor","seed","arm"]
    assert len(raw)==119040 and not raw.duplicated(key+["lead"]).any()
    metric = raw.groupby(key).lead.agg(["size","min","max"])
    assert metric.eq([20,1,20]).all().all()
    assert raw.groupby(["role","domain","file"]).ngroups==63
    f = raw.groupby(key)[["mse","energy","dot","mean_field","dynamic"]].mean().reset_index()
    basis = f[f.arm.eq("fixed")][key[:-1]+["mse"]].rename(columns={"mse":"fixed"})
    s = f.merge(basis,on=key[:-1],validate="many_to_one")
    assert (s.mse-s.fixed-s.energy+2*s["dot"]).abs().max()<3e-8
    assert (s.mse-s.mean_field-s.dynamic).abs().max()<3e-8
    for d in (first,second):
        charts = list(d.glob("*.png"))
        assert len(charts)==16
        for name in charts:
            with Image.open(name) as fig:
                assert fig.width*2==fig.height*5


def verify(a):
    base, adjusted = a.output,a.global_output
    score = base/"scores"
    first = read(score/"receipt.json")
    second = read(adjusted/"receipt.json")
    assert first["code"]==digest(HERE/"score_utility.py") and second["code"]==digest(HERE/"global_window.py")
    small = models(base,ARMS,42,first)
    aggregate = models(adjusted,NEW,42,second)
    for a,b in ORIGINS.items():
        assert small[b]["draws"]==aggregate[a]["draws"] and small[b]["trainable"]==aggregate[a]["trainable"]
    verify_draws(base/"42/training_pairs.csv.gz",small["point"]["fit"])
    physical(score,adjusted)
    audit = pd.read_csv(base/"issue_replay.csv")
    assert audit.windows.sum()==24 and audit.denoises_per_window.eq(4).all()
    assert audit.relative_mse_drift.max()<.004
    assert list(inspect.signature(UtilityIssue.__call__).parameters)==["self","observed"]
    assert first["independent_confirmation_opened"]==second["independent_confirmation_opened"]==0
    rank = pd.read_csv(score/"utility_pairs.csv.gz")
    assert rank.arm.nunique()==7 and rank.concordance.between(0,1).all()
    ideal = pd.read_csv(score/"ideal_risk_reductions.csv.gz")
    assert ideal.true_global.eq(1).all() and len(rank)==7*len(ideal)
    bound = pd.read_csv(score/"option_windows.csv.gz")
    assert len(bound)==744 and (bound.oracle_start_convex-bound.oracle_file_convex).max()<2e-8
    print("Verified matched draws, exact physical risks, ranking diagnostics, and 24 real single-issue replays.")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=SCREEN)
    p.add_argument("--global-output",type=Path,default=ROOT)
    verify(p.parse_args())
