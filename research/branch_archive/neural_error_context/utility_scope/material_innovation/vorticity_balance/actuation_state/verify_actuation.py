"""Verify real panels, all signed readouts, three seeds, and native online auditing."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from expanded_velocity_replay import CASE_KEYS, OUT as TRANSFER, read_issued
from fit_boundary_oscillator import OUT as BOUNDARY
from fit_dynamic_oscillator import OUT as DYNAMIC
from fit_horizon_state import save_receipt,verify
from fit_phase_clock import ANCHOR_LABEL,OUT as PHASE,ROOT
from oscillator_opportunity import ISSUED,OUT as OPPORTUNITY
from probe_actuation import OUT as PROBE
from replicate_boundary import DEST as BOUNDARY_REPLICATION
from replicate_dynamic import SEEDS
from score_components import checked

DEST=ROOT/"verified"


def check_fits(root,seed,arms,weights):
    path=root/str(seed)
    fit=verify(path)
    ledger=checked(path,"draws.csv.gz")
    assert len(ledger)==11520 and not ledger.duplicated(["fold","step","slot"]).any()
    assert ledger.groupby("fold").source_row.nunique().to_list()==[176,168,152]
    assert len(fit["products_by_fit"])==arms*3 and fit["updates"]==480*arms*3
    assert fit["new_native_denoises"]==fit["new_confirmation_opened"]==0
    for k,h in fit["products_by_fit"].items():
        child=path/k
        assert sha_file(child/"receipt.json")==h
        fit_=verify(child)
        assert fit_["parameters"]==weights and fit_["updates"]==480 and fit_["examples"]==3840
        raw=pd.read_csv(child/"train.csv")
        assert len(raw)==480 and raw.query_grad.iloc[1]>0
    y=checked(path,"physical_leads.csv.gz")
    idx=["fold","file","boundary","rate","arm","checkpoint"]
    assert not y.duplicated([*idx,"lead"]).any()
    assert y.groupby(idx).lead.nunique().eq(20).all()
    assert len(y[y.arm.eq(ANCHOR_LABEL)])==64*20 and set(y.seed)=={seed}
    return path,ledger


def check_online(folder,file):
    record=verify(folder)
    assert record["native_stages"]==[99,66,33,0] and record["new_native_denoises"]==8
    assert record["future_labels_read"]==record["new_confirmation_opened"]==0
    assert sha_file(file) in record["forecaster"].values()
    assert checked(folder,"windows.csv").rms_delta_m_s.max()<2e-4


def check_curves(folder):
    _=verify(folder)
    x=checked(folder,"curves.csv")
    assert x.groupby("rate").lead.apply(list).to_list()==[list(range(1,21))]*2
    figs=list(folder.glob("*.png"))
    assert len(figs)==4 and all(Image.open(f).size==(1500,600) for f in figs)


def check_transfer():
    issued,binding,note=read_issued()
    target=verify(TRANSFER)
    assert target["issue"]==sha_file(TRANSFER/"issue.json") and target["file_held"] and not target["group_held"]
    assert binding["native_steps"]==[99,66,33,0]
    assert note["originals"]==8 and note["windows"]==32 and note["targets_read"]==0
    assert target["independent_confirmation_opened"]==note["independent_confirmation_opened"]==0
    raw=checked(TRANSFER,"physical_leads.csv.gz")
    keys=[*CASE_KEYS,"fold","seed","arm"]
    assert not raw.duplicated([*keys,"lead"]).any() and raw.groupby(keys).lead.nunique().eq(20).all()
    assert set(raw.fold)=={-1,0,1,2} and set(raw.seed)=={0,*SEEDS}
    rows=pd.DataFrame(issued["rows"])[CASE_KEYS].sort_values(CASE_KEYS).reset_index(drop=True)
    ledger=checked(TRANSFER,"native_ledger.csv").sort_values(CASE_KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(rows,ledger[CASE_KEYS])
    assert ledger.denoises.eq(4).all() and ledger.denoises.sum()==128 and ledger.native_parity_rms_m_s.eq(0).all()
    clock=checked(TRANSFER,"frequency.csv")
    fields=[*CASE_KEYS,"fold"]
    prior=checked(ROOT/"expanded_frequency","fold_predictions.csv").pivot(
        index=fields,columns="arm",values="predicted_hz").reset_index()
    merged=clock.merge(prior,on=fields,suffixes=("_issue","_cached"),validate="one_to_one")
    assert len(merged)==96
    for a in ("ordered","activity"):
        np.testing.assert_array_equal(merged[f"{a}_issue"],merged[f"{a}_cached"])
    pairs=checked(TRANSFER,"paired.csv").query('population=="all" and view=="full" and rate==0 and metric=="mse"')
    q=pairs.query('arm=="anchored"').set_index("reference")
    assert q.loc[ANCHOR_LABEL,"group_lo"] < 0 < q.loc[ANCHOR_LABEL,"group_hi"]
    assert q.loc["anchored_fixed","effect_pct"] < 0
    for a in ("anchored","anchored_fixed"):
        assert raw.query('fold==-1 and seed==0 and arm==@a').shape[0]==32*20
    check_curves(TRANSFER)


def run():
    frequencies=checked(PROBE,"predictions.csv")
    assert not frequencies.duplicated(["part","fold","file","boundary","rate","arm"]).any()
    assert len(frequencies[frequencies.part.eq("held")])==64*4
    probe=verify(PROBE)
    assert probe["future_velocity_reads"]==probe["independent_confirmation_opened"]==probe["native_denoises"]==0
    freeze=verify(ISSUED)
    assert freeze["future_reads"]==freeze["independent_confirmation_opened"]==freeze["new_native_denoises"]==0
    p,l=check_fits(PHASE,42,5,21180)
    folders=[p,PROBE,ISSUED,OPPORTUNITY]
    for seed in SEEDS:
        d,ledger=check_fits(DYNAMIC,seed,5,21154)
        b,latest=check_fits(BOUNDARY,seed,4,21167)
        pd.testing.assert_frame_equal(ledger,latest)
        if seed==42:
            pd.testing.assert_frame_equal(l,latest)
        folders.extend((d,b))
    for name in ("phase_scores_42","dynamic_scores_42","boundary_scores_42","boundary_replication"):
        check_curves(ROOT/name)
        folders.append(ROOT/name)
    for arm,module in (("ordered","issue_phase_clock.py"),("oscillator","issue_dynamic_oscillator.py"),
                       ("anchored","issue_boundary_oscillator.py")):
        folder=ROOT/f"online/measured_42_{arm}_480"
        check_online(folder,ROOT/module)
        folders.append(folder)
    folders.append(ROOT/"dynamic_replication")
    if (TRANSFER/"receipt.json").is_file():
        check_transfer()
        folders.extend((ROOT/"expanded_frequency",TRANSFER))
    verified={str(p.relative_to(ROOT)):sha_file(p/"receipt.json") for p in folders if verify(p)}
    DEST.mkdir(exist_ok=True)
    save_receipt(DEST,"receipt.json",code=sha_file(Path(__file__)),parents=verified,
                 ordered_phase_updates=7200,oscillator_updates=21600,endpoint_updates=17280,
                 held_windows=64,independent_confirmation_opened=0)
    print("Verified 46,080 matched updates, 64 group-held development windows, three native parity audits and closed confirmation.")
    if TRANSFER in folders:
        print("Verified 32 file-held forcing windows, 96 exact clock replays, 128 Native denoises and 20 actual leads per arm.")


if __name__=="__main__":
    run()
