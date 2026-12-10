"""Score physical forecasts and frequency probes by original, cadence and source coverage."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt,verify
from fit_phase_clock import ANCHOR_LABEL,ARMS,OUT,ROOT,STEPS
from issue_direction_panel import KEYS
from physical_scores import fit_scores
from probe_actuation import OUT as PROBE
from score_actual_transfer import anchor_parity
from score_components import checked
from score_decoder import fit_table
from score_dictionary import NAMES,curves
from score_direction_panel import OUT as PREVIOUS
from score_medium import METRICS,phases
from score_supervised import later_only

REFERENCES = (ANCHOR_LABEL,"native","simple_refit","native_neural","history_neural",
              "source_lead_blend","empirical_replayed")


def frequency_pairs(raw):
    active = raw[raw.part.eq("held")].copy()
    active["error"] = (active.predicted_hz-active.forcing_hz).abs()
    out = []
    rng = np.random.default_rng(34142)
    for view,part in (("all",active),("seen",active[active.frequency_seen]),("unseen",active[~active.frequency_seen])):
        for rate in (0,1,2):
            z = part if rate==0 else part[part.rate.eq(rate)]
            files = z.groupby(["group","file","arm"]).error.mean().unstack()
            n = files.groupby(level="group").size().to_numpy()
            ids = rng.integers(len(n),size=(10000,len(n)))
            for arm in ("mean","activity","shuffled"):
                paired = files[arm]-files["ordered"]
                sums = paired.groupby(level="group").sum().to_numpy()
                observed = paired.mean()
                sampled = sums[ids].sum(axis=1)/n[ids].sum(axis=1)
                lo,hi = np.quantile(sampled,[.025,.975])
                out.append(dict(view=view,rate=rate,reference=arm,files=len(files),groups=len(n),
                                improvement_hz=observed,group_lo_hz=lo,group_hi_hz=hi))
    return pd.DataFrame(out)


def stratify(values,labels):
    active = values[values.arm.isin((*ARMS,ANCHOR_LABEL))].merge(labels,on=["fold",*KEYS],
                                                                validate="many_to_one")
    records = []
    for (prefix,step,rate),d in active[active.checkpoint.isin((0,*STEPS))].groupby(
            ["frequency_seen","checkpoint","rate"]):
        if step==0:
            continue
        base = active[active.frequency_seen.eq(prefix)&active.rate.eq(rate)&active.arm.eq(ANCHOR_LABEL)]
        ref = base.groupby("file").mse.mean()
        for arm,q in d.groupby("arm"):
            f = q.groupby("file").mse.mean()
            assert f.index.equals(ref.index)
            records.append(dict(frequency_seen=prefix,checkpoint=step,rate=rate,arm=arm,files=len(f),
                                mse=f.mean(),anchor_mse=ref.mean(),gain_pct=100*(1-f.mean()/ref.mean())))
    return pd.DataFrame(records)


def run(seed):
    trained = OUT/str(seed)
    fit = verify(trained)
    assert fit["updates"]==7200 and len(fit["products_by_fit"])==15
    values = checked(trained,"physical_leads.csv.gz")
    old = checked(PREVIOUS,"physical_leads.csv.gz")
    anchor_parity(values,old,ANCHOR_LABEL,ANCHOR_LABEL)
    keys = ["fold",*KEYS,"arm","checkpoint"]
    assert not values.duplicated([*keys,"lead"]).any()
    assert values.groupby(keys).lead.nunique().eq(20).all()
    official,_,_,identity = fit_table()
    ordinary = official[official.scope.eq("measured_original") & official.arm.isin(REFERENCES[3:])]
    full = pd.concat((values,old[old.arm.isin(REFERENCES[1:3])],ordinary),ignore_index=True)
    comparisons = [(k,j) for k in ARMS for j in REFERENCES]
    comparisons.extend((a,b) for a in ("ordered","nominal") for b in ARMS if b!=a and b!="nominal")
    stats = pd.concat((fit_scores(full,comparisons,STEPS),later_only(full,comparisons)),ignore_index=True)
    file = phases(full)
    signed = checked(trained,"action_leads.csv.gz")
    np.testing.assert_allclose(signed.reference_mse-signed.twice_alignment+signed.action_energy,
                               signed.corrected_mse,rtol=3e-6,atol=2e-9)
    fields = ["reference_mse","twice_alignment","action_energy","corrected_mse"]
    portions = (("full",signed),("first",signed[signed.lead.eq(1)]),
                ("early5",signed[signed.lead.le(5)]),("late5",signed[signed.lead.ge(16)]))
    by_part = [q.groupby(["arm","rate","file"])[fields].mean().groupby(level=["arm","rate"]).mean().assign(region=k)
               for k,q in portions]
    frequencies = checked(PROBE,"predictions.csv")
    labels = frequencies[frequencies.arm.eq("mean")&frequencies.part.eq("held")][["fold",*KEYS,"frequency_seen"]]
    dest = ROOT/f"phase_scores_{seed}"
    dest.mkdir(exist_ok=True)
    stats.to_csv(dest/"paired.csv",index=False)
    file.to_csv(dest/"file_scores.csv",index=False)
    file.groupby(["scope","rate","arm","checkpoint"])[list(METRICS)].mean().to_csv(dest/"physical_mse.csv")
    pd.concat(by_part).to_csv(dest/"direction_summary.csv")
    frequency_pairs(frequencies).to_csv(dest/"frequency_pairs.csv",index=False)
    stratify(values,labels).to_csv(dest/"stratified.csv",index=False)
    NAMES.update(ordered="Chronological inferred clock",activity="Activity-only inferred clock",
                 shuffled="Frame-shuffled inferred clock",constant="Constant clock",nominal="Nominal clock (diagnostic)")
    curves(full,dest,STEPS[-1],{*ARMS,*REFERENCES[:4]})
    assert all(Image.open(p).size==(1500,600) for p in dest.glob("*.png"))
    save_receipt(dest,"receipt.json",code=sha_file(Path(__file__)),fit=sha_file(trained/"receipt.json"),
                 earlier=sha_file(PREVIOUS/"receipt.json"),references=[sha_file(p/"receipt.json") for p in identity],
                 state_probe=sha_file(PROBE/"receipt.json"),new_native_denoises=0,new_confirmation_opened=0)
    mask = stats.reference.isin([ANCHOR_LABEL,*ARMS])
    print(stats[mask].query("rate==0 and view=='full' and metric=='mse'")
          [["checkpoint","arm","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    run(parser.parse_args().seed)
