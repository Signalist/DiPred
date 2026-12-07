"""Score exact-window hidden, visible-field and recurrent controls and their signed effects."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from crosslead_hidden import ARMS
from fit_band_state import STEPS
from fit_horizon_state import save_receipt
from fit_medium_transfer import ROOT as PRIOR
from physical_scores import fit_scores
from score_components import checked
from score_medium import METRICS, phases, within_stratum

ROOT=Path(__file__).resolve().parent
BAND=ROOT.parent/"common_observation_band"
MATCHED=PRIOR/"score/medium_42_7_109"
EARLY=PRIOR/"controls/42"
RIVAL=BAND/"frequency_complement"
ARCHIVED=BAND/"archived_references"
BASE_METHODS=("native","simple_refit","seed_only","strong_fixed","joint_ref_mixed","joint_ref_measured",
              "mixed_recurrent_seed","measured_recurrent_seed","mixed_immediate_query")
FINE=("mixed_high_history","complement_native")
HISTORY=("empirical_replayed","published_combination","published_strict_history","ordinary_ridge","published_fforma6",
         "past_mean_replayed","last_frame_replayed","level_ar_replayed","spectral_replayed")
PAIRS=[("hidden_aligned",c) for c in (*BASE_METHODS,*FINE,*HISTORY,"final_fields","clean_fields",
                                          "hidden_mismatch","hidden_parallel","hidden_erased")]
PAIRS.extend((a,b) for a in ("final_fields","clean_fields","hidden_parallel") for b in
             ("seed_only","strong_fixed","joint_ref_mixed",*FINE))
PAIRS.extend((a,b) for a,b in (("clean_fields","final_fields"),("hidden_parallel","clean_fields"),
                               ("hidden_parallel","hidden_mismatch")))
LEGEND={
    "native":"Native DiPred","simple_refit":"SimpleRes","strong_fixed":"Frozen strong direct",
    "mixed_high_history":"Fine-grid direct reference","complement_native":"Fine-grid Native reference",
    "measured_recurrent_seed":"Measured recurrent reference","final_fields":"Final physical fields",
    "clean_fields":"Four clean estimates","hidden_aligned":"Hidden recurrent",
    "hidden_mismatch":"Mismatched hidden recurrent","hidden_parallel":"Hidden parallel",
}


def archives():
    archived=checked(ARCHIVED,"physical_leads.csv.gz").query("arm in @HISTORY")
    earlier=pd.concat((checked(MATCHED,"physical_leads.csv.gz"),checked(EARLY,"physical_leads.csv.gz")),
                      ignore_index=True).query("arm in @BASE_METHODS")
    refs=[RIVAL/s for s in ("42","7","109")]
    fine=[checked(p,"physical_leads.csv.gz").query("arm=='mixed_high_history'") for p in refs]
    masked=[RIVAL/s for s in ("native_diagnostic","native_7","native_109")]
    explicit=[checked(p,"physical_leads.csv.gz").query("arm=='complement_native'") for p in masked]
    return pd.concat((archived,earlier,*fine,*explicit),ignore_index=True),[ARCHIVED,MATCHED,EARLY,*refs,*masked]


def joint(parts, previous):
    c=pd.concat(parts,ignore_index=True)
    target=pd.concat((c,previous),ignore_index=True)
    key=["scope","fold","file","boundary","rate","lead"]
    assert not target.duplicated(key+["arm","checkpoint","seed"]).any()
    for scope,p in target.groupby("scope"):
        reference=p.query("arm=='strong_fixed'")[key]
        for name,q in p.groupby("arm"):
            source=q[key].drop_duplicates()
            assert len(source.merge(reference,on=key,validate="one_to_one"))==len(reference)==len(source),(scope,name)
    return target


def equal_energy(raw):
    key=["scope","fold","file","boundary","rate","seed","checkpoint","region"]
    ref=raw.query("arm=='clean_fields' and variant=='full_delta'").set_index(key)["energy"]
    frame=raw.join(ref.rename("clean_energy"),on=key,validate="many_to_one")
    assert frame.clean_energy.notna().all()
    revise=frame.variant.eq("full_delta")
    ratio=np.sqrt(frame.clean_energy/frame.energy.clip(lower=1e-20))
    frame["equal_alignment"]=np.where(revise,frame.twice_alignment*ratio,frame.twice_alignment)
    frame["equal_energy"]=np.where(revise,frame.clean_energy,frame.energy)
    frame["equal_mse"]=frame.reference_mse-frame.equal_alignment+frame.equal_energy
    columns=["reference_mse","twice_alignment","energy","updated_mse","equal_alignment","equal_energy","equal_mse"]
    ids=["scope","checkpoint","arm","variant","region","rate"]
    windows=frame.groupby(ids+["file"])[columns].mean()
    stats=windows.groupby(level=ids).mean()
    combined=windows.groupby(level=ids[:-1]+["file"]).mean().groupby(level=ids[:-1]).mean()
    stats=pd.concat((stats,combined.assign(rate=0).set_index("rate",append=True))).reset_index()
    stats["gain_pct"]=100*(1-stats.updated_mse/stats.reference_mse)
    stats["equal_energy_gain_pct"]=100*(1-stats.equal_mse/stats.reference_mse)
    return frame,stats


def curves(raw, path):
    chosen=raw[raw.checkpoint.isin((0,960))&raw.arm.isin(LEGEND)]
    lines=[]
    for (scope,rate),p in chosen.groupby(["scope","rate"]):
        first=p.groupby(["file","arm","lead","seed"]).mse.mean()
        leads=first.groupby(level=["file","arm","lead"]).mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert leads.index.tolist()==list(range(1,21))
        render(leads,{k:v for k,v in LEGEND.items() if k in leads},path/f"{scope}_{rate}")
        lines.append(leads.reset_index().assign(scope=scope,rate=rate))
    files=list(path.glob("*.png"))
    assert len(files)==4*raw.scope.nunique() and all(Image.open(q).size==(1500,600) for q in files)
    pd.concat(lines,ignore_index=True).to_csv(path/"curves.csv",index=False)


def run(role, seeds):
    sources=[ROOT/f"fits/{role}_{seed}" for seed in seeds]
    parts=[checked(p,"physical_leads.csv.gz") for p in sources]
    for seed, table in zip(seeds,parts):
        assert table.seed.eq(seed).all()
    old, identity=archives()
    actual=joint(parts,old)
    out=ROOT/"score"/(role+"_"+"_".join(map(str,seeds)))
    out.mkdir(exist_ok=True,parents=True)
    score=fit_scores(actual,PAIRS,STEPS)
    score.to_csv(out/"paired.csv",index=False)
    within_stratum(actual,PAIRS).to_csv(out/"interval_paired.csv",index=False)
    files=phases(actual)
    files.to_csv(out/"file_scores.csv",index=False)
    files.groupby(["scope","arm","checkpoint","rate"])[list(METRICS)].mean().to_csv(out/"absolute_scores.csv")
    if all("clean_fields" in set(p.arm) for p in parts):
        source=pd.concat([checked(p,"signed_utility.csv.gz") for p in sources],ignore_index=True)
        raw,stats=equal_energy(source)
        raw.to_csv(out/"equal_energy_windows.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
        stats.to_csv(out/"signed_utility.csv",index=False)
    curves(actual,out)
    save_receipt(out,"receipt.json",code=sha_file(__file__),
                 inputs={str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json") for p in (*sources,*identity)},
                 seeds=list(seeds),scope="previously opened development originals",
                 new_native_denoises=0,new_confirmation_opened=0)
    a=score.query("arm=='hidden_aligned' and checkpoint==960 and rate==0 and metric=='mse' and view=='full'")
    print(a[["scope","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]].round(5).to_string(index=False),
          flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role",choices=("mixed","measured"),default="mixed")
    p.add_argument("--seeds",nargs="+",type=int,choices=(42,7,109),default=[42])
    args=p.parse_args()
    run(args.role,args.seeds)
