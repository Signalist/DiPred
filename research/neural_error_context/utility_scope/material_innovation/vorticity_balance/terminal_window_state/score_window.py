"""Report real 20-frame comparisons for terminal identity and time-contrast experiments."""

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from fit_band_state import STEPS
from fit_horizon_state import save_receipt
from physical_scores import fit_scores
from score_components import checked
from score_hidden import archives
from score_medium import METRICS,phases,within_stratum
from terminal_inputs import SWAPS

ROOT=Path(__file__).resolve().parent
PREVIOUS=ROOT.parent/"native_hidden_crosslead"
COMPETITORS=("native","simple_refit","strong_fixed","seed_only","mixed_high_history","complement_native",
             "measured_recurrent_seed","mixed_recurrent_seed","joint_ref_measured","joint_ref_mixed",
             "published_combination","published_strict_history","published_fforma6","ordinary_ridge","empirical_replayed")
LABELS={
    "native":"Native DiPred","simple_refit":"SimpleRes","strong_fixed":"Frozen strong direct",
    "mixed_high_history":"Fine-grid direct","complement_native":"Fine-grid Native reference",
    "measured_hidden_reference":"Prior measured hidden recurrence","terminal_aligned_ref":"Current terminal state",
    "paired_ordinary":"Ordinary window MSE","paired_same_original":"Within-original contrast",
    "paired_other_original":"Cross-original contrast","clock_ordinary":"Ordinary clock-pair MSE",
    "clock_matched":"Matched-clock contrast","clock_wrong":"Mismatched-clock contrast",
}
MAIN=["role","representation","scope","file","rate","arm","checkpoint","seed"]


def assert_common(raw):
    key=["scope","file","rate","boundary","lead"]
    rows=raw.drop_duplicates(key)
    for scope,p in raw.groupby("scope"):
        n=len(rows.query("scope==@scope"))
        for arm,q in p.groupby("arm"):
            u=q[key].drop_duplicates()
            assert len(u)==n,(scope,arm,len(u),n)


def snapshots(raw,labels,path):
    show=raw[raw.checkpoint.isin((0,960))&raw.arm.isin(labels)]
    tables=[]
    for (scope,rate),p in show.groupby(["scope","rate"]):
        curve=p.groupby(["file","arm","lead","seed"]).mse.mean().groupby(level=[0,1,2]).mean().groupby(
            level=["arm","lead"]).mean().unstack("arm")
        assert curve.index.tolist()==list(range(1,21))
        render(curve,labels,path/f"{scope}_{rate}")
        tables.append(curve.reset_index().assign(scope=scope,rate=rate))
    fs=list(path.glob("*.png"))
    assert len(fs)==4*raw.scope.nunique() and all(Image.open(q).size==(1500,600) for q in fs)
    pd.concat(tables,ignore_index=True).to_csv(path/"curves.csv",index=False)


def joint_references():
    all_data,roots=archives()
    refs=all_data[all_data.arm.isin(COMPETITORS)]
    selected=[checked(PREVIOUS/f"fits/measured_{s}","physical_leads.csv.gz").query("arm=='hidden_aligned'")
              for s in (42,7,109)]
    old=pd.concat([p.assign(arm="measured_hidden_reference") for p in selected],ignore_index=True)
    return pd.concat((refs,old),ignore_index=True),[*roots,*(PREVIOUS/f"fits/measured_{s}" for s in (42,7,109))]


def pooled_utility(input):
    raw=checked(input,"signed_utility.csv.gz")
    base=["scope","arm","checkpoint","region","rate"]
    found=[c for c in ("role","representation","variant") if c in raw and raw[c].nunique()>1]
    key=found+[c for c in base if c in raw]
    metrics=[i for i in raw.columns if i in ("baseline_mse","reference_mse","twice_alignment","energy","mse","updated_mse")]
    return raw.groupby(key+["file"])[metrics].mean().groupby(level=key).mean().reset_index()


def frozen():
    source=ROOT/"frozen"
    a=checked(source,"physical_leads.csv.gz")
    out=ROOT/"score/frozen"
    out.mkdir(exist_ok=True,parents=True)
    pairs=[(arm,"current") for arm in SWAPS]+[(SWAPS[0],SWAPS[2]),(SWAPS[0],SWAPS[1])]
    checks=[]
    for (m,how),q in a.groupby(["role","representation"]):
        x=fit_scores(q,pairs,(960,))
        x["role"],x["representation"]=m,how
        checks.append(x)
    joined=pd.concat(checks,ignore_index=True)
    joined.to_csv(out/"paired.csv",index=False)
    pooled_utility(source).to_csv(out/"signed_utility.csv",index=False)
    save_receipt(out,"receipt.json",score_code=sha_file(__file__),source=sha_file(source/"receipt.json"),
                 training_updates=0,native_denoises=0,new_confirmation_opened=0)


def refit():
    state=ROOT/"window_controls"
    raw=checked(state,"physical_leads.csv.gz")
    out=ROOT/"score/window_controls"
    out.mkdir(exist_ok=True,parents=True)
    pairs=[("terminal_aligned_ref",k) for k in ("trained_other_window","control_on_current")]
    results=[]
    for role,p in raw.groupby("training_media"):
        value=fit_scores(p,pairs,STEPS)
        results.append(value.assign(training_media=role))
    final=pd.concat(results,ignore_index=True)
    final.to_csv(out/"paired.csv",index=False)
    pooled_utility(state).to_csv(out/"signed_utility.csv",index=False)
    save_receipt(out,"receipt.json",code=sha_file(__file__),source=sha_file(state/"receipt.json"),
                 new_native_denoises=0,new_confirmation_opened=0)


def learned(role,seeds,family):
    main=[ROOT/f"{family}/{role}_{s}" for s in seeds]
    parts=[checked(d,"physical_leads.csv.gz") for d in main]
    for seed,p in zip(seeds,parts):
        assert p.seed.eq(seed).all()
    left,left_sources=joint_references()
    data=pd.concat((*parts,left),ignore_index=True)
    assert_common(data)
    new=sorted(parts[0].arm.unique())
    compare=[(a,b) for a in new for b in ("strong_fixed","mixed_high_history","complement_native",
                                         "measured_hidden_reference","native","simple_refit",
                                         "ordinary_ridge","published_combination","empirical_replayed")]
    compare.extend((a,b) for i,a in enumerate(new) for b in new[i+1:])
    out=ROOT/"score"/(family+"_"+role+"_"+"_".join(map(str,seeds)))
    out.mkdir(exist_ok=True,parents=True)
    fit_scores(data,compare,STEPS).to_csv(out/"paired.csv",index=False)
    within_stratum(data,compare).to_csv(out/"interval_paired.csv",index=False)
    for t,p in zip(seeds,parts):
        fit_scores(pd.concat((p,left),ignore_index=True),compare,STEPS).to_csv(out/f"seed_{t}_paired.csv",index=False)
    originals=phases(data)
    originals.to_csv(out/"file_scores.csv",index=False)
    originals.groupby(["scope","arm","checkpoint","rate"])[list(METRICS)].mean().to_csv(out/"absolute_scores.csv")
    plot=sorted(set(data.arm)&set(LABELS)&set((*new,"native","simple_refit","strong_fixed","complement_native","measured_hidden_reference")))
    snapshots(data,{a:LABELS[a] for a in plot},out)
    save_receipt(out,"receipt.json",code=sha_file(__file__),
                 inputs={str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json") for p in (*main,*left_sources)},
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("frozen","window","pair_fit","clock_fit"))
    p.add_argument("--role",choices=("mixed","measured"),default="mixed")
    p.add_argument("--seeds",nargs="+",type=int,choices=(42,7,109),default=[42])
    args=p.parse_args()
    if args.mode=="frozen":
        frozen()
    elif args.mode=="window":
        refit()
    else:
        learned(args.role,args.seeds,args.mode)
