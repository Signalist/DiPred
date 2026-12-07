"""Use file-paired true 20-frame scores for the subspace diagnostics and refits."""
import argparse

import pandas as pd

from acquire_poitiers import sha_file
from diagnose_matched_subspace import ROOT
from fit_horizon_state import save_receipt
from fit_pair_state import ROOT as PRIOR
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES,curves
from score_episode import REFS,old
from score_medium import METRICS,phases
from score_stage_directions import anchors
from score_window import assert_common

NAMES.update(direct_960="Long-budget point regression",history_query_960="History query",
             aligned_960="Explicit Native query",learned_history_space="History subspace contribution",
             learned_novel_space="Complement contribution",learned_fine="Fine contribution",
             signed_native_outside="Source-calibrated Native complement",
             signed_native_inside="Source-calibrated Native history subspace",
             signed_shifted_outside="Source-calibrated shifted complement",
             signed_history_outside="Source-calibrated history complement",
             offline_native_outside="Offline Native complement",
             offline_native_inside="Offline Native history subspace",
             offline_shifted_outside="Offline shifted complement",
             offline_history_outside="Offline history complement",
             input_anchor="Frozen upstream anchor",raw_input_mse="Original Native input",
             outside="Native dynamic complement",inside_matched="Equal-energy history subspace",
             shifted_outside="Shifted complement",full_matched="Equal-energy full Native dynamics",
             mean_only="Native window mean",history_only="History input",
             unrestricted="Unrestricted decoder",structured="Projected decoder",
             shifted="Shifted projection decoder")


def round_report(scores,step):
    print(scores.query("scope=='measured_original' and view=='full' and rate==0 and metric=='mse' and checkpoint==@step")
          [["arm","reference","effect_pct","group_lo","group_hi"]].round(6).to_string(index=False),flush=True)


def diagnostics(role,seeds):
    paths=[ROOT/"diagnostics"/f"{role}_{seed}" for seed in seeds]
    olds=[PRIOR/"fits"/f"{role}_{seed}" for seed in seeds]
    raw=pd.concat([checked(p,"physical_leads.csv.gz") for p in paths],ignore_index=True)
    main=pd.concat([checked(p,"physical_leads.csv.gz").query("checkpoint==960") for p in olds],ignore_index=True)
    for label,ref in (("direct_960","pair_mse"),("history_query_960","pair_history_query"),("aligned_960","pair_aligned")):
        pd.testing.assert_series_equal(anchors(raw,label),anchors(main,ref),rtol=1e-7,atol=1e-12)
    terms=pd.concat([checked(p,"window_actions.csv.gz") for p in paths],ignore_index=True)
    pairs=[(v,"history_query_960") for v in raw.arm.unique() if v.startswith("learned_")]
    pairs += [(v,"direct_960") for v in raw.arm.unique() if v.startswith(("signed_","offline_"))]
    pairs += [(f"{k}_native_outside",f"{k}_{comparison}")
              for k in ("signed","offline") for comparison in ("native_inside","shifted_outside","history_outside","source_outside")]
    return raw,terms,pairs,paths+olds


def input_refits(role,seeds,kind):
    paths=[ROOT/kind/f"{role}_{seed}" for seed in seeds]
    old_paths=[PRIOR/"fits"/f"{role}_{seed}" for seed in seeds]
    rows=pd.concat([checked(p,"physical_leads.csv.gz") for p in paths],ignore_index=True)
    archive=pd.concat([checked(p,"physical_leads.csv.gz") for p in old_paths],ignore_index=True)
    if kind=="input":
        pd.testing.assert_series_equal(anchors(rows,"input_anchor"),anchors(archive,"analogue_anchor"),
                                       atol=1e-12,rtol=1e-7)
        baseline=archive.query("arm=='pair_mse'").assign(arm="raw_input_mse")
        other=archive.query("arm=='pair_aligned'")
        active=list(rows[~rows.arm.eq("input_anchor")].arm.unique())
        pairs=[(a,k) for a in active for k in ("raw_input_mse","input_anchor","pair_aligned","native","simple_refit")]
        pairs.extend(("outside",v) for v in ("inside_matched","shifted_outside","full_matched","mean_only","history_only"))
    else:
        baseline=archive.query("arm=='pair_mse'").assign(arm="raw_input_mse")
        other=archive.query("arm=='pair_aligned'")
        pairs=[("structured",v) for v in ("unrestricted","shifted","input_anchor","raw_input_mse","pair_aligned",
                                          "native","simple_refit","measured_clock_reference","published_combination")]
    rows=pd.concat((rows,baseline,other),ignore_index=True)
    terms=pd.concat([checked(p,"signed_utility.csv.gz") for p in paths],ignore_index=True)
    return rows,terms,pairs,paths+old_paths


def score(kind,role,seeds):
    if kind=="diagnostics":
        raw,terms,pairs,ids=diagnostics(role,seeds)
        steps=[0]
    else:
        raw,terms,pairs,ids=input_refits(role,seeds,kind)
        steps=[240,480,960]
    prior,provenance=old()
    ids+=provenance
    data=pd.concat((raw,prior),ignore_index=True)
    assert_common(data)
    out=ROOT/"score"/(kind+"_"+role+"_"+"_".join(map(str,seeds)))
    out.mkdir(exist_ok=True,parents=True)
    q=fit_scores(data,pairs,steps)
    q.to_csv(out/"paired.csv",index=False)
    files=phases(data)
    files.to_csv(out/"file_scores.csv",index=False)
    files.groupby(["scope","arm","checkpoint","rate"])[list(METRICS)].mean().to_csv(out/"absolute.csv")
    terms.to_csv(out/"action_windows.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    active=(set(raw.arm)&set(NAMES))|{"native","simple_refit"}
    curves(data,out,steps[-1],active)
    if kind=="diagnostics":
        clock=pd.concat([checked(p,"common_clock.csv.gz") for p in ids if p in
                         [ROOT/"diagnostics"/f"{role}_{s}" for s in seeds]],ignore_index=True)
        dims=["scope","rate","arm"]
        ff=["base","energy","own_alignment","swapped_alignment","cosine"]
        per_file=clock.groupby(dims+["file","seed"])[ff].mean().groupby(level=dims+["file"]).mean()
        c=per_file.groupby(level=dims).mean()
        c.assign(own_minus_swap_pct=100*(c.own_alignment-c.swapped_alignment)/c.base).to_csv(out/"common_clock.csv")
    save_receipt(out,"receipt.json",code=sha_file(__file__),inputs={
        str(i.relative_to(ROOT.parent)):sha_file(i/"receipt.json") for i in ids},
        new_native_denoises=0,new_confirmation_opened=0)
    round_report(q,steps[-1])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind",choices=("diagnostics","input","structured"))
    cli.add_argument("--role",choices=("measured","mixed"),default="measured")
    cli.add_argument("--seeds",type=int,nargs="+",default=[42])
    a=cli.parse_args()
    score(a.kind,a.role,a.seeds)
