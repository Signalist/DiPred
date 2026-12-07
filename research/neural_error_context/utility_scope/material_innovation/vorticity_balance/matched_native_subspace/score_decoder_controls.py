"""Score repeatability and separate dynamic-only output constraints."""
import argparse

import pandas as pd

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt
from fit_output_coordinates import ROOT,STEPS
from fit_pair_state import ROOT as PRIOR
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES,curves
from score_episode import old
from score_matched_subspace import round_report
from score_medium import phases
from score_window import assert_common

NAMES.update(dynamic_structured="Free mean, observation dynamic projection",
             dynamic_shifted="Free mean, shifted dynamic projection")


def run(kind):
    seeds=(42,7,109) if kind=="repeat" else (42,)
    modes=[ROOT/"structured"/f"measured_{seed}" for seed in seeds]
    point=[PRIOR/"fits"/f"measured_{seed}" for seed in seeds]
    action=pd.concat([checked(p,"physical_leads.csv.gz") for p in modes],ignore_index=True)
    defaults=pd.concat([checked(p,"physical_leads.csv.gz").query("arm in ('pair_mse','pair_aligned')")
                        for p in point],ignore_index=True).replace({"pair_mse":"raw_input_mse"})
    references,provenance=old()
    folders=modes+point+provenance
    if kind=="dynamic":
        test=ROOT/"dynamic_output"
        raw=checked(test,"physical_leads.csv.gz").query("arm!='input_anchor'")
        folders.append(test)
        cases=[("dynamic_structured",k) for k in ("dynamic_shifted","structured","shifted","unrestricted","raw_input_mse")]
        cases += [("dynamic_shifted",k) for k in ("shifted","unrestricted","raw_input_mse")]
    else:
        raw=action.iloc[:0]
        cases=[(a,k) for a in ("structured","shifted") for k in ("unrestricted","raw_input_mse","pair_aligned","input_anchor")]
        cases.extend([("shifted","structured"),("unrestricted","raw_input_mse")])
    data=pd.concat((raw,action,defaults,references),ignore_index=True)
    assert_common(data)
    report=fit_scores(data,cases,list(STEPS))
    folder=ROOT/"score"/f"decoder_{kind}"
    folder.mkdir(exist_ok=True,parents=True)
    report.to_csv(folder/"paired.csv",index=False)
    phases(data).to_csv(folder/"file_scores.csv",index=False)
    curves(data,folder,960,set(pd.concat((raw,action,defaults)).arm)&set(NAMES)|{"native","simple_refit"})
    if kind=="repeat":
        for seed in seeds:
            selected=data[data.seed.isin((0,seed))]
            q=fit_scores(selected,cases,[960])
            q.to_csv(folder/f"seed_{seed}.csv",index=False)
    save_receipt(folder,"receipt.json",code=sha_file(__file__),inputs={
        str(i.relative_to(ROOT.parent)):sha_file(i/"receipt.json") for i in folders},
        new_native_denoises=0,new_confirmation_opened=0)
    round_report(report,960)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind",choices=("repeat","dynamic"))
    run(cli.parse_args().kind)
