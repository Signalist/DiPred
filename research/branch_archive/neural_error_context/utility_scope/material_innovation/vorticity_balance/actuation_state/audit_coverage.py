"""Inventory known forcing labels for the next legal-observation experiment."""

from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt
from ridge_data import FOLDS
from score_components import checked

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent/"broad_mixture_measured_coverage/context"
HELD = ROOT.parent/"native_directional_response/issued_panel"


def label(roster):
    key = roster.file.str.extract(r"^(\d+)_(\d+\.\d+)\.h5$")
    assert key.notna().all().all() and key[0].astype(int).eq(roster.group).all()
    frequency = key[1].astype(float)
    assert frequency.between(.5,1.4).all()
    assert set(roster.rate)=={1,2}
    clock = .02 * roster.rate
    return roster.assign(forcing_hz=frequency,dt_s=clock,cycles_in_past=19*clock*frequency)


def run():
    source = label(checked(SOURCE,"source_roster.csv"))
    target = label(checked(HELD,"windows.csv"))
    summary = []
    for fold,groups in enumerate(FOLDS):
        a,b = (x[x.fold.eq(fold)] for x in (source,target))
        assert set(a.group).isdisjoint(groups) and set(b.group).issubset(groups)
        assert set(a.file).isdisjoint(b.file)
        for scope,t in (("source",a),("held",b)):
            for rate,g in t.groupby("rate"):
                freq = sorted(g.forcing_hz.unique())
                summary.append(dict(fold=fold,scope=scope,rate=rate,originals=g.file.nunique(),windows=len(g),
                                    frequencies_hz=";".join(map(str,freq)),
                                    min_cycles=g.cycles_in_past.min(),max_cycles=g.cycles_in_past.max(),
                                    unseen_held_frequencies=len(set(freq)-set(a.forcing_hz))))
    out = ROOT/"coverage"
    out.mkdir(exist_ok=True)
    table = pd.DataFrame(summary)
    table.to_csv(out/"by_fold.csv",index=False)
    save_receipt(out,"receipt.json",code=sha_file(__file__),source=sha_file(SOURCE/"receipt.json"),
                 held=sha_file(HELD/"receipt.json"),past_frames=20,new_confirmation_opened=0,
                 future_target_reads=0,weight_fitting=0,new_native_denoises=0)
    print(table.round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
