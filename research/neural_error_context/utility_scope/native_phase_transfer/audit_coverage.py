"""Verify the eligible original sources and freeze the common strong point."""

from phase_regime_data import ROOT, REFERENCES, load, select_anchor

import json
from pathlib import Path

import pandas as pd

from history_basis import native_defaults
from kinematics_data import device, digest

OUT = ROOT/"coverage"


def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,sort_keys=True)+"\n")


def verify_selection(book,metadata,fields,duplicates,identities):
    choice,grid,scale = select_anchor(metadata,fields)
    candidates = metadata[metadata.phase.eq("fit")]
    record = dict(anchor=choice,selection=grid.to_dict("records"),
                  fixed_risk={k:float(v) for k,v in scale[choice].items()},
                  data=identities,source_rows=len(candidates),fit_removed=len(duplicates),
                  registered_originals=int(metadata.groupby(["domain","file"]).ngroups),
                  fixed_inputs=digest(book),protocol=digest(ROOT/"PROTOCOL.md"),
                  no_development_selection=True,new_native_denoises=0)
    return record,grid


def run():
    OUT.mkdir(exist_ok=True)
    rows,fields,repeats,ids = load()
    roster = OUT/"roster.csv.gz"
    rows.to_csv(roster,index=False,compression=dict(method="gzip",mtime=0))
    repeats.to_csv(OUT/"source_duplicates.csv",index=False)
    record,grid = verify_selection(roster,rows,fields,repeats,ids)
    anchor = record["anchor"]
    grid.to_csv(OUT/"source_anchor_selection.csv",index=False)
    risk = {}
    for ref in REFERENCES:
        risk[ref] = (fields["y"]-fields[ref]).square().mean((1,2,3,4)).numpy()
    info = rows.assign(**risk)
    info["native_wins"] = info.native<info.strict_history
    info["native_wins_over_anchor"] = info.native<info[anchor]
    info.to_csv(OUT/"case_risks.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    d = ["phase","panel","domain","rate"]
    rows_summary = []
    for tag,p in info.groupby(d):
        groups = p.groupby("file").native_wins.agg(["min","max"])
        metrics = p.groupby("file")[list(REFERENCES)].mean().mean()
        rows_summary.append(dict(zip(d,tag),windows=len(p),originals=len(groups),
                          native_win_windows=int(p.native_wins.sum()),
                          native_win_vs_anchor_windows=int(p.native_wins_over_anchor.sum()),
                          reversals=int(groups["min"].ne(groups["max"]).sum()),
                          **metrics.to_dict()))
    summary = pd.DataFrame(rows_summary)
    summary.to_csv(OUT/"covered_strata.csv",index=False)
    record["products"] = {p.name:digest(p) for p in OUT.iterdir() if p.name!="receipt.json"}
    write(OUT/"receipt.json",record)
    print("Selected frozen source reference",anchor)
    print(summary[[*d,"windows","originals","native_win_windows","native_win_vs_anchor_windows","reversals"]].to_string(index=False))


if __name__=="__main__":
    device()
    native_defaults()
    run()
