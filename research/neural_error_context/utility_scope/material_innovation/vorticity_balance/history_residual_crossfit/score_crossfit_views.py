"""Aggregate fitted-history diagnostics and render twenty physical lead points."""
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from nested_history import ROOT
from run_innovations import read_json
from sampling_context.score_context import boot, gain

OUT=ROOT/"figures"
LABELS=dict(native="Native DiPred",simple_refit="SimpleRes",ordinary_ridge="Frozen ridge",
            frozen_history="Strong history",crossfit_native="Cross-fitted Native",
            matched_native="Matched-exposure Native",matched_seen_native="Matched-exposure Native",
            crossfit_zero="Cross-fitted zero Native",seen_and_outer_native="Mixed seen history",
            seen_and_outer_zero="Matched zero Native",source_scalar="Source-fitted scalar")


def anchors():
    locations={"group":ROOT/"anchor_errors.csv","file":ROOT/"leave_file"/"anchor_errors.csv"}
    receipts={"group":ROOT/"inner_issue.json","file":ROOT/"leave_file"/"anchor_issue.json"}
    output=[]
    for label,path in locations.items():
        assert read_json(receipts[label])["errors"]==sha_file(path)
        frame=pd.read_csv(path)
        for metric in ("mse","dynamic"):
            table=frame.groupby(["group","file","arm"])[metric].mean().unstack()
            assert len(table)==16
            pair=table[["crossfit","matched_seen"]]
            output.append(dict(inner_exclusion=label,metric=metric,**boot(pair,gain),
                 relative_increase_pct=100*(pair.crossfit.mean()/pair.matched_seen.mean()-1)))
    pd.DataFrame(output).to_csv(OUT/"anchor_contrasts.csv",index=False)


def curves():
    presets=("native","simple_refit","ordinary_ridge","frozen_history")
    parts={
        "group":(ROOT/"pilot_42",(*presets,"crossfit_native","matched_native","crossfit_zero")),
        "file":(ROOT/"leave_file",(*presets,"crossfit_native","matched_seen_native","crossfit_zero")),
        "mixed":(ROOT/"mixed_replication",(*presets,"seen_and_outer_native","seen_and_outer_zero","source_scalar")),
    }
    output=[]
    for label,(path,terms) in parts.items():
        raw=path/"physical_leads.csv.gz"
        assert read_json(path/"receipt.json")["products"][raw.name]==sha_file(raw)
        lead=pd.read_csv(raw)
        lead=lead[lead.checkpoint.eq(320)&lead.arm.isin(terms)]
        for rate,panel in lead.groupby("rate"):
            c=panel.groupby(["file","lead","arm"]).mse.mean().groupby(level=["lead","arm"]).mean().unstack()
            assert c.index.to_list()==list(range(1,21)) and set(c)==set(terms)
            render(c,{a:LABELS[a] for a in terms},OUT/f"{label}_rate{rate}")
            output.append(c.assign(rate=rate,inner_exclusion=label).reset_index())
    pd.concat(output,ignore_index=True).to_csv(OUT/"curves.csv",index=False)


def direction():
    path=ROOT/"separated"/"direction_windows.csv"
    receipt=read_json(path.parent/"receipt.json")
    assert receipt["products"][path.name]==sha_file(path)
    table=pd.read_csv(path)
    fields=["mse","after","twice_alignment","energy","gain"]
    averaged=table.groupby(["file","scope","step","arm"])[fields].mean().reset_index()
    result=averaged.groupby(["scope","step","arm"])[fields].mean().reset_index()
    result.to_csv(OUT/"direction_summary.csv",index=False)


def main():
    OUT.mkdir(exist_ok=True)
    anchors()
    curves()
    direction()
    pngs=list(OUT.glob("*.png"))
    assert len(pngs)==12 and all(Image.open(p).size==(1500,600) for p in pngs)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),
         sources={name:sha_file(ROOT/name) for name in ("inner_issue.json","leave_file/anchor_issue.json",
                    "pilot_42/receipt.json","leave_file/receipt.json","separated/receipt.json",
                    "mixed_replication/receipt.json")},
         products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))


if __name__=="__main__":
    main()
