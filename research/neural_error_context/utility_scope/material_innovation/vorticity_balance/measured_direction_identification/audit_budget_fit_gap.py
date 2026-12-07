"""Measure same-source physical convergence at the two locked checkpoints."""

from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from build_direct_oof import data_source, fold_data
from extend_measured_budget import ARMS, OUT as BUDGET
from fit_measured_scope import format_inputs
from fit_operator import predict, restore
from fit_strict_support import strict_panels
from run_innovations import read_json
from score_components import checked

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"budget_fit_gap"


@torch.no_grad()
def run():
    panels, groups, data = data_source()
    strict = strict_panels(panels)
    ledger = read_json(BUDGET/"receipt.json")
    saved = checked(BUDGET,"prefix_parity.csv").set_index(["fold","arm"])
    all_rows = []
    for fold, group in enumerate(groups):
        native, _, _, _, scope = fold_data(panels,group,fold)
        zero, _, _, _, _ = fold_data(strict,group,fold)
        for arm in ARMS:
            part = zero if arm.startswith("strict") else native
            if arm.endswith(("motion","mispaired")):
                part = format_inputs(part,arm.split("_")[-1])
            key = f"{fold}/{arm}"
            branch = BUDGET/key
            proof = read_json(branch/"receipt.json")
            assert sha_file(branch/"receipt.json")==ledger["fits"][key]
            ids = list(range(len(part["rows"])))
            method = "solve_blank" if arm.endswith("blank") else "solve_aligned"
            truth = part["y"].cpu()
            for step in (480,960):
                forecast = predict(restore(branch,step),part,ids,method)
                error = (forecast-truth).square()
                if step==960:
                    assert abs(error.mean().item()-saved.loc[(fold,arm),"source_mse960"]) < 3e-9
                terms = torch.stack((error.mean((1,2,3,4)),error[:,:,0].mean((1,2,3)),
                                     error[:,:,:5].mean((1,2,3,4)),error[:,:,-5:].mean((1,2,3,4))),dim=1)
                for row, (loss, first, early, late) in zip(part["rows"].to_dict("records"),terms.tolist()):
                    all_rows.append(dict(arm=arm,scope=scope,fold=fold,checkpoint=step,
                                         file=row["file"],group=row["group"],boundary=row["boundary"],rate=row["rate"],
                                         mse=loss,first=first,early5=early,late5=late))
    OUT.mkdir(exist_ok=True)
    paths = (OUT/"source_windows.csv",OUT/"paired_fit.csv")
    source = pd.DataFrame(all_rows)
    source.to_csv(paths[0],index=False)
    file = source.groupby(["arm","scope","fold","file","checkpoint"])[["mse","first","early5","late5"]].mean()
    averages = file.groupby(level=["arm","scope","checkpoint"]).mean()
    before,after = (averages.xs(s,level="checkpoint") for s in (480,960))
    fit = (100*(1-after/before)).reset_index()
    fit.to_csv(paths[1],index=False)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),source=data,budget=sha_file(BUDGET/"receipt.json"),
          new_native_denoises=0,new_confirmation_opened=0,products={p.name:sha_file(p) for p in paths}))
    print(fit.round(5).to_string(index=False))


if __name__=="__main__":
    run()
