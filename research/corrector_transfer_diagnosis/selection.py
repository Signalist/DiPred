"""Rank immutable candidates on the original and expanded development windows."""
from collections import defaultdict
from statistics import mean

import torch

from research.corrector_simple_baseline.fit import table

from .candidates import baseline_outputs, candidate_output
from .metrics import grouped
from .protocol import OUT


def complexity(arm,models):
    if arm in ("Native","S3","B"):
        return ("Native","S3","B").index(arm),0,0
    entry = models[arm]
    cfg = entry["spec"]["config"]["model"]
    return 3 if entry["kind"]=="anchored" else 2, int(cfg["history"]),int(cfg.get("zero_anchor",False))


@torch.inference_mode()
def score_development(study,view,models,basis):
    rows = []
    cases = view.data.cases
    baseline = baseline_outputs(view)
    definitions = {name:(6000,) for name in baseline}
    definitions.update({name:spec["steps"] for name,spec in models.items() if spec["eligible"]})
    for arm,steps in definitions.items():
        for step in steps:
            value = baseline.get(arm)
            if value is None:
                value = candidate_output(study,view,models[arm],step,basis)
            errors = (value-view.target).square().mean((1,2,3,4)).tolist()
            rows.extend(dict(arm=arm,step=step,trajectory=c["file"],start=c["start"],re=c["re"],
                 original=c["original"],block=c["block"],mse=mse) for c,mse in zip(cases,errors))
        print("EXPANDED DEVELOPMENT",arm,len(steps),flush=True)
    table(OUT/"development_checkpoint_windows.csv",rows)
    return rows


def rank(rows,models,archive):
    cells = grouped(rows,("arm","step"))
    identities = sorted({r["trajectory"] for r in rows})
    table_rows = []
    selection = {}
    for role,field,fixed in (("old","original",True),("extended","all",True),("early","all",False),
                             ("early_block","early",True),("middle_block","middle",True),("late_block","late",True),
                             ("equal_blocks","equal_blocks",True)):
        choices = []
        for (arm,step),batch in cells.items():
            if fixed and step!=6000:
                continue
            if field=="original":
                selected = [r for r in batch if r["original"]]
            elif field in ("early","middle","late"):
                selected = [r for r in batch if r["block"]==field]
            else:
                selected = batch
            if field=="equal_blocks":
                tmp = grouped(selected,("trajectory","block"))
                track = {t:mean(mean(x["mse"] for x in tmp[t,b]) for b in ("early","middle","late")) for t in identities}
            else:
                track = {x[0]:mean(r["mse"] for r in backs) for x,backs in grouped(selected,("trajectory",)).items()}
            assert set(track)==set(identities)
            value = mean(track.values())
            choices.append((value,complexity(arm,models),step,arm,track,len(selected)))
        choices.sort(key=lambda x:x[:4])
        for i,(value,_,step,arm,_,windows) in enumerate(choices,1):
            table_rows.append(dict(rule=role,rank=i,arm=arm,step=step,mse=value,windows=windows,tracks=len(identities)))
        score,_,step,arm,_,_ = choices[0]
        selection[role] = dict(arm=arm,step=step,mse=score)
        winners = []
        for excluded in identities:
            winner = min((mean(s for t,s in x[4].items() if t!=excluded),*x[1:4]) for x in choices)
            winners.append(dict(rule=role,excluded=excluded,arm=winner[3],step=winner[2],mse=winner[0]))
        selection[role]["leave_one_out"] = winners
    selection["archived_old"] = dict(arm=archive["selection"]["final"],step=6000)
    selected = archive["selection"]["selected"]
    selection["archived_early"] = dict(arm=selected,step=archive["models"][selected]["selected"]["step"])
    table(OUT/"development_selection_comparison.csv",table_rows)
    table(OUT/"development_leave_one_out.csv",[r for v in selection.values() for r in v.get("leave_one_out",[])])
    return selection
