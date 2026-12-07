"""Refit the fine-grid history head with controlled Native frequency inputs."""

import inspect
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from band_geometry import lowpass
from complement_state import complement, lawful_inputs, support
from data_band import MatchedWindows
from episode_data import Support
from fit_band_state import STEPS
from fit_complement import WIDTH, fit, load, predict
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from medium_matching import ordered_draws
from regime_data import HISTORY
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP

ROOT = Path(__file__).resolve().parent
VARIANTS = ("no_explicit_native","common_native","complement_native")
SEED = 42
ARM = "high_history"


@torch.no_grad()
def lawful(panel, cutoff, helper, variant):
    p = panel.data
    h,pred = (p["refs"][k] for k in (HISTORY,"native"))
    offset = pred-h
    if variant=="common_native":
        changed = h+lowpass(offset.double(),cutoff).to(offset.dtype)
    elif variant=="complement_native":
        changed = h+complement(offset,cutoff)
    elif variant=="no_explicit_native":
        changed = h
    else:
        raise ValueError(variant)
    rate = torch.as_tensor(p["rows"].rate.to_numpy(),device=p["x"].device)
    fields = p["x"],changed,h,panel.direct,rate
    inputs = [lawful_inputs(*v,cutoff,helper) for v in zip(*(q.split(16) for q in fields))]
    return support(tuple(torch.cat(v) for v in zip(*inputs)),ARM)


def run():
    torch.backends.cuda.matmul.allow_tf32 = False
    dataset = MatchedWindows()
    helper = Support()
    helper_path = Path(inspect.getfile(Support))
    base_fit = ROOT/"frequency_complement/42"
    out = ROOT/"frequency_complement/native_diagnostic"
    out.mkdir(parents=True,exist_ok=True)
    config = out/"definition.json"
    settings = dict(code=sha_file(__file__), training=sha_file(Path(inspect.getfile(fit))),
                    baseline=sha_file(base_fit/"receipt.json"), provenance=dataset.provenance,
                    original_native_upstream=True, variants=list(VARIANTS),seed=SEED,
                    support=sha_file(helper_path),support_weights=sha_file(helper_path.parent.parent/"history_state/history.pt"))
    if not config.exists():
        write(config,settings)
    assert read_json(config)==settings

    rows, fits = [], {}
    for f,_ in enumerate(FOLDS):
        a,b,panels,matches,_,cutoff,*_ = dataset.fold(f)
        order = ordered_draws(matches,len(a.data["rows"]),STEPS[-1],SEED+f)["mixed"]
        usual = base_fit/f"{f}/mixed/{ARM}"
        assert read_json(usual/"order.json")==order
        base = torch.cat((a.base(),b.base()))
        y = torch.cat((a.data["y"],b.data["y"]))
        for variant in VARIANTS:
            k = f"{f}/{variant}"
            work = out/k
            work.mkdir(exist_ok=True,parents=True)
            train = tuple(torch.cat((u,v)) for u,v in zip(lawful(a,cutoff,helper,variant),lawful(b,cutoff,helper,variant)))
            held = [(p,lawful(p,cutoff,helper,variant)) for p in panels]
            fit(work,train,base,y,order,ARM,cutoff,SEED,sha_file(config),held,False)
            fits[k] = sha_file(work/"receipt.json")
            for step in STEPS:
                head = load(work,step,cutoff)
                for panel,inputs in held:
                    fixed = panel.base().cpu()
                    forecast = fixed+predict(head,inputs,ARM)
                    assert torch.equal(forecast[:,:,0],fixed[:,:,0])
                    records(rows,panel,f,variant,step,SEED,forecast)
            print("Native query refit on frozen anchor",f,variant,flush=True)
    results = with_columns(pd.DataFrame(rows))
    key=["scope","file","boundary","rate","arm","checkpoint","seed"]
    assert not results.duplicated(key+["lead"]).any() and results.groupby(key).lead.nunique().eq(20).all()
    results.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",definition=sha_file(config),fits=fits,updates=len(fits)*STEPS[-1],
                 batch_windows=WIDTH,new_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
