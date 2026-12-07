"""Score published reference fields with the same window identities as the band experiments."""

import inspect
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file
from data_band import MatchedWindows
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from history import features as history_features, risk_logits
from regime_data import CENTER, HISTORY
from ridge_data import FOLDS
from score_external import GZIP

ROOT = Path(__file__).resolve().parent
ARCHIVED = {
    CENTER:"published_combination",
    HISTORY:"published_strict_history",
    "ordinary_ridge":"ordinary_ridge",
    "empirical":"published_empirical",
    "fforma6":"published_fforma6",
    "strong_state_history":"published_history_state",
    "strong_direct":"published_neural_direct",
}


@torch.inference_mode()
def history_references(x):
    rows = []
    for window in x.split(12):
        _,scale,mean,issued,risk = history_features(window)
        point = mean+scale[:,:,None]*(risk_logits(risk).softmax(2)*issued).sum(2)
        mean = mean.expand_as(point)
        last = window[:,:,-1:].expand_as(point)
        ar = scale[:,:,None]*issued[:,:,3]+mean
        spectral = scale[:,:,None]*issued[:,:,5]+mean
        rows.append((point,mean,last,ar,spectral))
    return dict(zip(("empirical_replayed","past_mean_replayed","last_frame_replayed",
                     "level_ar_replayed","spectral_replayed"),(torch.cat(v) for v in zip(*rows))))


def run():
    data = MatchedWindows()
    rows, checks = [], []
    for f,_ in enumerate(FOLDS):
        _,_,panels,*_ = data.fold(f)
        for view in panels:
            archived = {v:view.references[k] for k,v in ARCHIVED.items() if k in view.references}
            generated = history_references(view.data["x"])
            if "published_empirical" in archived:
                delta = (archived["published_empirical"]-generated["empirical_replayed"]).square().mean().sqrt()
                checks.append(dict(fold=f,scope=view.scope,rms_m_s=delta.item()))
            for name,field in {**archived,**generated}.items():
                records(rows,view,f,name,0,42,field)
    out = ROOT/"archived_references"
    out.mkdir(exist_ok=True)
    scores = with_columns(pd.DataFrame(rows))
    key = ["scope","file","boundary","rate","arm"]
    assert not scores.duplicated(key+["lead"]).any() and scores.groupby(key).lead.nunique().eq(20).all()
    scores.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    scores.groupby(["scope","arm"]).agg(windows=("lead","size"),originals=("file","nunique")).assign(
        windows=lambda x:x.windows//20).to_csv(out/"coverage.csv")
    pd.DataFrame(checks).to_csv(out/"empirical_replay.csv",index=False)
    save_receipt(out,"receipt.json",source=data.provenance, code=sha_file(__file__),
                 history=sha_file(inspect.getfile(history_features)),previously_issued=True,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
