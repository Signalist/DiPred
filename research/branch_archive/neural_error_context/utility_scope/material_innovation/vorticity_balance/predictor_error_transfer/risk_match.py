"""Test whether mean point risk alone explains cross-predictor transfer loss."""

from fit_aux_pair import ARMS, EDGE, OUT as FIT, ROOT, load

from math import sqrt

import pandas as pd
import torch

from acquire_poitiers import sha_file
from aux_pair import observed_inputs
from boundary_edges import Fold
from data_band import MatchedWindows
from fit_age_probe import source_observation
from fit_horizon_state import save_receipt
from hidden_cache import tensor_keys
from phase_response import issue
from physical_fields import KEYS, SCOPES
from probe_pair_transfer import OUT as PREVIOUS, fit_scales, grouped, metrics
from ridge_data import FOLDS
from score_components import checked
from score_external import GZIP
from train_prefix import configure

OUT = ROOT/"risk_match"


class PersistenceBlend:
    def __init__(self, model, weight):
        self.model = model
        self.weight = weight

    def __call__(self, x, rates, leads):
        p, feature = self.model(x,rates,leads)
        return p+self.weight*(x[:,:,-1]-p),feature


def choose(models,x,rows):
    rate = x.new_tensor(rows.rate.to_numpy())
    _,packet,target = observed_inputs(x,rate)
    axes = (1,2,3,4)
    coarses = [issue(net,packet).double() for net in models]
    actual = target.double()
    last = packet[:,:,:,-1].transpose(1,2).double()
    metrics_ = {}
    for name,point in zip(ARMS,coarses):
        error,motion = actual-point,point-last
        metrics_[f"{name}_risk"] = error.square().mean(axes).cpu().numpy()
        metrics_[f"{name}_alignment"] = (2*error*motion).mean(axes).cpu().numpy()
        metrics_[f"{name}_power"] = motion.square().mean(axes).cpu().numpy()
    metrics_["persistence_risk"] = (actual-last).square().mean(axes).cpu().numpy()
    stats = rows[["file"]].assign(**metrics_).groupby("file").mean().mean()
    low,high = sorted(ARMS,key=lambda k:stats[f"{k}_risk"])
    intercept,goal,persist = (stats[name] for name in (f"{low}_risk",f"{high}_risk","persistence_risk"))
    if goal>=persist:
        print(f"Insufficient persistence risk headroom for {low}; using the nearest supported endpoint.",flush=True)
        return low,1.,dict(risk_low=intercept,risk_high=goal,risk_persistence=persist,
                           calculated_match=persist,fully_matched=False)
    slope,squared = [stats[f"{low}_{key}"] for key in ("alignment","power")]
    weight = (-slope+sqrt(slope**2+4*squared*(goal-intercept)))/(2*squared)
    assert 0<=weight<=1+1e-8
    matched = intercept+weight*slope+weight**2*squared
    assert abs(matched-goal)<1e-12
    return low,float(weight),dict(risk_low=intercept,risk_high=goal,risk_persistence=persist,
                                  calculated_match=matched,fully_matched=True)


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    bank = MatchedWindows()
    roster = checked(EDGE/"42","roster.csv.gz").query('split=="source"')
    scales,all_rows,estimates = [],[],[]
    for fold in range(len(FOLDS)):
        state = Fold(fold,bank.fold(fold))
        rows = roster[roster.fold.eq(fold)].reset_index(drop=True)
        past = source_observation(state,rows,rows)
        models = [load(fold,name) for name in ARMS]
        for medium,source in rows.groupby("medium"):
            train = past[source.index.tolist()]
            source = source.reset_index(drop=True)
            arm,factor,info = choose(models,train,source)
            revised = [PersistenceBlend(m,factor) if name==arm else m for name,m in zip(ARMS,models)]
            fitted_source,relation = metrics(revised,train,source,"source")
            scales.append(dict(fold=fold,medium=medium,arm=arm,weight=factor,**info))
            all_rows.append(fitted_source)
            for panel in state.data[2]:
                expected = "piv" if panel.scope==SCOPES[0] else "cfd" if panel.scope==SCOPES[1] else None
                if expected!=medium:
                    continue
                x_held = panel.data["x"]
                assert set(rows.input_sha256).isdisjoint(tensor_keys(x_held))
                table = panel.data["rows"][KEYS[:-1]].reset_index(drop=True).assign(medium=medium,fold=fold)
                score,check = metrics(revised,x_held,table,"held")
                all_rows.append(score)
                for label,d in (("source",relation),("held",check)):
                    estimates.append(d.assign(split=label))
            print(f"Fold {fold}, {medium}: source risk-match factor {factor:.4f}.",flush=True)
    raw = pd.concat(all_rows,ignore_index=True)
    relation = pd.concat(estimates,ignore_index=True)
    scales = pd.DataFrame(scales)
    calibration = fit_scales(raw[raw.split.eq("source")])
    bind = ["fold","medium","recipient","donor"]
    fixed = raw.merge(calibration[bind+["multiplier"]],on=bind,validate="many_to_one")
    fixed["mse"] = fixed.base_mse-fixed.multiplier*fixed.twice_alignment+fixed.multiplier.pow(2)*fixed.action_power
    score = grouped(fixed)
    score.to_csv(OUT/"summary.csv",index=False)
    fixed.to_csv(OUT/"by_window.csv.gz",index=False,compression=GZIP)
    relation.to_csv(OUT/"relationship.csv.gz",index=False,compression=GZIP)
    scales.to_csv(OUT/"risk_match_scales.csv",index=False)
    calibration.to_csv(OUT/"source_update_scales.csv",index=False)
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),protocol=sha_file(ROOT/"RISK_MATCH_PROTOCOL.md"),
                 aux=sha_file(FIT/"receipt.json"),previous=sha_file(PREVIOUS/"receipt.json"),data=bank.provenance,
                 source_only=True,new_native_denoises=0,new_confirmation_opened=0)
    print(score.query('split=="held"').round(5).to_string(index=False))


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
