"""Locate the lag-one error within and between the shared temporal blocks."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from data_band import MatchedWindows
from density_model import predict,prepare
from fit_broad_coverage import ANCHOR_LABEL
from fit_coherent import OUT,ROOT,load
from fit_dictionary import BASIS,COVERAGE,EXPERTS,batches
from fit_horizon_state import save_receipt,verify
from fit_pairs import AUX,auxiliary
from hidden_cache import HiddenArchive
from phase_readout import ARMS,prepare as phase_inputs
from ridge_data import FOLDS
from score_components import checked
from score_external import GZIP
from train_prefix import configure

RESULTS = ROOT/"lag_boundaries"
KEYS = ["fold","file","group","boundary","rate","arm"]
SWITCHES = (6,11,16)


def summarize(raw):
    rng = np.random.default_rng(47723)
    report = []
    for region,table in (("all",raw),("between",raw[raw.to_lead.isin(SWITCHES)]),
                         ("inside",raw[~raw.to_lead.isin(SWITCHES)])):
        for rate in (0,1,2):
            part = table if rate==0 else table[table.rate.eq(rate)]
            losses = part.groupby(["group","file","arm"]).mse.mean().unstack()
            earlier = losses[ANCHOR_LABEL].mean()
            grouped = losses.groupby(level="group")
            sums = grouped.sum()
            ids = rng.integers(len(sums),size=(4000,len(sums)))
            n = grouped.size().to_numpy()[ids].sum(1)
            base = sums[ANCHOR_LABEL].to_numpy()[ids].sum(1)/n
            for arm in ARMS:
                newer = losses[arm].mean()
                effect = 100*(1-newer/earlier)
                draw = 100*(1-(sums[arm].to_numpy()[ids].sum(1)/n)/base)
                lo,hi = np.quantile(draw,(.025,.975))
                report.append(dict(region=region,rate=rate,arm=arm,files=len(losses),groups=len(sums),
                                   candidate_mse=newer,reference_mse=earlier,effect_pct=effect,
                                   group_lo=lo,group_hi=hi))
    return pd.DataFrame(report)


@torch.inference_mode()
def run():
    bank,archive = MatchedWindows(),HiddenArchive()
    coverage,basis,experts,prefix = map(verify,(COVERAGE,BASIS,EXPERTS,AUX))
    fitted = OUT/"42"
    fit = verify(fitted)
    details = []
    for fold in range(len(FOLDS)):
        _,_,_,panels = batches(bank,archive,fold,coverage,basis,experts)
        support = auxiliary(fold,prefix)
        nets = {}
        for arm in ARMS:
            path = fitted/str(fold)/arm
            assert fit["fits"][f"{fold}/{arm}"] == sha_file(path/"receipt.json")
            nets[arm] = load(path,480)
        for panel,legal,point in panels:
            if panel.scope!="measured_original":
                continue
            true = panel.data["y"].diff(dim=2)
            x = phase_inputs(prepare(legal,point,panel.data["x"],support))
            roster = panel.data["rows"][["file","group","boundary","rate"]]
            shifted = roster.loc[roster.index.repeat(19)].reset_index(drop=True)
            shifted["to_lead"] = np.tile(np.arange(2,21),len(roster))
            fields = {arm:predict(net,x,arm)[0] for arm,net in nets.items()}
            fields[ANCHOR_LABEL] = point
            for arm,v in fields.items():
                mse = (v.diff(dim=2)-true).double().square().mean((1,3,4)).flatten().cpu().numpy()
                details.append(shifted.assign(arm=arm,fold=fold,mse=mse))
    raw = pd.concat(details,ignore_index=True)
    prior = checked(fitted,"physical_leads.csv.gz").query(
        "scope=='measured_original' and (checkpoint==480 or arm==@ANCHOR_LABEL)")
    old = prior.groupby(KEYS).lag1.mean().sort_index()
    replay = raw.groupby(KEYS).mse.mean().sort_index()
    assert old.index.equals(replay.index)
    np.testing.assert_allclose(old,replay,rtol=2e-5,atol=2e-10)
    report = summarize(raw)
    RESULTS.mkdir(exist_ok=True)
    raw.to_csv(RESULTS/"physical_lag1.csv.gz",index=False,compression=GZIP)
    report.to_csv(RESULTS/"paired.csv",index=False)
    save_receipt(RESULTS,"receipt.json",code=sha_file(Path(__file__)),fit=sha_file(fitted/"receipt.json"),
                 first_leads_after_switch=SWITCHES,new_native_denoises=0,new_confirmation_opened=0)
    print(report.query("rate==0").round(6).to_string(index=False),flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
