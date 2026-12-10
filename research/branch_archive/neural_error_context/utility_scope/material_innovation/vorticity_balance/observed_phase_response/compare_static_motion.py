"""Check whether observed-window motion improvements need local sign adaptation."""

from probe_response import AUX, EDGE, FOLDS, OUT as PREQUENTIAL, ROOT, SCOPES, exact_observed_pairs

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from boundary_edges import Fold
from data_band import MatchedWindows
from episode_model import coarse
from fit_age_probe import source_observation
from fit_horizon_state import save_receipt, verify
from fit_pairs import auxiliary
from phase_response import AGES_04, issue, prefixes
from physical_fields import KEYS
from score_components import checked
from score_external import GZIP
from support_age import physical_history, positions
from train_prefix import configure

OUT = ROOT/"prequential_motion_control"


def observations(model,x,meta,split):
    rate = x.new_tensor(meta.rate.to_numpy())
    exact_observed_pairs(meta,x,rate)
    observed = coarse(physical_history(x,rate))
    index,target = positions(x.device,AGES_04,1)
    packet = prefixes(observed,index)
    forecast = issue(model,packet)
    actual = observed[:,:,target]
    last = packet[:,:,:,-1].transpose(1,2)
    raw = []
    for i,age in ((2,.04),(3,0.)):
        error,motion = (actual-forecast)[:,:,i].double(),(last-forecast)[:,:,i].double()
        axes = (1,2,3)
        raw.append(meta[KEYS].assign(split=split,medium=meta.medium,age_s=age,
                                     base_mse=error.square().mean(axes).cpu().numpy(),
                                     alignment=(2*error*motion).mean(axes).cpu().numpy(),
                                     power=motion.square().mean(axes).cpu().numpy()))
    return pd.concat(raw,ignore_index=True)


def summary(table):
    variables = ("local","static_convex","static_signed","local_vs_convex","local_vs_signed")
    result = []
    rng = np.random.default_rng(607991)
    for (split,medium),data in table.groupby(["split","medium"]):
        file = data.groupby(["group","file"])[list(variables)].mean().reset_index()
        group = file.groupby("group")
        counts = group.size().to_numpy()
        values = group[list(variables)].sum().to_numpy()
        draw = rng.integers(0,len(counts),size=(4000,len(counts)))
        lo,hi = np.quantile(values[draw].sum(1)/counts[draw].sum(1,keepdims=True),[.025,.975],axis=0)
        for name,a,l,h in zip(variables,file[list(variables)].mean(),lo,hi):
            result.append(dict(split=split,medium=medium,metric=name,effect_pct=a,group_lo=l,group_hi=h,
                               groups=len(counts),files=len(file)))
    return pd.DataFrame(result)


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    dataset = MatchedWindows()
    roster = checked(EDGE/"42","roster.csv.gz").query('split=="source"')
    preceding = checked(PREQUENTIAL,"transfer_by_window.csv.gz").query('arm=="motion"')
    aux = verify(AUX)
    all_rows,fitted = [],[]
    for fold in range(len(FOLDS)):
        bank = Fold(fold,dataset.fold(fold))
        _,_,panels,*_ = bank.data
        model = auxiliary(fold,aux)["forward"]
        meta = roster[roster.fold.eq(fold)].reset_index(drop=True)
        x = source_observation(bank,meta,meta)
        train = observations(model,x,meta,"source")
        grouped = train.groupby(["medium","file"])[["alignment","power"]].mean().groupby(level=0).mean()
        gain = .5*grouped.alignment/grouped.power.clip(lower=1e-30)
        parameters = grouped.assign(signed=gain.clip(-2,2),convex=gain.clip(0,1)).reset_index().assign(fold=fold)
        fitted.append(parameters)
        tests = []
        for panel in panels:
            if panel.scope not in SCOPES:
                continue
            rows = panel.data["rows"][KEYS[:-1]].reset_index(drop=True)
            rows = rows.assign(fold=fold,medium="piv" if panel.scope==SCOPES[0] else "cfd")
            tests.append(observations(model,panel.data["x"],rows,"held"))
        joined = pd.concat((train,*tests),ignore_index=True).merge(parameters[["medium","signed","convex"]],
                                                                  on="medium",validate="many_to_one")
        all_rows.append(joined)
    stats = pd.concat(all_rows,ignore_index=True)
    match = [*KEYS,"split","age_s","medium"]
    master = stats.merge(preceding[match+["shrunken_mse","base_mse"]],on=match,validate="one_to_one",
                         suffixes=("", "_recorded"))
    assert len(master)==len(stats)==len(preceding)
    np.testing.assert_allclose(master.base_mse,master.base_mse_recorded,atol=2e-8,rtol=2e-5)
    for variant in ("convex","signed"):
        scale = master[variant]
        mse = master.base_mse-scale*master.alignment+scale.pow(2)*master.power
        master[f"static_{variant}"] = 100*(1-mse/master.base_mse)
        master[f"local_vs_{variant}"] = 100*(1-master.shrunken_mse/mse)
    master["local"] = 100*(1-master.shrunken_mse/master.base_mse)
    pd.concat(fitted,ignore_index=True).to_csv(OUT/"weights.csv",index=False)
    master.to_csv(OUT/"by_window.csv.gz",index=False,compression=GZIP)
    table = summary(master)
    table.to_csv(OUT/"paired.csv",index=False)
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),previous=sha_file(PREQUENTIAL/"receipt.json"),
                 data=dataset.provenance,new_native_denoises=0,new_confirmation_opened=0)
    print(table.round(5).to_string(index=False))


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
