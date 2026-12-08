"""Compare strict prequential phases using known observed targets only."""

from fit_driven import PREVIOUS as EDGE

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from boundary_edges import Fold
from data_band import MatchedWindows
from fit_age_probe import source_observation
from fit_horizon_state import save_receipt, verify
from fit_pairs import AUX, auxiliary
from hidden_cache import tensor_keys
from phase_response import AGES_04, CONTROLS, EPSILON, cells, observe, observed_axes
from physical_fields import KEYS, SCOPES
from ridge_data import FOLDS
from score_components import checked
from score_external import GZIP
from support_age import physical_history
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "prequential"


def exact_observed_pairs(meta, x, rate):
    common = physical_history(x,rate)
    for _,pair in meta.groupby(["medium","file","boundary"],sort=False):
        pair = pair.sort_values("rate")
        assert pair.rate.tolist()==[1,2]
        i,j = pair.index
        torch.testing.assert_close(common[i],common[j],rtol=0,atol=0)


def evidence(data, meta, split, fold):
    velocities = (data.error,data.actual-data.last)
    target = cells(data.error.double())
    directions = observed_axes(data)
    output, general = [], []
    keys = meta[KEYS].reset_index(drop=True).assign(medium=meta.medium.to_numpy(),fold=fold,split=split)
    for j,age in enumerate(AGES_04):
        error, persist = [value[:,:,j].square().mean((1,2,3)).cpu().numpy() for value in velocities]
        general.append(keys.assign(age_s=.04*age,mse_aux=error,mse_persist=persist,
                                   response_power=data.phase[:,:,j].square().mean((1,2,3)).cpu().numpy(),
                                   rotated_power=data.rotated[:,:,j].square().mean((1,2,3)).cpu().numpy()))
    for arm,direction in directions.items():
        basis = direction.double()
        proj = (target*basis).sum(-1)
        fit = proj[:,:2].mean(1)
        act = basis[:,2:]*fit[:,None,:,:,None]
        for k,slot in enumerate((2,3)):
            d,e = act[:,k],target[:,slot]
            shape = (d*e).mean((1,2,3))*2
            power = d.square().mean((1,2,3))
            full = e.square().mean((1,2,3))
            ceiling = (e*basis[:,slot]).sum(-1).square().sum((1,2))/(e.shape[1]*e.shape[2]*e.shape[3])
            output.append(keys.assign(arm=arm,age_s=.04*AGES_04[slot],base_mse=full.cpu().numpy(),
                                      alignment=shape.cpu().numpy(),energy=power.cpu().numpy(),
                                      directional_ceiling=ceiling.cpu().numpy(),
                                      early_late_coefficient_cos=torch.nn.functional.cosine_similarity(
                                          fit.flatten(1),proj[:,slot].flatten(1)).cpu().numpy()))
    return pd.concat(output,ignore_index=True),pd.concat(general,ignore_index=True)


def source_weights(train):
    per_file = train.groupby(["medium","arm","file"])[["alignment","energy"]].mean().groupby(
        level=["medium","arm"]).mean().reset_index()
    denom = per_file.energy.clip(lower=1e-30)
    return per_file.assign(shrink=(.5*per_file.alignment/denom).clip(0,1))


def physical_scores(data, weights):
    w = weights[["fold","medium","arm","shrink"]]
    known = data.merge(w,on=["fold","medium","arm"],validate="many_to_one")
    known["raw_mse"] = known.base_mse-known.alignment+known.energy
    known["shrunken_mse"] = known.base_mse-known.shrink*known.alignment+known.shrink.pow(2)*known.energy
    return known.assign(
        unshrunken_gain=100*(1-known.raw_mse/known.base_mse),
        shrunken_gain=100*(1-known.shrunken_mse/known.base_mse),
        ceiling_gain=100*known.directional_ceiling/known.base_mse,
    )


def grouped_results(raw):
    result = []
    keys = ["split","medium","rate","arm"]
    measures = ["unshrunken_gain","shrunken_gain","ceiling_gain","early_late_coefficient_cos"]
    # An aggregate over both cadences keeps both members of a file in the same draw.
    collapsed = pd.concat((raw,raw.assign(rate=0)),ignore_index=True)
    grouped = collapsed.groupby([*keys,"group","file"])[measures].mean().reset_index()
    rng = np.random.default_rng(199267)
    for tags, table in grouped.groupby(keys):
        clusters = table.groupby("group")
        counts = clusters.size().to_numpy()
        sums = clusters[measures].sum().to_numpy()
        draw = rng.integers(0,len(counts),size=(4000,len(counts)))
        intervals = np.quantile(sums[draw].sum(1)/counts[draw].sum(1,keepdims=True),[.025,.975],axis=0)
        for name, mean, lo, hi in zip(measures,table[measures].mean(),*intervals):
            result.append(dict(zip(keys,tags),metric=name,mean=mean,group_lo=lo,group_hi=hi,
                               files=len(table),groups=len(counts)))
    return pd.DataFrame(result)


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    archive = MatchedWindows()
    roster_file = EDGE/"42"
    roster = checked(roster_file,"roster.csv.gz").query('split=="source"')
    note = dict(code=sha_file(__file__),operator=sha_file(ROOT/"phase_response.py"),
                protocol=sha_file(ROOT/"PROTOCOL.md"), data=archive.provenance,
                source_roster=sha_file(roster_file/"receipt.json"), auxiliary=sha_file(AUX/"receipt.json"),
                ages=list(AGES_04),interval_s=.04,epsilon_frames=EPSILON,arms=list(CONTROLS))
    write(OUT/"definition.json",note)
    aux = verify(AUX)
    transfers, observed, fits, numerics = [], [], [], []
    for fold in range(len(FOLDS)):
        folder = Fold(fold,archive.fold(fold))
        _,_,panels,*_ = folder.data
        short = auxiliary(fold,aux)["forward"]
        source = roster[roster.fold.eq(fold)].reset_index(drop=True)
        x = source_observation(folder,source,source)
        rates = x.new_tensor(source.rate.to_numpy())
        exact_observed_pairs(source,x,rates)
        value = observe(short,x,rates,audit=True)
        transfer, audit = evidence(value,source,"source",fold)
        transfers.append(transfer)
        observed.append(audit)
        fits.append(source_weights(transfer).assign(fold=fold))
        numerics.append(dict(split="source",fold=fold,scope="matched",relative_linearity_rms=value.linear_error,
                             input_relative_shift=value.input_relative_shift))
        for panel in panels:
            if panel.scope not in SCOPES:
                continue
            meta = panel.data["rows"][KEYS[:-1]].reset_index(drop=True)
            meta = meta.assign(fold=fold,medium="piv" if panel.scope==SCOPES[0] else "cfd")
            x = panel.data["x"]
            assert set(source.input_sha256).isdisjoint(tensor_keys(x))
            rates = x.new_tensor(meta.rate.to_numpy())
            exact_observed_pairs(meta,x,rates)
            value = observe(short,x,rates,audit=True)
            transfer,audit = evidence(value,meta,"held",fold)
            transfers.append(transfer)
            observed.append(audit)
            numerics.append(dict(split="held",fold=fold,scope=panel.scope,relative_linearity_rms=value.linear_error,
                                 input_relative_shift=value.input_relative_shift))
        print(f"Fold {fold}: four strict causal perturbation checks and prequential scores.",flush=True)
    a = pd.concat(fits,ignore_index=True)
    a.to_csv(OUT/"source_shrinkage.csv",index=False)
    score = physical_scores(pd.concat(transfers,ignore_index=True),a)
    score.to_csv(OUT/"transfer_by_window.csv.gz",index=False,compression=GZIP)
    summary = grouped_results(score)
    summary.to_csv(OUT/"transfer_summary.csv",index=False)
    pd.concat(observed,ignore_index=True).to_csv(OUT/"observed_auxiliary.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(numerics).to_csv(OUT/"numerics.csv",index=False)
    save_receipt(OUT,"receipt.json",definition=sha_file(OUT/"definition.json"),paired_observed_clock=True,
                 future_truth_for_readout=False,new_native_denoises=0,new_confirmation_opened=0)
    print(summary.query('split=="held" and rate==0 and metric in ["shrunken_gain","ceiling_gain"]')
          .round(5).to_string(index=False))


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
