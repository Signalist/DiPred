"""Measure observed prequential coefficient transfer at fixed recipient motion."""

from fit_aux_pair import ARMS, EDGE, OUT as FIT, ROOT, load

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from aux_pair import observed_inputs, pair_errors
from boundary_edges import Fold
from data_band import MatchedWindows
from fit_age_probe import source_observation
from fit_horizon_state import save_receipt
from hidden_cache import tensor_keys
from phase_response import AGES_04, cells, unit
from physical_fields import KEYS, SCOPES
from probe_response import exact_observed_pairs
from ridge_data import FOLDS
from score_components import checked
from score_external import GZIP
from train_prefix import configure

OUT = ROOT/"prequential_cross"
LABELS = ("within","cross_matched","cross_only","shared","orthogonal_shared","observed_motion")


def same_energy(x,ref):
    amp = ref.norm(dim=-1,keepdim=True)
    has_energy = x.norm(dim=-1,keepdim=True)>1e-10
    out = torch.where(has_energy,amp*unit(x),ref)
    torch.testing.assert_close(out.norm(dim=-1,keepdim=True),amp,rtol=3e-10,atol=1e-12)
    return out


def metrics(models,x,meta,split):
    rate = x.new_tensor(meta.rate.to_numpy())
    exact_observed_pairs(meta,x,rate)
    _,p,y = observed_inputs(x,rate)
    a,b,ea,eb,shared,gap,orth = pair_errors(models,p,y)
    last = p[:,:,:,-1].transpose(1,2).double()
    local = cells(y.double()-last)
    common = cells(shared)
    two = cells(ea),cells(eb)
    vector = [unit(cells(field-last)) for field in (a,b)]
    records,relationship = [],[]
    keys = meta[KEYS].assign(medium=meta.medium,split=split)
    dims = (1,2,3)
    for i,receiver in enumerate(ARMS):
        own,other = two[i],two[1-i]
        earlier = own[:,:2]
        donor = (earlier,same_energy(other[:,:2],earlier),other[:,:2],same_energy(common[:,:2],earlier),
                 same_energy(orth[:,:2],earlier),same_energy(local[:,:2],earlier))
        for label,feature in zip(LABELS,donor):
            estimate = (feature*vector[i][:,:2]).sum(-1).mean(1)
            for t in (2,3):
                update = vector[i][:,t] * estimate[...,None]
                rows = keys.assign(recipient=receiver,donor=label,age_s=.04*AGES_04[t],
                                       base_mse=own[:,t].square().mean(dims).cpu().numpy(),
                                       twice_alignment=(2*own[:,t]*update).mean(dims).cpu().numpy(),
                                       action_power=update.square().mean(dims).cpu().numpy())
                records.append(rows)
    for t,age in enumerate(AGES_04):
        a_,b_ = [r[:,t].flatten(1) for r in two]
        ratio = torch.nn.functional.cosine_similarity(a_,b_)
        relationship.append(keys.assign(age_s=.04*age,error_cosine=ratio.cpu().numpy(),
            forecast_difference_power=gap[:,:,t].square().mean(dims).cpu().numpy(),
            shared_power=shared[:,:,t].square().mean(dims).cpu().numpy(),
            orthogonal_shared_power=orth[:,t].square().mean(dims).cpu().numpy()))
    return pd.concat(records,ignore_index=True),pd.concat(relationship,ignore_index=True)


def fit_scales(rows):
    key = ["fold","medium","recipient","donor"]
    moments = rows.groupby([*key,"file"])[["twice_alignment","action_power"]].mean().groupby(level=key).mean()
    scale = (.5*moments.twice_alignment/moments.action_power.clip(lower=1e-28)).clip(-1,1)
    return moments.assign(multiplier=scale).reset_index()


def grouped(scores):
    levels = ["split","medium","recipient","donor"]
    keys = [*levels,"group","file"]
    means = scores.groupby(keys)[["mse","base_mse"]].mean().reset_index()
    raw = []
    rng = np.random.default_rng(2748)
    for tag,item in means.groupby(levels):
        fresh = item.assign(gain=100*(1-item.mse/item.base_mse))
        groups = fresh.groupby("group").gain
        count,total = groups.size().to_numpy(),groups.sum().to_numpy()
        draw = rng.integers(0,len(count),size=(3000,len(count)))
        low,high = np.quantile(total[draw].sum(1)/count[draw].sum(1),[.025,.975])
        raw.append(dict(zip(levels,tag),gain_pct=fresh.gain.mean(),group_lo=low,group_hi=high,
                        files=len(item),groups=len(count)))
    return pd.DataFrame(raw)


def concatenate_case(models,state,roster,fold):
    source = roster[roster.fold.eq(fold)].reset_index(drop=True)
    source_x = source_observation(state,source,source)
    physical,relation = metrics(models,source_x,source,"source")
    ranks,means = [physical],[relation]
    for panel in state.data[2]:
        if panel.scope not in SCOPES:
            continue
        x = panel.data["x"]
        table = panel.data["rows"][KEYS[:-1]].reset_index(drop=True)
        table = table.assign(fold=fold,medium="piv" if panel.scope==SCOPES[0] else "cfd")
        assert set(source.input_sha256).isdisjoint(tensor_keys(x))
        raw,diagnostic = metrics(models,x,table,"held")
        ranks.append(raw)
        means.append(diagnostic)
    return ranks,means


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    roster = checked(EDGE/"42","roster.csv.gz").query('split=="source"')
    dataset = MatchedWindows()
    note = OUT/"definition.json"
    write(note,dict(code=sha_file(__file__),aux_fit=sha_file(FIT/"receipt.json"),
                    protocol=sha_file(ROOT/"PROTOCOL.md"),data=dataset.provenance,age_s=[.04*a for a in AGES_04]))
    raw,detail = [],[]
    for k in range(len(FOLDS)):
        models = [load(k,name) for name in ARMS]
        state = Fold(k,dataset.fold(k))
        rows,relation = concatenate_case(models,state,roster,k)
        raw.extend(rows)
        detail.extend(relation)
        print(f"Fold {k}: same target, two predictors and matched observed-error transport.",flush=True)
    records = pd.concat(raw,ignore_index=True)
    scale = fit_scales(records[records.split.eq("source")])
    selected = records.merge(scale[["fold","medium","recipient","donor","multiplier"]],
                             on=["fold","medium","recipient","donor"],validate="many_to_one")
    selected["mse"] = selected.base_mse-selected.multiplier*selected.twice_alignment+selected.multiplier.pow(2)*selected.action_power
    selected["unscaled_mse"] = selected.base_mse-selected.twice_alignment+selected.action_power
    selected.to_csv(OUT/"transfer_by_window.csv.gz",index=False,compression=GZIP)
    raw_rel = pd.concat(detail,ignore_index=True)
    raw_rel.to_csv(OUT/"predictor_relationship.csv.gz",index=False,compression=GZIP)
    keys = ["split","medium","rate","age_s"]
    values = raw_rel.groupby([*keys,"file"])[
        ["error_cosine","forecast_difference_power","shared_power","orthogonal_shared_power"]].mean()
    values.groupby(level=keys).mean().to_csv(OUT/"relationship_summary.csv")
    scale.to_csv(OUT/"source_multipliers.csv",index=False)
    direct = grouped(selected)
    direct.to_csv(OUT/"transfer_summary.csv",index=False)
    save_receipt(OUT,"receipt.json",definition=sha_file(note),issued_disagreement_identity_verified=True,
                 source_only_scales=True,new_native_denoises=0,new_confirmation_opened=0)
    print(direct.query('split=="held"').round(5).to_string(index=False))


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
