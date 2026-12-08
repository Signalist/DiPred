"""Cross-fit matched short-support ages on both physical lead clocks."""

from fit_driven import BASE, OUT as DRIVEN, evaluation_inputs, restore, training_inputs

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from boundary_edges import Fold
from data_band import MatchedWindows
from driven_state import predict
from edge_state import expand, trailing
from episode_model import coarse
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from fit_rollout_probe import audit_basis, fit as fit_rollout
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import RECORD, HiddenArchive, tensor_keys
from medium_matching import matched_ids
from physical_fields import KEYS, SCOPES
from physical_scores import fit_scores
from probe_innovations import apply, fit, recursive, statistics, truth_target
from probe_transition import OUT as OPERATORS, observations, solve
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from support_age import AGES, HORIZONS, MODES, compute, physical_history
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "age_probe"


def common_leads(rate):
    return slice(1,20,2) if rate == 1 else slice(0,10)


def check_pair(x, y, meta):
    fast, slow = [], []
    for _, group in meta.groupby(["medium","file","boundary"]):
        order = group.sort_values("rate")
        assert order.rate.tolist() == [1,2]
        f,s = order.index.tolist()
        fast.append(f)
        slow.append(s)
    n = x.new_tensor(meta.rate.to_numpy())
    common = physical_history(x,n)
    torch.testing.assert_close(common[fast],common[slow],rtol=0,atol=0)
    torch.testing.assert_close(y[fast,:,1::2],y[slow,:,:10],rtol=0,atol=0)
    return len(fast)


def source_observation(state, roster, meta):
    a,b,_,match,*_ = state.data
    size = len(a.data["rows"])
    ids = matched_ids(match,size)
    x = torch.cat((a.data["x"][ids["measured"]],b.data["x"][[j-size for j in ids["numerical"]]]))
    assert tensor_keys(x) == meta.input_sha256.tolist() == roster.input_sha256.tolist()
    return x


def query(data, ids, support, mode, leads):
    clock = data.query[ids][:,:,leads]
    size = clock.shape[2]
    observed = torch.cat((support.keys[ids],support.field(mode)[ids]),dim=1)
    features = observed.flatten(1,2).unsqueeze(2).expand(-1,-1,size,-1,-1)
    delta = clock-trailing(clock,1)
    return torch.cat((clock,delta,features,clock[:,6:10]*clock[:,-2:-1],
                      torch.ones_like(clock[:,:1])),dim=1)[:,:,1:]


def measures(rows, samples, split, summary):
    for (gap,label), support in samples.items():
        for j, tick in enumerate(AGES[gap][label]):
            summary.append(rows[KEYS].assign(
                medium=rows.medium.to_numpy(), split=split, age_set=label, horizon_s=.04*gap, age_s=.04*tick,
                mse=support.auxiliary_mse[:,j].cpu().numpy(),
                persistence_mse=support.persistence_mse[:,j].cpu().numpy()))


def clock_models(error, meta):
    result = {}
    for (medium,rate), rows in meta.groupby(["medium","rate"]):
        ids = rows.index.tolist()
        x,y = observations(error[ids][:,:,common_leads(rate)])
        weight = x.new_tensor(1/rows.groupby("file").file.transform("size").to_numpy())
        result[(medium,rate)] = solve(x,y,weight,list(range(18)))
    return result


def fit_source(data, meta, error, initial, sample, native, shared, fold, scores, saved):
    local, global_ = {}, {}
    for (medium,rate), rows in meta.groupby(["medium","rate"]):
        ids = rows.index.tolist()
        for clock,leads,operator in (("native",slice(None),native[(fold,medium,rate)]),
                                     ("common_04",common_leads(rate),shared[(medium,rate)])):
            labels = truth_target(operator,error[ids][:,:,leads],"innovation")
            for (gap,label), support in sample.items():
                for mode in MODES:
                    q = query(data,ids,support,mode,leads)
                    w = fit(q,labels,rows)
                    local[(medium,rate,clock,gap,label,mode)] = w
                    name = f"{label}_{mode}"
                    scores.append(statistics(rows,labels,apply(q,w),"source",name,"innovation")
                                  .assign(clock=clock,horizon_s=.04*gap))
                    if clock != "native" or gap != 1:
                        continue
                    fit_full = fit_rollout(q,operator,initial[ids],error[ids],rows)
                    audit_basis(operator,q[:1],initial[ids][:1],fit_full)
                    global_[(medium,rate,label,mode)] = fit_full
                    w = pd.DataFrame(fit_full.cpu().numpy(),columns=["u","v"])
                    saved.append(w.assign(fold=fold,medium=medium,rate=rate,age_set=label,mode=mode,index=w.index))
    return local,global_


def score_held(panel, data, meta, error, initial, sample, weights_, native, common, fold, raw, summary):
    local, global_ = weights_
    fields = {f"{age}_{m}":torch.empty_like(data.anchor) for age in AGES[1] for m in MODES}
    for (medium,rate), rows in meta.groupby(["medium","rate"]):
        ids = rows.index.tolist()
        for clock,leads,operator in (("native",slice(None),native[(fold,medium,rate)]),
                                     ("common_04",common_leads(rate),common[(medium,rate)])):
            true_target = truth_target(operator,error[ids][:,:,leads],"innovation")
            for (gap,label), support in sample.items():
                for mode in MODES:
                    q = query(data,ids,support,mode,leads)
                    w = local[(medium,rate,clock,gap,label,mode)]
                    name = f"{label}_{mode}"
                    summary.append(statistics(rows,true_target,apply(q,w),"held",name,"innovation")
                                   .assign(clock=clock,horizon_s=.04*gap))
                    if clock=="native" and gap==1:
                        estimate = apply(q,global_[(medium,rate,label,mode)])
                        path = recursive(operator,initial[ids],estimate)
                        fields[name][ids] = data.anchor[ids]+expand(path)
    records(raw,panel,fold,BASE,0,42,data.anchor.cpu())
    for name,point in fields.items():
        assert point.isfinite().all()
        records(raw,panel,fold,name,1,42,point.cpu())


def paired_innovation(data):
    metrics = ["mse","power","twice_alignment","energy"]
    keys = ["medium","rate","split","clock","horizon_s","arm"]
    grouped = data.groupby([*keys,"file"])[metrics].mean()
    result = grouped.groupby(level=keys).mean().reset_index()
    result["improvement_pct"] = 100*(1-result.mse/result.power)
    result["cosine"] = result.twice_alignment/(2*np.sqrt(result.power*result.energy))
    indexed = grouped.mse.unstack("arm")
    moments = grouped.power.unstack("arm")
    assert np.allclose(moments,moments.iloc[:,0].to_numpy()[:,None])
    changes = pd.DataFrame(index=indexed.index)
    for mode in MODES:
        changes[f"recent_over_earlier_{mode}_pp"] = 100*(indexed[f"earlier_{mode}"]-indexed[f"recent_{mode}"])/moments.iloc[:,0]
    for mode in ("motion","swapped"):
        changes[f"age_by_direction_vs_{mode}_pp"] = changes.recent_over_earlier_signed_pp-changes[f"recent_over_earlier_{mode}_pp"]
    return result,changes.reset_index()


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    prior = ROOT.parent/"blended_residual_edges"/"fits"/"42"
    driven = DRIVEN/"42_240"
    parent = ROOT.parent/"driven_residual_state"/"rollout_fit"
    reg = checked(prior,"roster.csv.gz")
    before = checked(driven,"physical_leads.csv.gz")
    old = checked(parent,"physical_leads.csv.gz")
    coverage,basis,expert_book,aux = map(verify,(COVERAGE,BASIS,EXPERTS,AUX))
    fixed,frozen = reference_receipts()
    coefficient = weights()
    table = checked(OPERATORS,"operators.csv").query('arm=="spatial"').sort_values(["output","index"])
    native = {k:torch.as_tensor(v.weight.to_numpy(),device="cuda",dtype=torch.float32).reshape(2,2,3,3)
              for k,v in table.groupby(["fold","medium","rate"])}
    dataset,archive = MatchedWindows(),HiddenArchive()
    identity = dict(code=sha_file(__file__),support=sha_file(ROOT/"support_age.py"),protocol=sha_file(ROOT/"PROTOCOL.md"),
                    data=dataset.provenance,backbone=sha_file(RECORD/"receipt.json"),aux=sha_file(AUX/"receipt.json"),
                    anchors=frozen,source_rollout=sha_file(parent/"receipt.json"),horizons_s=[.04,.08])
    write(OUT/"definition.json",identity)
    forecasts, moments, samples, coefficients, lengths = [],[],[],[],[]
    for fold in range(len(FOLDS)):
        bank = Fold(fold,dataset.fold(fold))
        item,target,_,held = batches(bank,archive,fold,coverage,basis,expert_book)
        baseline = FrozenReference(fold,fixed)
        short = auxiliary(fold,aux)["forward"]
        source,meta = training_inputs(bank,fold,archive,item,target,baseline.replay(item)[1],coefficient,short)
        x = source_observation(bank,reg[reg.fold.eq(fold)&reg.split.eq("source")],meta)
        count = check_pair(x,target,meta)
        support = compute(short,x,x.new_tensor(meta.rate.to_numpy()),verify=fold==0)
        measures(meta,support,"source",samples)
        initial = restore(driven/str(fold)/"driven_recurrent",240)
        _,delta = predict(initial,source,"driven_recurrent")
        error = coarse(target-source.anchor)
        shared = clock_models(error,meta)
        models = fit_source(source,meta,error,coarse(delta[:,:,:1]),support,native,shared,fold,moments,coefficients)
        print(f"Fold {fold}: {count} exactly matched source observation pairs.",flush=True)
        lengths.append(dict(fold=fold,split="source",scope="source",pairs=count))
        for panel,entry,p in held:
            if panel.scope not in SCOPES:
                continue
            expert_point = p if panel.scope==SCOPES[0] else baseline.replay(entry)[1]
            legal,_,meta_hold = evaluation_inputs(panel,entry,fold,expert_point,coefficient,archive,short)
            assert set(meta_hold.input_sha256).isdisjoint(meta.input_sha256)
            x = panel.data["x"]
            y = panel.data["y"]
            number = check_pair(x,y,meta_hold)
            lengths.append(dict(fold=fold,split="held",scope=panel.scope,pairs=number))
            evidence = compute(short,x,x.new_tensor(meta_hold.rate.to_numpy()))
            measures(meta_hold,evidence,"held",samples)
            _,start = predict(initial,legal,"driven_recurrent")
            score_held(panel,legal,meta_hold,coarse(y-legal.anchor),coarse(start[:,:,:1]),evidence,models,
                       native,shared,fold,forecasts,moments)
    raw = with_columns(pd.DataFrame(forecasts))
    anchor_parity(raw,before,BASE,BASE)
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    joined = pd.concat((raw,old[old.arm.eq("native_signed_rollout_fit")]),ignore_index=True)
    comparisons = [(a+"_"+mode,b) for a in AGES[1] for mode in MODES
                   for b in (BASE,"native_signed_rollout_fit")]
    comparisons += [(f"recent_{a}",f"earlier_{a}") for a in MODES]
    comparisons += [(f"{age}_signed",f"{age}_{a}") for age in AGES[1] for a in MODES[1:]]
    result = fit_scores(joined,comparisons,(1,))
    result.to_csv(OUT/"paired.csv",index=False)
    trace = pd.concat(moments,ignore_index=True)
    trace.to_csv(OUT/"innovation_windows.csv.gz",index=False,compression=GZIP)
    full, effects = paired_innovation(trace)
    full.to_csv(OUT/"signed_summary.csv",index=False)
    effects.to_csv(OUT/"age_contrast_by_file.csv",index=False)
    pd.concat(samples,ignore_index=True).to_csv(OUT/"observed_backtests.csv.gz",index=False,compression=GZIP)
    pd.concat(coefficients,ignore_index=True).to_csv(OUT/"rollout_coefficients.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(lengths).to_csv(OUT/"physical_pairs.csv",index=False)
    save_receipt(OUT,"receipt.json",definition=sha_file(OUT/"definition.json"),
                 paired_sequences_bitwise_identical=True, new_native_denoises=0,new_confirmation_opened=0)
    print(result.query('view=="full" and rate==0 and metric=="mse"')[
        ["scope","arm","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
