"""Separate propagated initialization and innovation errors under the archived linear operator."""

from fit_driven import OUT as FIT, ROOT, restore

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from data_band import MatchedWindows
from driven_state import predict
from edge_state import expand
from episode_model import coarse
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_edges import evaluation_inputs
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from frozen_blend import BASE, weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import HiddenArchive
from physical_fields import KEYS, SCOPES
from physical_scores import fit_scores
from probe_innovations import OUT as INNOVATION, apply, features, recursive, truth_target
from probe_transition import OUT as OPERATORS
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

OUT = ROOT/"accumulation"
POLICIES = (
    "legal_seed_predicted_innovation",
    "oracle_true_seed_predicted_innovation",
    "oracle_legal_seed_true_innovation",
    "oracle_remove_persistent_innovation_error",
)


def tables(meta, error, seed_term, bias, changing):
    dims = (1, 3, 4)
    result = {}
    terms = {"seed": seed_term, "persistent": bias, "changing": changing}
    for name, x in terms.items():
        result[f"{name}_power"] = x.square().mean(dims).cpu().numpy().reshape(-1)
    pairs = (("seed", "persistent"), ("seed", "changing"), ("persistent", "changing"))
    for a, b in pairs:
        result[f"{a}_x_{b}"] = (2*terms[a]*terms[b]).mean(dims).cpu().numpy().reshape(-1)
    risk = error.square().mean(dims).cpu().numpy().reshape(-1)
    np.testing.assert_allclose(risk, sum(result.values()),rtol=2e-5,atol=5e-10)
    out = meta.loc[meta.index.repeat(20)].reset_index(drop=True).assign(lead=np.tile(np.arange(1,21),len(meta)))
    return out.assign(total_error=risk,**result)


def evaluate(data, panel, model, rows, coeffs, kernels, fold, summaries, stats):
    e = coarse(panel.data["y"]-data.anchor)
    _,d = predict(model,data,"driven_recurrent")
    first = coarse(d[:, :, :1])
    evaluated = {arm: torch.empty_like(e) for arm in POLICIES}
    for rate, meta in rows.groupby("rate"):
        ids = meta.index.tolist()
        head = meta.medium.iloc[0]
        kernel = kernels[(fold,head,rate)]
        expected = truth_target(kernel,e[ids],"innovation")
        guessed = apply(features(data,ids,"native_signed"),coeffs[(fold,head,rate)])
        drift = (expected-guessed).mean(2,keepdim=True).expand_as(expected)
        z = first[ids]
        truth_seed = e[ids, :, :1]
        actual = recursive(kernel,z,guessed)
        carry_seed = recursive(kernel,truth_seed-z,torch.zeros_like(expected))
        carry_drift = recursive(kernel,torch.zeros_like(z),drift)
        carry_changing = recursive(kernel,torch.zeros_like(z),(expected-guessed)-drift)
        error = e[ids]-actual
        torch.testing.assert_close(error,carry_seed+carry_drift+carry_changing,rtol=3e-4,atol=4e-7)
        summaries.append(tables(meta.assign(scope=panel.scope),error,carry_seed,carry_drift,carry_changing))
        evaluated[POLICIES[0]][ids] = actual
        evaluated[POLICIES[1]][ids] = recursive(kernel,truth_seed,guessed)
        evaluated[POLICIES[2]][ids] = recursive(kernel,z,expected)
        evaluated[POLICIES[3]][ids] = recursive(kernel,z,guessed+drift)
    records(stats,panel,fold,BASE,0,42,data.anchor.cpu())
    for key,value in evaluated.items():
        records(stats,panel,fold,key,1,42,(data.anchor+expand(value)).cpu())


@torch.inference_mode()
def run():
    old = FIT/"42_240"
    stages, basis, expert, prefix = map(verify,(COVERAGE,BASIS,EXPERTS,AUX))
    refs,_ = reference_receipts()
    achieved = checked(INNOVATION,"physical_leads.csv.gz")
    coef = checked(INNOVATION,"coefficients.csv.gz").query('arm=="native_signed" and target=="innovation"')
    coeffs = {k: torch.as_tensor(p.sort_values("feature")[["u","v"]].to_numpy(),device="cuda",dtype=torch.float32)
              for k,p in coef.groupby(["fold","medium","rate"])}
    prior = checked(OPERATORS,"operators.csv").query('arm=="spatial"').sort_values(["output","index"])
    kernels = {k: torch.as_tensor(p.weight.to_numpy(),device="cuda",dtype=torch.float32).view(2,2,3,3)
               for k,p in prior.groupby(["fold","medium","rate"])}
    calibration = weights()
    data, archive = MatchedWindows(),HiddenArchive()
    summaries, raw = [],[]
    for fold in range(len(FOLDS)):
        _,_,_,held = batches(data,archive,fold,stages,basis,expert)
        replay = FrozenReference(fold,refs)
        short = auxiliary(fold,prefix)["forward"]
        model = restore(old/str(fold)/"driven_recurrent",240)
        for panel,item,p in held:
            if panel.scope not in SCOPES:
                continue
            issued = p if panel.scope==SCOPES[0] else replay.replay(item)[1]
            law,_,rows = evaluation_inputs(panel,item,fold,issued,calibration,archive,short)
            evaluate(law,panel,model,rows,coeffs,kernels,fold,summaries,raw)
    OUT.mkdir(exist_ok=True)
    results = with_columns(pd.DataFrame(raw))
    anchor_parity(results,achieved,BASE,BASE)
    anchor_parity(results,achieved,POLICIES[0],"native_signed_innovation")
    table = pd.concat(summaries,ignore_index=True)
    table.to_csv(OUT/"error_terms.csv.gz",index=False,compression=GZIP)
    groups = ["scope","rate","lead"]
    cols = ["total_error","seed_power","persistent_power","changing_power",
            "seed_x_persistent","seed_x_changing","persistent_x_changing"]
    parts = table.groupby([*groups,"file"])[cols].mean().groupby(level=groups).mean()
    parts.to_csv(OUT/"error_by_lead.csv")
    results.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pairs = [(a,BASE) for a in POLICIES]+[(a,POLICIES[0]) for a in POLICIES[1:]]
    scores = fit_scores(results,pairs,(1,))
    scores.to_csv(OUT/"paired.csv",index=False)
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),innovations=sha_file(INNOVATION/"receipt.json"),
                 supers=sha_file(OPERATORS/"receipt.json"),oracle_diagnostics_only=True,
                 new_native_denoises=0,new_confirmation_opened=0)
    print(scores.query('view=="full" and rate==0 and metric=="mse"')[[
        "scope","arm","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False),flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
