"""Isolate the effect of source training risk scales at fixed physical-space scoring."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from conditioned_model import ConditionedReadout, describe, issued, predict, prepare
from data_band import MatchedWindows
from episode_model import UNIT
from fine_query import design
from fit_actual_predictors import input_bundle
from fit_conditioned import PREVIOUS, ROOT, STEPS, metadata, monitored_loss, packed, restore
from fit_episode import strategy
from fit_fine_coverage import meld
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt, verify
from fit_joint_risk import HISTORY_FITS, NATIVE_FITS
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import load
from fit_residual_coordinates import coefficients
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

KEYS = ("conditioned","clock_only")
SHELF = ROOT/"risk_fits"


def fit_weights(anchor, target, meta):
    raw = (anchor-target).square().mean(dim=(1,2,3,4)).cpu().numpy()
    keys = ["medium","rate"]
    by_file = meta.assign(anchor_risk=raw).groupby([*keys,"file"]).anchor_risk.mean()
    cells = by_file.groupby(level=[0,1]).mean().rename("source_risk")
    check = meta.join(cells,on=keys).source_risk
    weight = anchor.new_tensor(check.to_numpy()).reciprocal()
    return weight/weight.mean(), cells


def train(path, pack, truth, weights, schedule, held, arm, definition):
    if (path/"receipt.json").exists():
        assert verify(path)["definition"] == definition
        return
    path.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(42)
    model = ConditionedReadout().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    ledger, valid = [], []
    start = perf_counter()
    for step, batch in enumerate(schedule,1):
        i = torch.as_tensor(batch,device=truth.device)
        val,delta,state = issued(model,pack,i,arm)
        y = truth[i]
        loss = monitored_loss(val,y)
        wk = weights[i]
        balanced = torch.dot(wk,(val-y).square().mean((1,2,3,4)))/wk.sum()
        opt.zero_grad(set_to_none=True)
        (balanced/UNIT**2).backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(),.8)
        grad = [layer.weight.grad.norm() for layer in
                (model.query[0],model.past[0],model.readout,model.modulation[-1])]
        if step == 1:
            assert torch.equal(val,pack.fine.centers[i,0]) and grad[2] > 0
        if step == 2:
            assert min(grad) > 0
        opt.step()
        terms = (*loss,balanced,delta.square().mean(),state.var(),norm,*grad)
        ledger.append([step,perf_counter()-start,*torch.stack(terms).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(model.state_dict(),path/f"step{step}.pt")
            for panel,item in held:
                x = predict(model,item,arm)[0]
                e = (x-panel.data["y"]).square().mean((1,3,4)).cpu().numpy()
                m = pd.DataFrame(e).groupby(panel.data["rows"].file.to_numpy()).mean().mean()
                valid.append([step,panel.scope,m.mean(),m.iloc[0],m.iloc[:5].mean(),m.iloc[-5:].mean()])
    summary = pd.DataFrame(ledger,columns=("step","seconds","mse","first","early5","late5","risk_scaled",
                                         "action_energy","variance","gradient","query_grad","support_grad",
                                         "head_grad","modulation_grad"))
    assert np.isfinite(summary.to_numpy()).all()
    summary.to_csv(path/"train.csv",index=False)
    pd.DataFrame(valid,columns=("step","scope","mse","first","early5","late5")).to_csv(
        path/"validation.csv",index=False)
    save_receipt(path,"receipt.json",definition=definition,updates=480,seed=42,arm=arm,
                 parameters=sum(p.numel() for p in model.parameters()),new_native_denoises=0,
                 new_confirmation_opened=0)


def run():
    bank, archive = MatchedWindows(), HiddenArchive()
    previous = PREVIOUS/"coverage"
    prior = verify(previous)
    reference = ROOT/"fits"/"42"
    baseline = verify(reference)
    arms = [f"{arm}_fractional" for arm in KEYS]
    SHELF.mkdir(exist_ok=True)
    definition = SHELF/"definition.json"
    names = ("fit_relative_risk.py","fit_conditioned.py","conditioned_model.py","RISK.md")
    identity = dict(source=bank.provenance,native=sha_file(RECORD/"receipt.json"),
                    source_coverage=sha_file(previous/"receipt.json"),base=sha_file(reference/"receipt.json"),
                    seed=42,steps=list(STEPS),arms=arms,code={name:sha_file(ROOT/name) for name in names})
    if not definition.exists():
        write(definition,identity)
    assert read_json(definition) == identity
    scores, utility, scales, fits = [], [], [], {}
    for fold in range(len(FOLDS)):
        real, calc, targets, matched, _, cutoff, *_ = bank.fold(fold)
        base,proxy = strategy("measured",fold,42,cutoff)
        experts = [load(folder/str(fold)/"pair_mse",960) for folder in (NATIVE_FITS,HISTORY_FITS)]
        coefs = coefficients(fold)
        size = len(real.data["rows"])
        ids = matched_ids(matched,size)
        a,b = ids["measured"],[k-size for k in ids["numerical"]]
        r = input_bundle(real,a,archive,base,proxy,experts,coefs,fold)
        n = input_bundle(calc,b,archive,base,proxy,experts,coefs)
        data = meld(r,n)
        y = torch.cat((real.data["y"][a],calc.data["y"][b]))
        meta = pd.concat((metadata(real,a,"measured"),metadata(calc,b,"numerical")),ignore_index=True)
        weights, summary = fit_weights(data.centers[:,0],y,meta)
        scales.append(summary.reset_index().assign(fold=fold))
        stats_path = reference/f"stats_{fold}.json"
        assert sha_file(stats_path) == baseline["products"][stats_path.name]
        stats = read_json(stats_path)
        standard = (data.past.new_tensor(stats["center"]),data.past.new_tensor(stats["scale"]))
        pack = prepare(design(data)["fine_actual"],describe(data.past,data.sound,data.movement),standard,meta)
        order = previous/f"order_{fold}.json"
        assert sha_file(order) == prior["products"][order.name]
        translate = {k:i for i,k in enumerate(ids["mixed"])}
        schedule = [[translate[i] for i in k] for k in read_json(order)["mixed"]]
        assert len(schedule) == 480
        seen = set(tensor_keys(real.data["x"][a])+tensor_keys(calc.data["x"][b]))
        held = []
        for panel in targets:
            assert seen.isdisjoint(tensor_keys(panel.data["x"]))
            legal = input_bundle(panel,slice(None),archive,base,proxy,experts,coefs)
            category = "measured" if panel.scope.startswith("measured") else "numerical"
            item = packed(legal,standard,metadata(panel,slice(None),category))
            held.append((panel,item))
            records(scores,panel,fold,"frozen",0,42,legal.centers[:,0].cpu())
        for arm,mode in zip(arms,KEYS):
            path = SHELF/str(fold)/arm
            train(path,pack,y,weights,schedule,held,mode,sha_file(definition))
            fits[f"{fold}/{arm}"] = sha_file(path/"receipt.json")
            for step in STEPS:
                model = restore(path,step)
                for panel,item in held:
                    point, delta = predict(model,item,mode)
                    records(scores,panel,fold,arm,step,42,point.cpu())
                    if step == 480:
                        signed_rows(utility,panel,arm,"source_inverse",fold,42,step,point.cpu(),delta.cpu())
            print(f"Fold {fold} {arm} complete",flush=True)
    frame = with_columns(pd.DataFrame(scores))
    keys = ["scope","file","boundary","rate","arm","seed","checkpoint"]
    assert not frame.duplicated(keys+["lead"]).any() and frame.groupby(keys).lead.nunique().eq(20).all()
    frame.to_csv(SHELF/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(SHELF/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.concat(scales).to_csv(SHELF/"source_scales.csv",index=False)
    save_receipt(SHELF,"receipt.json",definition=sha_file(definition),fits=fits,
                 updates=len(fits)*480,new_native_denoises=0,new_confirmation_opened=0)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
