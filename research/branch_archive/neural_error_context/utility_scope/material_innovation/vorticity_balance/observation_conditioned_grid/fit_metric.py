"""Fit local observation coordinates under fixed physical-space supervision."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from episode_model import UNIT
from fine_query import design
from fit_actual_predictors import input_bundle
from fit_conditioned import monitored_loss, PREVIOUS, ROOT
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
from metric_model import ARMS, MetricReadout, issue, predict, prepare
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

STEPS = (240,480)
SHELF = ROOT/"metric_fits"


def train(path, item, target, batches, held, seed, definition):
    if path and (path/"receipt.json").exists():
        assert verify(path)["definition"] == definition
        return
    if path:
        path.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    model = MetricReadout().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    traces, valid = [], []
    start = perf_counter()
    for step,ids in enumerate(batches,1):
        i = torch.as_tensor(ids,device=target.device)
        value, delta, state = issue(model,item,i)
        err = monitored_loss(value,target[i])
        opt.zero_grad(set_to_none=True)
        (err[0]/UNIT**2).backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(),.8)
        grad = [layer.weight.grad.norm() for layer in (model.query[0],model.past[0],model.readout)]
        if step == 1:
            assert torch.equal(value,item.physical.centers[i,0]) and grad[-1] > 0
        if step == 2:
            assert min(grad) > 0
        opt.step()
        terms = (*err,delta.square().mean(),state.var(),norm,*grad)
        traces.append([step,perf_counter()-start,*torch.stack(terms).detach().cpu().tolist()])
        if path and step in STEPS:
            torch.save(model.state_dict(),path/f"step{step}.pt")
            for panel, pack in held:
                point = predict(model,pack)[0]
                residual = (point-panel.data["y"]).square().mean((1,3,4)).cpu().numpy()
                avg = pd.DataFrame(residual).groupby(panel.data["rows"].file.to_numpy()).mean().mean()
                valid.append([step,panel.scope,avg.mean(),avg.iloc[0],avg.iloc[:5].mean(),avg.iloc[-5:].mean()])
    log = pd.DataFrame(traces,columns=("step","seconds","mse","first","early5","late5","action_energy",
                                      "variance","gradient","query_grad","support_grad","head_grad"))
    assert np.isfinite(log.to_numpy()).all()
    if path:
        log.to_csv(path/"train.csv",index=False)
        pd.DataFrame(valid,columns=("step","scope","mse","first","early5","late5")).to_csv(
            path/"validation.csv",index=False)
        save_receipt(path,"receipt.json",definition=definition,updates=len(batches),seed=seed,
                     parameters=sum(p.numel() for p in model.parameters()),
                     new_native_denoises=0,new_confirmation_opened=0)


def restore(path,step):
    model = MetricReadout().cuda().eval()
    w = path/f"step{step}.pt"
    assert sha_file(w) == read_json(path/"receipt.json")["products"][w.name]
    model.load_state_dict(torch.load(w,map_location="cpu",weights_only=True))
    return model


def run(seed,smoke):
    bank, archive = MatchedWindows(), HiddenArchive()
    prior = PREVIOUS/"coverage"
    proof = verify(prior)
    out = SHELF/str(seed)
    definition = out/"definition.json"
    names = ("METRIC.md","fit_metric.py","metric_model.py","fit_conditioned.py")
    ident = dict(source=bank.provenance,native=sha_file(RECORD/"receipt.json"),seed=seed,steps=list(STEPS),
                 arms=list(ARMS),source_coverage=sha_file(prior/"receipt.json"),
                 code={name:sha_file(ROOT/name) for name in names})
    if not smoke:
        out.mkdir(parents=True,exist_ok=True)
        if not definition.exists():
            write(definition,ident)
        assert read_json(definition) == ident
    fits, scores, utility = {}, [], []
    for fold in range(len(FOLDS)):
        real, calc, targets, match, _, cutoff, *_ = bank.fold(fold)
        base,proxy = strategy("measured",fold,42,cutoff)
        experts = [load(root/str(fold)/"pair_mse",960) for root in (NATIVE_FITS,HISTORY_FITS)]
        mix = coefficients(fold)
        size = len(real.data["rows"])
        ids = matched_ids(match,size)
        a,b = ids["measured"],[i-size for i in ids["numerical"]]
        r = input_bundle(real,a,archive,base,proxy,experts,mix,fold)
        n = input_bundle(calc,b,archive,base,proxy,experts,mix)
        data = meld(r,n)
        truth = torch.cat((real.data["y"][a],calc.data["y"][b]))
        parts = prepare(data,audit=True)
        order = prior/f"order_{fold}.json"
        assert sha_file(order) == proof["products"][order.name]
        remap = {global_ix:local_ix for local_ix,global_ix in enumerate(ids["mixed"])}
        batches = [[remap[ix] for ix in row] for row in read_json(order)["mixed"]]
        if smoke:
            comparison = design(data,verify=True)["fine_actual"]
            torch.testing.assert_close(parts["unit_metric"].query,comparison.query,rtol=1e-5,atol=1.5e-6)
            torch.testing.assert_close(parts["unit_metric"].support,comparison.support,rtol=1e-5,atol=1.5e-6)
            for arm in ARMS:
                train(None,parts[arm],truth,batches[:5],[],seed,None)
            print("Physical-coordinate, eigenvalue-control and real-window gradient checks passed",flush=True)
            return
        seen = set(tensor_keys(real.data["x"][a])+tensor_keys(calc.data["x"][b]))
        held = {arm:[] for arm in ARMS}
        for panel in targets:
            assert seen.isdisjoint(tensor_keys(panel.data["x"]))
            values = input_bundle(panel,slice(None),archive,base,proxy,experts,mix)
            records(scores,panel,fold,"frozen",0,seed,values.centers[:,0].cpu())
            for arm,pack in prepare(values).items():
                held[arm].append((panel,pack))
        for arm in ARMS:
            path = out/str(fold)/arm
            train(path,parts[arm],truth,batches,held[arm],seed,sha_file(definition))
            fits[f"{fold}/{arm}"] = sha_file(path/"receipt.json")
            for step in STEPS:
                net = restore(path,step)
                for panel,pack in held[arm]:
                    point,delta = predict(net,pack)
                    records(scores,panel,fold,arm,step,seed,point.cpu())
                    if step == 480:
                        signed_rows(utility,panel,arm,"source_inverse",fold,seed,step,point.cpu(),delta.cpu())
            print(f"Seed {seed} fold {fold} {arm} complete",flush=True)
    table = with_columns(pd.DataFrame(scores))
    key = ["scope","file","boundary","rate","arm","seed","checkpoint"]
    assert not table.duplicated(key+["lead"]).any() and table.groupby(key).lead.nunique().eq(20).all()
    table.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",definition=sha_file(definition),fits=fits,updates=len(fits)*480,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    args = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.seed,args.smoke)
