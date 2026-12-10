"""Fit the same neural readout with observed, placebo, or diagnostic conditioning."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from conditioned_model import ARMS, CONTEXT_DIM, ConditionedReadout, describe, issued, predict, prepare
from data_band import MatchedWindows
from episode_model import UNIT
from fine_query import design
from fit_actual_predictors import input_bundle
from fit_episode import strategy
from fit_fine_coverage import ROOT as PREVIOUS, meld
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

ROOT = Path(__file__).resolve().parent
STEPS = (240, 480)


def monitored_loss(output, y):
    e = (output-y).square()
    return e.mean(), e[:,:,0].mean(), e[:,:,:5].mean(), e[:,:,-5:].mean()


def train(path, item, target, schedule, held, arm, seed, definition):
    if path and (path/"receipt.json").exists():
        assert verify(path)["definition"] == definition
        return
    if path:
        path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = ConditionedReadout().cuda()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    trace, development = [], []
    start = perf_counter()
    for step, slots in enumerate(schedule, 1):
        i = torch.as_tensor(slots,device=target.device)
        forecast, delta, state = issued(model,item,i,arm)
        loss = monitored_loss(forecast, target[i])
        optimizer.zero_grad(set_to_none=True)
        (loss[0]/UNIT**2).backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(),.8)
        grads = [layer.weight.grad.norm() for layer in (model.query[0],model.past[0],model.readout,model.modulation[-1])]
        if step == 1:
            assert torch.equal(forecast, item.fine.centers[i,0]) and grads[2] > 0
        if step == 2:
            assert min(grads) > 0
        optimizer.step()
        terms = (*loss, delta.square().mean(), state.var(), norm, *grads)
        trace.append([step,perf_counter()-start,*torch.stack(terms).detach().cpu().tolist()])
        if path and step in STEPS:
            torch.save(model.state_dict(),path/f"step{step}.pt")
            for panel, pack in held:
                value = predict(model,pack,arm)[0]
                e = (value-panel.data["y"]).square().mean((1,3,4)).cpu().numpy()
                m = pd.DataFrame(e).groupby(panel.data["rows"].file.to_numpy()).mean().mean()
                development.append([step,panel.scope,m.mean(),m.iloc[0],m.iloc[:5].mean(),m.iloc[-5:].mean()])
    df = pd.DataFrame(trace,columns=("step","seconds","mse","first","early5","late5","action_energy","variance",
                                     "gradient","query_grad","support_grad","head_grad","modulation_grad"))
    assert np.isfinite(df.to_numpy()).all()
    if path:
        df.to_csv(path/"train.csv",index=False)
        pd.DataFrame(development,columns=("step","scope","mse","first","early5","late5")).to_csv(
            path/"validation.csv",index=False)
        save_receipt(path,"receipt.json",definition=definition,updates=len(schedule),seed=seed,arm=arm,
                     parameters=sum(p.numel() for p in model.parameters()),
                     new_native_denoises=0,new_confirmation_opened=0)


def restore(path, step):
    w = path/f"step{step}.pt"
    assert read_json(path/"receipt.json")["products"][w.name] == sha_file(w)
    model = ConditionedReadout().cuda().eval()
    model.load_state_dict(torch.load(w,map_location="cpu",weights_only=True))
    return model


def packed(legal, stats, meta):
    cue = describe(legal.past, legal.sound, legal.movement)
    return prepare(design(legal)["fine_actual"], cue, stats, meta)


def metadata(panel, ids, kind):
    return panel.data["rows"].iloc[ids][["file","group","boundary","rate"]].assign(medium=kind).reset_index(drop=True)


def rows(out, item, meta, fold, scope):
    donor = item.donors.cpu().numpy()
    frame = meta.assign(fold=fold,scope=scope,donor_file=meta.file.iloc[donor].to_numpy(),
                        donor_boundary=meta.boundary.iloc[donor].to_numpy())
    values = pd.DataFrame(item.normalized.cpu().numpy(),columns=[f"x{k:02}" for k in range(CONTEXT_DIM)])
    out.append(pd.concat((frame,values),axis=1))


def run(seed, smoke, selected):
    bank, archive = MatchedWindows(), HiddenArchive()
    prior = PREVIOUS/"coverage"
    proof = verify(prior)
    path = ROOT/"fits"/str(seed)
    definition = path/"definition.json"
    ident = dict(source=bank.provenance,native=sha_file(RECORD/"receipt.json"),seed=seed,steps=list(STEPS),
                 arms=list(selected),source_coverage=sha_file(prior/"receipt.json"),
                 code={k:sha_file(ROOT/k) for k in ("fit_conditioned.py","conditioned_model.py","PROTOCOL.md")})
    if not smoke:
        path.mkdir(exist_ok=True,parents=True)
        if not definition.exists():
            write(definition,ident)
        assert read_json(definition) == ident
    all_rows, detail, descriptors, fits = [], [], [], {}
    for fold in range(len(FOLDS)):
        real, calc, targets, match, _, cutoff, *_ = bank.fold(fold)
        basis, proxy = strategy("measured",fold,42,cutoff)
        experts = [load(root/str(fold)/"pair_mse",960) for root in (NATIVE_FITS,HISTORY_FITS)]
        coefs = coefficients(fold)
        size = len(real.data["rows"])
        selected_rows = matched_ids(match,size)
        a = selected_rows["measured"]
        b = [k-size for k in selected_rows["numerical"]]
        r = input_bundle(real,a,archive,basis,proxy,experts,coefs,fold)
        n = input_bundle(calc,b,archive,basis,proxy,experts,coefs)
        inputs = meld(r,n)
        actual = torch.cat((real.data["y"][a],calc.data["y"][b]))
        meta = pd.concat((metadata(real,a,"measured"),metadata(calc,b,"numerical")),ignore_index=True)
        cue = describe(inputs.past,inputs.sound,inputs.movement)
        stats = (cue[0].mean(dim=0), cue[0].std(dim=0,unbiased=False).clamp_min(.05))
        item = prepare(design(inputs,verify=True)["fine_actual"],cue,stats,meta)
        bijection = {old:new for new,old in enumerate(selected_rows["mixed"])}
        order = prior/f"order_{fold}.json"
        assert sha_file(order) == proof["products"][order.name]
        schedule = [[bijection[k] for k in batch] for batch in read_json(order)["mixed"]]
        assert len(schedule) == 480
        if smoke:
            for arm in selected:
                train(None,item,actual,schedule[:5],[],arm,seed,None)
            print("Observed fingerprints and all matched cases passed real-window zero-start and gradient checks",flush=True)
            return
        write(path/f"stats_{fold}.json",dict(center=stats[0].tolist(),scale=stats[1].tolist()))
        rows(descriptors,item,meta,fold,"train")
        seen = set(tensor_keys(real.data["x"][a])+tensor_keys(calc.data["x"][b]))
        held = []
        for panel in targets:
            assert seen.isdisjoint(tensor_keys(panel.data["x"]))
            legal = input_bundle(panel,slice(None),archive,basis,proxy,experts,coefs)
            kind = "measured" if panel.scope.startswith("measured") else "numerical"
            m = metadata(panel,slice(None),kind)
            test = packed(legal,stats,m)
            rows(descriptors,test,m,fold,panel.scope)
            held.append((panel,test))
            records(all_rows,panel,fold,"frozen",0,seed,legal.centers[:,0].cpu())
        for arm in selected:
            run_dir = path/str(fold)/arm
            train(run_dir,item,actual,schedule,held,arm,seed,sha_file(definition))
            fits[f"{fold}/{arm}"] = sha_file(run_dir/"receipt.json")
            for step in STEPS:
                model = restore(run_dir,step)
                for panel,test in held:
                    value, delta = predict(model,test,arm)
                    records(all_rows,panel,fold,arm,step,seed,value.cpu())
                    if step == 480:
                        signed_rows(detail,panel,arm,"source_inverse",fold,seed,step,value.cpu(),delta.cpu())
            print(f"Seed {seed} fold {fold} {arm} complete",flush=True)
    results = with_columns(pd.DataFrame(all_rows))
    key = ["scope","file","boundary","rate","arm","seed","checkpoint"]
    assert not results.duplicated(key+["lead"]).any() and results.groupby(key).lead.nunique().eq(20).all()
    results.to_csv(path/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(detail).to_csv(path/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.concat(descriptors).to_csv(path/"fingerprints.csv.gz",index=False,compression=GZIP)
    save_receipt(path,"receipt.json",definition=sha_file(definition),updates=len(fits)*480,fits=fits,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    cli.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    cli.add_argument("--smoke",action="store_true")
    args = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.seed,args.smoke,tuple(args.arms))
