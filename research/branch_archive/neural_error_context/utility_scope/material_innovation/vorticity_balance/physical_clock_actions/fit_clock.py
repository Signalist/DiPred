"""Refit the same residual experts on selectively re-indexed legal issued trajectories."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from clock_model import ARMS, ClockExperts, ClockPacket, observed_time, predict, sanity
from conditioned_model import describe,prepare
from data_band import MatchedWindows
from episode_model import UNIT
from fine_query import design
from fit_actual_predictors import input_bundle
from fit_conditioned import PREVIOUS, ROOT as CONDITIONED, STEPS, metadata, monitored_loss, packed
from fit_episode import strategy
from fit_experts import initial, restore as restore_old
from fit_fine_coverage import meld
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt, verify
from fit_joint_risk import HISTORY_FITS,NATIVE_FITS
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
SHELF = ROOT/"fits"


def geometry(data, standard, meta):
    return prepare(design(data)["fine_actual"],describe(data.past,data.sound,data.movement),standard,meta)


def clock_pack(base, interval=None, midpoint=None):
    data = base.fine.data
    dt = .02*data.rates if interval is None else torch.full_like(data.rates,interval)
    time = observed_time(data.past,data.rates,dt)
    return ClockPacket(base,dt,time,midpoint if midpoint is not None else float(time.median()))


def train(root,item,y,order,val,states,arm,seed,definition):
    if root and (root/"receipt.json").exists():
        assert verify(root)["definition"] == definition
        return
    if root:
        root.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    model = ClockExperts(*states).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    trace,development = [],[]
    now = perf_counter()
    for step, ids in enumerate(order,1):
        i = torch.as_tensor(ids,device=y.device)
        result,delta,w = model(item,i,arm)
        e = monitored_loss(result,y[i])
        opt.zero_grad(set_to_none=True)
        (e[0]/UNIT**2).backward()
        grad = nn.utils.clip_grad_norm_(model.parameters(),.8)
        a,b = model.gains.grad.norm(),model.mixer[-1].weight.grad.norm()
        if step==1:
            assert torch.equal(result,item.base.fine.centers[i,0]) and a>0
        if step==2:
            assert b>0
        opt.step()
        metrics = (*e,delta.square().mean(),w.var(),grad,a,b)
        trace.append([step,perf_counter()-now,*torch.stack(metrics).detach().cpu().tolist()])
        if root and step in STEPS:
            torch.save(model.state_dict(),root/f"step{step}.pt")
            for panel, context in val:
                out = predict(model,context,arm)[0]
                res = (out-panel.data["y"]).square().mean((1,3,4)).cpu().numpy()
                m = pd.DataFrame(res).groupby(panel.data["rows"].file.to_numpy()).mean().mean()
                development.append([step,panel.scope,m.mean(),m.iloc[0],m.iloc[:5].mean(),m.iloc[-5:].mean()])
    stat = pd.DataFrame(trace,columns=("step","seconds","mse","first","early5","late5","action_energy","gate_variance",
                                       "gradient","gain_grad","gate_grad"))
    assert np.isfinite(stat.to_numpy()).all()
    if root:
        stat.to_csv(root/"train.csv",index=False)
        pd.DataFrame(development,columns=("step","scope","mse","first","early5","late5")).to_csv(
            root/"validation.csv",index=False)
        save_receipt(root,"receipt.json",definition=definition,seed=seed,arm=arm,updates=len(order),
                     parameters=sum(p.numel() for p in model.parameters()),
                     new_native_denoises=0,new_confirmation_opened=0)


def restore(root,step,states):
    w = root/f"step{step}.pt"
    assert sha_file(w)==read_json(root/"receipt.json")["products"][w.name]
    model = ClockExperts(*states).cuda().eval()
    model.load_state_dict(torch.load(w,map_location="cpu",weights_only=True))
    return model


def run(seed,smoke):
    bank,archive = MatchedWindows(),HiddenArchive()
    prior = PREVIOUS/"coverage"
    basis = CONDITIONED/"fits"/"42"
    old = CONDITIONED/"expert_fits"/"42"
    source,normal = verify(prior),verify(basis)
    output = SHELF/str(seed)
    definition = output/"definition.json"
    filenames = ("fit_clock.py","clock_model.py","CLOCK.md")
    note = dict(code={name:sha_file(ROOT/name) for name in filenames},source=bank.provenance,
                native=sha_file(RECORD/"receipt.json"),coverage=sha_file(prior/"receipt.json"),
                standard=sha_file(basis/"receipt.json"),previous=sha_file(old/"receipt.json"),
                arms=list(ARMS),steps=list(STEPS),seed=seed)
    if not smoke:
        output.mkdir(parents=True,exist_ok=True)
        if not definition.exists():
            write(definition,note)
        assert read_json(definition)==note
    rows,terms,scale_audit,fits = [],[],[],{}
    for fold in range(len(FOLDS)):
        a,b,targets,match,_,cutoff,*_ = bank.fold(fold)
        base,proxy = strategy("measured",fold,42,cutoff)
        experts = [load(path/str(fold)/"pair_mse",960) for path in (NATIVE_FITS,HISTORY_FITS)]
        coeff = coefficients(fold)
        n = len(a.data["rows"])
        roster = matched_ids(match,n)
        m,s = roster["measured"],[k-n for k in roster["numerical"]]
        true_a = input_bundle(a,m,archive,base,proxy,experts,coeff,fold)
        true_b = input_bundle(b,s,archive,base,proxy,experts,coeff)
        data = meld(true_a,true_b)
        y = torch.cat((a.data["y"][m],b.data["y"][s]))
        meta = pd.concat((metadata(a,m,"measured"),metadata(b,s,"numerical")),ignore_index=True)
        stats = basis/f"stats_{fold}.json"
        assert sha_file(stats)==normal["products"][stats.name]
        scales = read_json(stats)
        normalizer = tuple(data.past.new_tensor(scales[k]) for k in ("center","scale"))
        source_pack = clock_pack(geometry(data,normalizer,meta))
        sanity(source_pack)
        states = initial(fold)
        order_file = prior/f"order_{fold}.json"
        assert sha_file(order_file)==source["products"][order_file.name]
        local = {k:i for i,k in enumerate(roster["mixed"])}
        schedule = [[local[i] for i in batch] for batch in read_json(order_file)["mixed"]]
        assert len(schedule)==480
        if smoke:
            archived = old/str(fold)/"expert_aligned"
            existing = restore_old(archived,480,states)
            reissued = restore(archived,480,states)
            i = torch.arange(4,device=y.device)
            anchor = existing(source_pack.base,i,"expert_aligned")[0]
            compatible = reissued(source_pack,i,"legacy_equivalent")[0]
            torch.testing.assert_close(anchor,compatible,atol=2e-6,rtol=1e-5)
            for arm in ARMS:
                train(None,source_pack,y,schedule[:5],[],states,arm,seed,None)
            print("Exact native time-lag, equivalent checkpoint and full-gradient real-data checks passed",flush=True)
            return
        midpoint = source_pack.reference
        write(output/f"clock_{fold}.json",dict(reference_seconds=midpoint,source_examples=len(source_pack)))
        scale_audit.append(meta.assign(fold=fold,scope="train",seconds=source_pack.scale.cpu().numpy()))
        seen = set(tensor_keys(a.data["x"][m])+tensor_keys(b.data["x"][s]))
        hold = []
        for p in targets:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            legal = input_bundle(p,slice(None),archive,base,proxy,experts,coeff)
            medium = "measured" if p.scope.startswith("measured") else "numerical"
            grouped = metadata(p,slice(None),medium)
            target = clock_pack(packed(legal,normalizer,grouped),midpoint=midpoint)
            scale_audit.append(grouped.assign(fold=fold,scope=p.scope,seconds=target.scale.cpu().numpy()))
            hold.append((p,target))
            records(rows,p,fold,"frozen",0,seed,legal.centers[:,0].cpu())
        for arm in ARMS:
            loc = output/str(fold)/arm
            train(loc,source_pack,y,schedule,hold,states,arm,seed,sha_file(definition))
            fits[f"{fold}/{arm}"] = sha_file(loc/"receipt.json")
            for step in STEPS:
                model = restore(loc,step,states)
                for p,test in hold:
                    field,delta,_ = predict(model,test,arm)
                    records(rows,p,fold,arm,step,seed,field.cpu())
                    if step==480:
                        signed_rows(terms,p,arm,"source_inverse",fold,seed,step,field.cpu(),delta.cpu())
            print(f"Seed {seed} fold {fold} {arm} complete",flush=True)
    raw = with_columns(pd.DataFrame(rows))
    key = ["scope","file","boundary","rate","arm","seed","checkpoint"]
    assert not raw.duplicated(key+["lead"]).any() and raw.groupby(key).lead.nunique().eq(20).all()
    raw.to_csv(output/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(terms).to_csv(output/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.concat(scale_audit).to_csv(output/"window_seconds.csv.gz",index=False,compression=GZIP)
    save_receipt(output,"receipt.json",definition=sha_file(definition),updates=480*len(fits),fits=fits,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    args = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run(args.seed,args.smoke)
