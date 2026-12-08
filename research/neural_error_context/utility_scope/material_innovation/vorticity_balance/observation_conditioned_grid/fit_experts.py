"""Fine-tune a lawful mixture of source-trained direct residual heads."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from conditioned_model import describe, prepare
from data_band import MatchedWindows
from episode_model import UNIT
from experts_model import ARMS, ResidualExperts, predict
from fine_query import design
from fit_actual_predictors import input_bundle
from fit_conditioned import PREVIOUS, ROOT, STEPS, metadata, monitored_loss, packed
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

SHELF = ROOT/"expert_fits"


def initial(fold):
    roots = PREVIOUS/"coverage"
    proof = read_json(roots/"receipt.json")
    saved = []
    for arm in ("source_measured","source_numerical"):
        path = roots/str(fold)/arm
        assert sha_file(path/"receipt.json") == proof["fits"][f"{fold}/{arm}"]
        w = path/"step480.pt"
        assert sha_file(w) == read_json(path/"receipt.json")["products"][w.name]
        saved.append(torch.load(w,map_location="cpu",weights_only=True))
    return saved


def train(path, item, target, batches, held, seed, arm, states, identity):
    if path and (path/"receipt.json").exists():
        assert verify(path)["definition"] == identity
        return
    if path:
        path.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    model = ResidualExperts(*states,freeze=arm=="expert_frozen").cuda()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params,lr=.00065,weight_decay=.001)
    start = perf_counter()
    trace,valid = [],[]
    for step,ids in enumerate(batches,1):
        i = torch.as_tensor(ids,device=target.device)
        value,delta,weights = model(item,i,arm)
        err = monitored_loss(value,target[i])
        opt.zero_grad(set_to_none=True)
        (err[0]/UNIT**2).backward()
        norm = nn.utils.clip_grad_norm_(params,.8)
        gain_grad = model.gains.grad.norm()
        gate_grad = model.mixer[-1].weight.grad.norm()
        if step == 1:
            assert torch.equal(value,item.fine.centers[i,0]) and gain_grad > 0
        if step == 2:
            assert gate_grad > 0
        opt.step()
        gain = 1.5*(5*model.gains).tanh()
        stats = (*err,delta.square().mean(),weights.var(),norm,gain_grad,gate_grad,gain[0],gain[1])
        trace.append([step,perf_counter()-start,*torch.stack(stats).detach().cpu().tolist()])
        if path and step in STEPS:
            torch.save(model.state_dict(),path/f"step{step}.pt")
            for panel, pack in held:
                q = predict(model,pack,arm)[0]
                error = (q-panel.data["y"]).square().mean((1,3,4)).cpu().numpy()
                m = pd.DataFrame(error).groupby(panel.data["rows"].file.to_numpy()).mean().mean()
                valid.append([step,panel.scope,m.mean(),m.iloc[0],m.iloc[:5].mean(),m.iloc[-5:].mean()])
    stats = pd.DataFrame(trace,columns=("step","seconds","mse","first","early5","late5","action_energy",
                                       "gate_variance","gradient","gain_grad","gate_grad","measured_gain","numerical_gain"))
    assert np.isfinite(stats.to_numpy()).all()
    if path:
        stats.to_csv(path/"train.csv",index=False)
        pd.DataFrame(valid,columns=("step","scope","mse","first","early5","late5")).to_csv(
            path/"validation.csv",index=False)
        save_receipt(path,"receipt.json",definition=identity,seed=seed,arm=arm,updates=len(batches),
                     parameters=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in params),
                     new_native_denoises=0,new_confirmation_opened=0)


def restore(path, step, states):
    w = path/f"step{step}.pt"
    assert read_json(path/"receipt.json")["products"][w.name] == sha_file(w)
    network = ResidualExperts(*states).cuda().eval()
    network.load_state_dict(torch.load(w,map_location="cpu",weights_only=True))
    return network


def run(seed,smoke,arms):
    bank,archive = MatchedWindows(),HiddenArchive()
    previous = PREVIOUS/"coverage"
    prior = verify(previous)
    reference = ROOT/"fits"/"42"
    baseline = verify(reference)
    path = SHELF/str(seed)
    definition = path/"definition.json"
    names = ("EXPERTS.md","fit_experts.py","experts_model.py","conditioned_model.py","fit_conditioned.py")
    definition_content = dict(source=bank.provenance,native=sha_file(RECORD/"receipt.json"),seed=seed,
                              arms=list(arms),steps=list(STEPS),
                              source_coverage=sha_file(previous/"receipt.json"),base=sha_file(reference/"receipt.json"),
                              code={name:sha_file(ROOT/name) for name in names})
    if not smoke:
        path.mkdir(parents=True,exist_ok=True)
        if not definition.exists():
            write(definition,definition_content)
        assert read_json(definition) == definition_content
    output,utility,gates,fits = [],[],[],{}
    for fold in range(len(FOLDS)):
        real,calc,targets,match,_,cutoff,*_ = bank.fold(fold)
        base,proxy = strategy("measured",fold,42,cutoff)
        component = [load(folder/str(fold)/"pair_mse",960) for folder in (NATIVE_FITS,HISTORY_FITS)]
        coeff = coefficients(fold)
        k = len(real.data["rows"])
        slots = matched_ids(match,k)
        a,b = slots["measured"],[j-k for j in slots["numerical"]]
        data = meld(input_bundle(real,a,archive,base,proxy,component,coeff,fold),
                    input_bundle(calc,b,archive,base,proxy,component,coeff))
        meta = pd.concat((metadata(real,a,"measured"),metadata(calc,b,"numerical")),ignore_index=True)
        truth = torch.cat((real.data["y"][a],calc.data["y"][b]))
        p = reference/f"stats_{fold}.json"
        assert sha_file(p) == baseline["products"][p.name]
        stats = read_json(p)
        scale = data.past.new_tensor(stats["center"]),data.past.new_tensor(stats["scale"])
        item = prepare(design(data)["fine_actual"],describe(data.past,data.sound,data.movement),scale,meta)
        order = previous/f"order_{fold}.json"
        assert sha_file(order) == prior["products"][order.name]
        lookup = {val:i for i,val in enumerate(slots["mixed"])}
        batches = [[lookup[j] for j in row] for row in read_json(order)["mixed"]]
        states = initial(fold)
        if smoke:
            for arm in arms:
                train(None,item,truth,batches[:6],[],seed,arm,states,None)
            print("Warm expert branches passed exact V initialization and live gate checks",flush=True)
            return
        seen = set(tensor_keys(real.data["x"][a])+tensor_keys(calc.data["x"][b]))
        held = []
        for panel in targets:
            assert seen.isdisjoint(tensor_keys(panel.data["x"]))
            category = "measured" if panel.scope.startswith("measured") else "numerical"
            legal = input_bundle(panel,slice(None),archive,base,proxy,component,coeff)
            held.append((panel,packed(legal,scale,metadata(panel,slice(None),category))))
            records(output,panel,fold,"frozen",0,seed,legal.centers[:,0].cpu())
        for arm in arms:
            folder = path/str(fold)/arm
            train(folder,item,truth,batches,held,seed,arm,states,sha_file(definition))
            fits[f"{fold}/{arm}"] = sha_file(folder/"receipt.json")
            for step in STEPS:
                model = restore(folder,step,states)
                for panel,context in held:
                    value,delta,g = predict(model,context,arm)
                    records(output,panel,fold,arm,step,seed,value.cpu())
                    if step == 480:
                        signed_rows(utility,panel,arm,"source_inverse",fold,seed,step,value.cpu(),delta.cpu())
                        keys = panel.data["rows"][["file","group","boundary","rate"]].reset_index(drop=True)
                        weights = pd.DataFrame(g.cpu().numpy(),columns=[f"lead_{j}" for j in range(1,21)])
                        gates.append(pd.concat((keys,weights),axis=1).assign(fold=fold,seed=seed,scope=panel.scope,arm=arm))
            print(f"Seed {seed} fold {fold} {arm} complete",flush=True)
    frame = with_columns(pd.DataFrame(output))
    keys = ["scope","file","boundary","rate","arm","seed","checkpoint"]
    assert not frame.duplicated(keys+["lead"]).any() and frame.groupby(keys).lead.nunique().eq(20).all()
    frame.to_csv(path/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(path/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.concat(gates).to_csv(path/"gate_values.csv.gz",index=False,compression=GZIP)
    save_receipt(path,"receipt.json",definition=sha_file(definition),fits=fits,updates=480*len(fits),
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    cli.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    args = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.seed,args.smoke,tuple(args.arms))
