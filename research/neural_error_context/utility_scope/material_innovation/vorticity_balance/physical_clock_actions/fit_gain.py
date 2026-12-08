"""Evaluate learned and source-fit gain with the same issued residual directions."""

import argparse
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file,write
from data_band import MatchedWindows
from episode_model import UNIT
from fit_actual_predictors import input_bundle
from fit_clock import ROOT, geometry
from fit_conditioned import PREVIOUS,ROOT as CONDITIONED,STEPS,metadata,monitored_loss
from fit_episode import strategy
from fit_experts import initial,predict as expert_predict,restore as restore_expert
from fit_fine_coverage import meld
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt,verify
from fit_joint_risk import HISTORY_FITS,NATIVE_FITS
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import load
from fit_residual_coordinates import coefficients
from gain_model import ARMS,GainHead,features,normalized
from hidden_cache import HiddenArchive,RECORD,tensor_keys
from medium_matching import matched_ids
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

OUTPUT = ROOT/"gain_fits"


@torch.inference_mode()
def forecast(model,packet,arm):
    i = torch.arange(len(packet),device=packet.anchor.device)
    parts = [model(packet,idx,arm) for idx in i.split(16)]
    return tuple(torch.cat(x) for x in zip(*parts))


def fit(path,pack,y,schedule,held,arm,seed,identity):
    if path and (path/"receipt.json").exists():
        assert verify(path)["definition"]==identity
        return
    if path:
        path.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    model = GainHead().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.0012,weight_decay=.001)
    traces, val = [],[]
    start = perf_counter()
    for step,ids in enumerate(schedule,1):
        i = torch.as_tensor(ids,device=y.device)
        point,d,gain = model(pack,i,arm)
        loss = monitored_loss(point,y[i])
        opt.zero_grad(set_to_none=True)
        (loss[0]/UNIT**2).backward()
        grad = nn.utils.clip_grad_norm_(model.parameters(),.8)
        f = model.feature[0].weight.grad.norm()
        h = model.feature[-1].weight.grad.norm()
        if step==1:
            assert torch.equal(point,pack.anchor[i]+pack.action[i]) and h>0
        if step==2:
            assert f>0
        opt.step()
        items = (*loss,d.square().mean(),gain.mean(),gain.var(),grad,f,h)
        traces.append([step,perf_counter()-start,*torch.stack(items).detach().cpu().tolist()])
        if path and step in STEPS:
            torch.save(model.state_dict(),path/f"step{step}.pt")
            for panel,inputs in held:
                out = forecast(model,inputs,arm)[0]
                e = (out-panel.data["y"]).square().mean((1,3,4)).cpu().numpy()
                m = pd.DataFrame(e).groupby(panel.data["rows"].file.to_numpy()).mean().mean()
                val.append([step,panel.scope,m.mean(),m.iloc[0],m.iloc[:5].mean(),m.iloc[-5:].mean()])
    frame = pd.DataFrame(traces,columns=("step","seconds","mse","first","early5","late5","action_energy",
                                        "mean_gain","gain_variance","gradient","feature_grad","head_grad"))
    assert np.isfinite(frame.to_numpy()).all()
    if path:
        frame.to_csv(path/"train.csv",index=False)
        pd.DataFrame(val,columns=("step","scope","mse","first","early5","late5")).to_csv(path/"validation.csv",index=False)
        save_receipt(path,"receipt.json",definition=identity,arm=arm,seed=seed,updates=len(schedule),
                     parameters=sum(p.numel() for p in model.parameters()),
                     new_native_denoises=0,new_confirmation_opened=0)


def restore(path,step):
    file = path/f"step{step}.pt"
    assert read_json(path/"receipt.json")["products"][file.name]==sha_file(file)
    model = GainHead().cuda().eval()
    model.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
    return model


@torch.inference_mode()
def scalars(meta,e,d,rates):
    weight = d.new_tensor(meta.groupby(["medium","file","rate"]).boundary.transform("count").rdiv(1.).to_numpy())
    p = (e*d).mean(dim=(1,3,4))*weight[:,None]
    q = d.square().mean(dim=(1,3,4))*weight[:,None]
    # Count each original input once after collapsing its windows.
    both = (p.sum()/q.sum().clamp_min(1e-12)).clamp(0,2)
    table = {int(r): (p[rates==r].sum(0)/q[rates==r].sum(0).clamp_min(1e-12)).clamp(0,2) for r in (1,2)}
    return dict(scale=float(both),by_rate={str(k):v.tolist() for k,v in table.items()})


def static(point,action,r,book):
    alpha = point.new_tensor([book["by_rate"][str(int(k))] for k in r])
    return {
        "frozen_scalar":point+action*book["scale"],
        "frozen_lead_gain":point+action*alpha[:,None,:,None,None],
    }


def run(seed,smoke):
    bank,archive = MatchedWindows(),HiddenArchive()
    old = CONDITIONED/"expert_fits"/"42"
    basis = CONDITIONED/"fits"/"42"
    source = PREVIOUS/"coverage"
    prior,normal = verify(source),verify(basis)
    frozen = verify(old)
    output = OUTPUT/str(seed)
    definition = output/"definition.json"
    names = ("GAIN.md","gain_model.py","fit_gain.py","clock_model.py","fit_clock.py")
    ident = dict(source=bank.provenance,native=sha_file(RECORD/"receipt.json"),seed=seed,arms=list(ARMS),
                 code={name:sha_file(ROOT/name) for name in names},coverage=sha_file(source/"receipt.json"),
                 baseline=sha_file(old/"receipt.json"),standard=sha_file(basis/"receipt.json"),steps=list(STEPS))
    if not smoke:
        output.mkdir(parents=True,exist_ok=True)
        if not definition.exists():
            write(definition,ident)
        assert read_json(definition)==ident
    raw,utility,gains,fits = [],[],[],{}
    for fold in range(len(FOLDS)):
        a,b,panels,match,_,cutoff,*_ = bank.fold(fold)
        base,proxy = strategy("measured",fold,42,cutoff)
        experts = [load(run/str(fold)/"pair_mse",960) for run in (NATIVE_FITS,HISTORY_FITS)]
        coeff = coefficients(fold)
        n = len(a.data["rows"])
        ids = matched_ids(match,n)
        i,j = ids["measured"],[k-n for k in ids["numerical"]]
        data = meld(input_bundle(a,i,archive,base,proxy,experts,coeff,fold),
                    input_bundle(b,j,archive,base,proxy,experts,coeff))
        y = torch.cat((a.data["y"][i],b.data["y"][j]))
        meta = pd.concat((metadata(a,i,"measured"),metadata(b,j,"numerical")),ignore_index=True)
        stats_path = basis/f"stats_{fold}.json"
        assert sha_file(stats_path)==normal["products"][stats_path.name]
        stats = read_json(stats_path)
        standard = tuple(data.past.new_tensor(stats[k]) for k in ("center","scale"))
        expert_path = old/str(fold)/"expert_aligned"
        assert sha_file(expert_path/"receipt.json")==frozen["fits"][f"{fold}/expert_aligned"]
        expert = restore_expert(expert_path,480,initial(fold))
        _,original,_ = expert_predict(expert,geometry(data,standard,meta),"expert_aligned")
        # Release the complete fine-grid latent state before forming the scalar training inputs.
        book = scalars(meta,y-data.centers[:,0],original,data.rates)
        variables = features(data,original)
        join = torch.cat(variables[:2],dim=2)
        center,scale = join.mean((0,1)),join.std((0,1),unbiased=False).clamp_min(.05)
        train = normalized(data.centers[:,0],original,variables,center,scale)
        schedule_paths = source/f"order_{fold}.json"
        assert sha_file(schedule_paths)==prior["products"][schedule_paths.name]
        local = {k:l for l,k in enumerate(ids["mixed"])}
        schedule = [[local[k] for k in batch] for batch in read_json(schedule_paths)["mixed"]]
        if smoke:
            for arm in ARMS:
                fit(None,train,y,schedule[:5],[],arm,seed,None)
            print("Physical gain fit verified exact issued initialization and live neural gradients",flush=True)
            return
        write(output/f"calibration_{fold}.json",dict(**book,center=center.tolist(),scale_vector=scale.tolist()))
        seen = set(tensor_keys(a.data["x"][i])+tensor_keys(b.data["x"][j]))
        held = []
        for p in panels:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            legal = input_bundle(p,slice(None),archive,base,proxy,experts,coeff)
            group = metadata(p,slice(None),"measured" if p.scope.startswith("measured") else "numerical")
            prediction,action,_ = expert_predict(expert,geometry(legal,standard,group),"expert_aligned")
            item = normalized(legal.centers[:,0],action,features(legal,action),center,scale)
            held.append((p,item))
            refs = static(item.anchor,item.action,legal.rates,book)
            refs.update(frozen=item.anchor,issued=prediction)
            for key,value in refs.items():
                records(raw,p,fold,key,0,seed,value.cpu())
        for arm in ARMS:
            loc = output/str(fold)/arm
            fit(loc,train,y,schedule,held,arm,seed,sha_file(definition))
            fits[f"{fold}/{arm}"] = sha_file(loc/"receipt.json")
            for step in STEPS:
                model = restore(loc,step)
                for p,test in held:
                    point,d,z = forecast(model,test,arm)
                    records(raw,p,fold,arm,step,seed,point.cpu())
                    if step==480:
                        signed_rows(utility,p,arm,"source_inverse",fold,seed,step,point.cpu(),d.cpu())
                        rows = p.data["rows"][["file","group","rate","boundary"]].reset_index(drop=True)
                        gain = pd.DataFrame(z.cpu().numpy(),columns=[f"lead_{k}" for k in range(1,21)])
                        gains.append(pd.concat((rows,gain),axis=1).assign(scope=p.scope,arm=arm,fold=fold,seed=seed))
            print(f"Seed {seed} fold {fold} {arm} complete",flush=True)
    frame = with_columns(pd.DataFrame(raw))
    key = ["scope","file","boundary","rate","arm","seed","checkpoint"]
    assert not frame.duplicated(key+["lead"]).any() and frame.groupby(key).lead.nunique().eq(20).all()
    frame.to_csv(output/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(output/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.concat(gains).to_csv(output/"gain_values.csv.gz",index=False,compression=GZIP)
    save_receipt(output,"receipt.json",definition=sha_file(definition),updates=480*len(fits),fits=fits,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    cli.add_argument("--smoke",action="store_true")
    args = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run(args.seed,args.smoke)
