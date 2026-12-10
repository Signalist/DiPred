"""Test a free vector outside the actual local span of three genuine forecasters."""

from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from actual_transfer_model import ActualPredictorReadout, index_tensor, ALTERNATIVES
from data_band import MatchedWindows
from episode_model import UNIT
from fit_actual_predictors import ROOT as PARENT, input_bundle, paired_program
from fit_episode import strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt, verify
from fit_joint_risk import DUAL_RUN, HISTORY_FITS, NATIVE_FITS, ORDER
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import load
from fit_residual_coordinates import DEPENDENCY, coefficients
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure
from two_forecast_operator import orthogonal

ROOT = PARENT/"two_directions"
ARMS = ("inverse_span","native_span","native_span_motion","native_span_shift","native_pool_free")
STEPS = (240,480)
VIEWS = (*ALTERNATIVES,"held_direct")


def project(vector, d1, d2):
    u = orthogonal(d2,d1)
    return orthogonal(orthogonal(vector,d1),u)


def issued(model,data,ix,center,arm):
    base_arm = "pooled_motion" if arm=="native_span_motion" else "pooled_free"
    q,s,r,v,d = data.reading(ix,center,base_arm)
    _, correction,z = model(q,s,r,v,d,base_arm)
    if arm!="native_pool_free":
        a = data.native[ix]-data.centers[ix,1]
        if arm=="native_span_shift":
            a,d = a.roll(16,dims=-1),d.roll(16,dims=-1)
        correction = project(correction,d,a)
    return v+correction,correction,z


@torch.inference_mode()
def predict(model,data,center,arm):
    all_ = [issued(model,data,ix.to(data.native.device),center,arm)[:2]
            for ix in torch.arange(len(data)).split(8)]
    return tuple(torch.cat([p[j] for p in all_]) for j in range(2))


def train(path,data,y,program,hold,arm,identity):
    if (path/"receipt.json").exists():
        assert verify(path)["definition"]==identity
        return
    path.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(42)
    model = ActualPredictorReadout().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    start = perf_counter()
    trace, valid = [], []
    for t,(ids,mix,_) in enumerate(program,1):
        ix = index_tensor(ids,y.device)
        center = torch.zeros_like(ix) if arm=="inverse_span" else index_tensor(mix,y.device)+1
        out,delta,state = issued(model,data,ix,center,arm)
        e = (out-y[ix]).square()
        opt.zero_grad(set_to_none=True)
        (e.mean()/UNIT**2).backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(),.8)
        grow = [v.weight.grad.norm() for v in (model.query[0],model.past[0],model.readout)]
        if t==1:
            assert torch.equal(out,data.centers[ix,center]) and grow[-1]>0
        if t==2:
            assert min(grow)>0
        opt.step()
        vals = (e.mean(),e[:,:,0].mean(),e[:,:,:5].mean(),e[:,:,-5:].mean(),delta.square().mean(),
                state.var(),norm,*grow)
        trace.append([t,perf_counter()-start,*torch.stack(vals).detach().cpu().tolist()])
        if t in STEPS:
            torch.save(model.state_dict(),path/f"step{t}.pt")
            for p,x in hold:
                point = predict(model,x,0,arm)[0]
                scores = (point-p.data["y"]).square().mean((1,3,4)).cpu().numpy()
                w = pd.DataFrame(scores).groupby(p.data["rows"].file.to_numpy()).mean().mean()
                valid.append([t,p.scope,w.mean(),w.iloc[0],w.iloc[:5].mean(),w.iloc[-5:].mean()])
    stats = pd.DataFrame(trace,columns=("step","seconds","mse","first","early5","late5","action_energy",
                                      "state_variance","gradient","query_grad","support_grad","head_grad"))
    assert np.isfinite(stats.to_numpy()).all()
    stats.to_csv(path/"train.csv",index=False)
    pd.DataFrame(valid,columns=("step","scope","mse","first","early5","late5")).to_csv(path/"validation.csv",index=False)
    save_receipt(path,"receipt.json",definition=identity,arm=arm,updates=len(program),
                 parameters=sum(p.numel() for p in model.parameters()),new_native_denoises=0,new_confirmation_opened=0)


def restore(path,k):
    w = path/f"step{k}.pt"
    assert sha_file(w)==read_json(path/"receipt.json")["products"][w.name]
    net = ActualPredictorReadout().cuda().eval()
    net.load_state_dict(torch.load(w,map_location="cpu",weights_only=True))
    return net


def run():
    bank,archive = MatchedWindows(),HiddenArchive()
    root = ROOT/"42_480"
    root.mkdir(exist_ok=True,parents=True)
    config = root/"definition.json"
    files = ("PREDICTOR_SPAN.md","fit_predictor_span.py","fit_actual_predictors.py","actual_transfer_model.py")
    ident = dict(code={v:sha_file(PARENT/v) for v in files},native=sha_file(RECORD/"receipt.json"),
                 source=bank.provenance,frames=list(VIEWS),arms=list(ARMS),seed=42,budget=480,
                 experts={str(x.relative_to(PARENT.parent)):sha_file(x/"receipt.json")
                          for x in (ORDER,DUAL_RUN,DEPENDENCY,NATIVE_FITS,HISTORY_FITS)})
    if not config.exists():
        write(config,ident)
    assert read_json(config)==ident
    rows = {k:[] for k in VIEWS}
    terms, fits = [], {}
    for fold in range(len(FOLDS)):
        a,_,panels,match,_,cutoff,*_ = bank.fold(fold)
        base,proxy = strategy("measured",fold,42,cutoff)
        experts = [load(p/str(fold)/"pair_mse",960) for p in (NATIVE_FITS,HISTORY_FITS)]
        coeff = coefficients(fold)
        ids = matched_ids(match,len(a.data["rows"]))["measured"]
        source = input_bundle(a,ids,archive,base,proxy,experts,coeff,fold)
        y = a.data["y"][ids]
        d = source.direction[:2].double()
        n = (source.native[:2]-source.centers[:2,1]).double()
        truth = [project(y[:2].double()-source.centers[:2,k].double(),d,n) for k in (0,1,2,3)]
        for same in truth[1:]:
            torch.testing.assert_close(truth[0],same,rtol=3e-5,atol=2e-7)
        order = read_json(ORDER/str(fold)/"direct_moment"/"order.json")
        program = paired_program(a.data["rows"].iloc[ids],order)
        seen = set(tensor_keys(a.data["x"][ids]))
        held = []
        for p in panels:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            targets = input_bundle(p,slice(None),archive,base,proxy,experts,coeff)
            targets = replace(targets,centers=torch.cat((targets.centers,p.direct.unsqueeze(1)),dim=1))
            held.append((p,targets))
            for j,k in enumerate(VIEWS):
                records(rows[k],p,fold,"frozen",0,42,targets.centers[:,j].cpu())
        for arm in ARMS:
            path = root/str(fold)/arm
            train(path,source,y,program,held,arm,sha_file(config))
            fits[f"{fold}/{arm}"] = sha_file(path/"receipt.json")
            for step in STEPS:
                model = restore(path,step)
                use = (0,) if step!=480 else range(len(VIEWS))
                for p,t in held:
                    for j in use:
                        point,delta = predict(model,t,j,arm)
                        records(rows[VIEWS[j]],p,fold,arm,step,42,point.cpu())
                        if step==480:
                            signed_rows(terms,p,arm,VIEWS[j],fold,42,step,point.cpu(),delta.cpu())
            print(f"Fold {fold} {arm}: exact-span training complete.",flush=True)
    ids = ["scope","file","boundary","rate","arm","checkpoint","seed"]
    for name,items in rows.items():
        table = with_columns(pd.DataFrame(items))
        assert not table.duplicated(ids+["lead"]).any() and table.groupby(ids).lead.nunique().eq(20).all()
        table.to_csv(root/f"{name}_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(terms).to_csv(root/"signed_utility.csv.gz",index=False,compression=GZIP)
    save_receipt(root,"receipt.json",definition=sha_file(config),fits=fits,updates=480*len(fits),
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run()
