"""Retrain an identical readout with its mean mode removed throughout optimization."""

from fit_driven import BASE, OUT, ROOT, evaluation_inputs, losses, training_inputs

from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from boundary_edges import Fold
from data_band import MatchedWindows
from driven_state import DrivenState, predict
from episode_model import UNIT
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import HiddenArchive
from physical_fields import SCOPES
from physical_scores import fit_scores
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

RUN = ROOT/"dynamic_only"
MODES = ("driven_recurrent","matched_parallel")
END = 240


class DynamicDriven(DrivenState):
    def forward(self, data, ids, arm, **kwargs):
        _, delta, state, gate = super().forward(data, ids, arm, **kwargs)
        delta = delta-delta.mean(2,keepdim=True)
        return data.anchor[ids]+delta,delta,state,gate


def fit(path, data, truth, order, held, arm, binding):
    if (path/"receipt.json").exists():
        assert verify(path)["binding"] == binding
        return
    path.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(42)
    model = DynamicDriven().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    trace, validations = [], []
    start = perf_counter()
    for step, row in enumerate(order,1):
        ids = torch.as_tensor(row,device=truth.device)
        estimate,d,z,gate = model(data,ids,arm)
        m = losses(estimate,truth[ids])
        opt.zero_grad(set_to_none=True)
        (m[0]/UNIT**2).backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),.8)
        h = model.decoder[-1].weight.grad.norm()
        s = model.transition.weight.grad.norm()
        q = model.query[0].weight.grad.norm()
        if step==1:
            assert torch.equal(estimate,data.anchor[ids]) and bool(h>0)
        if step==2:
            assert bool(min(s,q)>0)
        opt.step()
        trace.append([step,perf_counter()-start,*torch.stack(
            (*m, d.square().mean(), d.mean(2).abs().max(), z.var(unbiased=False),
             gate.mean(), norm, h, s, q)).detach().cpu().tolist()])
        if step in (120,END):
            torch.save(model.state_dict(),path/f"step{step}.pt")
        if step%40==0:
            for panel, view in held:
                prediction = predict(model,view,arm)[0]
                parts = (prediction-panel.data["y"]).square().mean((1,3,4)).cpu().numpy()
                mse = pd.DataFrame(parts).groupby(panel.data["rows"].file.to_numpy()).mean().mean()
                validations.append((step,panel.scope,mse.mean(),mse.iloc[0],mse.iloc[:5].mean(),mse.iloc[-5:].mean()))
    names = ["mse","first","early5","late5"]
    columns = ["step","seconds",*names,"energy","mean_defect","state_variance","gate",
               "gradient","head_grad","update_grad","query_grad"]
    frame = pd.DataFrame(trace,columns=columns)
    assert np.isfinite(trace).all() and frame.mean_defect.max()<1e-7
    frame.to_csv(path/"train.csv",index=False)
    pd.DataFrame(validations,columns=["step","scope",*names]).to_csv(path/"validation.csv",index=False)
    save_receipt(path,"receipt.json",binding=binding,mode=arm,parameters=sum(p.numel() for p in model.parameters()),
                 updates=len(order),new_native_denoises=0)


def load(path, checkpoint):
    weight = path/f"step{checkpoint}.pt"
    assert sha_file(weight)==verify(path)["products"][weight.name]
    model = DynamicDriven().cuda().eval()
    model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
    return model


def run():
    RUN.mkdir(exist_ok=True)
    prior = OUT/"42_240"
    published = checked(prior,"physical_leads.csv.gz")
    draws = checked(prior,"draws.csv.gz")
    cfg = tuple(map(verify,(COVERAGE,BASIS,EXPERTS,AUX)))
    bank, archive = MatchedWindows(),HiddenArchive()
    frozen,_ = reference_receipts()
    mixture = weights()
    parent = sha_file(prior/"receipt.json")
    binding = dict(parent=parent, model=sha_file(ROOT/"driven_state.py"),code=sha_file(__file__),
                   protocol=sha_file(ROOT/"DYNAMIC_PROTOCOL.md"))
    raw, fits = [],{}
    for fold in range(len(FOLDS)):
        view = Fold(fold,bank.fold(fold))
        features,target,order,held = batches(view,archive,fold,*cfg[:3])
        base = FrozenReference(fold,frozen)
        short = auxiliary(fold,cfg[3])["forward"]
        source,_ = training_inputs(view,fold,archive,features,target,base.replay(features)[1],mixture,short)
        use = order[:END]
        np.testing.assert_array_equal(np.asarray(use).flatten(),draws[draws.fold.eq(fold)].slot)
        inputs = []
        for panel,item,p in held:
            if panel.scope not in SCOPES:
                continue
            expert = p if panel.scope==SCOPES[0] else base.replay(item)[1]
            legal,_,_ = evaluation_inputs(panel,item,fold,expert,mixture,archive,short)
            records(raw,panel,fold,BASE,0,42,legal.anchor.cpu())
            inputs.append((panel,legal))
        for arm in MODES:
            path = RUN/str(fold)/arm
            fit(path,source,target,use,inputs,arm,binding)
            fits[f"{fold}/{arm}"] = sha_file(path/"receipt.json")
            for checkpoint in (120,END):
                net = load(path,checkpoint)
                for panel,legal in inputs:
                    result = predict(net,legal,arm)[0]
                    records(raw,panel,fold,f"{arm}_dynamic",checkpoint,42,result.cpu())
        print(f"Fold {fold}: two zero-mean retrains on identical source draws.",flush=True)
    physical = with_columns(pd.DataFrame(raw))
    anchor_parity(physical,published,BASE,BASE)
    physical.to_csv(RUN/"physical_leads.csv.gz",index=False,compression=GZIP)
    rows = pd.concat((physical,published[published.arm.isin(MODES)]),ignore_index=True)
    comparisons = [(a+"_dynamic",ref) for a in MODES for ref in (a,BASE)]
    comparisons.append((MODES[0]+"_dynamic",MODES[1]+"_dynamic"))
    result = fit_scores(rows,comparisons,(120,END))
    result.to_csv(RUN/"paired.csv",index=False)
    save_receipt(RUN,"receipt.json",binding=binding,fits=fits,updates=len(fits)*END,
                 new_native_denoises=0,new_confirmation_opened=0)
    print(result.query('view=="full" and rate==0 and checkpoint==240 and metric in ["mse","dynamic","first"]')[
        ["scope","arm","reference","metric","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
