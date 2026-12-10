"""Fit the same linear innovation map against the resulting 20-frame trajectory."""

from fit_driven import BASE, OUT as TRAINED, ROOT, evaluation_inputs, restore, training_inputs

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from boundary_edges import Fold
from data_band import MatchedWindows
from driven_state import predict
from edge_state import expand
from episode_model import coarse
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
from probe_innovations import ARMS, OUT as PREVIOUS, apply, features, recursive
from probe_transition import OUT as OPERATORS, execute
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

OUT = ROOT/"rollout_fit"


@torch.inference_mode()
def fit(query, kernel, seed, target, meta):
    n,c,t,h,w = query.shape
    weight = query.new_tensor(1/meta.groupby("file").file.transform("size").to_numpy()).sqrt()
    ncoef = 2*c
    gram = query.new_zeros((ncoef,ncoef),dtype=torch.float64)
    response = query.new_zeros(ncoef,dtype=torch.float64)
    eye = torch.eye(2,dtype=query.dtype,device=query.device).reshape(1,1,2,2,1,1)
    for indices in torch.arange(n,device=query.device).split(8):
        count = len(indices)
        legal = seed[indices]
        field = query.new_zeros((count,c,2,2,h,w))
        for step in range(t):
            legal = execute(kernel,legal)
            field = execute(kernel,field.reshape(count*c*2,2,1,h,w)).reshape_as(field)
            injection = query[indices, :, step].reshape(count,c,1,1,h,w)*eye
            field = field+injection
            rows = field.permute(0,3,4,5,1,2).reshape(count,2*h*w,ncoef).double()
            scale = weight[indices].double()
            rows = (rows*scale[:,None,None]).reshape(-1,ncoef)
            wanted = ((target[indices,:,step+1:step+2]-legal)*scale[:,None,None,None,None]).reshape(-1).double()
            gram += rows.mT@rows
            response += rows.mT@wanted
    reg = .002*gram.diag().mean().clamp_min(1e-18)
    coefficient = torch.linalg.solve(gram+reg*torch.eye(ncoef,device=query.device,dtype=gram.dtype),response)
    return coefficient.reshape(c,2).to(query)


@torch.inference_mode()
def audit_basis(kernel,q,seed,fit_coeff):
    kernel,q,seed,fit_coeff = (value.double() for value in (kernel,q,seed,fit_coeff))
    n,c,t,h,w = q.shape
    init = seed.clone()
    expected = recursive(kernel,seed,apply(q,fit_coeff))
    unit = torch.eye(2,dtype=q.dtype,device=q.device).reshape(1,1,2,2,1,1)
    p = q.new_zeros((n,c,2,2,h,w))
    for s in range(t):
        init = execute(kernel,init)
        p = execute(kernel,p.reshape(n*c*2,2,1,h,w)).reshape_as(p)
        p = p+q[:,:,s].reshape(n,c,1,1,h,w)*unit
        influence = torch.einsum("ncaehw,ca->nehw",p,fit_coeff).unsqueeze(2)
        torch.testing.assert_close(init+influence,expected[:,:,s+1:s+2],atol=2e-12,rtol=2e-9)


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    cfg = tuple(map(verify,(COVERAGE,BASIS,EXPERTS,AUX)))
    refs,_ = reference_receipts()
    coeff = weights()
    prior = checked(PREVIOUS,"physical_leads.csv.gz")
    initial_run = TRAINED/"42_240"
    kernels = checked(OPERATORS,"operators.csv").query('arm=="spatial"').sort_values(["output","index"])
    lookup = {k: torch.as_tensor(q.weight.to_numpy(),dtype=torch.float32,device="cuda").view(2,2,3,3)
              for k,q in kernels.groupby(["fold","medium","rate"])}
    source, archive = MatchedWindows(),HiddenArchive()
    raw, estimates, risk = [],[],[]
    for fold in range(len(FOLDS)):
        bank = Fold(fold,source.fold(fold))
        item,y,_,held = batches(bank,archive,fold,*cfg[:3])
        base = FrozenReference(fold,refs)
        short = auxiliary(fold,cfg[3])["forward"]
        packet,meta = training_inputs(bank,fold,archive,item,y,base.replay(item)[1],coeff,short)
        error = coarse(y-packet.anchor)
        initial = restore(initial_run/str(fold)/"driven_recurrent",240)
        _,delta = predict(initial,packet,"driven_recurrent")
        first = coarse(delta[:,:,:1])
        models = {}
        for (medium,rate),rows in meta.groupby(["medium","rate"]):
            ids = rows.index.tolist()
            kernel = lookup[(fold,medium,rate)]
            for arm in ARMS:
                q = features(packet,ids,arm)
                model = fit(q,kernel,first[ids],error[ids],rows)
                audit_basis(kernel,q[:1],first[ids][:1],model)
                models[(medium,rate,arm)] = model
                values = pd.DataFrame(model.cpu().numpy(),columns=["u","v"])
                estimates.append(values.assign(feature=values.index,fold=fold,medium=medium,rate=rate,arm=arm))
                e = error[ids]-recursive(kernel,first[ids],apply(q,model))
                r = error[ids]
                risk.append(rows.assign(arm=arm,coarse_mse=e.square().mean((1,2,3,4)).cpu().numpy(),
                                        reference_coarse_mse=r.square().mean((1,2,3,4)).cpu().numpy()))
        for panel, item, p in held:
            if panel.scope not in SCOPES:
                continue
            expert = p if panel.scope==SCOPES[0] else base.replay(item)[1]
            case,_,rows = evaluation_inputs(panel,item,fold,expert,coeff,archive,short)
            _,correct = predict(initial,case,"driven_recurrent")
            start = coarse(correct[:,:,:1])
            guesses = {arm: torch.empty_like(case.anchor) for arm in ARMS}
            for rate, group in rows.groupby("rate"):
                ids = group.index.tolist()
                medium = group.medium.iloc[0]
                kernel = lookup[(fold,medium,rate)]
                for arm in ARMS:
                    q = features(case,ids,arm)
                    forecast = recursive(kernel,start[ids],apply(q,models[(medium,rate,arm)]))
                    guesses[arm][ids] = case.anchor[ids]+expand(forecast)
            records(raw,panel,fold,BASE,0,42,case.anchor.cpu())
            for name, result in guesses.items():
                assert result.isfinite().all()
                records(raw,panel,fold,f"{name}_rollout_fit",1,42,result.cpu())
        print(f"Fold {fold}: full-window least-squares with three matched legal feature sets.",flush=True)
    forecast = with_columns(pd.DataFrame(raw))
    anchor_parity(forecast,prior,BASE,BASE)
    merged = pd.concat((forecast,prior[prior.arm.ne(BASE)]),ignore_index=True)
    comparisons = [(f"{a}_rollout_fit",b) for a in ARMS for b in
                   (BASE,f"{a}_innovation",f"{a}_residual","driven_recurrent")]
    comparisons.extend(("native_signed_rollout_fit",f"{a}_rollout_fit") for a in ARMS[1:])
    result = fit_scores(merged,comparisons,(1,))
    result.to_csv(OUT/"paired.csv",index=False)
    forecast.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(estimates,ignore_index=True).to_csv(OUT/"coefficients.csv",index=False)
    pd.concat(risk,ignore_index=True).to_csv(OUT/"source_risk.csv.gz",index=False,compression=GZIP)
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),protocol=sha_file(ROOT/"ROLLOUT_PROTOCOL.md"),
                 operator=sha_file(OPERATORS/"receipt.json"),same_features=sha_file(PREVIOUS/"receipt.json"),
                 new_native_denoises=0,new_confirmation_opened=0)
    print(result.query('view=="full" and rate==0 and metric=="mse"')[
        ["scope","arm","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
