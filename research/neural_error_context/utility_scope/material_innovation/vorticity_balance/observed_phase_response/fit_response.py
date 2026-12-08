"""Fit actual 20-frame predictors using matched auxiliary-response inputs."""

from fit_driven import BASE, OUT as DRIVEN, evaluation_inputs, training_inputs

import argparse
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from boundary_edges import Fold
from data_band import MatchedWindows
from driven_state import predict
from episode_model import UNIT
from fit_age_probe import source_observation
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_edges import MONITOR, OUT as EDGE, losses, source_records
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import RECORD, HiddenArchive
from phase_response import future_response
from physical_fields import SCOPES
from physical_scores import fit_scores
from probe_response import OUT as PROBE, ROOT
from response_head import ARMS, ResponseHead, prepare
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

STEPS = (120,240)
SEED = 42


@torch.inference_mode()
def audit_legal_queries(short,x,point,rate):
    lead = 11
    shifted = point.clone()
    shifted[:,:,lead:] += .17
    actual = future_response(short,x,point,rate)
    changed = future_response(short,x,shifted,rate)
    for a,b in zip(actual,changed):
        torch.testing.assert_close(a[:,:,:lead+1],b[:,:,:lead+1],rtol=0,atol=0)
    assert any(not torch.equal(a[:,:,lead+2:],b[:,:,lead+2:]) for a,b in zip(actual,changed))


def fit(folder,data,target,draws,held,arm,checkpoints,identity):
    folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(SEED)
    model = ResponseHead().cuda()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    monitor,validation = [],[]
    timer = perf_counter()
    for step,selected in enumerate(draws,1):
        ids = torch.as_tensor(selected,device=target.device)
        point,action,state,attention = model(data,ids,arm)
        error = losses(point,target[ids])
        optimizer.zero_grad(set_to_none=True)
        (error[0]/UNIT**2).backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(),.8)
        stages = (model.decoder[-1],model.query[0],model.key,model.value[0])
        grads = [v.weight.grad.norm() for v in stages]
        if step==1:
            assert torch.equal(point,data.anchor[ids]) and grads[0]>0
        if step==2:
            assert min(grads)>0
        optimizer.step()
        entropy = -(attention.clamp_min(1e-12).log()*attention).sum(2).mean()
        values = (*error,action.square().mean(),state.var(unbiased=False),entropy,grad,*grads)
        monitor.append([step,perf_counter()-timer,*torch.stack(values).detach().cpu().tolist()])
        if step in checkpoints:
            torch.save(model.state_dict(),folder/f"step{step}.pt")
        if step % 40 == 0:
            for panel,e in held:
                y,_ = predict(model,e,arm)
                frame = (y-panel.data["y"]).square().mean((1,3,4)).cpu().numpy()
                mean = pd.DataFrame(frame,index=panel.data["rows"].file.to_numpy()).groupby(level=0).mean().mean()
                validation.append([step,panel.scope,mean.mean(),mean.iloc[0],mean.iloc[:5].mean(),mean.iloc[-5:].mean()])
    names = ("step","seconds",*MONITOR,"correction_energy","state_variance","attention_entropy","gradient",
             "output_gradient","query_gradient","key_gradient","value_gradient")
    curves = pd.DataFrame(monitor,columns=names)
    assert np.isfinite(curves.to_numpy()).all()
    curves.to_csv(folder/"train.csv",index=False)
    if validation:
        pd.DataFrame(validation,columns=("step","scope",*MONITOR)).to_csv(folder/"validation.csv",index=False)
    save_receipt(folder,"receipt.json",definition=identity,arm=arm,seed=SEED,
                 parameters=sum(w.numel() for w in model.parameters()),updates=len(draws),
                 distinct_windows=len(np.unique(draws)),samples=sum(map(len,draws)),new_native_denoises=0)


def prepare_test(panels,ref,short,fold,archive,combo,source_meta,raw,execution):
    held = []
    for panel,packet,expert in panels:
        if panel.scope not in SCOPES:
            continue
        p = expert if panel.scope==SCOPES[0] else ref.replay(packet)[1]
        issued,_,rows = evaluation_inputs(panel,packet,fold,p,combo,archive,short)
        assert set(rows.input_sha256).isdisjoint(source_meta.input_sha256)
        x = panel.data["x"]
        rate = x.new_tensor(rows.rate.to_numpy())
        started = perf_counter()
        data = prepare(short,x,rate,issued)
        torch.cuda.synchronize()
        execution.append(dict(fold=fold,scope=panel.scope,windows=len(x),seconds=perf_counter()-started))
        records(raw,panel,fold,BASE,0,SEED,data.anchor.cpu())
        held.append((panel,data))
    return held


def run(smoke):
    out = ROOT/("future_smoke" if smoke else "future_fit")
    out.mkdir(exist_ok=True)
    old = DRIVEN/"42_240"
    baseline = checked(old,"physical_leads.csv.gz")
    roster = checked(EDGE/"42","roster.csv.gz").query('split=="source"')
    case,archive = MatchedWindows(),HiddenArchive()
    ref,ids = reference_receipts()
    combo = weights()
    specs = [verify(x) for x in (COVERAGE,BASIS,EXPERTS,AUX)]
    note = out/"definition.json"
    bindings = ("fit_response.py","response_head.py","phase_response.py","PROTOCOL.md")
    write(note,dict(code={s:sha_file(ROOT/s) for s in bindings},data=case.provenance,baseline=ids,
                    native_archive=sha_file(RECORD/"receipt.json"),auxiliary=sha_file(AUX/"receipt.json"),
                    observed_probe=sha_file(PROBE/"receipt.json"),seed=SEED,arms=list(ARMS),smoke=smoke))
    held_raw,source_raw,ordering,exec_time,reg = [],[],[],[],{}
    checkpoints = () if smoke else STEPS
    for fold in range(1 if smoke else len(FOLDS)):
        state = Fold(fold,case.fold(fold))
        item,y,order,panels = batches(state,archive,fold,*specs[:3],held=not smoke)
        reader = FrozenReference(fold,ref)
        short = auxiliary(fold,specs[3])["forward"]
        issued,meta = training_inputs(state,fold,archive,item,y,reader.replay(item)[1],combo,short)
        x = source_observation(state,roster[roster.fold.eq(fold)],meta)
        rates = x.new_tensor(meta.rate.to_numpy())
        audit_legal_queries(short,x[:2],issued.anchor[:2],rates[:2])
        data = prepare(short,x,rates,issued)
        schedule = order[:8 if smoke else STEPS[-1]]
        ordering.append(pd.DataFrame(schedule).stack().reset_index(name="slot").assign(fold=fold))
        outside = prepare_test(panels,reader,short,fold,archive,combo,meta,held_raw,exec_time)
        for arm in ARMS:
            folder = out/str(fold)/arm
            fit(folder,data,y,schedule,outside,arm,checkpoints,sha_file(note))
            reg[f"{fold}/{arm}"] = sha_file(folder/"receipt.json")
            for step in checkpoints:
                mark = folder/f"step{step}.pt"
                assert sha_file(mark)==verify(folder)["products"][mark.name]
                model = ResponseHead().cuda().eval()
                model.load_state_dict(torch.load(mark,weights_only=True,map_location="cpu"))
                field,_ = predict(model,data,arm)
                source_raw.append(source_records(meta,field,y,data.anchor,arm,step))
                for panel,legal in outside:
                    field,_ = predict(model,legal,arm)
                    records(held_raw,panel,fold,arm,step,SEED,field.cpu())
            print(f"Fold {fold}, {arm}: {len(schedule)} matched updates.",flush=True)
    pd.concat(ordering,ignore_index=True).to_csv(out/"draws.csv.gz",index=False,compression=GZIP)
    if held_raw:
        raw = with_columns(pd.DataFrame(held_raw))
        anchor_parity(raw,baseline,BASE,BASE)
        prior = ("native","simple_refit","pure_history","dipred_expert","matched_parallel","empirical",
                 "strong_direct","ordinary_ridge")
        full = pd.concat((raw,baseline[baseline.arm.isin(prior)]),ignore_index=True)
        compare = [(a,b) for a in ARMS for b in (BASE,*prior)]
        compare.extend((ARMS[0],b) for b in ARMS[1:])
        scores = fit_scores(full,compare,STEPS)
        scores.to_csv(out/"paired.csv",index=False)
        raw.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
        pd.concat(source_raw,ignore_index=True).to_csv(out/"source_mse.csv.gz",index=False,compression=GZIP)
        pd.DataFrame(exec_time).to_csv(out/"shared_device_batch_featurization.csv",index=False)
        primary = ARMS[0]
        print(scores.query('view=="full" and rate==0 and metric=="mse" and arm==@primary')[
            ["scope","checkpoint","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False),
            flush=True)
    save_receipt(out,"receipt.json",definition=sha_file(note),fits=reg,query_prefix_verified=True,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke",action="store_true")
    options = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(options.smoke)
