"""Fit matched free 20-frame corrections using predictor-specific or common observed errors."""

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
from fit_aux_pair import ARMS as AUXILIARIES, OUT as AUX_FIT, ROOT, load
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_edges import MONITOR, OUT as EDGE, losses, source_records
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import RECORD, HiddenArchive
from physical_fields import SCOPES
from physical_scores import fit_scores
from probe_pair_transfer import OUT as OBSERVED
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from shared_error_head import ARMS, SharedErrorHead, future_inputs, prepare
from train_prefix import configure

OUT = ROOT/"shared_fit"
STEPS = (120,240)


@torch.inference_mode()
def query_audit(models,x,point,rate):
    lead = 11
    changed = point.clone()
    changed[:,:,lead:] += .29
    base = future_inputs(models,x,point,rate)
    altered = future_inputs(models,x,changed,rate)
    for a,b in zip(base,altered):
        torch.testing.assert_close(a[:,:,:lead+1],b[:,:,:lead+1],rtol=0,atol=0)
        assert not torch.equal(a[:,:,lead+2:],b[:,:,lead+2:])


def fit(folder,source,truth,draws,held,arm,seed,checkpoints,identity):
    if (folder/"receipt.json").exists():
        assert verify(folder)["definition"]==identity
        return
    folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    model = SharedErrorHead().cuda()
    op = torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    trace,dev = [],[]
    start = perf_counter()
    for step,sample in enumerate(draws,1):
        i = torch.as_tensor(sample,device=truth.device)
        point,delta,state,attention = model(source,i,arm)
        error = losses(point,truth[i])
        op.zero_grad(set_to_none=True)
        (error[0]/UNIT**2).backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(),.8)
        detail = [v.weight.grad.norm() for v in (model.decode[-1],model.query[0],model.key,model.value[0])]
        if step==1:
            assert torch.equal(point,source.anchor[i]) and detail[0]>0
        if step==2:
            assert min(detail)>0
        op.step()
        sharpness = -(attention.clamp_min(1e-12).log()*attention).sum(2).mean()
        measures = (*error,delta.square().mean(),state.var(unbiased=False),sharpness,grad,*detail)
        trace.append([step,perf_counter()-start,*torch.stack(measures).detach().cpu().tolist()])
        if step in checkpoints:
            torch.save(model.state_dict(),folder/f"step{step}.pt")
        if step%40==0:
            for panel,data in held:
                pred,_ = predict(model,data,arm)
                m = (pred-panel.data["y"]).square().mean((1,3,4)).cpu().numpy()
                q = pd.DataFrame(m,index=panel.data["rows"].file.to_numpy()).groupby(level=0).mean().mean()
                dev.append([step,panel.scope,q.mean(),q.iloc[0],q.iloc[:5].mean(),q.iloc[-5:].mean()])
    columns = ("step","seconds",*MONITOR,"action_energy","state_variance","attention_entropy","gradient",
               "head_gradient","query_gradient","key_gradient","value_gradient")
    data = pd.DataFrame(trace,columns=columns)
    assert np.isfinite(data.to_numpy()).all()
    data.to_csv(folder/"train.csv",index=False)
    if dev:
        pd.DataFrame(dev,columns=("step","scope",*MONITOR)).to_csv(folder/"validation.csv",index=False)
    save_receipt(folder,"receipt.json",definition=identity,seed=seed,arm=arm,
                 updates=len(draws),parameters=sum(p.numel() for p in model.parameters()),
                 source_windows=len(np.unique(draws)),samples=sum(map(len,draws)),new_native_denoises=0)


def run(seed,smoke):
    out = ROOT/"shared_smoke" if smoke else OUT/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    bank,archive = MatchedWindows(),HiddenArchive()
    roster = checked(EDGE/"42","roster.csv.gz").query('split=="source"')
    old = checked(DRIVEN/"42_240","physical_leads.csv.gz")
    specs = [verify(p) for p in (COVERAGE,BASIS,EXPERTS,AUX)]
    references,ids = reference_receipts()
    combo = weights()
    stamp = out/"definition.json"
    files = ("fit_shared_state.py","shared_error_head.py","PROTOCOL.md")
    write(stamp,dict(code={s:sha_file(ROOT/s) for s in files},data=bank.provenance,baselines=ids,
                     issue=sha_file(RECORD/"receipt.json"),aux=sha_file(AUX_FIT/"receipt.json"),
                     prequential=sha_file(OBSERVED/"receipt.json"),seed=seed,arms=list(ARMS),smoke=smoke))
    raw,source_raw,order_raw,models = [],[],[],{}
    checkpoints = () if smoke else STEPS
    for fold in range(1 if smoke else len(FOLDS)):
        local = Fold(fold,bank.fold(fold))
        item,truth,draws,panels = batches(local,archive,fold,*specs[:3],held=not smoke)
        ref = FrozenReference(fold,references)
        auxiliary_models = [load(fold,name) for name in AUXILIARIES]
        # The old auxiliary is retained for constructing the unchanged strong query package.
        old_prefix = auxiliary(fold,specs[3])["forward"]
        base,meta = training_inputs(local,fold,archive,item,truth,ref.replay(item)[1],combo,old_prefix)
        x = source_observation(local,roster[roster.fold.eq(fold)],meta)
        rate = x.new_tensor(meta.rate.to_numpy())
        query_audit(auxiliary_models,x[:2],base.anchor[:2],rate[:2])
        source = prepare(auxiliary_models,x,rate,base)
        order = draws[:8 if smoke else STEPS[-1]]
        order_raw.append(pd.DataFrame(order).stack().reset_index(name="slot").assign(fold=fold))
        held = []
        for panel,packet,expert in panels:
            if panel.scope not in SCOPES:
                continue
            p = expert if panel.scope==SCOPES[0] else ref.replay(packet)[1]
            issued,_,rows = evaluation_inputs(panel,packet,fold,p,combo,archive,old_prefix)
            assert set(meta.input_sha256).isdisjoint(rows.input_sha256)
            h = panel.data["x"]
            e = prepare(auxiliary_models,h,h.new_tensor(rows.rate.to_numpy()),issued)
            held.append((panel,e))
            records(raw,panel,fold,BASE,0,seed,e.anchor.cpu())
        for arm in ARMS:
            folder = out/str(fold)/arm
            fit(folder,source,truth,order,held,arm,seed,checkpoints,sha_file(stamp))
            models[f"{fold}/{arm}"] = sha_file(folder/"receipt.json")
            for step in checkpoints:
                p = folder/f"step{step}.pt"
                assert sha_file(p)==verify(folder)["products"][p.name]
                model = SharedErrorHead().cuda().eval()
                model.load_state_dict(torch.load(p,map_location="cpu",weights_only=True))
                field,_ = predict(model,source,arm)
                source_raw.append(source_records(meta,field,truth,source.anchor,arm,step))
                for panel,data in held:
                    field,_ = predict(model,data,arm)
                    records(raw,panel,fold,arm,step,seed,field.cpu())
            print(f"Seed {seed} fold {fold} {arm}: {len(order)} matched future MSE updates.",flush=True)
    pd.concat(order_raw,ignore_index=True).to_csv(out/"draws.csv.gz",index=False,compression=GZIP)
    if raw:
        physical = with_columns(pd.DataFrame(raw))
        anchor_parity(physical,old,BASE,BASE)
        prior = ("native","simple_refit","pure_history","dipred_expert","matched_parallel","empirical",
                 "strong_direct","ordinary_ridge")
        merged = pd.concat((physical,old[old.arm.isin(prior)]),ignore_index=True)
        pairs = [(arm,b) for arm in ARMS for b in (BASE,*prior)]
        pairs.extend((ARMS[0],b) for b in ARMS[1:])
        table = fit_scores(merged,pairs,STEPS)
        table.to_csv(out/"paired.csv",index=False)
        physical.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
        pd.concat(source_raw,ignore_index=True).to_csv(out/"source_mse.csv.gz",index=False,compression=GZIP)
        main = ARMS[0]
        print(table.query('view=="full" and rate==0 and metric=="mse" and arm==@main')[
            ["scope","checkpoint","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False),
            flush=True)
    save_receipt(out,"receipt.json",definition=sha_file(stamp),fits=models,prefix_verified=True,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    config = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(config.seed,config.smoke)
