"""Fit an end-to-end 20-frame corrector with matched lead-link controls."""

from joint_data import ROOT, Windows

import argparse
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from fit_driven import BASE, OUT as DRIVEN
from fit_edges import MONITOR, OUT as EDGE, losses, source_records
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import RECORD
from joint_corrector import ARMS, LinkCorrector, features, predict
from physical_scores import fit_scores
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure
from episode_model import UNIT

STEPS = (120,240)
OUT = ROOT/"point_fits"
REFERENCES = ("native","simple_refit","strong_direct","ordinary_ridge","pure_history","matched_parallel","empirical")


def size(source):
    return source.frame.shape[-1],source.shared.shape[-1]+source.edge["aligned"].shape[-1]


def train(folder,source,truth,draws,held,arm,seed,definition,steps):
    if (folder/"receipt.json").exists():
        assert verify(folder)["definition"]==definition
        return
    folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    net = LinkCorrector(*size(source)).cuda()
    op = torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.001)
    trace,dev = [],[]
    started = perf_counter()
    for step,sample in enumerate(draws,1):
        idx = torch.as_tensor(sample,device=truth.device)
        point,correction,state,gate = net(source,idx,arm)
        measures = losses(point,truth[idx])
        op.zero_grad(set_to_none=True)
        (measures[0]/UNIT**2).backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(),.8)
        parts = (net.decode[-1],net.query[0],net.edge[0],net.transport,net.gate)
        norms = [part.weight.grad.norm() for part in parts]
        if step==1:
            assert torch.equal(point,source.anchor[idx]) and norms[0]>0
        if step==2:
            assert min(norms)>0
        op.step()
        series = (*measures,correction.square().mean(),state.var(unbiased=False),
                  gate.abs().mean(),grad,*norms)
        trace.append([step,perf_counter()-started,*torch.stack(series).detach().cpu().tolist()])
        if step in steps:
            torch.save(net.state_dict(),folder/f"step{step}.pt")
        if step%40==0:
            for item,pack in held:
                pred = predict(net,pack,arm)
                sq = (pred-item.truth).square().mean((1,3,4)).cpu().numpy()
                lead = pd.DataFrame(sq,index=item.rows.file).groupby(level=0).mean().mean()
                dev.append([step,item.panel.scope,lead.mean(),lead.iloc[0],lead.iloc[:5].mean(),lead.iloc[-5:].mean()])
    columns = ("step","seconds",*MONITOR,"action_energy","state_variance","gate_abs","gradient",
               "decoder_grad","query_grad","edge_grad","message_grad","gate_grad")
    q = pd.DataFrame(trace,columns=columns)
    assert np.isfinite(q.to_numpy()).all()
    q.to_csv(folder/"train.csv",index=False)
    if dev:
        pd.DataFrame(dev,columns=("step","scope",*MONITOR)).to_csv(folder/"validation.csv",index=False)
    save_receipt(folder,"receipt.json",definition=definition,arm=arm,updates=len(draws),seed=seed,
                 parameters=sum(p.numel() for p in net.parameters()),samples=sum(map(len,draws)),
                 unique_windows=len(np.unique(draws)),new_native_denoises=0)


def run(seed,smoke):
    out = ROOT/"point_smoke" if smoke else OUT/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    bank = Windows()
    compare = checked(DRIVEN/"42_240","physical_leads.csv.gz")
    definition = out/"definition.json"
    code = ("POINT_PROTOCOL.md","joint_data.py","joint_corrector.py","fit_point_links.py")
    write(definition,dict(code={f:sha_file(ROOT/f) for f in code},data=bank.bank.provenance,
                          base=bank.hashes,issue=sha_file(RECORD/"receipt.json"),
                          draw_manifest=sha_file(EDGE/"42"/"receipt.json"),seed=seed,smoke=smoke,
                          arms=ARMS,training_target="only_full_physical_point_mse"))
    stamp = sha_file(definition)
    rows,sources,fits,schedules = [],[],{},[]
    for fold in range(1 if smoke else len(FOLDS)):
        sample,panels,draws = bank.fold(fold)
        source = features(sample)
        held = [(item,features(item)) for item in panels]
        order = draws[:8 if smoke else STEPS[-1]]
        schedules.append(pd.DataFrame(order).stack().reset_index(name="slot").assign(fold=fold))
        steps = () if smoke else STEPS
        if steps:
            for item,data in held:
                records(rows,item.panel,fold,BASE,0,seed,data.anchor.cpu())
        for arm in ARMS:
            folder = out/str(fold)/arm
            train(folder,source,sample.truth,order,held,arm,seed,stamp,steps)
            fits[f"{fold}/{arm}"] = sha_file(folder/"receipt.json")
            for step in steps:
                file = folder/f"step{step}.pt"
                assert sha_file(file)==verify(folder)["products"][file.name]
                net = LinkCorrector(*size(source)).cuda().eval()
                net.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
                p = predict(net,source,arm)
                sources.append(source_records(sample.rows,p,sample.truth,source.anchor,arm,step))
                for item,pack in held:
                    p = predict(net,pack,arm)
                    records(rows,item.panel,fold,arm,step,seed,p.cpu())
                    if arm=="aligned_recurrent" and step==STEPS[-1]:
                        nogo = predict(net,pack,arm,parallel_override=True)
                        records(rows,item.panel,fold,"same_weights_parallel",step,seed,nogo.cpu())
            print(f"Fold {fold}: {arm}, {len(order)} full physical MSE updates.",flush=True)
    pd.concat(schedules,ignore_index=True).to_csv(out/"draws.csv.gz",index=False,compression=GZIP)
    if rows:
        physical = with_columns(pd.DataFrame(rows))
        anchor_parity(physical,compare,BASE,BASE)
        scores = pd.concat((physical,compare[compare.arm.isin(REFERENCES)]),ignore_index=True)
        pairs = [(arm,reference) for arm in ARMS for reference in (BASE,*REFERENCES)]
        pairs.extend((ARMS[0],ref) for ref in (*ARMS[1:],"same_weights_parallel"))
        result = fit_scores(scores,pairs,STEPS)
        result.to_csv(out/"paired.csv",index=False)
        physical.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
        pd.concat(sources,ignore_index=True).to_csv(out/"source_mse.csv.gz",index=False,compression=GZIP)
        print(result.query('view=="full" and metric=="mse" and rate==0 and arm=="aligned_recurrent"')[
            ["scope","checkpoint","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))
    save_receipt(out,"receipt.json",definition=stamp,fits=fits,zero_increment_verified=True,
                 labels_not_used_in_features=True,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    args = p.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.seed,args.smoke)
