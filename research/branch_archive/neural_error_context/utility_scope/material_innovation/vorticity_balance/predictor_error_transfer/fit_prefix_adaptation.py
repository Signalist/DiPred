"""Measure the effect of training with the actual frozen issue in every causal prefix."""

from fit_driven import BASE, OUT as DRIVEN, evaluation_inputs, training_inputs

import argparse
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from boundary_edges import Fold
from data_band import MatchedWindows
from edge_state import expand
from episode_model import UNIT, coarse
from fit_age_probe import source_observation
from fit_aux_pair import ROOT
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_edges import MONITOR, OUT as EDGE, losses, source_records
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import RECORD, HiddenArchive
from phase_response import prefixes
from physical_fields import SCOPES
from physical_scores import fit_scores
from prefix_diagnostic import packet_indices
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

ARMS = ("issued_context","clean_context","direct_history")
CHECKPOINTS = (120,240)
OUT = ROOT/"prefix_adaptation"
SCORES = ("native","simple_refit","strong_direct","pure_history","empirical","matched_parallel")


class PrefixCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(16,24,3,padding=1),nn.SiLU(),
                                      nn.Conv2d(24,16,3,padding=1),nn.SiLU())
        self.head = nn.Conv2d(16,2,1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self,features,anchor):
        n,t,c,h,w = features.shape
        state = self.features(features.reshape(n*t,c,h,w))
        correction = UNIT*expand(self.head(state).reshape(n,t,2,h,w).transpose(1,2))
        return anchor+correction,correction,state


@torch.no_grad()
def inputs(x,anchor,rate,source_truth=None):
    prefix_ids = packet_indices(x,rate)
    history = coarse(x)
    center = coarse(anchor).transpose(1,2)
    long = torch.cat((history,center.transpose(1,2)),dim=2)
    issued = prefixes(long,prefix_ids)
    index = torch.arange(4,-1,-1,device=x.device)
    historical = 19-(2/rate).long()[:,None,None]*index[None,None,:]
    direct = prefixes(history,historical).expand_as(issued)
    field = history[:,:,-1][:,None].expand_as(center)
    clock = (torch.arange(1,21,device=x.device)[None,:]*rate[:,None]/40)
    scale = rate[:,None].expand_as(clock)/2
    constants = torch.stack((clock,scale),dim=2)[:,:,:,None,None].expand(-1,-1,-1,*center.shape[-2:])

    def pack(path):
        past = (path-center.unsqueeze(3)).flatten(2,3)
        channels = torch.cat((center,field,past),dim=2)
        return torch.cat(((channels/UNIT).asinh(),constants),dim=2)

    data = {"issued_context":pack(issued),"direct_history":pack(direct)}
    if source_truth is not None:
        clean = prefixes(torch.cat((history,coarse(source_truth)),dim=2),prefix_ids)
        data["clean_context"] = pack(clean)
    else:
        data["clean_context"] = data["issued_context"]
    return data


@torch.inference_mode()
def audit(x,anchor,rate,truth):
    boundary = 11
    changed = anchor.clone()
    changed[:,:,boundary:] += .29
    original = inputs(x,anchor,rate)
    modified = inputs(x,changed,rate)
    assert original["clean_context"] is original["issued_context"]
    for arm in ARMS:
        a,b = original[arm],modified[arm]
        torch.testing.assert_close(a[:,:boundary],b[:,:boundary],rtol=0,atol=0)
        assert not torch.equal(a[:,boundary:],b[:,boundary:])
    changed = truth.clone()
    changed[:,:,boundary:] += .29
    clean = inputs(x,anchor,rate,truth)
    replay = inputs(x,anchor,rate,changed)
    torch.testing.assert_close(clean["clean_context"][:,:boundary+1],replay["clean_context"][:,:boundary+1],
                               rtol=0,atol=0)
    assert torch.equal(clean["issued_context"],replay["issued_context"])
    assert torch.equal(clean["direct_history"],replay["direct_history"])


@torch.inference_mode()
def predict(model,features,anchor):
    return torch.cat([model(a,b)[0] for a,b in zip(features.split(12),anchor.split(12))])


def train(path,source,anchor,target,draws,held,arm,seed,checkpoint,stamp):
    if (path/"receipt.json").exists():
        assert verify(path)["definition"]==stamp
        return
    path.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    model = PrefixCorrection().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    report,valid = [],[]
    start = perf_counter()
    for step,slots in enumerate(draws,1):
        ids = torch.as_tensor(slots,device=target.device)
        point,delta,state = model(source[ids],anchor[ids])
        loss = losses(point,target[ids])
        opt.zero_grad(set_to_none=True)
        (loss[0]/UNIT**2).backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(),.8)
        head = model.head.weight.grad.norm()
        features = model.features[0].weight.grad.norm()
        if step==1:
            assert torch.equal(point,anchor[ids]) and head>0
        if step==2:
            assert features>0
        opt.step()
        metrics = (*loss,delta.square().mean(),state.var(unbiased=False),gradient,head,features)
        report.append([step,perf_counter()-start,*torch.stack(metrics).detach().cpu().tolist()])
        if step in checkpoint:
            torch.save(model.state_dict(),path/f"step{step}.pt")
        if step%40==0:
            for panel,legal,frozen in held:
                p = predict(model,legal[arm],frozen)
                error = (p-panel.data["y"]).square().mean((1,3,4)).cpu().numpy()
                q = pd.DataFrame(error,index=panel.data["rows"].file).groupby(level=0).mean().mean()
                valid.append([step,panel.scope,q.mean(),q.iloc[0],q.iloc[:5].mean(),q.iloc[-5:].mean()])
    cols = ("step","seconds",*MONITOR,"correction_energy","state_variance","gradient","head_grad","feature_grad")
    trace = pd.DataFrame(report,columns=cols)
    assert np.isfinite(trace.to_numpy()).all()
    trace.to_csv(path/"train.csv",index=False)
    if valid:
        pd.DataFrame(valid,columns=("step","scope",*MONITOR)).to_csv(path/"validation.csv",index=False)
    save_receipt(path,"receipt.json",definition=stamp,seed=seed,arm=arm,updates=len(draws),
                 samples=sum(map(len,draws)),source_windows=len(np.unique(draws)),
                 parameters=sum(p.numel() for p in model.parameters()),new_native_denoises=0)


def run(seed,smoke):
    out = ROOT/"prefix_adaptation_smoke" if smoke else OUT/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    specs = [verify(p) for p in (COVERAGE,BASIS,EXPERTS,AUX)]
    roster = checked(EDGE/"42","roster.csv.gz").query('split=="source"')
    old = checked(DRIVEN/"42_240","physical_leads.csv.gz")
    bank,cache = MatchedWindows(),HiddenArchive()
    identity,hashes = reference_receipts()
    mix = weights()
    definition = out/"definition.json"
    files = ("fit_prefix_adaptation.py","prefix_diagnostic.py","PREFIX_ADAPTATION_PROTOCOL.md")
    write(definition,dict(code={n:sha_file(ROOT/n) for n in files},data=bank.provenance,baseline=hashes,
                          issue=sha_file(RECORD/"receipt.json"),draws=sha_file(EDGE/"42"/"receipt.json"),
                          seed=seed,arms=list(ARMS),smoke=smoke))
    fits,held_rows,train_rows,orders = {},[],[],[]
    for fold in range(1 if smoke else len(FOLDS)):
        local = Fold(fold,bank.fold(fold))
        item,target,draws,panels = batches(local,cache,fold,*specs[:3],held=not smoke)
        reference = FrozenReference(fold,identity)
        aux = auxiliary(fold,specs[3])["forward"]
        prior,meta = training_inputs(local,fold,cache,item,target,reference.replay(item)[1],mix,aux)
        x = source_observation(local,roster[roster.fold.eq(fold)],meta)
        rate = x.new_tensor(meta.rate.to_numpy())
        audit(x[:2],prior.anchor[:2],rate[:2],target[:2])
        source = inputs(x,prior.anchor,rate,target)
        ordering = draws[:8 if smoke else CHECKPOINTS[-1]]
        orders.append(pd.DataFrame(ordering).stack().reset_index(name="slot").assign(fold=fold))
        held = []
        for panel,query,expert in panels:
            if panel.scope not in SCOPES:
                continue
            point = expert if panel.scope==SCOPES[0] else reference.replay(query)[1]
            issued,_,rows = evaluation_inputs(panel,query,fold,point,mix,cache,aux)
            assert set(meta.input_sha256).isdisjoint(rows.input_sha256)
            obs = panel.data["x"]
            legal = inputs(obs,issued.anchor,obs.new_tensor(rows.rate.to_numpy()))
            held.append((panel,legal,issued.anchor))
            records(held_rows,panel,fold,BASE,0,seed,issued.anchor.cpu())
        next_ = () if smoke else CHECKPOINTS
        for arm in ARMS:
            path = out/str(fold)/arm
            train(path,source[arm],prior.anchor,target,ordering,held,arm,seed,next_,sha_file(definition))
            fits[f"{fold}/{arm}"] = sha_file(path/"receipt.json")
            for step in next_:
                checkpoint = path/f"step{step}.pt"
                assert sha_file(checkpoint)==verify(path)["products"][checkpoint.name]
                model = PrefixCorrection().cuda().eval()
                model.load_state_dict(torch.load(checkpoint,weights_only=True,map_location="cpu"))
                estimate = predict(model,source[arm],prior.anchor)
                train_rows.append(source_records(meta,estimate,target,prior.anchor,arm,step))
                for panel,legal,anchor in held:
                    estimate = predict(model,legal[arm],anchor)
                    records(held_rows,panel,fold,arm,step,seed,estimate.cpu())
            print(f"Fold {fold}: {arm}, {len(ordering)} matched 20-frame updates",flush=True)
    pd.concat(orders,ignore_index=True).to_csv(out/"draws.csv.gz",index=False,compression=GZIP)
    if held_rows:
        raw = with_columns(pd.DataFrame(held_rows))
        anchor_parity(raw,old,BASE,BASE)
        merged = pd.concat((raw,old[old.arm.isin(SCORES)]),ignore_index=True)
        comparisons = [(arm,ref) for arm in ARMS for ref in (BASE,*SCORES)]
        comparisons.extend((ARMS[0],ref) for ref in ARMS[1:])
        scores = fit_scores(merged,comparisons,CHECKPOINTS)
        scores.to_csv(out/"paired.csv",index=False)
        raw.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
        pd.concat(train_rows,ignore_index=True).to_csv(out/"source_mse.csv.gz",index=False,compression=GZIP)
        print(scores.query('view=="full" and rate==0 and metric=="mse"')[
            ["scope","checkpoint","arm","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))
    save_receipt(out,"receipt.json",definition=sha_file(definition),fits=fits,held_input_truth_free=True,
                 zero_initialization_verified=True,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    args = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.seed,args.smoke)
