"""Train matched coarse, fine, rotated and no-context readouts on the same wide draws."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from audit_free_increments import diagnostics
from data_band import MatchedWindows
from density_model import combine, predict, prepare
from episode_model import UNIT
from fit_broad_coverage import ANCHOR_LABEL, OUT as PREVIOUS, load_supervision
from fit_coverage_density import normalized_weights
from fit_dictionary import BASIS, COVERAGE, EXPERTS, STEPS, batches
from fit_dynamics import measure
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from fit_terminal import training_metadata
from hidden_cache import HiddenArchive
from intersection import defect
from phase_readout import ARMS, PhaseReadout, prepare as phase_inputs
from prepare_broad_context import OUT as CONTEXT, load_context
from ridge_data import FOLDS
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from state_model import issued
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fits"
STATS = ("step", "seconds", "weighted_loss", "mse", "first", "early5", "late5", "update_power",
         "state_variance", "grad_norm", "readout_grad", "query_grad", "signed_grad")


def train(path, data, y, scales, order, panels, arm, seed, definition):
    if path is not None:
        if (path / "receipt.json").is_file():
            assert verify(path)["definition"] == definition
            return
        path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    net = PhaseReadout().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.00065, weight_decay=.001)
    traces, validation = [], []
    started = perf_counter()
    for step, batch in enumerate(order, 1):
        ids = torch.as_tensor(batch, device=y.device)
        point, action, state = net(data, ids, arm)
        error = (point-y[ids]).square()
        loss = (error.mean((1, 2, 3, 4))*scales[ids]).mean()/UNIT**2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), .8)
        final, query = net.decode[-1].weight.grad.norm(), net.query[0].weight.grad.norm()
        signed = net.value[0].weight.grad[:, -4:].norm()
        if step == 1:
            assert torch.equal(point, data.anchor[ids]) and final > 0
        if step == 2:
            assert query > 0 and bool(signed > 0) == (arm != "coarse_direct")
        opt.step()
        moments = (loss, error.mean(), error[:, :, 0].mean(), error[:, :, :5].mean(),
                   error[:, :, -5:].mean(), action.square().mean(), state.var(unbiased=False),
                   grad, final, query, signed)
        traces.append([step, perf_counter()-started, *torch.stack(moments).detach().cpu().tolist()])
        if path is not None and step in STEPS:
            torch.save(net.state_dict(), path / f"step{step}.pt")
        if path is not None and step % 48 == 0:
            for panel, cues, _ in panels:
                output, delta = predict(net, cues, arm)
                projected = defect(delta,cues.axes)[1]
                assert projected < 2e-7
                validation.append([step, panel.scope, *measure(panel, output), projected])
    log = pd.DataFrame(traces, columns=STATS)
    assert np.isfinite(log).all().all()
    if path is None:
        print(f"{arm} started exactly on p and passed gradient checks",flush=True)
        return
    log.to_csv(path / "train.csv",index=False)
    columns = ("step", "scope", "mse", "mse_2_20", "first", "early5", "late5", "max_projection_defect")
    pd.DataFrame(validation, columns=columns).to_csv(path / "validation.csv",index=False)
    save_receipt(path,"receipt.json", definition=definition, arm=arm, seed=seed, updates=len(order),
                 examples=sum(map(len,order)), distinct_windows=len(set(order.flatten())),
                 parameters=sum(p.numel() for p in net.parameters()), new_native_denoises=0,
                 new_confirmation_opened=0)


def load(path, step):
    name = f"step{step}.pt"
    assert sha_file(path/name) == read_json(path/"receipt.json")["products"][name]
    net = PhaseReadout().cuda().eval()
    net.load_state_dict(torch.load(path/name,map_location="cpu",weights_only=True))
    return net


def run(smoke, seed):
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage,basis,experts,aux = map(verify,(COVERAGE,BASIS,EXPERTS,AUX))
    old = PREVIOUS/"42"
    schedules = checked(old,"schedule.csv.gz")
    roster = checked(CONTEXT,"source_roster.csv")
    supervision = load_supervision()
    out = OUT/str(seed)
    definition = out/"definition.json"
    spec = dict(code={k:sha_file(ROOT/k) for k in ("PROTOCOL.md","phase_readout.py",Path(__file__).name)},
                predecessors={k:sha_file(p/"receipt.json") for k,p in (("wide_fit",old),("context",CONTEXT),
                              ("expert",EXPERTS),("aux",AUX))},data=bank.provenance,arms=list(ARMS),
                checkpoints=list(STEPS),seed=seed)
    if not smoke:
        out.mkdir(parents=True,exist_ok=True)
        if not definition.exists():
            write(definition, spec)
        assert read_json(definition) == spec
    raw,signed,models = [],[],{}
    for fold, hold in enumerate(FOLDS):
        source,y,_,held = batches(bank, archive, fold, coverage, basis, experts, held=not smoke)
        old_history,meta = training_metadata(bank,fold)
        added,ids = load_context(fold,y.device)
        extra = roster[roster.fold.eq(fold)].reset_index(drop=True)
        assert extra.source_row.tolist() == ids and set(extra.group).isdisjoint(hold)
        support = auxiliary(fold,aux)
        p = issued(source,torch.arange(len(y),device=y.device))
        current = phase_inputs(combine(prepare(source,p,old_history,support),added))
        scales,_ = normalized_weights(meta,pd.concat((meta,extra),ignore_index=True),p,y)
        truth = torch.cat((y,supervision["y"][ids].to(y.device)))
        order = schedules[schedules.fold.eq(fold)].sort_values(["step","slot"]).wide_index.to_numpy().reshape(480,8)
        if smoke:
            for arm in ARMS:
                train(None,current,truth,scales,order[:5],[],arm,seed,None)
            return
        panels = [(pnl,phase_inputs(prepare(packet,point,pnl.data["x"],support)),point)
                  for pnl,packet,point in held]
        for pnl,_,point in panels:
            records(raw,pnl,fold,ANCHOR_LABEL,0,seed,point.cpu())
        for arm in ARMS:
            name = f"{fold}/{arm}"
            path = out/name
            train(path,current,truth,scales,order,panels,arm,seed,sha_file(definition))
            models[name] = sha_file(path/"receipt.json")
            for step in STEPS:
                net = load(path,step)
                for panel,data,point in panels:
                    forecast,action = predict(net,data,arm)
                    records(raw,panel,fold,arm,step,seed,forecast.cpu())
                    if step == STEPS[-1]:
                        diagnostics(signed,panel,arm,fold,panel.data["y"]-point,action)
            print(f"Fold {fold} {arm} completed",flush=True)
    table = with_columns(pd.DataFrame(raw))
    keys = ["scope","fold","file","rate","boundary","arm","seed","checkpoint"]
    assert not table.duplicated(keys+["lead"]).any() and table.groupby(keys).lead.nunique().eq(20).all()
    table.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(signed,ignore_index=True).assign(seed=seed,checkpoint=STEPS[-1]).to_csv(
        out/"signed_leads.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",definition=sha_file(definition),fits=models,updates=len(models)*STEPS[-1],
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--seed",choices=(42,7,109),type=int,default=42)
    opts = parser.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(opts.smoke,opts.seed)
