"""Recalibrate a frozen signed terminal increment on the other source medium."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from audit_window import scale
from data_band import MatchedWindows
from episode_data import Support
import fit_complement as fine
from fit_complement_native import lawful
from fit_hidden import load, prediction, signed_rows
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids, ordered_draws
from observed_response import ARMS, DirectionReadout, live_fields, rotate, support_fields
from prepare_prefix_direction import BANK, read_prefix, terminal_inputs
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
CLOCK = ROOT.parent / "terminal_window_state/clock_fit"
FINE = ROOT.parent / "common_observation_band/frequency_complement/native_diagnostic"
MEDIA = ("measured", "numerical")
STEPS = (240, 480, 960)
WATCH = (120, 240, 480, 720, 960)
BATCH = 8


@dataclass
class Case:
    panel: object
    anchor: torch.Tensor
    original: torch.Tensor
    full: torch.Tensor
    direction: torch.Tensor
    query: torch.Tensor
    support: dict
    observed_check: tuple


def sources(seed, fold, medium):
    numerical = BANK / str(seed) / str(fold)
    receipt = verify(numerical)
    prefix = numerical / "observed_prefix"
    assert sha_file(prefix/"receipt.json") == receipt["observed_prefix"]
    if medium == "measured":
        folder = CLOCK / f"measured_{seed}"
        tag = f"{fold}/clock_matched"
        path = folder / tag
        assert sha_file(path/"receipt.json") == read_json(folder/"receipt.json")["fits"][tag]
        scales = scale(f"measured_{seed}", fold)
    else:
        path = numerical / "numerical_terminal"
        assert sha_file(path/"receipt.json") == receipt["numerical_terminal"]
        weights = numerical / "numerical_scales.pt"
        assert sha_file(weights) == receipt["products"][weights.name]
        scales = tuple(tuple(v.cuda() for v in q) for q in torch.load(weights,map_location="cpu",weights_only=True))
    return load(path, 960), scales, read_prefix(prefix), sha_file(path/"receipt.json")


@torch.no_grad()
def assemble(panel, correction, scale_fit, pref, archive, anchor, ids=None):
    p = panel.data
    goal = slice(None) if ids is None else ids
    observed = p["x"][goal]
    rate = observed.new_tensor(p["rows"].rate.to_numpy())[goal]
    fixed = panel.base()[goal]
    a = anchor[goal]
    q = terminal_inputs(panel, archive, scale_fit, ids)
    full, _, depend = prediction(correction,q,"hidden_aligned")
    full, depend = full.to(observed), depend.to(observed)
    assert torch.equal(full[:,:,0],torch.zeros_like(full[:,:,0]))
    assert torch.equal(depend[:,:,0],torch.zeros_like(depend[:,:,0]))
    su, audit = support_fields(pref, observed, rate)
    features = live_fields(observed,rate,a,p["refs"]["native"][goal],full,depend)
    assert torch.isfinite(features).all() and all(torch.isfinite(v).all() for v in su.values())
    return Case(panel, a, fixed, full, depend, features, su, audit)


@torch.inference_mode()
def inference(model, case, arm):
    x = case.query.split(BATCH)
    s = case.support[arm].split(BATCH)
    d = case.direction.split(BATCH)
    return torch.cat([model(a,b,c,arm)[0] for a,b,c in zip(x,s,d)])


def model_load(folder, step):
    note = read_json(folder/"receipt.json")
    path = folder/f"step{step}.pt"
    assert sha_file(path)==note["products"][path.name]
    model = DirectionReadout().cuda().eval()
    model.load_state_dict(torch.load(path, map_location="cpu",weights_only=True))
    return model


def fit_arm(path, source, y, order, held, arm, seed, definition, smoke):
    if not smoke and (path/"receipt.json").exists():
        saved = verify(path)
        assert saved["definition"]==definition and read_json(path/"order.json")==order
        return
    torch.manual_seed(seed)
    model = DirectionReadout().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0008, weight_decay=.001)
    start = perf_counter()
    history, valid = [], []
    for step, ids in enumerate(order,1):
        basis = source.direction[ids]
        d, state, coefficients = model(source.query[ids],source.support[arm][ids],basis,arm)
        point = source.anchor[ids]+d
        loss = (point-y[ids]).square()
        optimizer.zero_grad(set_to_none=True)
        (loss.mean() / .01).backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), 1.)
        enc = model.support[0].weight.grad.norm()
        head = model.readout[-1].weight.grad.norm()
        query = model.query[0].weight.grad.norm()
        if step==1:
            assert torch.equal(point,source.anchor[ids]) and head>0 and state.var()>0
        if step==2:
            assert enc>0 and query>0
        if step in (1,2,*STEPS):
            assert torch.equal(point[:,:,0],source.anchor[ids,:,0])
            if arm=="response_scale":
                dot = (rotate(basis)*d).sum(1).abs().max()
                assert dot < 1e-7
        optimizer.step()
        items = (loss.mean(),loss[:,:,:1].mean(),loss[:,:,:5].mean(),loss[:,:,-5:].mean(),d.square().mean(),
                 coefficients.square().mean(),state.var(),norm,enc,query,head)
        history.append([step,*torch.stack(items).detach().cpu().tolist()])
        if not smoke and step in STEPS:
            torch.save(model.state_dict(),path/f"step{step}.pt")
        if not smoke and step in WATCH:
            model.eval()
            for case in held:
                prediction = case.anchor+inference(model,case,arm)
                values = (prediction-case.panel.data["y"]).square().mean((1,3,4)).cpu().numpy()
                original = pd.DataFrame(values).groupby(case.panel.data["rows"].file.to_numpy()).mean().mean()
                valid.append([step,case.panel.scope,original.mean(),original.iloc[0],
                              original.iloc[:5].mean(),original.iloc[-5:].mean()])
            model.train()
    assert np.isfinite(history).all()
    if not smoke:
        columns = ["step","mse","first","early5","late5","energy","coefficient_energy","state_variance",
                   "gradient","support_gradient","query_gradient","output_gradient"]
        pd.DataFrame(history,columns=columns).to_csv(path/"train.csv",index=False)
        pd.DataFrame(valid,columns=["step","scope","mse","first","early5","late5"]).to_csv(path/"validation.csv",index=False)
        write(path/"order.json",order)
        save_receipt(path,"receipt.json",definition=definition,parameters=sum(v.numel() for v in model.parameters()),
                     updates=len(order),elapsed_s=perf_counter()-start,new_native_denoises=0,
                     new_confirmation_opened=0)


def observe(rows, fold, case, role, seed):
    prediction, truth, persistence, _ = case.observed_check
    risk = (prediction-truth).square().mean((1,3,4)).cpu()
    base = (persistence-truth).square().mean((1,3,4)).cpu()
    meta = case.panel.data["rows"][["file","group","rate","boundary"]].to_dict("records")
    for desc,values,old in zip(meta,risk.tolist(),base.tolist()):
        for j,(mse,persist) in enumerate(zip(values,old)):
            rows.append(dict(fold=fold,seed=seed,terminal_medium=role,scope=case.panel.scope,
                             cut=4+2*(j//2),sample_lead=1+j%2,physical_lead_s=.04*(1+j%2),
                             short_mse=mse,persistence_mse=persist,**desc))


def eval_baselines(raw, utility, case, fold, seed, medium, expert):
    p = case.panel
    for name,forecast in (
        ("response_anchor",case.anchor),
        ("response_frozen_terminal",case.original+case.full),
        ("response_anchor_terminal",case.anchor+case.full),
        ("response_unscaled_state",case.anchor+case.direction),
        ("response_source_scalar",case.anchor+expert*case.direction),
    ):
        records(raw,p,fold,name,0,seed,forecast.cpu())
        signed_rows(utility,p,name,medium,fold,seed,0,forecast.cpu(),(forecast-case.anchor).cpu())


def run(seed, medium, arms, max_steps, smoke):
    torch.backends.cuda.matmul.allow_tf32 = False
    source, hidden, helper = MatchedWindows(), HiddenArchive(), Support()
    root = ROOT / f"fits/{medium}_{seed}_{max_steps}"
    if not smoke:
        root.mkdir(exist_ok=True,parents=True)
    setup = dict(code={p:sha_file(ROOT/p) for p in ("fit_direction_readout.py","observed_response.py","PROTOCOL.md")},
                 source=source.provenance, prefix_and_numerical=sha_file(BANK/str(seed)/"receipt.json"),
                 native_hidden=sha_file(RECORD/"receipt.json"), fine=sha_file(FINE/"receipt.json"),
                 terminal_medium=medium, calibration_medium="numerical" if medium=="measured" else "measured",
                 seed=seed, updates=max_steps, arms=list(arms))
    definition = root / "definition.json"
    if not smoke:
        if not definition.exists():
            write(definition,setup)
        assert read_json(definition)==setup
    raw,sign,fit_receipts,short,roster = [],[],{},[],[]
    expert_scales, issue_identity = {}, {}
    for fold,_ in enumerate(FOLDS):
        a,b,panels,matching,_,cutoff,*_ = source.fold(fold)
        n = len(a.data["rows"])
        subset = matched_ids(matching,n)
        cal = b if medium=="measured" else a
        alternate = "numerical" if medium=="measured" else "measured"
        conversion = n if alternate=="numerical" else 0
        choice = subset[alternate]
        indices = [v-conversion for v in choice]
        by_id = {j:i for i,j in enumerate(choice)}
        order = [[by_id[j] for j in k] for k in ordered_draws(matching,n,max_steps,seed+fold)[alternate]]
        train_hash = tensor_keys(cal.data["x"][indices])
        fixed_head,scales,prefix,identity = sources(seed,fold,medium)
        issue_identity[str(fold)] = identity
        fine_path = FINE/f"{fold}/complement_native"
        assert read_json(FINE/"receipt.json")["fits"][f"{fold}/complement_native"]==sha_file(fine_path/"receipt.json")
        fine_head = fine.load(fine_path,960,cutoff)

        def anchor(panel):
            output = fine.predict(fine_head,lawful(panel,cutoff,helper,"complement_native"),"high_history")
            return panel.base()+output.to(panel.direct)

        trained = assemble(cal,fixed_head,scales,prefix,hidden,anchor(cal),indices)
        y = cal.data["y"][indices]
        e = y-trained.anchor
        g = trained.direction
        # A source-only scalar provides a simple fit with the same calibration windows.
        avg = (e*g).mean((1,2,3,4))
        mag = g.square().mean((1,2,3,4))
        by_file = pd.DataFrame(dict(file=cal.data["rows"].iloc[indices].file.to_numpy(),
                                    product=avg.cpu().tolist(),energy=mag.cpu().tolist())).groupby("file").mean().mean()
        scalar = float(by_file["product"] / max(by_file["energy"],1e-12))
        expert_scales[str(fold)] = scalar
        records0 = cal.data["rows"].iloc[indices][["file","group","boundary","rate"]]
        roster.append(records0.assign(terminal_medium=medium,calibration_medium=alternate,fold=fold,
                                     observed_sha256=train_hash))
        if smoke:
            for arm in arms:
                fit_arm(root,trained,y,order[:5],[],arm,seed,None,True)
            print("matched direction readout real smoke",medium,fold,len(indices),flush=True)
            return
        held = []
        for p in panels:
            assert set(train_hash).isdisjoint(tensor_keys(p.data["x"]))
            t = assemble(p,fixed_head,scales,prefix,hidden,anchor(p))
            held.append(t)
            observe(short,fold,t,medium,seed)
            eval_baselines(raw,sign,t,fold,seed,medium,scalar)
        for arm in arms:
            tag = f"{fold}/{arm}"
            path = root / tag
            path.mkdir(exist_ok=True,parents=True)
            fit_arm(path,trained,y,order,held,arm,seed,sha_file(definition),False)
            fit_receipts[tag] = sha_file(path/"receipt.json")
            for step in [v for v in STEPS if v<=max_steps]:
                fitted = model_load(path,step)
                for case in held:
                    delta = inference(fitted,case,arm)
                    result = case.anchor+delta
                    records(raw,case.panel,fold,arm,step,seed,result.cpu())
                    signed_rows(sign,case.panel,arm,medium,fold,seed,step,result.cpu(),delta.cpu())
            print("calibrated terminal direction",medium,seed,fold,arm,flush=True)
    outcome = with_columns(pd.DataFrame(raw))
    keys = ["scope","file","rate","boundary","seed","arm","checkpoint"]
    assert not outcome.duplicated(keys+["lead"]).any() and outcome.groupby(keys).lead.nunique().eq(20).all()
    outcome.to_csv(root/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(sign).to_csv(root/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(short).to_csv(root/"observed_short_forecast.csv.gz",index=False,compression=GZIP)
    pd.concat(roster).to_csv(root/"source_roster.csv.gz",index=False,compression=GZIP)
    save_receipt(root,"receipt.json",definition=sha_file(definition),fits=fit_receipts,
                 terminal_source_weights=issue_identity,source_scalars=expert_scales,updates=len(fit_receipts)*max_steps,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    cli.add_argument("--role",choices=MEDIA,default="measured")
    cli.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    cli.add_argument("--steps",type=int,choices=STEPS,default=480)
    cli.add_argument("--smoke",action="store_true")
    opts = cli.parse_args()
    configure()
    run(opts.seed,opts.role,opts.arms,opts.steps,opts.smoke)
