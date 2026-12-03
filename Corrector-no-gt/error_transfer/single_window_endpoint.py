"""Refit and test final-stage residual readouts against forecast-amplitude controls."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .data import groups
from .full_residual_train import atomic_save
from .signed_field_recurrence import UNIT
from .single_window_condition_transport import TAG as PRIOR, load_condition, roles
from .single_window_frozen_observer import state_scores
from .single_window_patch_transport import MODES
from .single_window_residual import BATCH, FRAMES, checkpoint, measures, origins, stratum_weights, summarize
from .single_window_ridge_state import TAG as RIDGE, reconstruction
from .single_window_stage_linear import BASE, PENALTIES, TAG as LINEAR
from .single_window_stage_observer import project, trajectory_features
from .train_signed_field import R

TAG = "single_window_endpoint"
WIDTH = 6 * MODES + 3
REFITS = ("endpoint_hidden", "endpoint_visible")
DAMPING = ("raw_damping", "fixed_damping")
MASK = "drop_early_unscaled"
PARALLEL = "drop_early_parallel"
ORTHOGONAL = "drop_early_orthogonal"
MASKED = ("drop_early_calibrated", "parallel_calibrated", "orthogonal_calibrated")
SCALARS = (*DAMPING, *MASKED)
CONTROLS = (BASE, "linear_decoder", "simple", "capacity_simple")
PAIRS = tuple(("endpoint_hidden", arm) for arm in (*REFITS[1:], *SCALARS, *CONTROLS))
PAIRS += tuple((arm, BASE) for arm in (*DAMPING, *MASKED, MASK, PARALLEL, ORTHOGONAL, "endpoint_visible"))
PAIRS += ((MASK, PARALLEL), (MASK, ORTHOGONAL), (MASK, "drop_early_calibrated"))


def center(data):
    return data - data.mean(dim=1, keepdim=True)


def endpoint_features(features):
    raw, earlier, _, h, _, _ = features["visible"].split(MODES, dim=-1)
    step_two = torch.cat((h[:, -2:-1], earlier[:, :-1]), dim=1)
    common = torch.cat((features["common"], raw-earlier), dim=-1)
    return {
        "endpoint_hidden": center(torch.cat((common, features["decoder"][..., -MODES:]), dim=-1)),
        "endpoint_visible": center(torch.cat((common, raw-step_two), dim=-1)),
    }


@torch.inference_mode()
def collect(native, prior, dataset, cases):
    records, calls = [], 0
    for batch in groups(cases, BATCH):
        sequence = dataset.load(batch, FRAMES)
        h, truth = sequence[:, :, :FRAMES].contiguous(), sequence[:, :, FRAMES:]
        raw, correction, features, used = trajectory_features(native, prior, h, verify=not records)
        base = raw + correction
        raw_signal = center(project(raw/UNIT, prior.low))
        fixed_signal = center(project(base/UNIT, prior.low))
        target = (truth-base)/UNIT
        linear_input = center(torch.cat((features["common"], features["decoder"]), dim=-1))
        records.append({k: v.cpu() for k, v in dict(
            **endpoint_features(features), raw_damping=raw_signal, fixed_damping=fixed_signal,
            x=linear_input, base=base, y=truth, raw=raw, target=target,
            low=center(project(target, prior.low))).items()})
        calls += used
    assert calls == 4*len(cases)
    return {key: torch.cat([d[key] for d in records]) for key in records[0]}, calls


def drop_early(x, original):
    split = x.shape[-1] - 6*MODES
    keep = torch.cat((x[..., :split], x[..., -2*MODES:]), dim=-1)
    weight = torch.cat((original[:split], original[-2*MODES:]), dim=0)
    return keep @ weight


def decompose(candidate, reference):
    dims = (1, 2, 3)
    dot = (candidate*reference).sum(dim=dims, keepdim=True)
    reference_energy = reference.square().sum(dim=dims, keepdim=True)
    scale = dot / reference_energy.clamp_min(1.e-12)
    parallel = scale*reference
    return parallel, candidate-parallel, scale.flatten()


def scaled_features(batch, original):
    value = drop_early(batch["x"], original)
    parallel, cross, _ = decompose(value, batch["raw_damping"])
    return {
        "raw_damping": batch["raw_damping"], "fixed_damping": batch["fixed_damping"],
        "drop_early_calibrated": value, "parallel_calibrated": parallel,
        "orthogonal_calibrated": cross, MASK: value, PARALLEL: parallel, ORTHOGONAL: cross,
    }


@torch.inference_mode()
def fit_refits(prior, training, held):
    rows, source = training
    hold_rows, hold = held
    weights = torch.as_tensor(stratum_weights(rows), device="cuda", dtype=torch.float64)
    held_weights = stratum_weights(hold_rows)
    learned, selections = {}, []
    for arm in REFITS:
        gram = torch.zeros(WIDTH, WIDTH, device="cuda", dtype=torch.float64)
        cross = torch.zeros(WIDTH, MODES, device="cuda", dtype=torch.float64)
        for i in range(0, len(rows), BATCH):
            p = slice(i, i+BATCH)
            x = source[arm][p].cuda().flatten(1, 2).double()
            y = source["low"][p].cuda().flatten(1, 2).double()
            wx = x*(weights[p]/x.shape[1])[:, None, None]
            gram += wx.flatten(0,1).T @ x.flatten(0,1)
            cross += wx.flatten(0,1).T @ y.flatten(0,1)
        scale = gram.diag().clamp_min(1.e-10).sqrt()
        gram = gram/(scale[:, None]*scale[None, :])
        identity = torch.eye(WIDTH, device=gram.device, dtype=gram.dtype)
        candidates = [(None, torch.zeros_like(cross, dtype=torch.float32))]
        for ridge in PENALTIES:
            weight = torch.linalg.solve(gram+ridge*identity, cross/scale[:, None])/scale[:, None]
            candidates.append((ridge, weight.float()))
        score = []
        for i in range(0,len(hold_rows),BATCH):
            p = slice(i,i+BATCH)
            x, target = hold[arm][p].cuda(), hold["target"][p].cuda()
            square = [(reconstruction((x @ w) @ prior.low.T)-target).square().mean((1,2,3,4))
                      for _, w in candidates]
            score.append(torch.stack(square,dim=1))
        losses = held_weights @ torch.cat(score).cpu().numpy()
        best = int(losses.argmin())
        learned[arm] = candidates[best][1]
        selections.extend(dict(arm=arm,kind="ridge",setting=r,held_mse=float(v),selected=i==best)
                          for i,((r,_),v) in enumerate(zip(candidates,losses)))
        print(arm,selections[-len(candidates)+best],flush=True)
    return learned,selections


@torch.inference_mode()
def fit_scalars(training, held, original):
    rows,data = training
    held_rows,hold = held
    weighted = torch.as_tensor(stratum_weights(rows),device="cuda",dtype=torch.float64)
    dots, powers = {a:0. for a in SCALARS}, {a:0. for a in SCALARS}
    keys = ("raw_damping","fixed_damping","x","low")
    for i in range(0,len(rows),BATCH):
        p = slice(i,i+BATCH)
        batch = {k:data[k][p].cuda() for k in keys}
        for arm,v in scaled_features(batch,original).items():
            if arm in SCALARS:
                dots[arm] += ((batch["low"]*v).double().mean((1,2,3)) @ weighted[p]).item()
                powers[arm] += (v.square().double().mean((1,2,3)) @ weighted[p]).item()
    held_weights = torch.as_tensor(stratum_weights(held_rows),device="cuda",dtype=torch.float64)
    grids, costs = {}, {}
    for arm in SCALARS:
        slope = dots[arm]/max(powers[arm],1.e-15)
        # Amplitude prototypes fit one global coefficient; mask paths also test
        # a fixed unit scale so its robustness on source data is measurable.
        if arm in DAMPING:
            candidates = (0., .25*slope, .5*slope, slope, 1.5*slope)
        else:
            candidates = (0., .125, .25, .5, .75, 1., 1.25, slope)
        grids[arm] = torch.as_tensor(candidates,device="cuda",dtype=torch.float64)
        costs[arm] = torch.zeros_like(grids[arm])
    for i in range(0,len(held_rows),BATCH):
        p = slice(i,i+BATCH)
        batch = {k:hold[k][p].cuda() for k in keys}
        residual = batch["low"]
        for arm,v in scaled_features(batch,original).items():
            if arm in SCALARS:
                d = ((residual*v).double().mean((1,2,3)) @ held_weights[p])
                e = (v.square().double().mean((1,2,3)) @ held_weights[p])
                alpha = grids[arm]
                costs[arm] += e*alpha.square()-2*d*alpha
    selected,records = {},[]
    for arm in SCALARS:
        i = int(costs[arm].argmin())
        selected[arm] = grids[arm][i].item()
        records.extend(dict(arm=arm,kind="scale",setting=a,held_low_mse_change=b,selected=j==i)
                       for j,(a,b) in enumerate(zip(grids[arm].cpu().tolist(),costs[arm].cpu().tolist())))
        print(arm,records[-len(grids[arm])+i],flush=True)
    return selected,records


def predictions(prior, batch, original, fitted, scalars):
    corrections = {arm:batch[arm] @ fitted[arm] for arm in REFITS}
    variants = scaled_features(batch, original)
    corrections.update({arm: variants[arm]*scalars.get(arm,1.) for arm in variants})
    corrections["linear_decoder"] = batch["x"] @ original
    return {BASE:batch["base"], "no_corrector":batch["raw"],
            **{arm:batch["base"]+UNIT*reconstruction(v @ prior.low.T) for arm,v in corrections.items()}}


def mask_diagnostics(batch, original):
    masked = drop_early(batch["x"],original)
    parallel, _, gamma = decompose(masked,batch["raw_damping"])
    energy = masked.square().mean((1,2,3))
    return dict(raw_parallel_fraction=parallel.square().mean((1,2,3))/energy.clamp_min(1.e-15),
                raw_fluctuation_scale=gamma, correction_energy=energy*UNIT**2)


@torch.inference_mode()
def score(prior,panels,original,fitted,scalars):
    rows,states,diag = [],[],[]
    for cohort,(cases,fields) in panels.items():
        for i in range(0,len(cases),BATCH):
            p = slice(i,i+BATCH)
            data = {k:v[p].cuda() for k,v in fields.items()}
            issued=predictions(prior,data,original,fitted,scalars)
            masks=mask_diagnostics(data,original)
            meta=[dict(dataset=cohort,condition=c["re"],file=c["file"],origin=c["start"],seed=0) for c in cases[p]]
            diag.extend(dict(**row,**{k:v[j].item() for k,v in masks.items()}) for j,row in enumerate(meta))
            for arm,out in issued.items():
                metrics=measures(out,data["y"])
                low=state_scores(out,data["y"],prior.low)
                rows.extend(dict(**row,arm=arm,**{k:v[j].item() for k,v in metrics.items()}) for j,row in enumerate(meta))
                states.extend(dict(**row,arm=arm,**{k:v[j].item() for k,v in low.items()}) for j,row in enumerate(meta))
    return pd.DataFrame(rows),pd.DataFrame(states),pd.DataFrame(diag)


def run():
    native,prior=Native(),load_condition(BASE)
    prior_path=checkpoint(BASE,0,PRIOR)
    original_path=checkpoint("linear_decoder",0,LINEAR)
    prior_receipt=R/f"{LINEAR}_verification.json"
    receipt=json.loads(prior_receipt.read_text())
    assert receipt["fixed_prior"]==sha(prior_path) and receipt["weights"]["linear_decoder"]==sha(original_path)
    original=torch.load(original_path,map_location="cuda")["weight"]
    registry=json.loads((R/f"{RIDGE}_verification.json").read_text())
    panels,calls={},{}
    for cohort,(dataset,count) in roles().items():
        cases=origins(dataset,count)
        assert [[r["file"],r["start"]] for r in cases] == registry["starts"][cohort]
        fields,calls[cohort]=collect(native,prior,dataset,cases)
        panels[cohort]=cases,fields
        print(cohort,len(cases),calls[cohort],flush=True)
    fitted,refit_rows=fit_refits(prior,panels["fit"],panels["source_selection"])
    scalars,scale_rows=fit_scalars(panels["fit"],panels["source_selection"],original)
    del panels["fit"]
    for arm,weight in fitted.items():
        atomic_save(dict(arm=arm,backbone=sha(CHECKPOINT),baseline=sha(prior_path),weight=weight.cpu()),
                    checkpoint(arm,0,TAG))
    pd.DataFrame(refit_rows+scale_rows).to_csv(R/f"{TAG}_selection.csv",index=False)
    current,low,diag=score(prior,panels,original,fitted,scalars)
    old=R/f"{LINEAR}_windows.csv.gz"
    assert sha(old)==receipt["output"]
    refs=pd.read_csv(old).query('arm in ["simple","capacity_simple"]')
    table=pd.concat((current,refs),ignore_index=True)
    path,low_path,diag_path=(R/f"{TAG}_{tail}.csv.gz" for tail in ("windows","low_windows","mask_diagnostics"))
    table.to_csv(path,index=False)
    low.to_csv(low_path,index=False)
    diag.to_csv(diag_path,index=False)
    summary=summarize(table,PAIRS)
    summary.to_csv(R/f"{TAG}_paired.csv",index=False)
    summarize(low,tuple((a,b) for a,b in PAIRS if b not in ("simple","capacity_simple"))).to_csv(
        R/f"{TAG}_low_paired.csv",index=False)
    (R/f"{TAG}_verification.json").write_text(json.dumps(
        dict(code=sha(Path(__file__)),protocol=sha(PROTOCOL),backbone=sha(CHECKPOINT),frames=FRAMES,calls=calls,
             prior=sha(prior_path),original=sha(original_path),reference=sha(prior_receipt),
             output=sha(path),low_output=sha(low_path),diagnostics=sha(diag_path),scalars=scalars,
             refits={a:sha(checkpoint(a,0,TAG)) for a in REFITS},learned_parameters=WIDTH*MODES),
        indent=2)+"\n")
    print(summary.query('metric in ["mse","lag4"]').round(5).to_string(index=False))


if __name__=="__main__":
    run()
