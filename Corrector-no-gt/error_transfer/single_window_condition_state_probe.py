"""Separate upstream state observability from residual coupling in a frozen 20-to-20 forecast."""
import json
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .score_patch_coefficients import as_matrix
from .signed_field_recurrence import UNIT
from .single_window_condition_transport import BOUND, CONDITIONS, PENALTIES, TAPS, ConditionalPatchTransport
from .single_window_condition_transport import PER_VELOCITY, load_reference, roles
from .single_window_patch_transport import PATCHES
from .single_window_residual import BATCH, FRAMES, collect, measures, origins, stratum_weights, summarize
from .single_window_ridge_state import TAG as RIDGE, reconstruction
from .single_window_split_state import MEAN_WIDTH
from .single_window_transport_tangent import TAG as FIXED
from .train_signed_field import R

TAG = "single_window_condition_state_probe"
ARMS = ("observed_previous", "observed_first", "forecast_previous", "boundary_increment")
ORACLE_SWAP = "observed_fit_forecast_input"
BASE = "frame_spatial"
PAIRS = tuple((arm, BASE) for arm in (*ARMS, ORACLE_SWAP)) + (
    ("observed_previous", "observed_first"), ("observed_previous", "forecast_previous"),
    ("observed_previous", ORACLE_SWAP), ("boundary_increment", "forecast_previous"),
)


def previous(source):
    return torch.cat((torch.zeros_like(source[:, :1]), source[:, :-1]), dim=1)


def first(source):
    return torch.cat((torch.zeros_like(source[:, :1]), source[:, :1].expand(-1, FRAMES-1, -1, -1)), dim=1)


@torch.inference_mode()
def prepare(net, native, h, b, truth):
    design = net.design(native, h, b)
    _, _, proposal = net.proposal(design)
    level = (net.level(design[:, :1, :, :MEAN_WIDTH]) @ net.low).transpose(2, 3)
    observed = ((as_matrix((truth-b)/UNIT).transpose(2, 3)) @ net.low).transpose(2, 3) - level
    forecast = proposal-proposal.mean(dim=1, keepdim=True)
    increment = h[:, :, -1:] - h[:, :, -5:-4]
    boundary = ((as_matrix(increment/UNIT).transpose(2, 3)) @ net.low).transpose(2, 3)
    states = {"observed_previous": previous(observed), "observed_first": first(observed),
              "forecast_previous": previous(forecast), "boundary_increment": first(boundary)}
    context = net.context(native,b)["flow"]
    base = b+net.from_inputs(design, {"flow":context})
    return states, context, observed-forecast, base


def spatial(net, state):
    return F.pad(state, (0, 1))[..., net.neighbors]


@torch.inference_mode()
def statistics(net, native, cases, data):
    dimensions = TAPS*CONDITIONS
    weights = torch.as_tensor(stratum_weights(cases), dtype=torch.float64, device="cuda")
    gram = {arm: torch.zeros(PER_VELOCITY, dimensions, dimensions, device="cuda", dtype=torch.float64)
            for arm in ARMS}
    cross = {arm: value[..., 0].clone() for arm, value in gram.items()}
    for i,(h,b,y) in enumerate(data.cuda().split(BATCH, dim=1)):
        states, context, target, _ = prepare(net,native,h,b,y)
        target = target.reshape(len(h), FRAMES, 2, PER_VELOCITY, PATCHES)
        target = target.permute(3, 0, 1, 2, 4).reshape(PER_VELOCITY, len(h), -1, 1).double()
        w = weights[i*BATCH:i*BATCH+len(h)][None, :, None, None]/target.shape[2]
        weighted = (target*w).flatten(1,2)
        for arm, state in states.items():
            mapping = spatial(net,state).unsqueeze(-2)*context[:, :, None, None]
            x = mapping.reshape(len(h), FRAMES, 2, PER_VELOCITY, dimensions, PATCHES)
            x = x.permute(3, 0, 1, 2, 5, 4).reshape(PER_VELOCITY, len(h), -1, dimensions).double()
            adj = x.flatten(1,2).transpose(1,2)
            gram[arm] += adj @ (x*w).flatten(1,2)
            cross[arm] += (adj @ weighted).squeeze(-1)
    return gram, cross


def perturbation(net, source, context, weight):
    taps = torch.einsum("btcp,mkc->btmkp", context, weight.float().reshape(PER_VELOCITY,TAPS,CONDITIONS))
    taps = taps / (taps.abs().sum(dim=3, keepdim=True)/BOUND).clamp_min(1.)
    projected = (spatial(net,source)*taps.repeat(1,1,2,1,1)).sum(dim=3).transpose(2,3)
    return UNIT*reconstruction(projected @ net.low.T)


@torch.inference_mode()
def fit(net, native, panels):
    gram, cross = statistics(net, native, *panels["fit"])
    rows, data = panels["source_selection"]
    weights = stratum_weights(rows)
    held = [(prepare(net,native,h,b,y),y) for h,b,y in data.cuda().split(BATCH,dim=1)]
    selections, results = [], {}
    for arm in ARMS:
        scale = gram[arm].diagonal(dim1=-2,dim2=-1).clamp_min(1.e-12)
        estimates = [(None, torch.zeros_like(cross[arm]))]
        for penalty in PENALTIES:
            matrix = gram[arm] + torch.diag_embed(penalty*scale)
            estimates.append((penalty, torch.linalg.solve(matrix,cross[arm].unsqueeze(-1)).squeeze(-1)))
        outcomes = []
        for penalty, value in estimates:
            scores = [(base + perturbation(net,states[arm],context,value)-y).square().mean(dim=(1,2,3,4))
                      for (states,context,_,base),y in held]
            outcomes.append(dict(arm=arm, penalty=penalty, held_mse=float(weights @ torch.cat(scores).cpu().numpy()),
                                 norms=value.norm().item()))
        chosen = min(range(len(outcomes)), key=lambda i: outcomes[i]["held_mse"])
        results[arm] = estimates[chosen][1]
        selections.extend(dict(**row,selected=i==chosen) for i,row in enumerate(outcomes))
        print(outcomes[chosen], flush=True)
    pd.DataFrame(selections).to_csv(R / f"{TAG}_selection.csv", index=False)
    return results


@torch.inference_mode()
def score(net, native, panels, fitted):
    rows = []
    for cohort, (cases,data) in panels.items():
        for i, (h,b,y) in enumerate(data.cuda().split(BATCH,dim=1)):
            states, context, _, base = prepare(net,native,h,b,y)
            forecasts = {arm: base + perturbation(net,states[arm],context,weights) for arm,weights in fitted.items()}
            forecasts[ORACLE_SWAP] = base + perturbation(net,states["forecast_previous"],context,fitted["observed_previous"])
            forecasts[BASE] = base
            for arm, forecast in forecasts.items():
                torch.testing.assert_close(forecast[:,:,:1],base[:,:,:1],rtol=0.,atol=0.)
                stats = measures(forecast,y)
                for j, case in enumerate(cases[i*BATCH:i*BATCH+len(h)]):
                    rows.append(dict(dataset=cohort,file=case["file"],origin=case["start"],condition=case["re"],
                                     arm=arm,seed=0,**{m:v[j].item() for m,v in stats.items()}))
    return pd.DataFrame(rows)


def run():
    native = Native()
    net = ConditionalPatchTransport("flow_previous")
    net.load_state_dict(load_reference(), strict=False)
    net = net.cuda().eval().requires_grad_(False)
    prior = R / f"{RIDGE}_verification.json"
    old = json.loads(prior.read_text())
    panels, calls = {}, {}
    for cohort, (dataset,count) in roles().items():
        cases = origins(dataset,count)
        assert [[r["file"],r["start"]] for r in cases] == old["starts"][cohort]
        data, calls[cohort] = collect(native,dataset,cases)
        panels[cohort] = cases,data
        print(cohort,len(cases),calls[cohort],flush=True)
    fitted = fit(net,native,panels)
    del panels["fit"]
    output = score(net,native,panels,fitted)
    path = R / f"{TAG}_windows.csv.gz"
    output.to_csv(path,index=False)
    result = summarize(output, PAIRS)
    result.to_csv(R / f"{TAG}_paired.csv", index=False)
    (R / f"{TAG}_verification.json").write_text(json.dumps(
        dict(code=sha(Path(__file__)),protocol=sha(PROTOCOL),backbone=sha(CHECKPOINT),frames=FRAMES,
             reference=sha(R / f"{FIXED}_verification.json"),calls=calls,output=sha(path),
             coefficient_count=PER_VELOCITY*TAPS*CONDITIONS,
             scope="Oracle arms access an earlier measured target to localize the information bottleneck.",
             coefficients={arm:v.cpu().tolist() for arm,v in fitted.items()}), indent=2)+"\n")
    print(result.query('metric in ["mse","lag4"]').round(5).to_string(index=False))


if __name__ == "__main__":
    run()
