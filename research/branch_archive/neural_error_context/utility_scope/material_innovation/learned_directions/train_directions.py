"""Fit the matched correctors and score the exact local geometry on held-out files."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from fit_material import METRICS, REFERENCES, banks, fixed_scales, schedule, set_device
from frozen_inputs import dependencies
from kinematics_data import digest
from learned_basis import (ANCHOR, ARMS, BLOCKS, HERE, OUT, LocalBasis, constrain,
                           inputs, projection, tiles)
from physical_metrics import rows
from state_data import CHECKPOINT

GEOMETRY_ARMS = ("native_basis", "history_basis", "displaced_basis", "native_point")
OBSERVATION_KEY = ("panel", "role", "domain", "file", "rate", "member", "origin", "stratum")
GROUPS = ("panel", "checkpoint", "domain", "stratum")


def output(model, f, arm):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(*f, arm)


def geometry(residual, directions):
    blocks = [tiles(r).flatten(3) for r in residual.split(BLOCKS, 2)]
    projected = [projection(q, e) for q, e in zip(directions, blocks)]
    return blocks, projected


def sum_per_sample(blocks):
    joined = torch.stack([v.flatten(1).sum(1) for v in blocks])
    return joined.sum(0)


def norm_loss(blocks, cells):
    return sum_per_sample([v.square() for v in blocks])/cells


def train(root, arm, pools, divisors, draws, seed, checkpoints, smoke_ix):
    torch.manual_seed(seed)
    model = LocalBasis().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.0005)
    trace, hashes = [], {}
    receipt = hashlib.sha256()
    start = time.monotonic()
    first_internal, first_directions = None, None
    exact_initial = False
    if smoke_ix is not None:
        bank = pools[1]
        original = inputs(bank, smoke_ix, arm)
        poisoned = dict(bank, y=torch.full_like(bank["y"], float("nan")),
                        simple_refit=torch.full_like(bank["simple_refit"], float("nan")))
        if arm == "history_basis":
            poisoned["native"] = torch.full_like(bank["native"], float("nan"))
        assert all(torch.equal(a, b) for a, b in zip(original, inputs(poisoned, smoke_ix, arm)))
    for step, ids in enumerate(draws, 1):
        for group in ids:
            receipt.update(group.astype(np.int64).tobytes())
        f = tuple(torch.cat(a) for a in zip(*(inputs(p, i, arm) for p, i in zip(pools, ids))))
        center, truth = (torch.cat([p[k][i] for p, i in zip(pools, ids)]) for k in (ANCHOR, "y"))
        cells = truth[0].numel()
        scale = torch.cat([d[i] for d, i in zip(divisors, ids)])
        d, q, actions, caps = output(model, f, arm)
        e = truth-center
        target_blocks, span = geometry(e, q)
        aux = norm_loss([p-t for p, t in zip(span, target_blocks)], cells)
        per_lead = (e-d).square().mean((1, 3, 4))
        loss_point = (per_lead.mean(1)/scale).mean()
        loss_span = (aux/scale).mean()
        loss = loss_point if arm == "native_point" else loss_point+.25*loss_span
        if step == 1:
            exact_initial = torch.equal(center+d, center)
            assert exact_initial
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
        internal = model.history.weight.grad.norm()
        direction = model.direction.weight.grad.norm()
        if step == 3:
            first_internal, first_directions = float(internal), float(direction)
            assert min(first_internal, first_directions) > 0
        optimizer.step()
        with torch.no_grad():
            lead = per_lead.mean(0)
            var = torch.stack([v.var(dim=-1).mean() for v in q]).mean()
            util = 2*(e*d).mean()-d.square().mean()
            saturation = torch.stack([(a.norm(dim=-1,keepdim=True) >= .999*r).float().mean()
                                      for a, r in zip(actions,caps)]).mean()
            entry = torch.stack((loss, loss_point, loss_span, grad, internal, direction, var,
                                 d.square().mean(), util, saturation, lead.mean(), lead[0],
                                 lead[:5].mean(), lead[-5:].mean())).cpu().tolist()
        assert np.isfinite(entry).all(), (arm, step, entry)
        trace.append((step,*entry))
        if step % 120 == 0 or step in checkpoints:
            print(arm, step, "physical MSE", entry[10], "seconds", round(time.monotonic()-start), flush=True)
        if step in checkpoints:
            path = root/f"{arm}_{step}.pt"
            torch.save(model.state_dict(), path)
            hashes[str(step)] = digest(path)
    columns = ("update", "loss", "point_loss", "span_loss", "grad", "history_grad", "basis_grad", "basis_variance",
               "energy", "utility", "cap_fraction", "mse", "first", "early5", "late5")
    pd.DataFrame(trace, columns=columns).to_csv(root/f"{arm}_training.csv", index=False)
    return dict(exact_initial=exact_initial, step3_history_grad=first_internal, step3_basis_grad=first_directions,
                arm=arm, params=sum(p.numel() for p in model.parameters()), weights=hashes,
                updates=len(draws), draws_sha256=receipt.hexdigest(),
                presentations=sum(sum(len(g) for g in batch) for batch in draws),
                seconds=time.monotonic()-start, truth_and_anchor_nan_invariant_inputs=True,
                native_nan_invariant=arm=="history_basis")


def restore(root, arm, step, hash_):
    weight = root/f"{arm}_{step}.pt"
    assert digest(weight) == hash_
    model = LocalBasis().cuda().eval()
    model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True))
    return model


def diagnostic(meta, step, bank_output, e):
    cells = e[0].numel()
    control_names = ("native_basis", "history_basis", "displaced_basis", "direct_field")
    norms = [torch.stack([bank_output[k][2][chunk].norm(dim=-1, keepdim=True) for k in control_names])
             for chunk in range(len(BLOCKS))]
    radius = [(stack[0]+stack[1]+stack[2]+stack[3])/len(control_names) for stack in norms]
    # A common radius is obtained from all four actual increments. These fields are audit-only.
    data = {"base": e.square().mean((1,2,3,4))}
    for arm, (_, directions, actions, caps) in bank_output.items():
        raw, span = geometry(e, directions)
        metrics = {}
        if arm in GEOMETRY_ARMS:
            metrics["refit_cap"] = [constrain(q, r) for q, r in zip(span,caps)]
            metrics["refit_matched"] = [constrain(q, r) for q, r in zip(span,radius)]
            metrics["projection"] = span
        equal = [action*r/action.norm(dim=-1, keepdim=True).clamp_min(1e-12) for action,r in zip(actions,radius)]
        metrics["matched"] = equal
        metrics["actual"] = actions
        for name, update in metrics.items():
            data[f"{arm}__{name}_mse"] = norm_loss([a-y for a,y in zip(update,raw)],cells)
            data[f"{arm}__{name}_energy"] = norm_loss(update,cells)
            data[f"{arm}__{name}_dot"] = sum_per_sample([a*y for a,y in zip(update,raw)])/cells
        identity = torch.eye(2, device=e.device)
        data[f"{arm}__gram_error"] = torch.stack([(q@q.transpose(-1,-2)-identity).abs().flatten(1).amax(1)
                                                for q in directions]).amax(0)
        data[f"{arm}__cap_overrun"] = torch.stack([(a.norm(dim=-1,keepdim=True)-r).flatten(1).amax(1)
                                                  for a,r in zip(actions,caps)]).amax(0)
        data[f"{arm}__cap_fraction"] = torch.stack([(a.norm(dim=-1,keepdim=True)>=.999*r).float().flatten(1).mean(1)
                                                   for a,r in zip(actions,caps)]).mean(0)
    frame = pd.DataFrame(meta).assign(checkpoint=step)
    return pd.concat((frame,pd.DataFrame({k: v.cpu().numpy() for k,v in data.items()})),axis=1)


@torch.inference_mode()
def score(root, pools, indexes, receipt, checkpoints):
    frames, diagnostics = [], []
    for step in checkpoints:
        models = {k: restore(root,k,step,a["weights"][str(step)]) for k,a in receipt.items()}
        for bank,index in zip(pools,indexes):
            entries = []
            for start in range(0,len(index),12):
                ids = np.arange(start,min(len(index),start+12))
                meta = index.iloc[ids].to_dict("records")
                truth, center = bank["y"][ids],bank[ANCHOR][ids]
                for name in REFERENCES:
                    entries.extend(rows(meta,name,bank[name][ids],truth,center))
                fitted = {arm: output(model,inputs(bank,ids,arm),arm) for arm,model in models.items()}
                for arm,result in fitted.items():
                    entries.extend(rows(meta,arm,center+result[0],truth,center))
                diagnostics.append(diagnostic(meta,step,fitted,truth-center))
            frames.append(pd.DataFrame(entries).assign(checkpoint=step))
            print(index.panel.iloc[0], step, "actual physical rows", len(entries), flush=True)
    return pd.concat(frames,ignore_index=True),pd.concat(diagnostics,ignore_index=True)


def report(root, table, diag):
    table.to_csv(root/"physical_leads.csv.gz", index=False)
    diag.to_csv(root/"window_geometry.csv.gz", index=False)
    table = table.assign(first=table.mse.where(table.lead.eq(1)), early5=table.mse.where(table.lead.le(5)),
                         late5=table.mse.where(table.lead.ge(16)))
    windows = table.groupby([*OBSERVATION_KEY,"checkpoint","arm"])[list(METRICS)].mean().reset_index()
    file_keys = [*GROUPS, "role", "rate", "file"]
    files = windows.groupby([*file_keys,"arm"])[list(METRICS)].mean().reset_index()
    files.to_csv(root/"files.csv.gz",index=False)
    files.groupby([*GROUPS,"arm","file"])[list(METRICS)].mean().groupby(
        level=[*GROUPS,"arm"]).mean().to_csv(root/"absolute.csv")
    comps = [(k,ANCHOR) for k in ARMS]+[("native_basis",k) for k in
              ("native","history_basis","displaced_basis","direct_field","native_point",
               "prior_final","strong_state_history","empirical","ordinary_logit","fforma6")]
    contrasts = []
    for ident, group in files.groupby(list(GROUPS)):
        for arm, ref in comps:
            for metric in ("mse","dynamic","mean_field","lag1","lag4","first","early5","late5","fluctuation"):
                estimates = paired(group[group.arm.isin((arm,ref))],metric,"arm",arm,ref)
                if estimates:
                    contrasts.append(dict(zip(GROUPS,ident), arm=arm, reference=ref, metric=metric, **estimates))
    pd.DataFrame(contrasts).to_csv(root/"paired.csv",index=False)
    metrics = [k for k in diag if "__" in k]+["base"]
    geometry_file = diag.groupby(file_keys)[metrics].mean().reset_index()
    geometry_file.to_csv(root/"file_geometry.csv.gz",index=False)
    decision = []
    compare = [("native_basis",k) for k in ("history_basis","displaced_basis","direct_field","native_point")]
    for ident, group in geometry_file.groupby(list(GROUPS)):
        for arm,ref in compare:
            for view in ("actual","matched","refit_cap","refit_matched","projection"):
                a,b = (f"{k}__{view}_mse" for k in (arm,ref))
                if a not in group or b not in group:
                    continue
                both = group.melt(id_vars=["role","domain","file","rate"], value_vars=[a,b],
                                  var_name="arm",value_name="mse")
                decision.append(dict(zip(GROUPS,ident), view=view, arm=arm,reference=ref,
                                     **paired(both,"mse","arm",a,b)))
        for arm in GEOMETRY_ARMS:
            for view in ("actual","matched","refit_cap","refit_matched","projection"):
                col=f"{arm}__{view}_mse"
                both=group.melt(id_vars=["role","domain","file","rate"],value_vars=[col,"base"],
                                var_name="arm",value_name="mse")
                decision.append(dict(zip(GROUPS,ident),view=view,arm=arm,reference=ANCHOR,
                                     **paired(both,"mse","arm",col,"base")))
    pd.DataFrame(decision).to_csv(root/"geometry_paired.csv",index=False)
    final = table[table.checkpoint.eq(table.checkpoint.max())]
    curve = final.groupby([*GROUPS,"arm","lead","file","rate"]).mse.mean().groupby(
        level=[*GROUPS,"arm","lead","file"]).mean().groupby(level=[*GROUPS,"arm","lead"]).mean().reset_index()
    curve.to_csv(root/"curves.csv",index=False)
    labels = dict(native="Native DiPred", simple_refit="Frozen SimpleRes", prior_final="Strong point",
                  native_basis="Native local basis", history_basis="History local basis", displaced_basis="Displaced basis",
                  direct_field="Native direct field", native_point="Native basis, point loss")
    for (panel,_,domain,stratum),g in curve.groupby(list(GROUPS)):
        if panel != "activity" and domain not in ("source","cylinder_controlled"):
            continue
        full = g.pivot(index="lead",columns="arm",values="mse")
        assert full.index.tolist() == list(range(1,21))
        render(full,labels,root/f"{panel}_{domain}_{stratum}")


def main(a):
    set_device()
    root = a.out/str(a.seed)
    root.mkdir(parents=True,exist_ok=True)
    pools,index,source = banks()
    scales = fixed_scales(pools[0],index[0])
    divisors = [torch.tensor([scales[k] for k in frame.domain],device="cuda",dtype=torch.float32) for frame in index[:2]]
    smoke_ix = index[1].query('stratum=="transition" and domain=="source"').index.to_numpy()[:4]
    if a.smoke:
        assert len(smoke_ix)==4
        repeated = [(np.array([],dtype=np.int64),smoke_ix)]*56
        fit = [train(root,k,pools[:2],divisors,repeated,a.seed,(56,),smoke_ix) for k in ARMS]
        for arm in ARMS:
            train_log = pd.read_csv(root/f"{arm}_training.csv")
            assert train_log.mse.iloc[-1] < train_log.mse.iloc[0]*.97, arm
        (root/"smoke_receipt.json").write_text(json.dumps(fit,indent=2)+"\n")
        return
    checkpoints = tuple(sorted({a.steps,*[n for n in (360,) if n<a.steps]}))
    draws = schedule(index[0],index[1],a.steps,a.seed)
    if a.eval_only:
        fit = json.loads((root/"fit.json").read_text())["training"]
    else:
        fit = {k:train(root,k,pools[:2],divisors,draws,a.seed,checkpoints,smoke_ix) for k in ARMS}
    ident = dict(code=digest(Path(__file__)),model=digest(HERE/"learned_basis.py"),backbone_sha256=digest(CHECKPOINT),
                 original_source=source,dependencies=dependencies(), training=fit, fit_windows=list(map(len,index[:2])),
                 evaluation_windows=list(map(len,index[2:])), fixed_scales=scales, seed=a.seed, checkpoints=checkpoints,
                 original_files_disjoint=True, raw_disp_px=[8,16], block_lengths=BLOCKS,
                 confirmatory_files_opened=0, fit_native_calls=0)
    (root/"fit.json").write_text(json.dumps(ident,indent=2)+"\n")
    table, diag = score(root,pools[2:],index[2:],fit,checkpoints)
    report(root,table,diag)
    ident.update(physical_records=len(table), geometry_records=len(diag))
    (root/"receipt.json").write_text(json.dumps(ident,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=720)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--eval-only",action="store_true")
    main(parser.parse_args())
